//! Multi-space isolation on the RECALL read path.
//!
//! The most important correctness property of a multi-tenant memory store:
//! one space's RECALL must not return another space's memories. Brain enforces
//! this structurally — every memory row carries its owning `space_id`, RECALL
//! carries no client-supplied space filter, and the handler scopes every read
//! to the caller's authenticated space. There is no cross-space read path to
//! opt into. This test proves that scoping holds.
//!
//! A single shard (`start(1)`) forces both spaces onto shard 0 — `hash(space)
//! % 1 == 0` — so what's under test is the *logical* per-space filter, not the
//! incidental physical separation that distinct shards would provide.
//!
//! These tests assert which memories appear in a result set.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::error::ErrorResponse;
use brain_protocol::envelope::request::{
    EncodeRequest, MemoryInspectRequest, RecallRequest, RequestBody, SpaceCreateRequest,
    TxnAbortRequest, TxnBeginRequest, TxnCommitRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::{ErrorCategoryWire, ErrorCodeWire};
use brain_protocol::Frame;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
#[cfg(feature = "wal-crash-test-hooks")]
use tokio::time::{sleep, Instant};

use brain_server::config;
use redb::ReadableTable;

mod support_derived;
mod support_harness;

#[cfg(feature = "wal-crash-test-hooks")]
use brain_protocol::envelope::request::{ForgetRequest, LinkRequest, UnlinkRequest};
#[cfg(feature = "wal-crash-test-hooks")]
use brain_protocol::shared::primitives::{EdgeKindWire, ForgetMode};
use support_harness::start_with_real_keystore;
#[cfg(feature = "wal-crash-test-hooks")]
use support_harness::start_with_real_keystore_paused_after_sync;

const FLAG_EOS: u8 = 1 << 7;

/// Stops `server` once the link worker has settled every memory written to
/// `spaces`. A server booted afterwards over `data_dir` finds no link work:
/// it opens no generation and syncs no record before the test's own requests.
#[cfg(feature = "wal-crash-test-hooks")]
async fn stop_with_links_settled(
    server: support_harness::Server,
    data_dir: &std::path::Path,
    spaces: &[[u8; 16]],
) {
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    for space in spaces {
        support_derived::wait_hint_cleared(
            data_dir,
            "test",
            *space,
            brain_metadata::SpaceWork::Links,
            scratch.path(),
        )
        .await;
    }
    server.stop().await;
}

/// [`start_with_real_keystore`] on a shard that derives no `SimilarTo` or
/// `FollowedBy` edge, so every memory edge in a space is one a caller linked.
#[cfg(feature = "wal-crash-test-hooks")]
async fn start_with_caller_edges_only(data_dir: &std::path::Path) -> support_harness::Server {
    support_harness::start_with_real_keystore_from_config(
        data_dir,
        support_harness::stub_dispatcher(),
        |cfg| {
            cfg.workers.auto_edge.enabled = false;
            cfg.workers.temporal_edge.enabled = false;
        },
    )
    .await
}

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

/// Encode `text` and return the assigned `memory_id`.
async fn encode(client: &mut TcpStream, stream_id: u32, text: &str) -> u128 {
    encode_with_request_id(client, stream_id, text, *uuid::Uuid::now_v7().as_bytes())
        .await
        .0
}

async fn encode_with_request_id(
    client: &mut TcpStream,
    stream_id: u32,
    text: &str,
    request_id: [u8; 16],
) -> (u128, u64) {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        (encode_request(text, request_id), request_id),
    )
    .await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => (r.memory_id, r.lsn),
        other => panic!("encode failed: opcode={opcode} body={other:?}"),
    }
}

fn encode_request(text: &str, _request_id: [u8; 16]) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        source_context: None,
        text: text.into(),
        session_id: 0,
        txn_id: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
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

#[cfg(feature = "wal-crash-test-hooks")]
async fn stage_transaction_link_unlink_forget(
    client: &mut TcpStream,
    txn_id: [u8; 16],
    source_id: u128,
    survivor_id: u128,
    unlinked_id: u128,
    forgotten_id: u128,
) {
    let requests = [
        (
            RequestBody::Link(LinkRequest {
                source: source_id,
                target: survivor_id,
                kind: EdgeKindWire::References,
                weight: 1.0,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [0xE1; 16],
        ),
        (
            RequestBody::Link(LinkRequest {
                source: source_id,
                target: unlinked_id,
                kind: EdgeKindWire::References,
                weight: 1.0,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [0xE2; 16],
        ),
        (
            RequestBody::Unlink(UnlinkRequest {
                source: source_id,
                target: unlinked_id,
                kind: EdgeKindWire::References,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [0xE3; 16],
        ),
        (
            RequestBody::Forget(ForgetRequest {
                memory_id: forgotten_id,
                mode: ForgetMode::Hard,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [0xE4; 16],
        ),
    ];
    let [link_survivor, link_unlinked, unlink, forget] = requests;
    for (stream_id, request, target_id) in [
        (7, link_survivor, survivor_id),
        (9, link_unlinked, unlinked_id),
    ] {
        let (opcode, response) = round_trip(client, stream_id, request).await;
        assert_eq!(opcode, Opcode::LinkResp.as_u16(), "{response:?}");
        let ResponseBody::Link(response) = response else {
            panic!("expected LINK preview: {response:?}");
        };
        assert_eq!(response.source, source_id);
        assert_eq!(response.target, target_id);
        assert_eq!(response.kind, EdgeKindWire::References);
        assert_eq!(response.weight, 1.0);
        assert!(response.created_at_unix_nanos > 0);
        assert!(!response.already_existed);
    }
    let (opcode, response) = round_trip(client, 11, unlink).await;
    assert_eq!(opcode, Opcode::UnlinkResp.as_u16(), "{response:?}");
    let ResponseBody::Unlink(response) = response else {
        panic!("expected UNLINK preview: {response:?}");
    };
    assert_eq!(response.source, source_id);
    assert_eq!(response.target, unlinked_id);
    assert_eq!(response.kind, EdgeKindWire::References);
    assert!(response.removed);

    let (opcode, response) = round_trip(client, 13, forget).await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16(), "{response:?}");
    let ResponseBody::Forget(response) = response else {
        panic!("expected FORGET preview: {response:?}");
    };
    assert_eq!(response.memory_id, forgotten_id);
    assert!(!response.was_already_forgotten);
    assert_eq!(response.edges_removed, 0);
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_operation_admission() {
    let data_dir = tempfile::tempdir().expect("isolated transaction operation directory");
    seed_test_namespace(data_dir.path());
    let target_space = [0xC4; 16];
    let sibling_space = [0xC5; 16];
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut target = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect transaction target");
    let mut sibling = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect sibling transaction scope");
    handshake_as(
        &mut target,
        &server.mint("test", target_space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut sibling,
        &server.mint("test", sibling_space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    create_space(&mut target, 1).await;
    create_space(&mut sibling, 1).await;
    let txn_id = [0xC6; 16];
    let (opcode, response) = round_trip(
        &mut target,
        5,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
    assert!(matches!(response, ResponseBody::TxnBegin(_)));
    let (source_id, _) = encode_in_transaction(
        &mut target,
        7,
        "native transaction link source",
        [0xC7; 16],
        txn_id,
    )
    .await;
    let (survivor_id, _) = encode_in_transaction(
        &mut target,
        9,
        "native linked transaction survivor",
        [0xC8; 16],
        txn_id,
    )
    .await;
    let (unlinked_id, _) = encode_in_transaction(
        &mut target,
        11,
        "native unlinked transaction member",
        [0xC9; 16],
        txn_id,
    )
    .await;
    let (forgotten_id, _) = encode_in_transaction(
        &mut target,
        13,
        "native forgotten transaction member",
        [0xCA; 16],
        txn_id,
    )
    .await;
    stage_transaction_link_unlink_forget(
        &mut target,
        txn_id,
        source_id,
        survivor_id,
        unlinked_id,
        forgotten_id,
    )
    .await;
    let (opcode, response) = round_trip(
        &mut target,
        21,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(
        opcode,
        Opcode::TxnCommitResp.as_u16(),
        "commit response: {response:?}"
    );
    let ResponseBody::TxnCommit(response) = response else {
        panic!("expected transaction commit response: {response:?}");
    };
    assert_eq!(response.operations_applied, 8);
    match inspect(&mut target, 23, survivor_id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.text, "native linked transaction survivor")
        }
        other => panic!("mixed transaction ENCODE missing: {other:?}"),
    }
    match inspect(&mut target, 25, forgotten_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound,
            "hard FORGET applied in exact transaction"
        ),
        other => panic!("hard FORGET did not apply: {other:?}"),
    }
    let sibling_id = encode(&mut sibling, 1, "sibling transaction data").await;
    assert!(sibling_id > 0);
    server.stop().await;
    let (target_records, sibling_records) =
        generation_records_paths(data_dir.path(), target_space, sibling_space);
    let (target_facts, reference_targets) =
        generation_data_snapshot(&target_records, Some(source_id));
    assert_eq!(target_facts, (4, 1));
    assert_eq!(generation_data_facts(&sibling_records), (1, 1));
    assert_eq!(reference_targets, [survivor_id]);
    assert!(!reference_targets.contains(&unlinked_id));
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_admission_refusal_retry() {
    use brain_storage::wal::payload::{
        OperationReceiptPayload, SpaceTransactionOperationPayload, SpaceTransactionPayload,
    };
    use brain_storage::wal::{WalReader, WalRecord, WalRecordKind};

    let data_dir = tempfile::tempdir().expect("isolated transaction refusal directory");
    let root = data_dir.path();
    seed_test_namespace(root);
    let target_space = [0xA1; 16];
    let sibling_space = [0xA2; 16];
    let seed = start_with_real_keystore(root).await;
    let mut target = connect_preview_client(&seed, target_space).await;
    let mut sibling = connect_preview_client(&seed, sibling_space).await;
    create_space(&mut target, 1).await;
    create_space(&mut sibling, 1).await;
    drop(target);
    drop(sibling);
    seed.stop().await;
    let namespace = test_namespace_paths(root);
    let (target_records, _) = generation_records_paths(root, target_space, sibling_space);

    let server = start_with_real_keystore(root).await;
    let mut target = connect_preview_client(&server, target_space).await;
    let mut sibling = connect_preview_client(&server, sibling_space).await;
    let txn_id = [0xA3; 16];
    let encode_ids = [[0xA4; 16], [0xA5; 16]];
    begin_preview_transaction(&mut target, txn_id).await;
    let (source_id, _) =
        encode_in_transaction(&mut target, 3, "refusal source", encode_ids[0], txn_id).await;
    let (destination_id, _) =
        encode_in_transaction(&mut target, 5, "refusal target", encode_ids[1], txn_id).await;

    let shard = root.join("0");
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read isolated shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    let read_wal = || {
        WalReader::open(shard.join("wal"), shard_uuid)
            .expect("open isolated shard WAL")
            .collect::<Result<Vec<_>, _>>()
            .expect("decode isolated shard WAL")
    };
    let transaction_frames = |records: &[WalRecord]| {
        records
            .iter()
            .filter(|record| record.kind == WalRecordKind::SpaceTransaction)
            .map(|record| {
                SpaceTransactionPayload::decode(&record.payload)
                    .expect("decode isolated shard transaction")
            })
            .filter(|frame| frame.transaction_id().0.as_bytes() == &txn_id)
            .collect::<Vec<_>>()
    };
    // A refused keyed request appends exactly its own receipt, in the requesting space,
    // and nothing else: no data record and no record in any other space.
    let assert_only_receipt = |before: &[WalRecord], after: &[WalRecord], space, key, what| {
        assert_eq!(
            &after[..before.len()],
            before,
            "{what} rewrote earlier WAL records"
        );
        let [appended] = &after[before.len()..] else {
            panic!("{what} appended {:?}", &after[before.len()..]);
        };
        assert_eq!(appended.kind, WalRecordKind::OperationReceipt, "{what}");
        let receipt = OperationReceiptPayload::from_wal_record(appended)
            .expect("decode the refusal's operation receipt");
        assert_eq!(receipt.space(), space, "{what} wrote outside its own space");
        assert_eq!(receipt.key(), key, "{what} receipt names another request");
    };
    let baseline = read_wal();
    assert!(transaction_frames(&baseline).is_empty());

    let link = |request_id, weight| {
        (
            RequestBody::Link(LinkRequest {
                source: source_id,
                target: destination_id,
                kind: EdgeKindWire::References,
                weight,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            request_id,
        )
    };
    preview_error(
        round_trip(&mut sibling, 3, link([0xA6; 16], 0.5)).await,
        ErrorCodeWire::TxnNotFound,
    );
    let after_wrong_scope = read_wal();
    assert_only_receipt(
        &baseline,
        &after_wrong_scope,
        sibling_space,
        [0xA6; 16],
        "wrong scope",
    );
    assert!(transaction_frames(&after_wrong_scope).is_empty());

    let error = preview_error(
        round_trip(&mut target, 7, link([0xA7; 16], 2.0)).await,
        ErrorCodeWire::InvalidArgument,
    );
    assert!(error.message.contains("weight 2 out of range"), "{error:?}");
    let after_invalid = read_wal();
    assert_only_receipt(
        &after_wrong_scope,
        &after_invalid,
        target_space,
        [0xA7; 16],
        "invalid LINK",
    );
    assert!(transaction_frames(&after_invalid).is_empty());

    let accepted_link_id = [0xA8; 16];
    let (opcode, body) = round_trip(&mut target, 9, link(accepted_link_id, 0.5)).await;
    assert_eq!(opcode, Opcode::LinkResp.as_u16(), "{body:?}");
    assert!(matches!(body, ResponseBody::Link(_)));
    let (opcode, body) = round_trip(
        &mut target,
        11,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16(), "{body:?}");
    let ResponseBody::TxnCommit(commit) = body else {
        panic!("expected transaction commit response: {body:?}");
    };
    assert_eq!(commit.txn_id, txn_id);
    assert_eq!(commit.operations_applied, 3);

    let committed = transaction_frames(&read_wal());
    let [frame] = committed.as_slice() else {
        panic!("expected one transaction frame, found {}", committed.len());
    };
    drop(target);
    drop(sibling);
    server.stop().await;

    let identity = frame.identity();
    let frame_paths = brain_storage::SpaceGenerationPaths::new(&shard, &namespace, identity)
        .expect("derive WAL owner's exact generation paths");
    assert_eq!(frame_paths.records(), target_records);
    assert_eq!(frame.members().len(), commit.operations_applied as usize);
    let [source, destination, edge] = frame.members() else {
        panic!("expected two ENCODEs followed by one LINK");
    };
    for (member, request_id, memory_id) in [
        (source, encode_ids[0], source_id),
        (destination, encode_ids[1], destination_id),
    ] {
        assert_eq!(member.request_id().0.as_bytes(), &request_id);
        let SpaceTransactionOperationPayload::Encode(encode) = member.payload() else {
            panic!("expected ENCODE: {:?}", member.payload());
        };
        let body = encode
            .body_for(identity, frame.local_namespace())
            .expect("ENCODE belongs to the transaction owner");
        assert_eq!(body.memory_id.raw(), memory_id);
    }
    assert_eq!(edge.request_id().0.as_bytes(), &accepted_link_id);
    let SpaceTransactionOperationPayload::Link(link) = edge.payload() else {
        panic!("expected LINK: {:?}", edge.payload());
    };
    assert_eq!(link.source, brain_core::NodeRef::Memory(source_id.into()));
    assert_eq!(
        link.target,
        brain_core::NodeRef::Memory(destination_id.into())
    );
    assert_eq!(
        link.edge_kind,
        brain_core::EdgeKindRef::Builtin(brain_core::EdgeKind::References)
    );
    assert_eq!(link.weight, 0.5);
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_precommitted_targets() {
    let data_dir = tempfile::tempdir().expect("isolated precommitted transaction directory");
    seed_test_namespace(data_dir.path());
    let target_space = [0xD1; 16];
    let sibling_space = [0xD2; 16];
    let server = start_with_caller_edges_only(data_dir.path()).await;
    let mut target = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect precommitted target");
    let mut sibling = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect equal-ID sibling");
    handshake_as(
        &mut target,
        &server.mint("test", target_space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut sibling,
        &server.mint("test", sibling_space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    create_space(&mut target, 1).await;
    create_space(&mut sibling, 1).await;

    let source_text = "precommitted transaction source";
    let target_text = "precommitted transaction target";
    let source_id = encode(&mut target, 3, source_text).await;
    let target_id = encode(&mut target, 5, target_text).await;
    let stale_peer_id = encode(&mut target, 7, "forgotten stale-edge peer").await;
    let sibling_source_id = encode(&mut sibling, 3, "sibling source").await;
    let sibling_target_id = encode(&mut sibling, 5, "sibling target").await;
    assert_ne!(source_id, sibling_source_id);
    assert_ne!(target_id, sibling_target_id);

    server.stop().await;
    drop(target);
    drop(sibling);
    let (target_records, sibling_records) =
        generation_records_paths(data_dir.path(), target_space, sibling_space);
    link_generation_memories(&target_records, source_id, target_id);
    link_generation_memories(&target_records, source_id, stale_peer_id);
    forget_generation_memory(&target_records, stale_peer_id);
    copy_generation_memories(
        &target_records,
        &sibling_records,
        &[source_id, target_id],
        sibling_space,
    );

    let server = start_with_caller_edges_only(data_dir.path()).await;
    let mut target = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("reconnect precommitted target after copied sibling rows");
    let mut sibling = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("reconnect sibling with equal memory IDs");
    handshake_as(
        &mut target,
        &server.mint("test", target_space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut sibling,
        &server.mint("test", sibling_space, brain_metadata::api_keys::bits::FULL),
    )
    .await;

    let target_txn = [0xD4; 16];
    let sibling_txn = [0xD5; 16];
    for (client, stream_id, txn_id) in
        [(&mut target, 9, target_txn), (&mut sibling, 9, sibling_txn)]
    {
        let (opcode, body) = round_trip(
            client,
            stream_id,
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 30,
                act_as: None,
            }),
        )
        .await;
        assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
        assert!(matches!(body, ResponseBody::TxnBegin(_)));
    }

    let link_request = LinkRequest {
        source: source_id,
        target: target_id,
        kind: EdgeKindWire::References,
        weight: 0.75,
        txn_id: Some(target_txn),
        act_as: None,
    };
    let (opcode, body) = round_trip(
        &mut target,
        11,
        (RequestBody::Link(link_request.clone()), [0xD6; 16]),
    )
    .await;
    assert_eq!(opcode, Opcode::LinkResp.as_u16());
    let ResponseBody::Link(link_response) = body else {
        panic!("expected LINK response: {body:?}");
    };
    assert!(link_response.already_existed);
    let (opcode, body) = round_trip(
        &mut target,
        13,
        (
            RequestBody::Unlink(UnlinkRequest {
                source: source_id,
                target: target_id,
                kind: EdgeKindWire::References,
                txn_id: Some(target_txn),
                act_as: None,
            }),
            [0xD7; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::UnlinkResp.as_u16());
    assert!(matches!(body, ResponseBody::Unlink(response) if response.removed));
    let (opcode, body) = round_trip(
        &mut target,
        15,
        (
            RequestBody::Forget(ForgetRequest {
                memory_id: target_id,
                mode: ForgetMode::Hard,
                txn_id: Some(target_txn),
                act_as: None,
            }),
            [0xD8; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16());
    assert!(
        matches!(body, ResponseBody::Forget(response) if !response.was_already_forgotten && response.edges_removed == 0)
    );
    let (opcode, body) = round_trip(
        &mut target,
        29,
        (RequestBody::Link(link_request), [0xD6; 16]),
    )
    .await;
    preview_error((opcode, body), ErrorCodeWire::IdempotencyConflict);
    let (opcode, body) = round_trip(
        &mut target,
        27,
        (
            RequestBody::Link(LinkRequest {
                source: source_id,
                target: stale_peer_id,
                kind: EdgeKindWire::References,
                weight: 0.25,
                txn_id: Some(target_txn),
                act_as: None,
            }),
            [0xDD; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    assert!(
        matches!(body, ResponseBody::Error(error) if error.category == ErrorCategoryWire::Validation)
    );
    let (opcode, body) = round_trip(
        &mut target,
        17,
        (
            RequestBody::Link(LinkRequest {
                source: source_id,
                target: target_id,
                kind: EdgeKindWire::References,
                weight: 0.25,
                txn_id: Some(target_txn),
                act_as: None,
            }),
            [0xDB; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    assert!(
        matches!(body, ResponseBody::Error(error) if error.category == ErrorCategoryWire::NotFound)
    );
    let (opcode, body) = round_trip(
        &mut target,
        19,
        (
            RequestBody::Forget(ForgetRequest {
                memory_id: source_id,
                mode: ForgetMode::Hard,
                txn_id: Some(target_txn),
                act_as: None,
            }),
            [0xDC; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16());
    assert!(
        matches!(body, ResponseBody::Forget(response) if !response.was_already_forgotten && response.edges_removed == 0)
    );
    let (opcode, body) = round_trip(
        &mut target,
        21,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id: target_txn,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16());
    assert!(matches!(body, ResponseBody::TxnCommit(response) if response.operations_applied == 4));

    let (opcode, body) = round_trip(
        &mut sibling,
        11,
        (
            RequestBody::Unlink(UnlinkRequest {
                source: source_id,
                target: target_id,
                kind: EdgeKindWire::References,
                txn_id: Some(sibling_txn),
                act_as: None,
            }),
            [0xD9; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::UnlinkResp.as_u16());
    assert!(matches!(body, ResponseBody::Unlink(response) if !response.removed));
    let (opcode, body) = round_trip(
        &mut sibling,
        13,
        (
            RequestBody::Link(LinkRequest {
                source: source_id,
                target: target_id,
                kind: EdgeKindWire::References,
                weight: 0.5,
                txn_id: Some(sibling_txn),
                act_as: None,
            }),
            [0xDA; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::LinkResp.as_u16());
    assert!(matches!(body, ResponseBody::Link(response) if !response.already_existed));
    let (opcode, body) = round_trip(
        &mut sibling,
        15,
        RequestBody::TxnCommit(TxnCommitRequest {
            act_as: None,
            txn_id: sibling_txn,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16());
    assert!(matches!(body, ResponseBody::TxnCommit(response) if response.operations_applied == 2));

    match inspect(&mut target, 23, source_id).await {
        ResponseBody::Error(error) => assert_eq!(error.category, ErrorCategoryWire::NotFound),
        other => panic!("target hard FORGET was not applied: {other:?}"),
    }
    match inspect(&mut target, 25, target_id).await {
        ResponseBody::Error(error) => assert_eq!(error.category, ErrorCategoryWire::NotFound),
        other => panic!("target hard FORGET after rejected LINK was not applied: {other:?}"),
    }
    match inspect(&mut sibling, 17, sibling_target_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, "sibling target"),
        other => panic!("sibling equal-ID memory changed: {other:?}"),
    }
    server.stop().await;
    let target_db = brain_metadata::MetadataDb::open(&target_records)
        .expect("reopen target generation after hard FORGET");
    let target_txn = target_db.read_txn().expect("read target tombstone");
    let target_table = target_txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .expect("open target tombstone rows");
    let target_row = target_table
        .get(brain_core::MemoryId::from(source_id).to_be_bytes())
        .expect("read target tombstone row")
        .expect("target tombstone row remains");
    assert!(target_row.value().is_hard_forgotten());
    drop(target_row);
    drop(target_table);
    drop(target_txn);
    drop(target_db);

    let sibling_db = brain_metadata::MetadataDb::open(&sibling_records)
        .expect("reopen sibling generation after target hard FORGET");
    let sibling_txn = sibling_db.read_txn().expect("read sibling equal-ID row");
    let sibling_table = sibling_txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .expect("open sibling equal-ID rows");
    let sibling_row = sibling_table
        .get(brain_core::MemoryId::from(source_id).to_be_bytes())
        .expect("read sibling equal-ID memory")
        .expect("sibling keeps its equal-ID row");
    assert!(sibling_row.value().is_active());
    drop(sibling_row);
    drop(sibling_table);
    drop(sibling_txn);
    drop(sibling_db);
    assert_distinct_generation_files(data_dir.path(), target_space, sibling_space);
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_forget_high_degree() {
    let data_dir = tempfile::tempdir().expect("isolated high-degree transaction directory");
    seed_test_namespace(data_dir.path());
    let space = [0xE1; 16];
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = TcpStream::connect(server.data_plane_addr).await.unwrap();
    handshake_as(
        &mut client,
        &server.mint("test", space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    create_space(&mut client, 1).await;
    let anchor = encode(&mut client, 3, "high-degree transaction anchor").await;
    server.stop().await;
    drop(client);

    let (records, _) = generation_records_paths(data_dir.path(), space, space);
    let (unlinked_peer, duplicate_peer) = seed_high_degree_forget_edges(&records, anchor);
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = TcpStream::connect(server.data_plane_addr).await.unwrap();
    handshake_as(
        &mut client,
        &server.mint("test", space, brain_metadata::api_keys::bits::FULL),
    )
    .await;

    let txn_id = [0xE2; 16];
    let (opcode, _) = round_trip(
        &mut client,
        1,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());

    let (opcode, body) = round_trip(
        &mut client,
        3,
        (
            RequestBody::Link(LinkRequest {
                source: anchor,
                target: duplicate_peer,
                kind: EdgeKindWire::References,
                weight: 0.75,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [0xE3; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::LinkResp.as_u16());
    assert!(matches!(body, ResponseBody::Link(response) if response.already_existed));
    let (opcode, body) = round_trip(
        &mut client,
        5,
        (
            RequestBody::Unlink(UnlinkRequest {
                source: anchor,
                target: unlinked_peer,
                kind: EdgeKindWire::References,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [0xE4; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::UnlinkResp.as_u16());
    assert!(matches!(body, ResponseBody::Unlink(response) if response.removed));

    let (opcode, body) = round_trip(
        &mut client,
        7,
        (
            RequestBody::Forget(ForgetRequest {
                memory_id: anchor,
                mode: ForgetMode::Soft,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [0xE5; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16());
    let ResponseBody::Forget(response) = body else {
        panic!("unexpected FORGET response: {body:?}");
    };
    assert!(!response.was_already_forgotten);
    // 4,097 edges in each direction, less both edges to the inactive
    // peer and the buffered UNLINK, plus one self-edge.
    assert_eq!(response.edges_removed, 8192);

    let (opcode, body) = round_trip(
        &mut client,
        9,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16());
    assert!(matches!(body, ResponseBody::TxnCommit(response) if response.operations_applied == 3));
    match inspect(&mut client, 11, anchor).await {
        ResponseBody::Error(error) => assert_eq!(error.category, ErrorCategoryWire::NotFound),
        other => panic!("high-degree FORGET was not applied: {other:?}"),
    }
    server.stop().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
fn seed_high_degree_forget_edges(path: &std::path::Path, anchor: u128) -> (u128, u128) {
    use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
    use brain_metadata::tables::{edge, memory};

    let anchor = MemoryId::from(anchor);
    let peer = |offset| MemoryId::pack(anchor.namespace().raw(), anchor.slot() + offset, 1);
    let db = brain_metadata::MetadataDb::open(path).unwrap();
    let txn = db.write_txn().unwrap();
    {
        let mut memories = txn.open_table(memory::MEMORIES_TABLE).unwrap();
        let template = memories.get(anchor.to_be_bytes()).unwrap().unwrap().value();
        let mut edges = txn.open_table(edge::EDGES_TABLE).unwrap();
        let mut reverse = txn.open_table(edge::EDGES_REVERSE_TABLE).unwrap();
        let data = edge::EdgeData::new(1.0, edge::origin::EXPLICIT, edge::derived_by::CLIENT, 1);
        let mut link = |source, target| {
            edge::link(
                &mut edges,
                &mut reverse,
                NodeRef::Memory(source),
                EdgeKindRef::Builtin(EdgeKind::References),
                NodeRef::Memory(target),
                edge::zero_disambiguator(),
                &data,
            )
            .unwrap();
        };
        for offset in 1..=4097 {
            let id = peer(offset);
            let mut row = template.clone();
            row.memory_id_bytes = id.to_be_bytes();
            row.slot_id = id.slot();
            row.slot_version = id.version();
            row.set_flag(memory::flags::ACTIVE, offset != 1);
            memories.insert(&row.memory_id_bytes, &row).unwrap();
            link(anchor, id);
            link(id, anchor);
        }
        link(anchor, anchor);
    }
    txn.commit().unwrap();
    (peer(2).raw(), peer(3).raw())
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_preview_scope_refusal() {
    for fault in [
        PreviewGenerationFault::MissingRecords,
        PreviewGenerationFault::RetiredCustody,
        PreviewGenerationFault::ReplacementGeneration,
    ] {
        assert_generation_preview_refusal(fault).await;
    }
    assert_foreign_preview_matches_absent().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
#[derive(Clone, Copy, Debug)]
enum PreviewGenerationFault {
    MissingRecords,
    RetiredCustody,
    ReplacementGeneration,
}

#[cfg(feature = "wal-crash-test-hooks")]
async fn connect_preview_client(server: &support_harness::Server, space: [u8; 16]) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect transaction preview client");
    handshake_as(
        &mut client,
        &server.mint("test", space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    client
}

#[cfg(feature = "wal-crash-test-hooks")]
async fn begin_preview_transaction(client: &mut TcpStream, txn_id: [u8; 16]) {
    let (opcode, body) = round_trip(
        client,
        1,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
    assert!(matches!(body, ResponseBody::TxnBegin(_)));
}

#[cfg(feature = "wal-crash-test-hooks")]
fn preview_requests(
    txn_id: [u8; 16],
    source: u128,
    target: u128,
    request_tag: u8,
) -> [(RequestBody, [u8; 16]); 3] {
    [
        (
            RequestBody::Link(LinkRequest {
                source,
                target,
                kind: EdgeKindWire::References,
                weight: 1.0,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [request_tag; 16],
        ),
        (
            RequestBody::Unlink(UnlinkRequest {
                source,
                target,
                kind: EdgeKindWire::References,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [request_tag + 1; 16],
        ),
        (
            RequestBody::Forget(ForgetRequest {
                memory_id: target,
                mode: ForgetMode::Hard,
                txn_id: Some(txn_id),
                act_as: None,
            }),
            [request_tag + 2; 16],
        ),
    ]
}

fn preview_error(response: (u16, ResponseBody), code: ErrorCodeWire) -> ErrorResponse {
    let (opcode, body) = response;
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("expected {code:?}, got {body:?}");
    };
    assert_eq!(error.code, code, "{error:?}");
    error
}

#[cfg(feature = "wal-crash-test-hooks")]
async fn assert_generation_preview_refusal(fault: PreviewGenerationFault) {
    let data_dir = tempfile::tempdir().expect("isolated generation fault directory");
    let root = data_dir.path();
    seed_test_namespace(root);
    let space = [0x75; 16];
    let server = start_with_real_keystore(root).await;
    let mut client = connect_preview_client(&server, space).await;
    create_space(&mut client, 1).await;
    let source = encode(&mut client, 3, "generation refusal source").await;
    let target = encode(&mut client, 5, "generation refusal target").await;
    drop(client);
    stop_with_links_settled(server, root, &[space]).await;

    let (records, _) = generation_records_paths(root, space, space);
    let namespace = test_namespace_paths(root);
    let control = namespace.metadata_db();
    copy_generation_memories(&records, &control, &[source, target], space);
    link_generation_memories(&records, source, target);
    link_generation_memories(&control, source, target);
    let before = generation_data_snapshot(&records, Some(source));
    assert_eq!(before.1, vec![target]);
    assert_preview_rows_and_edges(&control, source, &[target], &[source, target], &[]);

    let server = start_with_real_keystore(root).await;
    let mut client = connect_preview_client(&server, space).await;
    let txn_id = [0x76; 16];
    begin_preview_transaction(&mut client, txn_id).await;
    let (staged, _) = encode_in_transaction(
        &mut client,
        3,
        "uncommitted generation member",
        [0x77; 16],
        txn_id,
    )
    .await;

    let shard = root.join("0");
    let space_uuid = uuid::Uuid::from_bytes(space);
    let held_records = root.join("held-generation-records.redb");
    let retirement_marker = namespace
        .root()
        .join(format!("retire-generation-{space_uuid}"));
    let (code, message) = match fault {
        PreviewGenerationFault::MissingRecords => {
            std::fs::rename(&records, &held_records).expect("remove published records path");
            (
                ErrorCodeWire::Internal,
                "storage for this namespace is temporarily unavailable; retry",
            )
        }
        PreviewGenerationFault::RetiredCustody => {
            std::fs::write(&retirement_marker, [])
                .expect("request retirement of exact generation root");
            (
                ErrorCodeWire::Internal,
                "storage for this namespace is temporarily unavailable; retry",
            )
        }
        PreviewGenerationFault::ReplacementGeneration => {
            std::fs::write(
                namespace
                    .root()
                    .join(format!("replace-generation-{space_uuid}")),
                uuid::Uuid::now_v7().as_bytes(),
            )
            .expect("set replacement selection identity");
            (ErrorCodeWire::TxnNotFound, "transaction not found")
        }
    };

    let requests = preview_requests(txn_id, source, target, 0x78)
        .into_iter()
        .map(OperationRequest::from)
        .chain([OperationRequest::from(RequestBody::TxnCommit(
            TxnCommitRequest {
                txn_id,
                act_as: None,
            },
        ))]);
    for (index, request) in requests.enumerate() {
        let operation = request.0.opcode();
        let response = round_trip(&mut client, 5 + index as u32 * 2, request).await;
        let error = preview_error(response, code);
        assert!(
            error.message.contains(message),
            "{fault:?} {operation:?}: {error:?}"
        );
    }

    drop(client);
    server.stop().await;
    if matches!(fault, PreviewGenerationFault::MissingRecords) {
        assert!(
            !records.exists(),
            "pinning must not recreate the records file"
        );
        std::fs::rename(&held_records, &records).expect("restore records for inspection");
    }
    if matches!(fault, PreviewGenerationFault::RetiredCustody) {
        assert!(
            !retirement_marker.exists(),
            "generation root retirement did not complete"
        );
    }
    assert_eq!(generation_data_snapshot(&records, Some(source)), before);
    assert_preview_rows_and_edges(&records, source, &[target], &[source, target], &[staged]);
    assert_preview_rows_and_edges(&control, source, &[target], &[source, target], &[staged]);
    assert_eq!(preview_transaction_frames(&shard, txn_id), 0, "{fault:?}");
}

#[cfg(feature = "wal-crash-test-hooks")]
async fn assert_foreign_preview_matches_absent() {
    let data_dir = tempfile::tempdir().expect("isolated foreign preview directory");
    let root = data_dir.path();
    seed_test_namespace(root);
    let space = [0x85; 16];
    let sibling_space = [0x86; 16];
    let server = start_with_real_keystore(root).await;
    let mut client = connect_preview_client(&server, space).await;
    let mut sibling = connect_preview_client(&server, sibling_space).await;
    create_space(&mut client, 1).await;
    create_space(&mut sibling, 1).await;
    let source = encode(&mut client, 3, "local edge source").await;
    let local = encode(&mut client, 5, "local edge target").await;
    let foreign = encode(&mut sibling, 3, "sibling-only memory").await;
    let foreign_id = brain_core::MemoryId::from(foreign);
    let absent = brain_core::MemoryId::pack(
        foreign_id.namespace().raw(),
        foreign_id.slot(),
        foreign_id
            .version()
            .checked_add(1)
            .expect("fresh fixture version"),
    )
    .raw();
    assert_ne!(foreign, source);
    assert_ne!(foreign, local);
    drop(client);
    drop(sibling);
    server.stop().await;

    let (records, sibling_records) = generation_records_paths(root, space, sibling_space);
    copy_generation_memories(&records, &sibling_records, &[source], sibling_space);
    link_generation_memories(&sibling_records, source, foreign);
    link_generation_memories(&records, source, local);
    assert_preview_rows_and_edges(
        &records,
        source,
        &[local],
        &[source, local],
        &[foreign, absent],
    );
    assert_preview_rows_and_edges(
        &sibling_records,
        source,
        &[foreign],
        &[source, foreign],
        &[absent],
    );

    let server = start_with_real_keystore(root).await;
    let mut client = connect_preview_client(&server, space).await;
    let txn_id = [0x87; 16];
    begin_preview_transaction(&mut client, txn_id).await;
    let mut link_errors = Vec::new();
    for (target, stream, tag) in [(foreign, 3, 0x88), (absent, 9, 0x8B)] {
        let [link, unlink, forget] = preview_requests(txn_id, source, target, tag);
        let mut error = preview_error(
            round_trip(&mut client, stream, link).await,
            ErrorCodeWire::MemoryNotFound,
        );
        assert_eq!(error.category, ErrorCategoryWire::NotFound);
        assert_eq!(
            error.message,
            format!("memory not found: LINK target memory {target} not found")
        );
        error.message.clear();
        link_errors.push(error);
        let (opcode, body) = round_trip(&mut client, stream + 2, unlink).await;
        assert_eq!(opcode, Opcode::UnlinkResp.as_u16());
        assert!(matches!(body, ResponseBody::Unlink(response)
            if response.source == source && response.target == target
            && response.kind == EdgeKindWire::References && !response.removed));
        let (opcode, body) = round_trip(&mut client, stream + 4, forget).await;
        assert_eq!(opcode, Opcode::ForgetResp.as_u16());
        assert!(matches!(body, ResponseBody::Forget(response)
            if response.memory_id == target && response.was_already_forgotten
            && response.edges_removed == 0));
    }
    assert_eq!(link_errors[0], link_errors[1]);
    let (opcode, body) = round_trip(
        &mut client,
        15,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16(), "{body:?}");
    assert!(matches!(body, ResponseBody::TxnCommit(response)
        if response.txn_id == txn_id && response.operations_applied == 2));

    drop(client);
    server.stop().await;
    assert_preview_rows_and_edges(
        &records,
        source,
        &[local],
        &[source, local],
        &[foreign, absent],
    );
    assert_preview_rows_and_edges(
        &sibling_records,
        source,
        &[foreign],
        &[source, foreign],
        &[absent],
    );
    assert_eq!(preview_transaction_frames(&root.join("0"), txn_id), 1);
}

#[cfg(feature = "wal-crash-test-hooks")]
fn assert_preview_rows_and_edges(
    path: &std::path::Path,
    source: u128,
    targets: &[u128],
    active: &[u128],
    missing: &[u128],
) {
    let db = brain_metadata::MetadataDb::open(path).expect("open preview fixture records");
    let txn = db.read_txn().expect("read preview fixture records");
    let rows = txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .expect("open preview fixture memory rows");
    for id in active {
        let row = rows
            .get(id.to_be_bytes())
            .expect("read active preview fixture row")
            .expect("preview fixture row must survive");
        assert!(row.value().is_active(), "memory {id} must remain active");
    }
    for id in missing {
        assert!(rows
            .get(id.to_be_bytes())
            .expect("check absent fixture row")
            .is_none());
    }
    let edges = brain_metadata::tables::edge::list_memory_edges_from(
        &txn,
        brain_core::MemoryId::from(source),
        Some(brain_core::EdgeKind::References),
        0,
    )
    .expect("read preview fixture edges");
    let actual: Vec<_> = edges
        .rows
        .into_iter()
        .map(|(_, target, _)| target.raw())
        .collect();
    assert_eq!(actual, targets);
}

#[cfg(feature = "wal-crash-test-hooks")]
fn preview_transaction_frames(shard: &std::path::Path, txn_id: [u8; 16]) -> usize {
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read preview fixture shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open preview fixture WAL")
        .map(|record| record.expect("decode preview fixture WAL record"))
        .filter(|record| record.kind == brain_storage::wal::WalRecordKind::SpaceTransaction)
        .filter(|record| {
            brain_storage::wal::payload::SpaceTransactionPayload::decode(&record.payload)
                .expect("decode preview fixture transaction")
                .transaction_id()
                .0
                .as_bytes()
                == &txn_id
        })
        .count()
}

#[cfg(feature = "wal-crash-test-hooks")]
fn copy_generation_memories(
    source_path: &std::path::Path,
    target_path: &std::path::Path,
    ids: &[u128],
    target_space: [u8; 16],
) {
    let source = brain_metadata::MetadataDb::open(source_path).expect("open source generation");
    let source_txn = source.read_txn().expect("read source generation rows");
    let source_table = source_txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .expect("open source memory rows");
    let mut rows = Vec::with_capacity(ids.len());
    for raw_id in ids {
        let id = brain_core::MemoryId::from(*raw_id);
        rows.push(
            source_table
                .get(id.to_be_bytes())
                .expect("read precommitted target row")
                .expect("target row exists in its generation")
                .value(),
        );
    }
    drop(source_table);
    drop(source_txn);
    drop(source);

    let target = brain_metadata::MetadataDb::open(target_path).expect("open sibling generation");
    let txn = target
        .write_txn()
        .expect("begin sibling fixture transaction");
    {
        let mut memories = txn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .expect("open sibling memory rows");
        for mut row in rows {
            row.space_id_bytes = target_space;
            memories
                .insert(&row.memory_id_bytes, &row)
                .expect("copy equal-ID row into sibling generation");
        }
    }
    txn.commit().expect("commit equal-ID sibling fixture");
}

#[cfg(feature = "wal-crash-test-hooks")]
fn link_generation_memories(path: &std::path::Path, source: u128, target: u128) {
    let db = brain_metadata::MetadataDb::open(path).expect("open target generation records");
    let txn = db.write_txn().expect("begin target generation edge setup");
    {
        let mut edges = txn
            .open_table(brain_metadata::tables::edge::EDGES_TABLE)
            .expect("open target generation edges");
        let mut reverse = txn
            .open_table(brain_metadata::tables::edge::EDGES_REVERSE_TABLE)
            .expect("open target generation reverse edges");
        brain_metadata::tables::edge::link(
            &mut edges,
            &mut reverse,
            brain_core::NodeRef::Memory(brain_core::MemoryId::from(source)),
            brain_core::EdgeKindRef::Builtin(brain_core::EdgeKind::References),
            brain_core::NodeRef::Memory(brain_core::MemoryId::from(target)),
            brain_metadata::tables::edge::zero_disambiguator(),
            &brain_metadata::tables::edge::EdgeData::new(
                1.0,
                brain_metadata::tables::edge::origin::EXPLICIT,
                brain_metadata::tables::edge::derived_by::CLIENT,
                1,
            ),
        )
        .expect("insert target-only committed edge");
    }
    txn.commit().expect("commit target-only edge fixture");
}

#[cfg(feature = "wal-crash-test-hooks")]
fn forget_generation_memory(path: &std::path::Path, memory_id: u128) {
    let db = brain_metadata::MetadataDb::open(path).expect("open generation for tombstone setup");
    let txn = db.write_txn().expect("begin generation tombstone setup");
    {
        let mut memories = txn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .expect("open generation memory rows");
        let mut row = memories
            .get_mut(brain_core::MemoryId::from(memory_id).to_be_bytes())
            .expect("read stale-edge peer")
            .expect("stale-edge peer exists");
        let mut value = row.value();
        value.set_flag(brain_metadata::tables::memory::flags::ACTIVE, false);
        row.insert(&value)
            .expect("mark stale-edge peer soft-forgotten");
    }
    txn.commit().expect("commit stale-edge peer tombstone");
}

/// Create the exact generation bound to this authenticated key.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    let request = SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::SpaceCreate(request)).await;
    match body {
        ResponseBody::SpaceCreate(response) if opcode == Opcode::SpaceCreateResp.as_u16() => {
            assert!(
                response.created,
                "fresh SPACE_CREATE must publish its generation"
            );
        }
        other => panic!("SPACE_CREATE failed: opcode={opcode} body={other:?}"),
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

fn generation_records_paths(
    data_dir: &std::path::Path,
    space_a: [u8; 16],
    space_b: [u8; 16],
) -> (std::path::PathBuf, std::path::PathBuf) {
    let (_, records_a) = generation_records(data_dir, space_a);
    let (_, records_b) = generation_records(data_dir, space_b);
    (records_a, records_b)
}

fn generation_records(
    data_dir: &std::path::Path,
    space: [u8; 16],
) -> (brain_storage::SpaceIdentity, std::path::PathBuf) {
    let namespace_paths = test_namespace_paths(data_dir);
    let control = brain_metadata::MetadataDb::open(namespace_paths.metadata_db())
        .expect("open namespace placement store");
    let placements = brain_metadata::SpacePlacements::new(
        control.db(),
        namespace_paths.uuid(),
        std::num::NonZeroU64::MIN,
    )
    .expect("open space placements");
    let placement = placements
        .lookup(brain_core::SpaceId::from(space))
        .expect("read exact placement")
        .expect("SPACE_CREATE published placement");
    assert!(matches!(
        placement.state(),
        brain_metadata::PlacementState::Active(_)
    ));
    let identity = placement.intent().identity();
    let paths =
        brain_storage::SpaceGenerationPaths::new(&data_dir.join("0"), &namespace_paths, identity)
            .expect("derive exact generation paths");
    let records = paths.records();
    assert!(records.is_file(), "exact records file exists: {records:?}");
    (identity, records)
}

fn test_namespace_paths(data_dir: &std::path::Path) -> brain_storage::NamespacePaths {
    let shard_root = data_dir.join("0");
    let shard_db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
        .expect("reopen shard namespace registry");
    let namespace = {
        let rtxn = shard_db.read_txn().expect("read namespace registry");
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, "test")
            .expect("lookup test namespace")
            .expect("test namespace exists")
    };
    drop(shard_db);

    let namespace_entry = brain_storage::load_catalog(&shard_root)
        .expect("load namespace catalog")
        .into_iter()
        .find(|entry| entry.id == namespace.raw())
        .expect("test namespace has a durable address");
    brain_storage::NamespacePaths::at(&shard_root, namespace_entry.uuid)
}

fn assert_distinct_generation_files(
    data_dir: &std::path::Path,
    space_a: [u8; 16],
    space_b: [u8; 16],
) {
    let (records_a, records_b) = generation_records_paths(data_dir, space_a, space_b);
    assert_ne!(
        records_a, records_b,
        "sibling spaces own separate records files"
    );
}

fn generation_data_facts(records_path: &std::path::Path) -> (usize, usize) {
    generation_data_snapshot(records_path, None).0
}

fn generation_data_snapshot(
    records_path: &std::path::Path,
    source_id: Option<u128>,
) -> ((usize, usize), Vec<u128>) {
    let db = brain_metadata::MetadataDb::open(records_path).expect("open exact records store");
    let (rows, reference_targets) = {
        let txn = db.read_txn().expect("begin exact records read");
        let table = txn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .expect("open exact memory table");
        let mut count = 0;
        for row in table.iter().expect("iterate exact memory rows") {
            row.expect("read exact memory row");
            count += 1;
        }
        let targets = source_id.map_or_else(Vec::new, |source_id| {
            brain_metadata::tables::edge::list_memory_edges_from(
                &txn,
                brain_core::MemoryId::from(source_id),
                Some(brain_core::EdgeKind::References),
                0,
            )
            .expect("read exact-generation reference edges")
            .rows
            .into_iter()
            .filter(|(kind, _, _)| *kind == brain_core::EdgeKind::References)
            .map(|(_, target, _)| target.raw())
            .collect()
        });
        (count, targets)
    };
    drop(db);
    let vector_dir = records_path
        .parent()
        .expect("records file has generation root")
        .join("vectors");
    let vectors = std::fs::read_dir(vector_dir)
        .expect("read exact vector frames")
        .map(|entry| entry.expect("read vector directory entry"))
        .filter(|entry| entry.path().is_file())
        .count();
    ((rows, vectors), reference_targets)
}

/// Recall the caller's own memories; returns the `memory_id`s in the result
/// set. Scope is always the caller's own space — there is no client filter.
async fn recall_ids(client: &mut TcpStream, stream_id: u32, cue: &str) -> Vec<u128> {
    recall_ids_with_txn(client, stream_id, cue, None).await
}

async fn recall_ids_with_txn(
    client: &mut TcpStream,
    stream_id: u32,
    cue: &str,
    txn_id: Option<[u8; 16]>,
) -> Vec<u128> {
    let req = RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 50,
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
        txn_id,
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
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Recall(req)).await;
    assert_eq!(
        opcode,
        Opcode::RecallResp.as_u16(),
        "expected RecallResp, got 0x{opcode:02x}: {body:?}"
    );
    match body {
        ResponseBody::Recall(r) => {
            assert!(r.is_final, "RECALL response must be final");
            r.memories.iter().map(|h| h.memory_id).collect()
        }
        other => panic!("expected RecallResp, got {other:?}"),
    }
}

struct TxnRecallFixture {
    _data_dir: tempfile::TempDir,
    server: Option<support_harness::Server>,
    client: TcpStream,
    foreign: TcpStream,
    sibling: TcpStream,
    first: [u8; 16],
    space: [u8; 16],
    second: [u8; 16],
    cue: &'static str,
}

impl TxnRecallFixture {
    const SUBJECT: [u8; 16] = [0xB6; 16];

    async fn start() -> Self {
        Self::start_with_dispatcher(support_harness::stub_dispatcher()).await
    }

    async fn start_with_dispatcher(
        dispatcher: std::sync::Arc<dyn brain_embed::Dispatcher>,
    ) -> Self {
        let data_dir = tempfile::tempdir().expect("isolated txn recall directory");
        seed_test_namespace(data_dir.path());
        let space = [0xB1u8; 16];
        let sibling_space = [0xB2u8; 16];
        let server =
            support_harness::start_with_real_keystore_with_dispatcher(data_dir.path(), dispatcher)
                .await;
        let token = server
            .auth_store
            .mint(
                [0; 16],
                Self::SUBJECT,
                "test".into(),
                space,
                brain_metadata::api_keys::bits::FULL,
                Vec::new(),
                0,
            )
            .expect("mint fixture subject key")
            .secret_bytes;
        let sibling_token =
            server.mint("test", sibling_space, brain_metadata::api_keys::bits::FULL);
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect client");
        let mut foreign = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect foreign client");
        let mut sibling = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect sibling");
        handshake_as(&mut client, &token).await;
        handshake_as(&mut foreign, &token).await;
        handshake_as(&mut sibling, &sibling_token).await;
        create_space(&mut client, 1).await;
        create_space(&mut sibling, 1).await;
        Self {
            _data_dir: data_dir,
            server: Some(server),
            client,
            foreign,
            sibling,
            first: [0xB3; 16],
            space,
            second: [0xB4; 16],
            cue: "buffered transaction recall marker",
        }
    }

    async fn begin(client: &mut TcpStream, stream_id: u32, txn_id: [u8; 16]) {
        let response = round_trip(
            client,
            stream_id,
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 30,
                act_as: None,
            }),
        )
        .await;
        assert_eq!(
            response.0,
            Opcode::TxnBeginResp.as_u16(),
            "{:?}",
            response.1
        );
    }

    async fn abort(client: &mut TcpStream, stream_id: u32, txn_id: [u8; 16]) {
        let response = round_trip(
            client,
            stream_id,
            RequestBody::TxnAbort(TxnAbortRequest {
                txn_id,
                act_as: None,
            }),
        )
        .await;
        assert_eq!(
            response.0,
            Opcode::TxnAbortResp.as_u16(),
            "{:?}",
            response.1
        );
    }

    async fn finish(mut self) {
        self.server.take().expect("server is running").stop().await;
    }
}

async fn txn_recall_response(
    client: &mut TcpStream,
    stream_id: u32,
    cue: &str,
    txn_id: Option<[u8; 16]>,
) -> (u16, ResponseBody) {
    round_trip(
        client,
        stream_id,
        RequestBody::Recall(RecallRequest {
            txn_id,
            ..recall_request_for_test(cue)
        }),
    )
    .await
}

fn recall_memory_ids(response: (u16, ResponseBody)) -> Vec<u128> {
    assert_eq!(response.0, Opcode::RecallResp.as_u16(), "{:?}", response.1);
    let ResponseBody::Recall(result) = response.1 else {
        panic!("expected RECALL response")
    };
    result
        .memories
        .iter()
        .map(|memory| memory.memory_id)
        .collect()
}

fn recall_request_for_test(cue: &str) -> RecallRequest {
    RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 50,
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
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_recall_sees_buffered_writes() {
    let mut fixture = TxnRecallFixture::start().await;
    TxnRecallFixture::begin(&mut fixture.client, 3, fixture.first).await;
    let (memory_id, _) = encode_in_transaction(
        &mut fixture.client,
        5,
        fixture.cue,
        [0xB5; 16],
        fixture.first,
    )
    .await;
    let pending =
        txn_recall_response(&mut fixture.client, 7, fixture.cue, Some(fixture.first)).await;
    assert_eq!(pending.0, Opcode::RecallResp.as_u16(), "{:?}", pending.1);
    let ResponseBody::Recall(result) = pending.1 else {
        panic!("expected RECALL response")
    };
    let memory = result
        .memories
        .iter()
        .find(|memory| memory.memory_id == memory_id)
        .expect("pending encode is recalled");
    assert_eq!(memory.space_id, fixture.space);
    assert_eq!(
        memory.kind,
        brain_protocol::shared::primitives::MemoryKindWire::Episodic
    );
    assert_eq!(memory.lsn, 0);
    assert_eq!(memory.edges_out_count, 0);
    assert_eq!(memory.edges_in_count, 0);
    assert!(!recall_memory_ids(
        txn_recall_response(&mut fixture.client, 9, fixture.cue, None).await
    )
    .contains(&memory_id));
    TxnRecallFixture::abort(&mut fixture.client, 11, fixture.first).await;
    fixture.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_recall_hides_buffered_writes_after_subject_erasure() {
    use brain_core::{MemoryId, RequestId, SpaceId, SubjectId};
    use brain_protocol::shared::enums::RetrieverNameWire;

    let dispatcher = support_harness::KeywordDispatcher::new(&[("buffered", 0)], [0xB6; 16]);
    let mut fixture = TxnRecallFixture::start_with_dispatcher(dispatcher).await;
    TxnRecallFixture::begin(&mut fixture.client, 3, fixture.first).await;
    let (memory_id, _) = encode_in_transaction(
        &mut fixture.client,
        5,
        fixture.cue,
        [0xB5; 16],
        fixture.first,
    )
    .await;
    let (_, before) =
        txn_recall_response(&mut fixture.client, 7, fixture.cue, Some(fixture.first)).await;
    let ResponseBody::Recall(before) = before else {
        panic!("expected RECALL response: {before:?}");
    };
    let hit = before
        .memories
        .iter()
        .find(|hit| hit.memory_id == memory_id)
        .expect("pending encode is recalled before erasure");
    for lane in [RetrieverNameWire::Lexical, RetrieverNameWire::Semantic] {
        assert!(hit.contributing_retrievers.contains(&lane));
    }

    fixture.server.as_ref().expect("running server").handles[0]
        .erase_space_subject(
            MemoryId::from_raw(memory_id).namespace(),
            SpaceId::from(fixture.space),
            SubjectId::from_bytes(TxnRecallFixture::SUBJECT),
            RequestId::from([0xB7; 16]),
        )
        .await
        .expect("erase the subject of the pending encode");
    let (opcode, response) = round_trip(
        &mut fixture.client,
        9,
        RequestBody::Recall(RecallRequest {
            txn_id: Some(fixture.first),
            trace: true,
            include_text: true,
            ..recall_request_for_test(fixture.cue)
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::RecallResp.as_u16(), "{response:?}");
    let ResponseBody::Recall(after) = response else {
        panic!("expected RECALL response: {response:?}");
    };
    assert!(after.memories.is_empty());
    let trace = after.trace.expect("traced recall");
    for name in [RetrieverNameWire::Lexical, RetrieverNameWire::Semantic] {
        let lane = trace
            .retrievers
            .iter()
            .find(|lane| lane.name == name)
            .expect("retrieval lane");
        assert_eq!(lane.candidate_count, 0, "{name:?}");
        assert!(lane.candidates.is_empty(), "{name:?}");
    }
    TxnRecallFixture::abort(&mut fixture.client, 11, fixture.first).await;
    fixture.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_recall_never_sees_other_txn_or_space() {
    let mut fixture = TxnRecallFixture::start().await;
    TxnRecallFixture::begin(&mut fixture.client, 3, fixture.first).await;
    TxnRecallFixture::begin(&mut fixture.client, 5, fixture.second).await;
    let (memory_id, _) = encode_in_transaction(
        &mut fixture.client,
        7,
        fixture.cue,
        [0xB5; 16],
        fixture.first,
    )
    .await;
    assert!(!recall_memory_ids(
        txn_recall_response(&mut fixture.client, 9, fixture.cue, Some(fixture.second)).await
    )
    .contains(&memory_id));
    let foreign =
        txn_recall_response(&mut fixture.foreign, 3, fixture.cue, Some(fixture.first)).await;
    preview_error(foreign, ErrorCodeWire::TxnNotFound);
    assert!(recall_memory_ids(
        txn_recall_response(&mut fixture.foreign, 5, fixture.cue, None).await
    )
    .is_empty());
    let sibling =
        txn_recall_response(&mut fixture.sibling, 3, fixture.cue, Some(fixture.first)).await;
    preview_error(sibling, ErrorCodeWire::TxnNotFound);
    assert!(recall_memory_ids(
        txn_recall_response(&mut fixture.sibling, 5, fixture.cue, None).await
    )
    .is_empty());
    fixture.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_recall_after_abort_sees_nothing() {
    let mut fixture = TxnRecallFixture::start().await;
    TxnRecallFixture::begin(&mut fixture.client, 3, fixture.first).await;
    let (memory_id, _) = encode_in_transaction(
        &mut fixture.client,
        5,
        fixture.cue,
        [0xB5; 16],
        fixture.first,
    )
    .await;
    TxnRecallFixture::abort(&mut fixture.client, 7, fixture.first).await;
    assert!(!recall_memory_ids(
        txn_recall_response(&mut fixture.client, 9, fixture.cue, None).await
    )
    .contains(&memory_id));
    preview_error(
        txn_recall_response(&mut fixture.client, 11, fixture.cue, Some(fixture.first)).await,
        ErrorCodeWire::TransactionTimeout,
    );
    assert!(recall_memory_ids(
        txn_recall_response(&mut fixture.client, 13, fixture.cue, None).await
    )
    .is_empty());
    fixture.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_recall_rejects_bad_txn_id() {
    let mut fixture = TxnRecallFixture::start().await;
    preview_error(
        txn_recall_response(&mut fixture.client, 3, fixture.cue, Some([0xBF; 16])).await,
        ErrorCodeWire::TxnNotFound,
    );
    assert!(recall_memory_ids(
        txn_recall_response(&mut fixture.client, 5, fixture.cue, None).await
    )
    .is_empty());
    fixture.finish().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_recall_write_hits_queue_deadline_while_pending_child() {
    use tracing::Instrument as _;

    let Some(data_dir) = std::env::var_os(TXN_PENDING_RECALL_CHILD_DATA_ENV) else {
        return;
    };
    let data_dir = std::path::PathBuf::from(data_dir);
    let space = [0xCD; 16];
    let marker = data_dir.join("post-sync-transaction.marker");
    let server = start_with_real_keystore_paused_after_sync(&data_dir, &marker).await;
    let token = server.mint("test", space, brain_metadata::api_keys::bits::FULL);
    let mut a = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect txn owner");
    let mut b = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect writer peer");
    handshake_as(&mut a, &token).await;
    handshake_as(&mut b, &token).await;
    create_space(&mut a, 1).await;
    let txn_id = [0xCE; 16];
    let (opcode, response) = round_trip(
        &mut a,
        3,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
    assert!(matches!(response, ResponseBody::TxnBegin(_)));
    encode_in_transaction(&mut a, 5, "pending transaction encode", [0xCF; 16], txn_id).await;
    let _commit = tokio::spawn(
        async move {
            round_trip(
                &mut a,
                7,
                RequestBody::TxnCommit(TxnCommitRequest {
                    txn_id,
                    act_as: None,
                }),
            )
            .await
        }
        .instrument(tracing::Span::current()),
    );
    let deadline = Instant::now() + std::time::Duration::from_secs(30);
    while !marker.exists() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for pending transaction marker"
        );
        sleep(std::time::Duration::from_millis(10)).await;
    }
    let (opcode, response) = round_trip(
        &mut b,
        1,
        encode_request("write during pending", [0xD0; 16]),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    let ResponseBody::Error(error) = response else {
        panic!("expected a queued write deadline error")
    };
    assert_eq!(error.code, ErrorCodeWire::Overloaded);
    assert_eq!(
        error.message,
        "overloaded: space write queue cannot meet the deadline"
    );
    assert!(error.retry_after_ms.is_some_and(|delay| delay > 0));
    println!("pending transaction write queue deadline verified");
    std::process::exit(0);
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_recall_write_hits_queue_deadline_while_pending() {
    let data_dir = tempfile::tempdir().expect("isolated pending transaction directory");
    seed_test_namespace(data_dir.path());
    let child_exe = std::env::current_exe().expect("integration test executable");
    let mut child = KillOnDrop(
        std::process::Command::new(child_exe)
            .arg("--exact")
            .arg("txn_recall_write_hits_queue_deadline_while_pending_child")
            .arg("--nocapture")
            .env(TXN_PENDING_RECALL_CHILD_DATA_ENV, data_dir.path())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("start pending transaction child"),
    );
    let deadline = Instant::now() + std::time::Duration::from_secs(45);
    let status = loop {
        if let Some(status) = child.0.try_wait().expect("poll pending transaction child") {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for pending transaction child"
        );
        sleep(std::time::Duration::from_millis(10)).await;
    };
    assert!(
        status.success(),
        "pending transaction child exited with {status}"
    );
    let mut output = String::new();
    let mut stdout = child.0.stdout.take().expect("child stdout is captured");
    std::io::Read::read_to_string(&mut stdout, &mut output).expect("read child output");
    assert!(
        output.contains("pending transaction write queue deadline verified"),
        "{output}"
    );
}

/// Wait until `memory_id`'s vector is stored: its embedding follows the ack.
async fn wait_vector_stored(client: &mut TcpStream, stream_id: u32, memory_id: u128) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            if let ResponseBody::MemoryInspect(memory) = inspect(client, stream_id, memory_id).await
            {
                if memory.artifact.vector.len() == brain_embed::VECTOR_DIM {
                    return;
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the memory's vector was stored");
}

async fn inspect(client: &mut TcpStream, stream_id: u32, memory_id: u128) -> ResponseBody {
    let request = MemoryInspectRequest {
        limit: None,
        cursors: Default::default(),
        trace: false,
        memory_id,
        section_limit: None,
        as_of: None,
        include: vec![brain_protocol::ops::memory::MemoryInspectInclude::Vector],
        act_as: None,
    };
    let (opcode, response) =
        round_trip(client, stream_id, RequestBody::MemoryInspect(request)).await;
    if matches!(response, ResponseBody::MemoryInspect(_)) {
        assert_eq!(opcode, Opcode::MemoryInspectResp.as_u16());
    } else {
        assert_eq!(opcode, Opcode::Error.as_u16());
    }
    response
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn native_generation_custody_restart() {
    let root = tempfile::tempdir().expect("isolated custody fixture root");
    let executable = std::env::current_exe().expect("integration test executable");
    for (case, cause) in [
        (
            "missing",
            Some("existing generation custody state is missing"),
        ),
        ("malformed", Some("is malformed")),
        ("healthy", None),
    ] {
        let output = std::process::Command::new(&executable)
            .args([
                "--exact",
                "generation_custody_restart_fixture",
                "--ignored",
                "--nocapture",
            ])
            .env("BRAIN_TEST_GENERATION_CUSTODY_ROOT", root.path())
            .env("BRAIN_TEST_GENERATION_CUSTODY_CASE", case)
            .output()
            .expect("run isolated custody restart fixture");
        assert!(
            output.status.success(),
            "{case} custody fixture exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let events = String::from_utf8(output.stdout).expect("UTF-8 startup events");
        assert!(
            events.contains("shard ready"),
            "{case} restarted shard readiness was not captured"
        );
        if let Some(cause) = cause {
            let faults: Vec<_> = events
                .lines()
                .filter(|line| line.contains("namespace generation custody recovery failed"))
                .collect();
            assert_eq!(faults.len(), 1, "{case}: {events}");
            let fault = faults[0];
            assert!(fault.contains("keystore.unopenable"), "{fault}");
            assert!(fault.contains("spaces.keystore"), "{fault}");
            assert!(fault.contains(cause), "{fault}");
            assert!(
                !events.contains("space records recovery failed"),
                "{events}"
            );
        } else {
            for fault in [
                "keystore.unopenable",
                "not readable by this build",
                "capability degraded",
            ] {
                assert!(!events.contains(fault), "healthy restart emitted {fault}");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "spawned by native_generation_custody_restart to isolate startup tracing"]
async fn generation_custody_restart_fixture() {
    let root = std::path::PathBuf::from(
        std::env::var_os("BRAIN_TEST_GENERATION_CUSTODY_ROOT").expect("owned custody fixture root"),
    );
    let case = std::env::var("BRAIN_TEST_GENERATION_CUSTODY_CASE").expect("custody fixture case");
    let dir = tempfile::tempdir_in(&root).expect("isolated custody case directory");
    tokio::time::timeout(std::time::Duration::from_secs(120), async {
        match case.as_str() {
            "missing" => {
                assert_generation_custody_refusal(dir.path(), GenerationCustodyFault::Missing)
                    .await;
            }
            "malformed" => {
                assert_generation_custody_refusal(dir.path(), GenerationCustodyFault::Malformed)
                    .await;
            }
            "healthy" => assert_healthy_custody_restart(dir.path()).await,
            _ => panic!("unknown custody fixture case {case}"),
        }
    })
    .await
    .expect("native custody fixture deadline");
}

async fn connect_custody_scope(
    server: &support_harness::Server,
    namespace: &str,
    space: [u8; 16],
) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect custody scope");
    handshake_as(
        &mut client,
        &server.mint(namespace, space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    client
}

async fn assert_custody_memory(client: &mut TcpStream, stream_id: u32, id: u128, text: &str) {
    match inspect(client, stream_id, id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.memory_id, id);
            assert_eq!(memory.text, text);
        }
        other => panic!("custody memory is not inspectable: {other:?}"),
    }
}

fn capture_custody_startup_events() {
    tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::DEBUG)
        .try_init()
        .expect("capture startup events in the fixture process");
}

async fn assert_healthy_custody_restart(root: &std::path::Path) {
    let scopes = [
        ([0x71; 16], "cedar grows on the northern slope"),
        ([0x72; 16], "the river crosses the southern meadow"),
    ];
    let server = start_with_real_keystore(root).await;
    let mut ids = Vec::with_capacity(scopes.len());
    for (space, text) in scopes {
        let mut client = connect_custody_scope(&server, "test", space).await;
        create_space(&mut client, 1).await;
        let id = encode(&mut client, 3, text).await;
        assert_custody_memory(&mut client, 5, id, text).await;
        ids.push(id);
    }
    server.stop().await;
    let identities: Vec<_> = scopes
        .iter()
        .map(|(space, _)| generation_records(root, *space).0)
        .collect();
    assert_ne!(identities[0], identities[1]);

    capture_custody_startup_events();
    let server = start_with_real_keystore(root).await;
    for ((space, text), id) in scopes.into_iter().zip(ids) {
        let mut client = connect_custody_scope(&server, "test", space).await;
        assert_custody_memory(&mut client, 1, id, text).await;
    }
    server.stop().await;
    for ((space, _), identity) in scopes.into_iter().zip(identities) {
        assert_eq!(generation_records(root, space).0, identity);
    }
}

#[derive(Clone, Copy, Debug)]
enum GenerationCustodyFault {
    Missing,
    Malformed,
}

async fn assert_generation_custody_refusal(root: &std::path::Path, fault: GenerationCustodyFault) {
    use std::os::unix::fs::MetadataExt;

    support_harness::install_multi_namespace_bounds();
    seed_namespaces(root, &["test", "healthy"]);
    let original = [0x73; 16];
    let sibling = [0x74; 16];
    let healthy = [0x75; 16];
    let other_active = [0x76; 16];
    let text = "the orchard blooms in early spring";
    let server = start_with_real_keystore(root).await;
    for space in [original, other_active] {
        let mut client = connect_custody_scope(&server, "test", space).await;
        create_space(&mut client, 1).await;
    }
    let mut client = connect_custody_scope(&server, "healthy", healthy).await;
    create_space(&mut client, 1).await;
    let healthy_memory = encode(&mut client, 3, text).await;
    drop(client);
    server.stop().await;

    let (original_identity, _) = generation_records(root, original);
    let paths = test_namespace_paths(root);
    let custody = paths.spaces_keystore();
    let malformed = match fault {
        GenerationCustodyFault::Missing => {
            std::fs::remove_file(&custody).expect("remove published generation custody");
            None
        }
        GenerationCustodyFault::Malformed => {
            let staged = root.join("malformed-custody-fixture");
            std::fs::write(&staged, [0_u8]).expect("stage synthetic malformed custody");
            std::fs::rename(staged, &custody).expect("install malformed custody fixture");
            Some(std::fs::symlink_metadata(&custody).expect("malformed custody metadata"))
        }
    };

    capture_custody_startup_events();
    let server = start_with_real_keystore(root).await;
    let mut client = connect_custody_scope(&server, "test", original).await;
    assert_custody_storage_refusal(
        round_trip(
            &mut client,
            1,
            encode_request(
                "write without generation custody",
                *uuid::Uuid::now_v7().as_bytes(),
            ),
        )
        .await,
        fault,
    );
    drop(client);
    let mut client = connect_custody_scope(&server, "test", sibling).await;
    assert_custody_storage_refusal(
        round_trip(
            &mut client,
            1,
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Enabled,
            }),
        )
        .await,
        fault,
    );
    drop(client);
    let mut client = connect_custody_scope(&server, "healthy", healthy).await;
    assert_custody_memory(&mut client, 1, healthy_memory, text).await;
    drop(client);
    server.stop().await;

    let after = std::fs::symlink_metadata(&custody);
    if let Some(before) = malformed {
        let after = after.expect("malformed custody remains in place");
        assert_eq!(after.dev(), before.dev());
        assert_eq!(after.ino(), before.ino());
        assert_eq!(after.len(), before.len());
        assert_eq!(after.ctime(), before.ctime());
        assert_eq!(after.ctime_nsec(), before.ctime_nsec());
        assert_eq!(after.modified().unwrap(), before.modified().unwrap());
        assert_eq!(std::fs::read(&custody).unwrap(), [0_u8]);
    } else {
        assert_eq!(after.unwrap_err().kind(), std::io::ErrorKind::NotFound);
    }
    assert_eq!(generation_records(root, original).0, original_identity);
    let control = brain_metadata::MetadataDb::open(paths.metadata_db())
        .expect("open namespace placement store after refusal");
    let placements =
        brain_metadata::SpacePlacements::new(control.db(), paths.uuid(), std::num::NonZeroU64::MIN)
            .expect("open space placements after refusal");
    assert!(
        placements
            .lookup(brain_core::SpaceId::from(sibling))
            .unwrap()
            .is_none(),
        "{fault:?} custody left a sibling placement"
    );
}

fn assert_custody_storage_refusal(
    (opcode, body): (u16, ResponseBody),
    fault: GenerationCustodyFault,
) {
    assert_eq!(opcode, Opcode::Error.as_u16(), "{fault:?}: {body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("{fault:?}: expected storage refusal, got {body:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::Internal);
    assert_eq!(error.category, ErrorCategoryWire::Internal);
    assert_eq!(
        error.message,
        "storage for this namespace is temporarily unavailable; retry"
    );
}

/// The core isolation guarantee: space B's RECALL never returns a memory that
/// space A encoded — even though both spaces live on the same shard and share
/// one HNSW/tantivy index. The scope is the caller's authenticated space,
/// applied unconditionally; there is no wire field that could widen it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn default_recall_does_not_leak_other_spaces_memories() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await; // one shard → both spaces collocated

    let space_a = [0xAAu8; 16];
    let space_b = [0xBBu8; 16];

    let mut a = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect a");
    let mut b = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect b");
    handshake_as(
        &mut a,
        &server.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut b,
        &server.mint("test", space_b, brain_metadata::api_keys::bits::FULL),
    )
    .await;

    // The native listener provisions each exact generation before writes.
    create_space(&mut a, 1).await;
    create_space(&mut b, 1).await;

    // Space A stores private memories.
    let a1 = encode(&mut a, 1, "space A private: the launch code is hunter2").await;
    let a2 = encode(&mut a, 3, "space A private: meet Priya at noon").await;
    wait_vector_stored(&mut a, 21, a1).await;
    let a_inspected = inspect(&mut a, 5, a1).await;
    match a_inspected {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.memory_id, a1);
            assert_eq!(memory.text, "space A private: the launch code is hunter2");
            assert_eq!(memory.artifact.vector.len(), brain_embed::VECTOR_DIM);
            assert!(memory.artifact.vector.iter().all(|value| *value == 0.0));
            assert_eq!(
                memory
                    .artifact
                    .record
                    .as_ref()
                    .map(|record| record.memory_id),
                Some(a1)
            );
        }
        other => panic!("MEMORY_INSPECT failed for the owning space: {other:?}"),
    }

    // Space B stores its own, then recalls under the default scope.
    let b1 = encode(&mut b, 1, "space B note: review the design doc").await;
    wait_vector_stored(&mut b, 21, b1).await;
    match inspect(&mut b, 3, b1).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.memory_id, b1);
            assert_eq!(memory.text, "space B note: review the design doc");
            assert_eq!(memory.artifact.vector.len(), brain_embed::VECTOR_DIM);
        }
        other => panic!("MEMORY_INSPECT failed for space B: {other:?}"),
    }
    match inspect(&mut b, 3, a1).await {
        ResponseBody::Error(error) => {
            assert_eq!(error.category, ErrorCategoryWire::NotFound);
        }
        other => panic!("sibling MEMORY_INSPECT must return NotFound: {other:?}"),
    }
    match inspect(&mut a, 9, b1).await {
        ResponseBody::Error(error) => {
            assert_eq!(error.category, ErrorCategoryWire::NotFound);
        }
        other => panic!("reverse sibling MEMORY_INSPECT must return NotFound: {other:?}"),
    }
    let b_ids = recall_ids(&mut b, 5, "private launch code doc").await;

    // B must not see A's memories...
    assert!(
        !b_ids.contains(&a1) && !b_ids.contains(&a2),
        "ISOLATION BREACH: space B's default recall returned space A's memory_id(s); \
         got {b_ids:?}, A owns [{a1}, {a2}]"
    );
    // ...and the hits B does get must all be B's own.
    for id in &b_ids {
        assert_eq!(
            *id, b1,
            "space B's default recall returned an id it doesn't own: {id} (B owns {b1})"
        );
    }

    // Symmetrically, A must not see B's memory.
    let a_ids = recall_ids(&mut a, 7, "review design doc note").await;
    assert!(
        !a_ids.contains(&b1),
        "ISOLATION BREACH: space A's recall returned space B's memory {b1}; got {a_ids:?}"
    );

    server.stop().await;
    assert_distinct_generation_files(data_dir.path(), space_a, space_b);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_encode_commit_isolated() {
    let data_dir = tempfile::tempdir().expect("isolated transaction directory");
    seed_test_namespace(data_dir.path());
    let space = [0xC1u8; 16];
    let sibling = [0xC2u8; 16];
    let server = start_with_real_keystore(data_dir.path()).await;
    let token = server.mint("test", space, brain_metadata::api_keys::bits::FULL);
    let sibling_token = server.mint("test", sibling, brain_metadata::api_keys::bits::FULL);
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect transaction test");
    let mut sibling_client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect sibling transaction scope");
    handshake_as(&mut client, &token).await;
    handshake_as(&mut sibling_client, &sibling_token).await;
    create_space(&mut client, 1).await;
    create_space(&mut sibling_client, 1).await;

    let txn_id = [0xD1u8; 16];
    let (opcode, body) = round_trip(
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
    assert!(matches!(body, ResponseBody::TxnBegin(_)));

    let (memory_id, buffered_lsn) = encode_in_transaction(
        &mut client,
        5,
        "native exact-space transaction payload",
        [0xD2; 16],
        txn_id,
    )
    .await;
    assert!(memory_id > 0);
    assert_eq!(buffered_lsn, 0, "buffered ENCODE has no durable LSN yet");

    let (opcode, body) = round_trip(
        &mut client,
        7,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16());
    let ResponseBody::TxnCommit(response) = body else {
        panic!("expected transaction commit response: {body:?}");
    };
    assert_eq!(response.operations_applied, 1);
    match inspect(&mut client, 9, memory_id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.text, "native exact-space transaction payload");
        }
        other => panic!("committed transaction memory is not inspectable: {other:?}"),
    }
    match inspect(&mut sibling_client, 3, memory_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound,
            "sibling space cannot hydrate the target transaction memory"
        ),
        other => panic!("sibling space unexpectedly read target data: {other:?}"),
    }

    let sibling_txn = [0xD3u8; 16];
    let (opcode, body) = round_trip(
        &mut sibling_client,
        5,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: sibling_txn,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
    assert!(matches!(body, ResponseBody::TxnBegin(_)));
    let (opcode, body) = round_trip(
        &mut sibling_client,
        7,
        RequestBody::TxnAbort(TxnAbortRequest {
            act_as: None,
            txn_id: sibling_txn,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnAbortResp.as_u16());
    assert!(matches!(body, ResponseBody::TxnAbort(_)));

    server.stop().await;
    let (records, sibling_records) = generation_records_paths(data_dir.path(), space, sibling);
    assert_eq!(
        generation_data_facts(&records),
        (1, 1),
        "exact transaction commit owns one memory and vector frame"
    );
    assert_eq!(
        generation_data_facts(&sibling_records),
        (0, 0),
        "refused transactions leave the sibling space empty"
    );
}

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_CHILD_DATA_ENV: &str = "BRAIN_NATIVE_ENCODE_CRASH_CHILD_DATA";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_REQUEST_ID: [u8; 16] = [0x77; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const SIBLING_REQUEST_ID: [u8; 16] = [0x88; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_CHILD_DATA_ENV: &str = "BRAIN_NATIVE_TXN_CRASH_CHILD_DATA";

#[cfg(feature = "wal-crash-test-hooks")]
const TXN_PENDING_RECALL_CHILD_DATA_ENV: &str = "BRAIN_TXN_PENDING_RECALL_CHILD_DATA";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_CHILD_DATA_ENV: &str = "BRAIN_NATIVE_FORGET_ONLY_CRASH_CHILD_DATA";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_ID: [u8; 16] = [0xDA; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_REQUEST_ID: [u8; 16] = [0xD8; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_SURVIVOR_REQUEST_ID: [u8; 16] = [0xD6; 16];

#[cfg(feature = "wal-crash-test-hooks")]
async fn wait_for_synced_lsn(
    child: &mut std::process::Child,
    marker: &std::path::Path,
    description: &str,
) -> u64 {
    let deadline = Instant::now() + std::time::Duration::from_secs(30);
    loop {
        if let Ok(contents) = std::fs::read_to_string(marker) {
            if let Ok(lsn) = contents.trim().parse::<u64>() {
                return lsn;
            }
        }
        if let Some(status) = child.try_wait().expect("poll crash-test child") {
            panic!("{description} child exited before post-sync barrier: {status}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for complete {description} LSN marker"
        );
        sleep(std::time::Duration::from_millis(10)).await;
    }
}

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_UNLINKED_REQUEST_ID: [u8; 16] = [0xD5; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_FORGOTTEN_REQUEST_ID: [u8; 16] = [0xD4; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_TEXT: &str = "durable transaction recovered into exact generation";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_SURVIVOR_TEXT: &str = "surviving transaction member";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_UNLINKED_TEXT: &str = "unlinked transaction member";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_FORGOTTEN_TEXT: &str = "forgotten transaction member";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_TXN_ID: [u8; 16] = [0xCB; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_MEMORY_REQUEST_ID: [u8; 16] = [0xCC; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_SURVIVOR_REQUEST_ID: [u8; 16] = [0xCF; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_REQUEST_ID: [u8; 16] = [0xCD; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_SIBLING_REQUEST_ID: [u8; 16] = [0xCE; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_TEXT: &str = "memory removed by an operation-only transaction";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_SURVIVOR_TEXT: &str = "surviving LINK endpoint after forget";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_SIBLING_TEXT: &str = "sibling survives operation-only replay";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_SIBLING_REQUEST_ID: [u8; 16] = [0xD9; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_SIBLING_TEXT: &str = "sibling data remains separate after transaction replay";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TEXT: &str = "durable target written before exact commit";

#[cfg(feature = "wal-crash-test-hooks")]
const SIBLING_TEXT: &str = "durable sibling survives target recovery";

#[cfg(feature = "wal-crash-test-hooks")]
struct KillOnDrop(std::process::Child);

#[cfg(feature = "wal-crash-test-hooks")]
impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The child is run only by `native_encode_restart`; the parent terminates it
/// at the marker written after the synced append and before exact commit.
#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_encode_restart_child() {
    let Some(data_dir) = std::env::var_os(CRASH_CHILD_DATA_ENV) else {
        return;
    };
    let data_dir = std::path::PathBuf::from(data_dir);
    let space_a = [0xAAu8; 16];
    let space_b = [0xBBu8; 16];
    let initial = start_with_real_keystore(&data_dir).await;
    let mut a = TcpStream::connect(initial.data_plane_addr)
        .await
        .expect("connect crash target");
    let mut b = TcpStream::connect(initial.data_plane_addr)
        .await
        .expect("connect sibling");
    handshake_as(
        &mut a,
        &initial.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut b,
        &initial.mint("test", space_b, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    create_space(&mut a, 1).await;
    create_space(&mut b, 1).await;
    let (sibling_id, sibling_lsn) =
        encode_with_request_id(&mut b, 1, SIBLING_TEXT, SIBLING_REQUEST_ID).await;
    assert!(sibling_id > 0 && sibling_lsn > 0);
    stop_with_links_settled(initial, &data_dir, &[space_a, space_b]).await;

    let marker = data_dir.join("post-sync.marker");
    let server = start_with_real_keystore_paused_after_sync(&data_dir, &marker).await;
    let mut a = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect crash target after sibling commit");
    handshake_as(
        &mut a,
        &server.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    let _ = encode_with_request_id(&mut a, 3, CRASH_TEXT, CRASH_REQUEST_ID).await;
    panic!("post-sync test barrier must keep the target request pending");
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_encode_restart() {
    use std::os::unix::process::ExitStatusExt;

    let data_dir = tempfile::tempdir().expect("isolated crash-recovery directory");
    seed_test_namespace(data_dir.path());
    let marker = data_dir.path().join("post-sync.marker");
    let child_exe = std::env::current_exe().expect("integration test executable");
    let mut child = KillOnDrop(
        std::process::Command::new(child_exe)
            .arg("--exact")
            .arg("native_encode_restart_child")
            .arg("--nocapture")
            .env(CRASH_CHILD_DATA_ENV, data_dir.path())
            .spawn()
            .expect("start native listener child"),
    );

    let synced_lsn = wait_for_synced_lsn(&mut child.0, &marker, "ENCODE").await;
    assert!(synced_lsn > 0);
    child.0.kill().expect("SIGKILL child after durable sync");
    let status = child.0.wait().expect("reap killed child");
    assert_eq!(status.signal(), Some(9), "child was force-killed");

    let space_a = [0xAAu8; 16];
    let space_b = [0xBBu8; 16];
    let first = start_with_real_keystore(data_dir.path()).await;
    let token_a = first.mint("test", space_a, brain_metadata::api_keys::bits::FULL);
    let token_b = first.mint("test", space_b, brain_metadata::api_keys::bits::FULL);
    let mut a = TcpStream::connect(first.data_plane_addr)
        .await
        .expect("connect first restarted target");
    let mut b = TcpStream::connect(first.data_plane_addr)
        .await
        .expect("connect first restarted sibling");
    handshake_as(&mut a, &token_a).await;
    handshake_as(&mut b, &token_b).await;
    let (target_id, target_lsn) =
        encode_with_request_id(&mut a, 1, CRASH_TEXT, CRASH_REQUEST_ID).await;
    assert_eq!(target_lsn, synced_lsn, "replay preserves the assigned LSN");
    let (sibling_id, sibling_lsn) =
        encode_with_request_id(&mut b, 1, SIBLING_TEXT, SIBLING_REQUEST_ID).await;
    assert!(sibling_lsn > 0);
    match inspect(&mut a, 3, target_id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.text, CRASH_TEXT);
            assert_eq!(
                memory.artifact.record.as_ref().map(|record| record.lsn),
                Some(synced_lsn)
            );
        }
        other => panic!("replayed target is not inspectable: {other:?}"),
    }
    match inspect(&mut b, 3, sibling_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, SIBLING_TEXT),
        other => panic!("sibling was not preserved: {other:?}"),
    }
    // Each memory's vector frame is written once its embedding lands.
    wait_vector_stored(&mut a, 5, target_id).await;
    wait_vector_stored(&mut b, 5, sibling_id).await;
    first.stop().await;
    let (target_records, sibling_records) =
        generation_records_paths(data_dir.path(), space_a, space_b);
    let target_facts_after_first_restart = generation_data_facts(&target_records);
    let sibling_facts_after_first_restart = generation_data_facts(&sibling_records);
    assert_eq!(target_facts_after_first_restart, (1, 1));
    assert_eq!(sibling_facts_after_first_restart, (1, 1));

    let second = start_with_real_keystore(data_dir.path()).await;
    let token_a = second.mint("test", space_a, brain_metadata::api_keys::bits::FULL);
    let token_b = second.mint("test", space_b, brain_metadata::api_keys::bits::FULL);
    let mut a = TcpStream::connect(second.data_plane_addr)
        .await
        .expect("connect second restarted target");
    let mut b = TcpStream::connect(second.data_plane_addr)
        .await
        .expect("connect second restarted sibling");
    handshake_as(&mut a, &token_a).await;
    handshake_as(&mut b, &token_b).await;
    let replay = encode_with_request_id(&mut a, 1, CRASH_TEXT, CRASH_REQUEST_ID).await;
    assert_eq!(replay, (target_id, target_lsn), "receipt is idempotent");
    let sibling_replay = encode_with_request_id(&mut b, 1, SIBLING_TEXT, SIBLING_REQUEST_ID).await;
    assert_eq!(sibling_replay, (sibling_id, sibling_lsn));
    match inspect(&mut a, 3, target_id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.text, CRASH_TEXT);
            assert_eq!(
                memory.artifact.record.as_ref().map(|record| record.lsn),
                Some(synced_lsn)
            );
        }
        other => panic!("target did not survive second restart: {other:?}"),
    }
    match inspect(&mut b, 3, sibling_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, SIBLING_TEXT),
        other => panic!("sibling did not survive second restart: {other:?}"),
    }
    second.stop().await;
    assert_distinct_generation_files(data_dir.path(), space_a, space_b);
    assert_eq!(
        generation_data_facts(&target_records),
        target_facts_after_first_restart,
        "second replay and identical request add no target row or vector frame"
    );
    assert_eq!(
        generation_data_facts(&sibling_records),
        sibling_facts_after_first_restart,
        "target replay leaves sibling rows and vector frames unchanged"
    );
}

#[cfg(feature = "wal-crash-test-hooks")]
#[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct SiblingEvidence {
    namespace_uuid: [u8; 16],
    space_id: [u8; 16],
    generation: [u8; 16],
    receipt_request_digest: [u8; 32],
    receipt_ingested_at: u64,
    row_digest: [u8; 32],
    vector_name: String,
    vector_digest: [u8; 32],
    wal_header: (u8, u8, u64, u64),
    wal_payload_digest: [u8; 32],
}

#[cfg(feature = "wal-crash-test-hooks")]
#[derive(serde::Serialize, serde::Deserialize)]
struct TransactionCrashBaseline {
    sibling_id: [u8; 16],
    sibling_lsn: u64,
    forgotten_id: [u8; 16],
    sibling: SiblingEvidence,
}

#[cfg(feature = "wal-crash-test-hooks")]
impl TransactionCrashBaseline {
    fn write(
        data_dir: &std::path::Path,
        space: [u8; 16],
        request_id: [u8; 16],
        (sibling_id, sibling_lsn): (u128, u64),
        forgotten_id: u128,
    ) {
        let baseline = Self {
            sibling_id: sibling_id.to_be_bytes(),
            sibling_lsn,
            forgotten_id: forgotten_id.to_be_bytes(),
            sibling: SiblingEvidence::capture(data_dir, space, request_id, sibling_id, sibling_lsn),
        };
        let staging = data_dir.join("transaction-crash-baseline.staging");
        use std::io::Write;

        let bytes = serde_json::to_vec(&baseline).expect("serialize crash baseline");
        let mut file = std::fs::File::create(&staging).expect("create crash baseline");
        file.write_all(&bytes).expect("write crash baseline");
        file.sync_all().expect("sync crash baseline");
        std::fs::rename(staging, data_dir.join("transaction-crash-baseline.json"))
            .expect("publish crash baseline");
    }

    fn read(data_dir: &std::path::Path) -> Self {
        let bytes = std::fs::read(data_dir.join("transaction-crash-baseline.json"))
            .expect("read original crash baseline");
        serde_json::from_slice(&bytes).expect("decode original crash baseline")
    }

    async fn inspect_sibling(&self, client: &mut TcpStream, stream: u32, text: &str) {
        match inspect(client, stream, u128::from_be_bytes(self.sibling_id)).await {
            ResponseBody::MemoryInspect(memory) => {
                assert_eq!(memory.text, text);
                assert_eq!(
                    memory.artifact.record.as_ref().map(|record| record.lsn),
                    Some(self.sibling_lsn)
                );
            }
            other => panic!("original sibling missing after transaction replay: {other:?}"),
        }
    }

    fn assert_sibling(&self, data_dir: &std::path::Path, space: [u8; 16], request_id: [u8; 16]) {
        assert_eq!(
            SiblingEvidence::capture(
                data_dir,
                space,
                request_id,
                u128::from_be_bytes(self.sibling_id),
                self.sibling_lsn,
            ),
            self.sibling,
            "replay changed the original sibling evidence"
        );
    }
}

#[cfg(feature = "wal-crash-test-hooks")]
impl SiblingEvidence {
    fn capture(
        data_dir: &std::path::Path,
        space: [u8; 16],
        request_id: [u8; 16],
        memory_id: u128,
        lsn: u64,
    ) -> Self {
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        use brain_storage::wal::{payload::SpaceEncodePayload, WalRecordKind};

        let (identity, records) = generation_records(data_dir, space);
        let memory_id = brain_core::MemoryId::from(memory_id);
        let request_id = brain_core::RequestId::from(request_id);
        assert!(lsn > 0);
        let record = recovery_wal(data_dir)
            .find(|record| record.lsn.raw() == lsn)
            .expect("original sibling WAL record exists");
        assert_eq!(record.kind, WalRecordKind::SpaceEncode);
        let payload =
            SpaceEncodePayload::decode(&record.payload).expect("decode sibling ENCODE WAL");
        assert_eq!(payload.identity(), identity);
        assert_eq!(payload.native_request_id(), request_id);
        let db = brain_metadata::MetadataDb::open(&records).expect("open sibling records");
        let txn = db.read_txn().expect("read sibling records");
        let receipt = brain_metadata::read_space_encode_receipt(
            &txn,
            identity,
            memory_id.namespace(),
            request_id,
        )
        .expect("read original sibling ENCODE receipt")
        .expect("original sibling receipt exists");
        assert_eq!(receipt.memory_id(), memory_id);
        assert_eq!(receipt.lsn(), record.lsn);
        let wal_receipt = brain_metadata::SpaceEncodeReceipt::from_payload(
            memory_id.namespace(),
            record.lsn,
            &payload,
        )
        .expect("derive full sibling receipt from WAL");
        assert_eq!(
            receipt, wal_receipt,
            "sibling durable receipt must match the original WAL"
        );

        let rows = txn
            .open_table(MEMORIES_TABLE)
            .expect("open sibling memory rows");
        let mut entries = rows.iter().expect("iterate sibling memory rows");
        let (key, row) = entries
            .next()
            .expect("original sibling row exists")
            .expect("read sibling row");
        assert_eq!(key.value(), memory_id.to_be_bytes());
        let row = row.value();
        assert!(row.is_active());
        assert!(entries.next().is_none(), "sibling has exactly one row");
        let row_digest = *blake3::hash(&<MemoryMetadata as redb::Value>::as_bytes(&row)).as_bytes();

        let mut frames = std::fs::read_dir(
            records
                .parent()
                .expect("sibling generation root")
                .join("vectors"),
        )
        .expect("read sibling vector directory")
        .map(|entry| entry.expect("read sibling vector entry"))
        .filter(|entry| entry.file_type().expect("read vector entry type").is_file());
        let frame = frames.next().expect("original sibling vector frame exists");
        assert!(
            frames.next().is_none(),
            "sibling has exactly one vector frame"
        );
        let vector_bytes = std::fs::read(frame.path()).expect("read original sibling vector frame");
        Self {
            namespace_uuid: *identity.namespace().as_bytes(),
            space_id: *identity.space().0.as_bytes(),
            generation: *identity.generation().as_bytes(),
            receipt_request_digest: *receipt.request_digest(),
            receipt_ingested_at: receipt.ingested_at(),
            row_digest,
            vector_name: frame
                .file_name()
                .into_string()
                .expect("UTF-8 vector frame name"),
            vector_digest: *blake3::hash(&vector_bytes).as_bytes(),
            wal_header: (
                record.kind.as_u8(),
                record.flags,
                record.timestamp_ns,
                record.space_id_lo64,
            ),
            wal_payload_digest: *blake3::hash(&record.payload).as_bytes(),
        }
    }
}

#[cfg(feature = "wal-crash-test-hooks")]
fn recovery_wal(data_dir: &std::path::Path) -> impl Iterator<Item = brain_storage::wal::WalRecord> {
    let shard_root = data_dir.join("0");
    let shard_uuid = std::fs::read(shard_root.join("shard.uuid"))
        .expect("read exact test shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    brain_storage::wal::WalReader::open(shard_root.join("wal"), shard_uuid)
        .expect("open isolated shard WAL")
        .map(|record| record.expect("decode isolated shard WAL"))
}

#[cfg(feature = "wal-crash-test-hooks")]
fn assert_hard_tombstone(records: &std::path::Path, memory_id: u128) {
    let db = brain_metadata::MetadataDb::open(records).expect("open target records");
    let txn = db.read_txn().expect("read target records");
    let rows = txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .expect("open target memory rows");
    let row = rows
        .get(memory_id.to_be_bytes())
        .expect("read target tombstone")
        .expect("original target tombstone exists");
    assert!(
        row.value().is_hard_forgotten(),
        "target has a durable hard tombstone"
    );
}

#[cfg(feature = "wal-crash-test-hooks")]
fn forget_only_frame(
    data_dir: &std::path::Path,
    identity: brain_storage::SpaceIdentity,
    synced_lsn: u64,
    memory_id: u128,
) -> brain_storage::wal::WalRecord {
    use brain_storage::wal::{
        payload::{ForgetMode, SpaceTransactionOperationPayload, SpaceTransactionPayload},
        WalRecordKind,
    };

    let mut matching = recovery_wal(data_dir)
        .filter(|record| record.kind == WalRecordKind::SpaceTransaction)
        .map(|record| {
            let group = SpaceTransactionPayload::decode(&record.payload)
                .expect("decode exact transaction WAL");
            (record, group)
        })
        .filter(|(_, group)| group.transaction_id().0.as_bytes() == &CRASH_FORGET_ONLY_TXN_ID);
    let (record, group) = matching.next().expect("FORGET transaction frame exists");
    assert!(
        matching.next().is_none(),
        "FORGET transaction has exactly one WAL frame"
    );
    assert_eq!(record.lsn.raw(), synced_lsn);
    assert_eq!(group.identity(), identity);
    let [member] = group.members() else {
        panic!("expected exactly one accepted member in the FORGET transaction");
    };
    let SpaceTransactionOperationPayload::Forget(forget) = member.payload() else {
        panic!("expected the sole accepted member to be FORGET");
    };
    assert_eq!(forget.mode, ForgetMode::Hard);
    assert_eq!(forget.memory_id.raw(), memory_id);
    assert_eq!(
        forget.request_id.0.as_bytes(),
        &CRASH_FORGET_ONLY_REQUEST_ID
    );
    assert_eq!(forget.space_id, identity.space());
    assert_eq!(
        forget.namespace_id,
        brain_core::MemoryId::from(memory_id).namespace()
    );
    assert_eq!(group.local_namespace(), forget.namespace_id);
    record
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_restart_child() {
    let Some(data_dir) = std::env::var_os(CRASH_TXN_CHILD_DATA_ENV) else {
        return;
    };
    let data_dir = std::path::PathBuf::from(data_dir);
    let space_a = [0xACu8; 16];
    let space_b = [0xBCu8; 16];
    let initial = start_with_caller_edges_only(&data_dir).await;
    let mut a = TcpStream::connect(initial.data_plane_addr)
        .await
        .expect("connect transaction target");
    let mut b = TcpStream::connect(initial.data_plane_addr)
        .await
        .expect("connect transaction sibling");
    handshake_as(
        &mut a,
        &initial.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut b,
        &initial.mint("test", space_b, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    create_space(&mut a, 1).await;
    create_space(&mut b, 1).await;
    let (source_id, _) =
        encode_with_request_id(&mut a, 3, CRASH_TXN_TEXT, CRASH_TXN_REQUEST_ID).await;
    let (forgotten_id, _) = encode_with_request_id(
        &mut a,
        5,
        CRASH_TXN_FORGOTTEN_TEXT,
        CRASH_TXN_FORGOTTEN_REQUEST_ID,
    )
    .await;
    let sibling = encode_with_request_id(
        &mut b,
        1,
        CRASH_TXN_SIBLING_TEXT,
        CRASH_TXN_SIBLING_REQUEST_ID,
    )
    .await;
    stop_with_links_settled(initial, &data_dir, &[space_a, space_b]).await;
    TransactionCrashBaseline::write(
        &data_dir,
        space_b,
        CRASH_TXN_SIBLING_REQUEST_ID,
        sibling,
        forgotten_id,
    );

    let marker = data_dir.join("post-sync-transaction.marker");
    let server = start_with_real_keystore_paused_after_sync(&data_dir, &marker).await;
    let mut a = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect target after committing the seed memories");
    handshake_as(
        &mut a,
        &server.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    let (opcode, response) = round_trip(
        &mut a,
        1,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: CRASH_TXN_ID,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
    assert!(matches!(response, ResponseBody::TxnBegin(_)));
    let (survivor_id, _) = encode_in_transaction(
        &mut a,
        3,
        CRASH_TXN_SURVIVOR_TEXT,
        CRASH_TXN_SURVIVOR_REQUEST_ID,
        CRASH_TXN_ID,
    )
    .await;
    let (unlinked_id, _) = encode_in_transaction(
        &mut a,
        5,
        CRASH_TXN_UNLINKED_TEXT,
        CRASH_TXN_UNLINKED_REQUEST_ID,
        CRASH_TXN_ID,
    )
    .await;
    stage_transaction_link_unlink_forget(
        &mut a,
        CRASH_TXN_ID,
        source_id,
        survivor_id,
        unlinked_id,
        forgotten_id,
    )
    .await;
    let (opcode, response) = round_trip(
        &mut a,
        15,
        RequestBody::TxnCommit(TxnCommitRequest {
            act_as: None,
            txn_id: CRASH_TXN_ID,
        }),
    )
    .await;
    panic!("post-sync transaction barrier must keep commit pending; got {opcode}: {response:?}");
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_restart() {
    use std::os::unix::process::ExitStatusExt;

    let data_dir = tempfile::tempdir().expect("isolated transaction recovery directory");
    seed_test_namespace(data_dir.path());
    let marker = data_dir.path().join("post-sync-transaction.marker");
    let child_exe = std::env::current_exe().expect("integration test executable");
    let mut child = KillOnDrop(
        std::process::Command::new(child_exe)
            .arg("--exact")
            .arg("native_txn_restart_child")
            .arg("--nocapture")
            .env(CRASH_TXN_CHILD_DATA_ENV, data_dir.path())
            .spawn()
            .expect("start native transaction listener child"),
    );
    let synced_lsn = wait_for_synced_lsn(&mut child.0, &marker, "transaction").await;
    assert!(synced_lsn > 0);
    child
        .0
        .kill()
        .expect("SIGKILL child after transaction WAL sync");
    let status = child.0.wait().expect("reap transaction child");
    assert_eq!(
        status.signal(),
        Some(9),
        "transaction child was force-killed"
    );

    let space_a = [0xACu8; 16];
    let space_b = [0xBCu8; 16];
    let baseline = TransactionCrashBaseline::read(data_dir.path());
    assert!(baseline.sibling_lsn < synced_lsn);
    let (target_identity, target_records) = generation_records(data_dir.path(), space_a);
    let first = start_with_real_keystore(data_dir.path()).await;
    let mut a = TcpStream::connect(first.data_plane_addr)
        .await
        .expect("connect first transaction restart");
    let mut b = TcpStream::connect(first.data_plane_addr)
        .await
        .expect("connect first sibling restart");
    handshake_as(
        &mut a,
        &first.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut b,
        &first.mint("test", space_b, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    let (source_id, source_lsn) =
        encode_with_request_id(&mut a, 1, CRASH_TXN_TEXT, CRASH_TXN_REQUEST_ID).await;
    assert!(
        (1..synced_lsn).contains(&source_lsn),
        "source ENCODE receipt predates the transaction WAL frame"
    );
    let (survivor_id, survivor_lsn) = encode_with_request_id(
        &mut a,
        3,
        CRASH_TXN_SURVIVOR_TEXT,
        CRASH_TXN_SURVIVOR_REQUEST_ID,
    )
    .await;
    assert_eq!(
        survivor_lsn, synced_lsn,
        "group ENCODE members share their LSN"
    );
    let (unlinked_id, unlinked_lsn) = encode_with_request_id(
        &mut a,
        5,
        CRASH_TXN_UNLINKED_TEXT,
        CRASH_TXN_UNLINKED_REQUEST_ID,
    )
    .await;
    assert_eq!(unlinked_lsn, synced_lsn);
    let (forgotten_id, forgotten_lsn) = encode_with_request_id(
        &mut a,
        7,
        CRASH_TXN_FORGOTTEN_TEXT,
        CRASH_TXN_FORGOTTEN_REQUEST_ID,
    )
    .await;
    assert!(
        (1..synced_lsn).contains(&forgotten_lsn),
        "forgotten endpoint's ENCODE receipt predates the transaction WAL frame"
    );
    assert_eq!(forgotten_id.to_be_bytes(), baseline.forgotten_id);
    match inspect(&mut a, 9, forgotten_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound,
            "transaction hard-forget removed the precommitted memory"
        ),
        other => panic!("forgotten memory returned after replay: {other:?}"),
    }
    match inspect(&mut a, 11, source_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, CRASH_TXN_TEXT),
        other => panic!("precommitted source is not inspectable: {other:?}"),
    }
    match inspect(&mut a, 13, survivor_id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.text, CRASH_TXN_SURVIVOR_TEXT);
            assert_eq!(
                memory.artifact.record.as_ref().map(|record| record.lsn),
                Some(synced_lsn)
            );
        }
        other => panic!("surviving transaction member is not inspectable: {other:?}"),
    }
    match inspect(&mut a, 15, unlinked_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, CRASH_TXN_UNLINKED_TEXT),
        other => panic!("unlinked transaction member is not inspectable: {other:?}"),
    }
    let (opcode, body) = round_trip(
        &mut a,
        17,
        RequestBody::TxnCommit(TxnCommitRequest {
            act_as: None,
            txn_id: CRASH_TXN_ID,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16());
    let ResponseBody::TxnCommit(first_commit_replay) = body else {
        panic!("expected recovered durable transaction receipt: {body:?}");
    };
    assert_eq!(first_commit_replay.txn_id, CRASH_TXN_ID);
    assert_eq!(first_commit_replay.operations_applied, 6);
    assert!(first_commit_replay.committed_at_unix_nanos > 0);

    let (opcode, body) = round_trip(
        &mut a,
        19,
        RequestBody::TxnCommit(TxnCommitRequest {
            act_as: None,
            txn_id: CRASH_TXN_ID,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16());
    let ResponseBody::TxnCommit(second_commit_replay) = body else {
        panic!("expected repeated durable transaction receipt: {body:?}");
    };
    assert_eq!(
        second_commit_replay, first_commit_replay,
        "repeated commit returns the exact durable response"
    );

    let (opcode, body) = round_trip(
        &mut b,
        3,
        RequestBody::TxnCommit(TxnCommitRequest {
            act_as: None,
            txn_id: CRASH_TXN_ID,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    let ResponseBody::Error(error) = body else {
        panic!("sibling generation unexpectedly returned the commit receipt: {body:?}");
    };
    assert_eq!(error.category, ErrorCategoryWire::NotFound);
    baseline
        .inspect_sibling(&mut b, 5, CRASH_TXN_SIBLING_TEXT)
        .await;

    let (opcode, body) = round_trip(
        &mut a,
        21,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: CRASH_TXN_ID,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    let ResponseBody::Error(error) = body else {
        panic!("expected committed transaction ID reuse refusal: {body:?}");
    };
    assert_eq!(error.category, ErrorCategoryWire::Validation);

    first.stop().await;
    assert_eq!(
        generation_records(data_dir.path(), space_a).0,
        target_identity
    );
    assert_hard_tombstone(&target_records, forgotten_id);
    baseline.assert_sibling(data_dir.path(), space_b, CRASH_TXN_SIBLING_REQUEST_ID);
    let (first_target_facts, first_reference_targets) =
        generation_data_snapshot(&target_records, Some(source_id));
    assert_eq!(first_target_facts, (4, 1));
    assert_eq!(first_reference_targets, [survivor_id]);
    assert!(!first_reference_targets.contains(&unlinked_id));

    let second = start_with_real_keystore(data_dir.path()).await;
    let mut a = TcpStream::connect(second.data_plane_addr)
        .await
        .expect("connect second transaction restart");
    let mut b = TcpStream::connect(second.data_plane_addr)
        .await
        .expect("connect second sibling restart");
    handshake_as(
        &mut a,
        &second.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut b,
        &second.mint("test", space_b, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    assert_eq!(
        encode_with_request_id(&mut a, 1, CRASH_TXN_TEXT, CRASH_TXN_REQUEST_ID).await,
        (source_id, source_lsn),
        "second replay preserves the precommitted source receipt"
    );
    assert_eq!(
        encode_with_request_id(
            &mut a,
            3,
            CRASH_TXN_SURVIVOR_TEXT,
            CRASH_TXN_SURVIVOR_REQUEST_ID,
        )
        .await,
        (survivor_id, survivor_lsn),
        "second replay does not duplicate surviving transaction data"
    );
    assert_eq!(
        encode_with_request_id(
            &mut a,
            5,
            CRASH_TXN_UNLINKED_TEXT,
            CRASH_TXN_UNLINKED_REQUEST_ID,
        )
        .await,
        (unlinked_id, unlinked_lsn)
    );
    assert_eq!(
        encode_with_request_id(
            &mut a,
            7,
            CRASH_TXN_FORGOTTEN_TEXT,
            CRASH_TXN_FORGOTTEN_REQUEST_ID,
        )
        .await,
        (forgotten_id, forgotten_lsn)
    );
    match inspect(&mut a, 9, forgotten_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound,
            "second replay preserves the hard forget"
        ),
        other => panic!("forgotten target returned after second restart: {other:?}"),
    }
    match inspect(&mut a, 11, source_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, CRASH_TXN_TEXT),
        other => panic!("source missing after second transaction restart: {other:?}"),
    }
    match inspect(&mut a, 13, survivor_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, CRASH_TXN_SURVIVOR_TEXT),
        other => panic!("survivor missing after second transaction restart: {other:?}"),
    }
    match inspect(&mut a, 15, unlinked_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, CRASH_TXN_UNLINKED_TEXT),
        other => panic!("unlinked member missing after second transaction restart: {other:?}"),
    }
    baseline
        .inspect_sibling(&mut b, 3, CRASH_TXN_SIBLING_TEXT)
        .await;
    second.stop().await;
    assert_eq!(
        generation_records(data_dir.path(), space_a).0,
        target_identity
    );
    assert_hard_tombstone(&target_records, forgotten_id);
    baseline.assert_sibling(data_dir.path(), space_b, CRASH_TXN_SIBLING_REQUEST_ID);
    let transaction_frames = recovery_wal(data_dir.path())
        .filter(|record| record.kind == brain_storage::wal::WalRecordKind::SpaceTransaction)
        .filter(|record| {
            brain_storage::wal::payload::SpaceTransactionPayload::decode(&record.payload)
                .expect("decode exact transaction WAL payload")
                .transaction_id()
                .0
                .as_bytes()
                == &CRASH_TXN_ID
        })
        .count();
    assert_eq!(
        transaction_frames, 1,
        "replayed commit retries did not append a duplicate transaction WAL frame"
    );
    assert_distinct_generation_files(data_dir.path(), space_a, space_b);
    let (second_target_facts, second_reference_targets) =
        generation_data_snapshot(&target_records, Some(source_id));
    assert_eq!(second_target_facts, first_target_facts);
    assert_eq!(second_reference_targets, first_reference_targets);
    assert_eq!(second_reference_targets, [survivor_id]);
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_forget_only_restart_child() {
    let Some(data_dir) = std::env::var_os(CRASH_FORGET_ONLY_CHILD_DATA_ENV) else {
        return;
    };
    let data_dir = std::path::PathBuf::from(data_dir);
    let space_a = [0xCCu8; 16];
    let space_b = [0xCDu8; 16];
    let initial = start_with_real_keystore(&data_dir).await;
    let mut a = TcpStream::connect(initial.data_plane_addr)
        .await
        .expect("connect operation-only transaction target");
    let mut b = TcpStream::connect(initial.data_plane_addr)
        .await
        .expect("connect operation-only transaction sibling");
    handshake_as(
        &mut a,
        &initial.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut b,
        &initial.mint("test", space_b, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    create_space(&mut a, 1).await;
    create_space(&mut b, 1).await;
    let memory_id = encode_with_request_id(
        &mut a,
        3,
        CRASH_FORGET_ONLY_TEXT,
        CRASH_FORGET_ONLY_MEMORY_REQUEST_ID,
    )
    .await
    .0;
    let survivor_id = encode_with_request_id(
        &mut a,
        5,
        CRASH_FORGET_ONLY_SURVIVOR_TEXT,
        CRASH_FORGET_ONLY_SURVIVOR_REQUEST_ID,
    )
    .await
    .0;
    let sibling = encode_with_request_id(
        &mut b,
        3,
        CRASH_FORGET_ONLY_SIBLING_TEXT,
        CRASH_FORGET_ONLY_SIBLING_REQUEST_ID,
    )
    .await;
    stop_with_links_settled(initial, &data_dir, &[space_a, space_b]).await;
    TransactionCrashBaseline::write(
        &data_dir,
        space_b,
        CRASH_FORGET_ONLY_SIBLING_REQUEST_ID,
        sibling,
        memory_id,
    );

    let marker = data_dir.join("post-sync-forget-only-transaction.marker");
    let server = start_with_real_keystore_paused_after_sync(&data_dir, &marker).await;
    let mut a = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect operation-only transaction commit");
    handshake_as(
        &mut a,
        &server.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    let (opcode, response) = round_trip(
        &mut a,
        3,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: CRASH_FORGET_ONLY_TXN_ID,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
    assert!(matches!(response, ResponseBody::TxnBegin(_)));
    let (opcode, response) = round_trip(
        &mut a,
        5,
        (
            RequestBody::Forget(ForgetRequest {
                memory_id,
                mode: ForgetMode::Hard,
                txn_id: Some(CRASH_FORGET_ONLY_TXN_ID),
                act_as: None,
            }),
            CRASH_FORGET_ONLY_REQUEST_ID,
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16());
    assert!(matches!(response, ResponseBody::Forget(_)));
    let (opcode, response) = round_trip(
        &mut a,
        7,
        (
            RequestBody::Link(LinkRequest {
                source: memory_id,
                target: survivor_id,
                kind: EdgeKindWire::References,
                weight: 1.0,
                txn_id: Some(CRASH_FORGET_ONLY_TXN_ID),
                act_as: None,
            }),
            [0xD0; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    assert!(
        matches!(response, ResponseBody::Error(error) if error.category == ErrorCategoryWire::NotFound)
    );
    let (opcode, response) = round_trip(
        &mut a,
        9,
        RequestBody::TxnCommit(TxnCommitRequest {
            act_as: None,
            txn_id: CRASH_FORGET_ONLY_TXN_ID,
        }),
    )
    .await;
    panic!("post-sync operation-only transaction barrier must keep commit pending; got {opcode}: {response:?}");
}

#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_forget_only_restart() {
    use std::os::unix::process::ExitStatusExt;

    let data_dir = tempfile::tempdir().expect("isolated operation-only recovery directory");
    seed_test_namespace(data_dir.path());
    let marker = data_dir
        .path()
        .join("post-sync-forget-only-transaction.marker");
    let child_exe = std::env::current_exe().expect("integration test executable");
    let mut child = KillOnDrop(
        std::process::Command::new(child_exe)
            .arg("--exact")
            .arg("native_txn_forget_only_restart_child")
            .arg("--nocapture")
            .env(CRASH_FORGET_ONLY_CHILD_DATA_ENV, data_dir.path())
            .spawn()
            .expect("start operation-only transaction child"),
    );
    let synced_lsn = wait_for_synced_lsn(&mut child.0, &marker, "operation-only transaction").await;
    assert!(synced_lsn > 0);
    child
        .0
        .kill()
        .expect("SIGKILL child after operation-only WAL sync");
    let status = child.0.wait().expect("reap killed operation-only child");
    assert_eq!(status.signal(), Some(9), "child was force-killed");

    let space_a = [0xCCu8; 16];
    let space_b = [0xCDu8; 16];
    let baseline = TransactionCrashBaseline::read(data_dir.path());
    assert!(baseline.sibling_lsn < synced_lsn);
    let original_memory_id = u128::from_be_bytes(baseline.forgotten_id);
    let (target_identity, target_records) = generation_records(data_dir.path(), space_a);
    let synced_frame = forget_only_frame(
        data_dir.path(),
        target_identity,
        synced_lsn,
        original_memory_id,
    );
    let first = start_with_real_keystore(data_dir.path()).await;
    let mut a = TcpStream::connect(first.data_plane_addr)
        .await
        .expect("connect first operation-only restart");
    let mut b = TcpStream::connect(first.data_plane_addr)
        .await
        .expect("connect first operation-only sibling restart");
    handshake_as(
        &mut a,
        &first.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut b,
        &first.mint("test", space_b, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    let (memory_id, memory_lsn) = encode_with_request_id(
        &mut a,
        1,
        CRASH_FORGET_ONLY_TEXT,
        CRASH_FORGET_ONLY_MEMORY_REQUEST_ID,
    )
    .await;
    assert!(memory_lsn < synced_lsn);
    let (survivor_id, survivor_lsn) = encode_with_request_id(
        &mut a,
        3,
        CRASH_FORGET_ONLY_SURVIVOR_TEXT,
        CRASH_FORGET_ONLY_SURVIVOR_REQUEST_ID,
    )
    .await;
    assert!(survivor_lsn < synced_lsn);
    assert_eq!(memory_id, original_memory_id);
    match inspect(&mut a, 3, memory_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound,
            "operation-only WAL replay hard-forgot its target"
        ),
        other => panic!("operation-only hard-forget did not recover: {other:?}"),
    }
    match inspect(&mut a, 5, survivor_id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.text, CRASH_FORGET_ONLY_SURVIVOR_TEXT)
        }
        other => panic!("surviving FORGET-then-LINK endpoint changed: {other:?}"),
    }
    baseline
        .inspect_sibling(&mut b, 3, CRASH_FORGET_ONLY_SIBLING_TEXT)
        .await;
    first.stop().await;
    assert_eq!(
        generation_records(data_dir.path(), space_a).0,
        target_identity
    );
    assert_hard_tombstone(&target_records, original_memory_id);
    baseline.assert_sibling(
        data_dir.path(),
        space_b,
        CRASH_FORGET_ONLY_SIBLING_REQUEST_ID,
    );
    assert_eq!(
        forget_only_frame(
            data_dir.path(),
            target_identity,
            synced_lsn,
            original_memory_id
        ),
        synced_frame,
    );
    let target_facts = generation_data_facts(&target_records);
    assert_eq!(target_facts, (2, 1));
    assert!(
        generation_data_snapshot(&target_records, Some(memory_id))
            .1
            .is_empty(),
        "a LINK rejected after FORGET has no WAL replay effect"
    );

    let second = start_with_real_keystore(data_dir.path()).await;
    let mut a = TcpStream::connect(second.data_plane_addr)
        .await
        .expect("connect second operation-only restart");
    let mut b = TcpStream::connect(second.data_plane_addr)
        .await
        .expect("connect second operation-only sibling restart");
    handshake_as(
        &mut b,
        &second.mint("test", space_b, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    handshake_as(
        &mut a,
        &second.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    assert_eq!(
        encode_with_request_id(
            &mut a,
            1,
            CRASH_FORGET_ONLY_TEXT,
            CRASH_FORGET_ONLY_MEMORY_REQUEST_ID,
        )
        .await,
        (memory_id, memory_lsn),
        "second replay preserves the original ENCODE receipt"
    );
    assert_eq!(
        encode_with_request_id(
            &mut a,
            3,
            CRASH_FORGET_ONLY_SURVIVOR_TEXT,
            CRASH_FORGET_ONLY_SURVIVOR_REQUEST_ID,
        )
        .await,
        (survivor_id, survivor_lsn),
        "second replay preserves the other ENCODE receipt"
    );
    match inspect(&mut a, 3, memory_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound,
            "second operation-only replay preserves hard-forget"
        ),
        other => panic!("memory returned after second operation-only restart: {other:?}"),
    }
    match inspect(&mut a, 5, survivor_id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.text, CRASH_FORGET_ONLY_SURVIVOR_TEXT)
        }
        other => panic!("survivor changed after second operation-only replay: {other:?}"),
    }
    baseline
        .inspect_sibling(&mut b, 3, CRASH_FORGET_ONLY_SIBLING_TEXT)
        .await;
    second.stop().await;
    assert_eq!(
        generation_records(data_dir.path(), space_a).0,
        target_identity
    );
    assert_hard_tombstone(&target_records, original_memory_id);
    baseline.assert_sibling(
        data_dir.path(),
        space_b,
        CRASH_FORGET_ONLY_SIBLING_REQUEST_ID,
    );
    assert_eq!(
        forget_only_frame(
            data_dir.path(),
            target_identity,
            synced_lsn,
            original_memory_id
        ),
        synced_frame,
    );
    assert_distinct_generation_files(data_dir.path(), space_a, space_b);
    assert_eq!(generation_data_facts(&target_records), target_facts);
    assert!(
        generation_data_snapshot(&target_records, Some(memory_id))
            .1
            .is_empty(),
        "the rejected LINK remains absent after the second restart"
    );
}

// ---------------------------------------------------------------------------
// Claim RECALL over the native request
// ---------------------------------------------------------------------------

use brain_protocol::{
    AnswerShapeWire, EmptyReasonWire, EntityTypeListRequest, EvidenceRefWire, ResolvedCell,
    SchemaScope, SchemaUploadRequest, ShapeDispositionWire, StatementCreateRequest,
    StatementKindWire, StatementObjectWire, StatementValueWire, WantWire,
};

const CLAIM_PREDICATE: &str = "test:likes";
const CLAIM_SCHEMA: &str = r#"
namespace test
define entity_type Person {}
define predicate likes {
    kind: Fact
    subject: Entity<Person>
    object: Value<text>
}
"#;

/// A connection to a freshly created space, and the claim subject created in it.
async fn claim_client(server: &support_harness::Server, space: [u8; 16]) -> (TcpStream, [u8; 16]) {
    let token = server.mint("test", space, brain_metadata::api_keys::bits::FULL);
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect claim client");
    handshake_as(&mut client, &token).await;
    create_space(&mut client, 1).await;
    let (_, schema) = round_trip(
        &mut client,
        97,
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: CLAIM_SCHEMA.into(),
            dry_run: false,
            act_as: None,
            scope: SchemaScope::Space,
        }),
    )
    .await;
    assert!(
        matches!(&schema, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "{schema:?}"
    );
    let (_, types) = round_trip(
        &mut client,
        99,
        RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    let ResponseBody::EntityTypeList(types) = types else {
        panic!("ENTITY_TYPE_LIST failed: {types:?}");
    };
    let person = types
        .items
        .iter()
        .find(|item| item.type_qname == "test:Person")
        .expect("declared person type");
    let request = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
        entity_type_id: person.entity_type_id,
        canonical_name: "priya".into(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        act_as: None,
    });
    let subject = match round_trip(&mut client, 101, request).await {
        (opcode, ResponseBody::EntityCreate(created))
            if opcode == Opcode::EntityCreateResp.as_u16() =>
        {
            created.entity_id
        }
        (opcode, body) => panic!("ENTITY_CREATE failed: opcode={opcode} body={body:?}"),
    };
    (client, subject)
}

/// Writes one claim in the cell `subject`/`CLAIM_PREDICATE` and returns its statement id.
async fn write_claim(
    client: &mut TcpStream,
    stream_id: u32,
    subject: [u8; 16],
    object: &str,
    evidence: u128,
) -> [u8; 16] {
    let request = StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: CLAIM_PREDICATE.into(),
        object: StatementObjectWire::Value(StatementValueWire::Text(object.into())),
        confidence: 0.8,
        evidence: EvidenceRefWire::Inline(vec![
            brain_core::MemoryId::from_raw(evidence).to_be_bytes()
        ]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: None,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::StatementCreate(request)).await;
    match body {
        ResponseBody::StatementCreate(created)
            if opcode == Opcode::StatementCreateResp.as_u16() =>
        {
            created.statement_id
        }
        other => panic!("claim write failed: opcode={opcode} body={other:?}"),
    }
}

fn claim_recall_request(
    subject: [u8; 16],
    cue: &str,
    want: Option<WantWire>,
    predicate: &str,
    cursor: Vec<u8>,
    max_results: u32,
) -> RecallRequest {
    RecallRequest {
        trace: true,
        max_results,
        want,
        resolved_cell: Some(ResolvedCell {
            subject,
            predicate: predicate.into(),
        }),
        claims_cursor: cursor,
        ..recall_request_for_test(cue)
    }
}

async fn claim_recall(
    client: &mut TcpStream,
    stream_id: u32,
    request: RecallRequest,
) -> brain_protocol::envelope::response::RecallResponseFrame {
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Recall(request)).await;
    assert_eq!(opcode, Opcode::RecallResp.as_u16(), "{body:?}");
    let ResponseBody::Recall(frame) = body else {
        panic!("expected RECALL response, got {body:?}");
    };
    frame
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recall_claims_over_native_request() {
    let data_dir = tempfile::tempdir().expect("isolated claim recall directory");
    seed_test_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await;
    let (mut client, subject) = claim_client(&server, [0xC1; 16]).await;
    let tea = encode(&mut client, 3, "the user drinks tea every morning").await;
    let coffee = encode(&mut client, 5, "the user drinks coffee every evening").await;
    let tea_claim = write_claim(&mut client, 7, subject, "tea", tea).await;
    let coffee_claim = write_claim(&mut client, 9, subject, "coffee", coffee).await;

    let frame = claim_recall(
        &mut client,
        11,
        claim_recall_request(
            subject,
            "tea",
            Some(WantWire::Set),
            CLAIM_PREDICATE,
            Vec::new(),
            50,
        ),
    )
    .await;
    assert_eq!(frame.shape, AnswerShapeWire::Set);
    assert_eq!(frame.shape_disposition, ShapeDispositionWire::Honoured);
    assert_eq!(
        frame.cell,
        Some(ResolvedCell {
            subject,
            predicate: CLAIM_PREDICATE.into(),
        })
    );
    assert!(frame.claims_next_cursor.is_empty());
    let evidence_of = |statement: [u8; 16]| {
        frame
            .claims
            .iter()
            .find(|claim| claim.statement_id == statement)
            .map(|claim| claim.evidence.clone())
    };
    assert_eq!(frame.claims.len(), 2);
    assert_eq!(evidence_of(tea_claim), Some(vec![tea]));
    assert_eq!(evidence_of(coffee_claim), Some(vec![coffee]));
    let trace = frame.trace.as_deref().expect("traced claim recall");
    assert!(
        trace
            .assembly
            .statement_sourced
            .iter()
            .any(|source| source.memory_id == tea && source.statement_id == tea_claim),
        "{:?}",
        trace.assembly.statement_sourced
    );

    // Claim-only: the declared cell anchors a recall with no cue.
    let frame = claim_recall(
        &mut client,
        13,
        claim_recall_request(
            subject,
            "",
            Some(WantWire::Set),
            CLAIM_PREDICATE,
            Vec::new(),
            50,
        ),
    )
    .await;
    assert_eq!(frame.claims.len(), 2);
    assert!(frame.memories.is_empty());

    // A multi-valued cell displaces a SINGULAR request, naming the state.
    let frame = claim_recall(
        &mut client,
        15,
        claim_recall_request(
            subject,
            "tea",
            Some(WantWire::Singular),
            CLAIM_PREDICATE,
            Vec::new(),
            50,
        ),
    )
    .await;
    assert_eq!(frame.shape, AnswerShapeWire::Set);
    assert_eq!(frame.shape_disposition, ShapeDispositionWire::Displaced);

    // A predicate the generation never interned is an explicit empty cell.
    let frame = claim_recall(
        &mut client,
        17,
        claim_recall_request(
            subject,
            "tea",
            Some(WantWire::Set),
            "facts:unknown",
            Vec::new(),
            50,
        ),
    )
    .await;
    assert_eq!(frame.shape, AnswerShapeWire::Empty);
    assert_eq!(frame.empty_reason, Some(EmptyReasonWire::NoCell));
    assert!(frame.claims.is_empty());

    // Another space never sees the cell.
    let (mut sibling, _) = claim_client(&server, [0xC2; 16]).await;
    let frame = claim_recall(
        &mut sibling,
        3,
        claim_recall_request(
            subject,
            "tea",
            Some(WantWire::Set),
            CLAIM_PREDICATE,
            Vec::new(),
            50,
        ),
    )
    .await;
    assert_eq!(frame.shape, AnswerShapeWire::Empty);
    assert_eq!(frame.empty_reason, Some(EmptyReasonWire::NoCell));

    // An unaddressed claim want is refused naming the field; the connection stays open.
    let unaddressed = RecallRequest {
        want: Some(WantWire::Set),
        ..recall_request_for_test("tea")
    };
    let error = preview_error(
        round_trip(&mut client, 19, RequestBody::Recall(unaddressed)).await,
        ErrorCodeWire::InvalidArgument,
    );
    assert!(error.message.contains("resolved_cell"), "{error:?}");
    let scalar = RecallRequest {
        want: Some(WantWire::Scalar),
        ..recall_request_for_test("tea")
    };
    let error = preview_error(
        round_trip(&mut client, 21, RequestBody::Recall(scalar)).await,
        ErrorCodeWire::InvalidArgument,
    );
    assert!(error.message.contains("Scalar"), "{error:?}");
    let named = RecallRequest {
        subject_name: "someone".into(),
        ..recall_request_for_test("tea")
    };
    let frame = claim_recall(&mut client, 23, named).await;
    assert!(frame.is_final);
    assert_eq!(frame.shape, AnswerShapeWire::Passages);
    assert!(frame.memories.iter().any(|memory| memory.memory_id == tea));
    assert!(recall_ids(&mut client, 25, "tea").await.contains(&tea));

    drop(client);
    drop(sibling);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recall_claims_cursor_is_generation_bound() {
    let data_dir = tempfile::tempdir().expect("isolated claim cursor directory");
    seed_test_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await;
    let (mut client, subject) = claim_client(&server, [0xC3; 16]).await;
    let memory = encode(&mut client, 3, "the user likes tea coffee and cocoa").await;
    let mut written = Vec::new();
    for (index, object) in ["tea", "coffee", "cocoa"].into_iter().enumerate() {
        written.push(write_claim(&mut client, 5 + 2 * index as u32, subject, object, memory).await);
    }
    written.sort_unstable();

    let first = claim_recall(
        &mut client,
        11,
        claim_recall_request(
            subject,
            "",
            Some(WantWire::Set),
            CLAIM_PREDICATE,
            Vec::new(),
            2,
        ),
    )
    .await;
    assert_eq!(first.shape, AnswerShapeWire::Set);
    assert_eq!(first.claims.len(), 2);
    assert!(!first.claims_next_cursor.is_empty());
    let second = claim_recall(
        &mut client,
        13,
        claim_recall_request(
            subject,
            "",
            Some(WantWire::Set),
            CLAIM_PREDICATE,
            first.claims_next_cursor.clone(),
            2,
        ),
    )
    .await;
    assert_eq!(second.claims.len(), 1);
    assert!(second.claims_next_cursor.is_empty());
    let paged: Vec<[u8; 16]> = first
        .claims
        .iter()
        .chain(&second.claims)
        .map(|claim| claim.statement_id)
        .collect();
    assert_eq!(
        paged, written,
        "pages are complete and in statement-id order"
    );

    // The cursor is refused by any other generation, and when it is malformed.
    let (mut other, _) = claim_client(&server, [0xC4; 16]).await;
    let error = preview_error(
        round_trip(
            &mut other,
            3,
            RequestBody::Recall(claim_recall_request(
                subject,
                "",
                Some(WantWire::Set),
                CLAIM_PREDICATE,
                first.claims_next_cursor.clone(),
                2,
            )),
        )
        .await,
        ErrorCodeWire::InvalidArgument,
    );
    assert!(error.message.contains("another generation"), "{error:?}");
    for malformed in [vec![1], vec![0; 33], {
        let mut cursor = first.claims_next_cursor.clone();
        cursor.push(0);
        cursor
    }] {
        let error = preview_error(
            round_trip(
                &mut client,
                15,
                RequestBody::Recall(claim_recall_request(
                    subject,
                    "",
                    Some(WantWire::Set),
                    CLAIM_PREDICATE,
                    malformed,
                    2,
                )),
            )
            .await,
            ErrorCodeWire::InvalidArgument,
        );
        assert!(error.message.contains("claims_cursor"), "{error:?}");
    }
    // The refusals left the connection open and the cursor still valid at home.
    let again = claim_recall(
        &mut client,
        17,
        claim_recall_request(
            subject,
            "",
            Some(WantWire::Set),
            CLAIM_PREDICATE,
            first.claims_next_cursor,
            2,
        ),
    )
    .await;
    assert_eq!(again.claims.len(), 1);

    drop(client);
    drop(other);
    server.stop().await;
}
