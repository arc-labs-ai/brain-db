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
//! The test harness embeds with a zero-vector stub dispatcher, so similarity
//! ranking is degenerate; these tests assert only on *which* `memory_id`s
//! appear in a result set (membership), never on score ordering.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, MemoryInspectRequest, RecallRequest, RequestBody, SpaceCreateRequest,
    TxnAbortRequest, TxnBeginRequest, TxnCommitRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::ErrorCategoryWire;
use brain_protocol::Frame;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
#[cfg(feature = "wal-crash-test-hooks")]
use tokio::time::{sleep, Instant};

use brain_server::config;
use redb::ReadableTable;

mod support_harness;

#[cfg(feature = "wal-crash-test-hooks")]
use brain_protocol::envelope::request::{ForgetRequest, LinkRequest, UnlinkRequest};
#[cfg(feature = "wal-crash-test-hooks")]
use brain_protocol::shared::primitives::{EdgeKindWire, ForgetMode};
use support_harness::start_with_real_keystore;
#[cfg(feature = "wal-crash-test-hooks")]
use support_harness::start_with_real_keystore_paused_after_sync;

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header read");
    let payload_len = u32::from_be_bytes([0, header[16], header[17], header[18]]) as usize;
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

async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    send_frame(
        client,
        Frame::new(opcode, FLAG_EOS, stream_id, req.encode()),
    )
    .await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        &resp.payload,
    )
    .expect("decode resp");
    (resp_opcode, body)
}

/// Handshake presenting `token` (a key minted for a specific space), so each
/// test connection is a distinct, controllable space. Identity is the key.
async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "isolation-tester".into(),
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
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Encode(req)).await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => (r.memory_id, r.lsn),
        other => panic!("encode failed: opcode={opcode} body={other:?}"),
    }
}

async fn encode_in_transaction(
    client: &mut TcpStream,
    stream_id: u32,
    text: &str,
    request_id: [u8; 16],
    txn_id: [u8; 16],
) -> (u128, u64) {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        request_id,
        txn_id: Some(txn_id),
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Encode(req)).await;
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
        RequestBody::Link(LinkRequest {
            source: source_id,
            target: survivor_id,
            kind: EdgeKindWire::References,
            weight: 1.0,
            request_id: [0xE1; 16],
            txn_id: Some(txn_id),
            act_as: None,
        }),
        RequestBody::Link(LinkRequest {
            source: source_id,
            target: unlinked_id,
            kind: EdgeKindWire::References,
            weight: 1.0,
            request_id: [0xE2; 16],
            txn_id: Some(txn_id),
            act_as: None,
        }),
        RequestBody::Unlink(UnlinkRequest {
            source: source_id,
            target: unlinked_id,
            kind: EdgeKindWire::References,
            request_id: [0xE3; 16],
            txn_id: Some(txn_id),
            act_as: None,
        }),
        RequestBody::Forget(ForgetRequest {
            memory_id: forgotten_id,
            mode: ForgetMode::Hard,
            request_id: [0xE4; 16],
            txn_id: Some(txn_id),
            act_as: None,
        }),
    ];
    for (index, request) in requests.into_iter().enumerate() {
        let (_, response) = round_trip(client, 7 + index as u32 * 2, request).await;
        assert!(
            !matches!(response, ResponseBody::Error(_)),
            "transaction operation {index} failed: {response:?}"
        );
    }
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
        RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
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
            ErrorCategoryWire::NotFound as u8,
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

/// Create the exact generation bound to this authenticated key.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    let request = SpaceCreateRequest {
        metadata: None,
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        act_as: None,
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
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("create isolated shard directories");
    let db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
        .expect("open isolated namespace registry");
    let namespace = {
        let wtxn = db.write_txn().expect("begin namespace seed");
        let namespace = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "test", 0)
            .expect("intern test namespace");
        wtxn.commit().expect("commit namespace seed");
        namespace
    };
    brain_storage::NamespaceCatalog::reconcile(
        &shard_root,
        &[(namespace.raw(), "test".to_owned())],
    )
    .expect("publish namespace storage address");
}

fn generation_records_paths(
    data_dir: &std::path::Path,
    space_a: [u8; 16],
    space_b: [u8; 16],
) -> (std::path::PathBuf, std::path::PathBuf) {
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
    let namespace_paths = brain_storage::NamespacePaths::at(&shard_root, namespace_entry.uuid);
    let control = brain_metadata::MetadataDb::open(namespace_paths.metadata_db())
        .expect("open namespace placement store");
    let placements = brain_metadata::SpacePlacements::new(
        control.db(),
        namespace_paths.uuid(),
        std::num::NonZeroU64::MIN,
    )
    .expect("open space placements");
    let path_for = |space: [u8; 16]| {
        let placement = placements
            .lookup(brain_core::SpaceId::from(space))
            .expect("read exact placement")
            .expect("SPACE_CREATE published placement");
        assert!(matches!(
            placement.state(),
            brain_metadata::PlacementState::Active(_)
        ));
        let paths = brain_storage::SpaceGenerationPaths::new(
            &shard_root,
            &namespace_paths,
            placement.intent().identity(),
        )
        .expect("derive exact generation paths");
        let records = paths.records();
        assert!(records.is_file(), "exact records file exists: {records:?}");
        records
    };
    let records_a = path_for(space_a);
    let records_b = path_for(space_b);
    (records_a, records_b)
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
        kind_filter: None,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        request_id: Some(*uuid::Uuid::now_v7().as_bytes()),
        txn_id: None,
        act_as: None,
        // No shape declared and no cell addressed: the answer is PASSAGES,
        // which is the honest shape for a question the engine was not given an
        // address for. First page, so no claims cursor.
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Recall(req)).await;
    assert_eq!(
        opcode,
        Opcode::RecallResp.as_u16(),
        "expected RecallResp, got 0x{opcode:02x}: {body:?}"
    );
    match body {
        ResponseBody::Recall(r) => {
            assert!(r.is_final, "v1 RECALL response must be final");
            r.memories.iter().map(|h| h.memory_id).collect()
        }
        other => panic!("expected RecallResp, got {other:?}"),
    }
}

async fn inspect(client: &mut TcpStream, stream_id: u32, memory_id: u128) -> ResponseBody {
    let request = MemoryInspectRequest {
        memory_id,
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
            assert_eq!(error.category, ErrorCategoryWire::NotFound as u8);
        }
        other => panic!("sibling MEMORY_INSPECT must return NotFound: {other:?}"),
    }
    match inspect(&mut a, 9, b1).await {
        ResponseBody::Error(error) => {
            assert_eq!(error.category, ErrorCategoryWire::NotFound as u8);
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
        RequestBody::TxnCommit(TxnCommitRequest { txn_id }),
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
            ErrorCategoryWire::NotFound as u8,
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
const CRASH_FORGET_ONLY_CHILD_DATA_ENV: &str = "BRAIN_NATIVE_FORGET_ONLY_CRASH_CHILD_DATA";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_ID: [u8; 16] = [0xDA; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_REQUEST_ID: [u8; 16] = [0xD8; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_TXN_SURVIVOR_REQUEST_ID: [u8; 16] = [0xD6; 16];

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
const CRASH_FORGET_ONLY_REQUEST_ID: [u8; 16] = [0xCD; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_SIBLING_REQUEST_ID: [u8; 16] = [0xCE; 16];

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_TEXT: &str = "memory removed by an operation-only transaction";

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_FORGET_ONLY_SIBLING_TEXT: &str = "sibling survives operation-only replay";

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
    initial.stop().await;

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

    let deadline = Instant::now() + std::time::Duration::from_secs(30);
    while !marker.is_file() {
        if let Some(status) = child.0.try_wait().expect("poll child") {
            panic!("child exited before the post-sync barrier: {status}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for synced WAL"
        );
        sleep(std::time::Duration::from_millis(10)).await;
    }
    let synced_lsn = std::fs::read_to_string(&marker)
        .expect("read synced LSN marker")
        .parse::<u64>()
        .expect("marker contains assigned LSN");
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
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_txn_restart_child() {
    let Some(data_dir) = std::env::var_os(CRASH_TXN_CHILD_DATA_ENV) else {
        return;
    };
    let data_dir = std::path::PathBuf::from(data_dir);
    let space_a = [0xACu8; 16];
    let space_b = [0xBCu8; 16];
    let initial = start_with_real_keystore(&data_dir).await;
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
    let sibling_request = [0xD9; 16];
    let _ = encode_with_request_id(&mut b, 1, CRASH_TXN_SIBLING_TEXT, sibling_request).await;
    initial.stop().await;

    let marker = data_dir.join("post-sync-transaction.marker");
    let server = start_with_real_keystore_paused_after_sync(&data_dir, &marker).await;
    let mut a = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect target after sibling commit");
    handshake_as(
        &mut a,
        &server.mint("test", space_a, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    let (opcode, response) = round_trip(
        &mut a,
        3,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: CRASH_TXN_ID,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
    assert!(matches!(response, ResponseBody::TxnBegin(_)));
    let (source_id, _) = encode_in_transaction(
        &mut a,
        5,
        CRASH_TXN_TEXT,
        CRASH_TXN_REQUEST_ID,
        CRASH_TXN_ID,
    )
    .await;
    let (survivor_id, _) = encode_in_transaction(
        &mut a,
        7,
        CRASH_TXN_SURVIVOR_TEXT,
        CRASH_TXN_SURVIVOR_REQUEST_ID,
        CRASH_TXN_ID,
    )
    .await;
    let (unlinked_id, _) = encode_in_transaction(
        &mut a,
        9,
        CRASH_TXN_UNLINKED_TEXT,
        CRASH_TXN_UNLINKED_REQUEST_ID,
        CRASH_TXN_ID,
    )
    .await;
    let (forgotten_id, _) = encode_in_transaction(
        &mut a,
        11,
        CRASH_TXN_FORGOTTEN_TEXT,
        CRASH_TXN_FORGOTTEN_REQUEST_ID,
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
        13,
        RequestBody::TxnCommit(TxnCommitRequest {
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
    let deadline = Instant::now() + std::time::Duration::from_secs(30);
    while !marker.is_file() {
        if let Some(status) = child.0.try_wait().expect("poll transaction child") {
            panic!("transaction child exited before post-sync barrier: {status}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for synced transaction WAL"
        );
        sleep(std::time::Duration::from_millis(10)).await;
    }
    let synced_lsn = std::fs::read_to_string(&marker)
        .expect("read synced transaction LSN")
        .parse::<u64>()
        .expect("transaction marker contains assigned LSN");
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
    let (source_id, target_lsn) =
        encode_with_request_id(&mut a, 1, CRASH_TXN_TEXT, CRASH_TXN_REQUEST_ID).await;
    assert_eq!(target_lsn, synced_lsn, "replay preserves transaction LSN");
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
    assert_eq!(forgotten_lsn, synced_lsn);
    let (sibling_id, sibling_lsn) =
        encode_with_request_id(&mut b, 1, CRASH_TXN_SIBLING_TEXT, [0xD9; 16]).await;
    assert!(sibling_lsn > 0);
    match inspect(&mut a, 9, forgotten_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound as u8,
            "transaction hard-forget removed its ENCODE member"
        ),
        other => panic!("forgotten transaction member returned after replay: {other:?}"),
    }
    match inspect(&mut a, 11, source_id).await {
        ResponseBody::MemoryInspect(memory) => assert_eq!(memory.text, CRASH_TXN_TEXT),
        other => panic!("source transaction member is not inspectable: {other:?}"),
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
    first.stop().await;
    let (target_records, sibling_records) =
        generation_records_paths(data_dir.path(), space_a, space_b);
    let (first_target_facts, first_reference_targets) =
        generation_data_snapshot(&target_records, Some(source_id));
    let first_sibling_facts = generation_data_facts(&sibling_records);
    assert_eq!(first_target_facts, (4, 1));
    assert_eq!(first_reference_targets, [survivor_id]);
    assert!(!first_reference_targets.contains(&unlinked_id));
    assert_eq!(first_sibling_facts, (1, 1));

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
        (source_id, target_lsn),
        "second replay preserves the source member receipt"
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
    assert_eq!(
        encode_with_request_id(&mut b, 1, CRASH_TXN_SIBLING_TEXT, [0xD9; 16],).await,
        (sibling_id, sibling_lsn),
        "second replay does not duplicate sibling data"
    );
    match inspect(&mut a, 9, forgotten_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound as u8,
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
    second.stop().await;
    assert_distinct_generation_files(data_dir.path(), space_a, space_b);
    let (second_target_facts, second_reference_targets) =
        generation_data_snapshot(&target_records, Some(source_id));
    assert_eq!(second_target_facts, first_target_facts);
    assert_eq!(second_reference_targets, first_reference_targets);
    assert_eq!(second_reference_targets, [survivor_id]);
    assert_eq!(generation_data_facts(&sibling_records), first_sibling_facts);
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
    let _ = encode_with_request_id(
        &mut b,
        3,
        CRASH_FORGET_ONLY_SIBLING_TEXT,
        CRASH_FORGET_ONLY_SIBLING_REQUEST_ID,
    )
    .await;
    initial.stop().await;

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
        RequestBody::Forget(ForgetRequest {
            memory_id,
            mode: ForgetMode::Hard,
            request_id: CRASH_FORGET_ONLY_REQUEST_ID,
            txn_id: Some(CRASH_FORGET_ONLY_TXN_ID),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16());
    assert!(matches!(response, ResponseBody::Forget(_)));
    let _ = round_trip(
        &mut a,
        7,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id: CRASH_FORGET_ONLY_TXN_ID,
        }),
    )
    .await;
    panic!("post-sync operation-only transaction barrier must keep commit pending");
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
    let deadline = Instant::now() + std::time::Duration::from_secs(30);
    while !marker.is_file() {
        if let Some(status) = child.0.try_wait().expect("poll operation-only child") {
            panic!("operation-only child exited before post-sync barrier: {status}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for synced operation-only WAL"
        );
        sleep(std::time::Duration::from_millis(10)).await;
    }
    let synced_lsn = std::fs::read_to_string(&marker)
        .expect("read operation-only transaction LSN")
        .parse::<u64>()
        .expect("operation-only marker contains assigned LSN");
    assert!(synced_lsn > 0);
    child
        .0
        .kill()
        .expect("SIGKILL child after operation-only WAL sync");
    let status = child.0.wait().expect("reap killed operation-only child");
    assert_eq!(status.signal(), Some(9), "child was force-killed");

    let space_a = [0xCCu8; 16];
    let space_b = [0xCDu8; 16];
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
    let (sibling_id, sibling_lsn) = encode_with_request_id(
        &mut b,
        1,
        CRASH_FORGET_ONLY_SIBLING_TEXT,
        CRASH_FORGET_ONLY_SIBLING_REQUEST_ID,
    )
    .await;
    match inspect(&mut a, 3, memory_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound as u8,
            "operation-only WAL replay hard-forgot its target"
        ),
        other => panic!("operation-only hard-forget did not recover: {other:?}"),
    }
    match inspect(&mut b, 3, sibling_id).await {
        ResponseBody::MemoryInspect(memory) => {
            assert_eq!(memory.text, CRASH_FORGET_ONLY_SIBLING_TEXT)
        }
        other => panic!("operation-only replay changed sibling state: {other:?}"),
    }
    first.stop().await;
    let (target_records, sibling_records) =
        generation_records_paths(data_dir.path(), space_a, space_b);
    let target_facts = generation_data_facts(&target_records);
    let sibling_facts = generation_data_facts(&sibling_records);
    assert_eq!(target_facts, (1, 1));
    assert_eq!(sibling_facts, (1, 1));

    let second = start_with_real_keystore(data_dir.path()).await;
    let mut a = TcpStream::connect(second.data_plane_addr)
        .await
        .expect("connect second operation-only restart");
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
    match inspect(&mut a, 3, memory_id).await {
        ResponseBody::Error(error) => assert_eq!(
            error.category,
            ErrorCategoryWire::NotFound as u8,
            "second operation-only replay preserves hard-forget"
        ),
        other => panic!("memory returned after second operation-only restart: {other:?}"),
    }
    second.stop().await;
    assert_distinct_generation_files(data_dir.path(), space_a, space_b);
    assert_eq!(generation_data_facts(&target_records), target_facts);
    assert_eq!(generation_data_facts(&sibling_records), sibling_facts);
    assert!(sibling_lsn > 0);
}
