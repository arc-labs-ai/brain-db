//! Lexical pipeline exit integration test.
//!
//! Exercises the full lexical pipeline end-to-end via the wire:
//! - ENCODE a memory whose text contains a brain-analyzer
//!   protected token (`ACME-1247`).
//! - Stop the server so the indexer drain task commits + drops
//!   its writer (the drop-of-Sender path in `run_loop`).
//! - Open the memory's space's own memory-text index from disk and query
//!   through the public `LexicalRetriever` surface — the protected
//!   token must surface the memory's id.
//!
//! Linux-only because the shard runtime uses Glommio.

#![cfg(target_os = "linux")]

use brain_index::{
    IndexStatus, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
    RankedItemId, SpaceAddress, SpaceLexical, TantivyLexicalRetriever,
};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, RecallRequest, RequestBody, SpaceCreateRequest,
    TxnBeginRequest, TxnCommitRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;
use brain_server::shard;

mod support_harness;

use support_harness::{start_with_real_keystore, Server};
use tempfile::TempDir;

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers — copied from the extractors exit test.
// ---------------------------------------------------------------------------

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

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "lexical-visibility-test".into(),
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

async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    let payload = support_harness::operation_payload(&req, None);
    send_frame(client, Frame::new(opcode, FLAG_EOS, stream_id, payload)).await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

fn encode_request(text: &str) -> RequestBody {
    encode_request_in(text, None)
}

fn encode_request_in(text: &str, txn_id: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn forget_request(memory_id: u128, mode: ForgetMode, txn_id: Option<[u8; 16]>) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id,
        mode,
        txn_id,
        act_as: None,
    })
}

/// Begin a transaction on the connection's space.
async fn begin(client: &mut TcpStream, stream_id: u32) -> [u8; 16] {
    let txn_id = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 60,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16(), "{body:?}");
    txn_id
}

/// Commit a transaction and return how many operations it applied.
async fn commit(client: &mut TcpStream, stream_id: u32, txn_id: [u8; 16]) -> u32 {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::TxnCommit(response) if opcode == Opcode::TxnCommitResp.as_u16() => {
            response.operations_applied
        }
        other => panic!("expected TxnCommitResp, got {other:?}"),
    }
}

async fn encode(client: &mut TcpStream, stream_id: u32, request: RequestBody) -> u128 {
    let (opcode, body) = round_trip(client, stream_id, request).await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("expected EncodeResp, got {other:?}"),
    }
}

/// Query one space's memory-text index through the public retriever without
/// opening or creating anything for it. Answers the hits and whether the
/// space has any index directory on disk after the read.
fn read_only_hits(
    shard_dir: &std::path::Path,
    namespace: brain_core::NamespaceId,
    space: brain_core::SpaceId,
    term: &str,
) -> (Vec<RankedItemId>, bool) {
    let shard = std::sync::Arc::new(
        brain_metadata::MetadataDb::open(brain_storage::ShardPaths::at(shard_dir).metadata_db())
            .expect("open shard metadata post-stop"),
    );
    let stores = brain_planner::executor::context::NamespaceStores::try_new(shard, shard_dir)
        .expect("reconcile shard catalog post-stop");
    let space_dir = stores
        .catalog()
        .resolve(namespace)
        .expect("namespace address")
        .space(space)
        .root()
        .to_path_buf();
    let dirs = support_harness::offline_lexical_dirs(stores, shard_dir.parent().unwrap());
    let retriever =
        TantivyLexicalRetriever::new(brain_ops::index::text_indexer::lexical_indexes(dirs));
    let hits = retriever
        .retrieve(
            namespace,
            &[space],
            &LexicalQuery {
                terms: vec![term.into()],
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve")
        .into_iter()
        .map(|r| r.id)
        .collect();
    (hits, space_dir.exists())
}

/// Register the test namespace on the shard before it boots, so the
/// authenticated caller's namespace exists.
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

/// Boot one shard and create the authenticated caller's space, so writes
/// have a space to land in.
async fn start_active_space(data_dir: &std::path::Path) -> (Server, TcpStream) {
    prepare_namespace(data_dir);
    let server = start_with_real_keystore(data_dir).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;
    let response = round_trip(
        &mut client,
        99,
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
    (server, client)
}

/// Open the memory-text index of `space`, the space `memory` was written to,
/// after the server has stopped and query through the public retriever.
fn retrieve_memory_hits(
    shard_dir: &std::path::Path,
    memory: brain_core::MemoryId,
    space: brain_core::SpaceId,
    term: &str,
) -> Vec<RankedItemId> {
    let namespace = memory.namespace();
    let shard = std::sync::Arc::new(
        brain_metadata::MetadataDb::open(brain_storage::ShardPaths::at(shard_dir).metadata_db())
            .expect("open shard metadata post-stop"),
    );
    let stores = brain_planner::executor::context::NamespaceStores::try_new(shard, shard_dir)
        .expect("reconcile shard catalog post-stop");
    let dirs = support_harness::offline_lexical_dirs(stores, shard_dir.parent().unwrap());
    let address = SpaceAddress::new(namespace, space);
    let startup =
        SpaceLexical::open(dirs.as_ref(), address).expect("open space lexical index post-stop");
    {
        assert!(
            matches!(startup.memory_status, IndexStatus::Ready),
            "memory_text must be Ready after server stop; got {:?}",
            startup.memory_status,
        );
    }
    drop(startup);
    let indexes = brain_ops::index::text_indexer::lexical_indexes(dirs);
    let retriever = TantivyLexicalRetriever::new(indexes);
    retriever
        .retrieve(
            namespace,
            &[space],
            &LexicalQuery {
                terms: vec![term.into()],
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve")
        .into_iter()
        .map(|r| r.id)
        .collect()
}

// ---------------------------------------------------------------------------
// Phase-exit lifecycle tests.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn encode_then_lexical_retrieve_returns_hit() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        encode_request("ticket ACME-1247 reproduces under heavy load"),
    )
    .await;
    assert_eq!(opcode, Opcode::EncodeResp.as_u16());
    let memory_id = match body {
        ResponseBody::Encode(r) => brain_core::MemoryId::from(r.memory_id),
        other => panic!("expected EncodeResp, got {other:?}"),
    };

    // Server::stop drops the per-shard channels; the drain task
    // sees Sender disconnected, commits the final batch, exits.
    let space = server.default_space;
    server.stop().await;

    let hits = retrieve_memory_hits(
        &data_dir.path().join("0"),
        memory_id,
        brain_core::SpaceId::from(space),
        "acme-1247",
    );
    assert_eq!(
        hits.len(),
        1,
        "ACME-1247 must surface after ENCODE; got {hits:?}"
    );
    match hits[0] {
        RankedItemId::Memory(id) => assert_eq!(id, memory_id),
        other => panic!("expected Memory id, got {other:?}"),
    }

    drop(data_dir);
}

#[tokio::test(flavor = "current_thread")]
async fn a_memory_acked_before_a_recall_is_found_by_its_exact_text() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;

    for index in 0..6 {
        let token = format!("LEX-{}", 10_000 + index);
        let stream = 101 + index * 4;
        let memory = encode(&mut client, stream, encode_request(&token)).await;
        let request = RecallRequest {
            scope: Default::default(),
            trace: false,
            cue_text: token.clone(),
            subject_name: String::new(),
            max_results: 10,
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
        };
        let (opcode, body) =
            round_trip(&mut client, stream + 2, RequestBody::Recall(request)).await;
        assert_eq!(opcode, Opcode::RecallResp.as_u16(), "{body:?}");
        let ResponseBody::Recall(recall) = body else {
            panic!("expected RECALL response: {body:?}");
        };
        assert!(
            recall.memories.iter().any(|hit| hit.memory_id == memory),
            "RECALL for {token} missed acknowledged memory {memory}",
        );
    }
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn forget_removes_memory_from_lexical_index() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;

    let (_, body) = round_trip(
        &mut client,
        1,
        encode_request("forgettable note about pineapples"),
    )
    .await;
    let memory_id_bytes = match body {
        ResponseBody::Encode(r) => r.memory_id,
        _ => unreachable!(),
    };

    let (opcode, body) = round_trip(
        &mut client,
        3,
        forget_request(memory_id_bytes, ForgetMode::Soft, None),
    )
    .await;
    assert!(
        matches!(&body, ResponseBody::Forget(r) if opcode == Opcode::ForgetResp.as_u16() && !r.was_already_forgotten),
        "FORGET must find the written memory: {body:?}",
    );

    let space = server.default_space;
    server.stop().await;

    let hits = retrieve_memory_hits(
        &data_dir.path().join("0"),
        brain_core::MemoryId::from_raw(memory_id_bytes),
        brain_core::SpaceId::from(space),
        "pineappl",
    );
    assert!(
        hits.is_empty(),
        "FORGET must remove the doc from memory_text; got {hits:?}",
    );

    drop(data_dir);
}

/// The live tantivy rebuild preserves already-indexed data and resumes
/// indexing new writes — the end-to-end invariant-#7 guarantee for a hot
/// lexical rebuild.
///
/// 1. ENCODE a memory (its rows land in authoritative redb at ack).
/// 2. Drive the shard's live rebuild (`ShardHandle::rebuild_index`) for a
///    tantivy target — quiesce indexers, rebuild both lexical indexes from
///    redb, reopen, swap the retriever, resume the indexers.
/// 3. ENCODE a second memory AFTER the rebuild — proves the resumed
///    indexer writes to the new index.
/// 4. Stop and read the on-disk index: both memories are present.
#[tokio::test(flavor = "current_thread")]
async fn live_tantivy_rebuild_preserves_data_and_resumes_indexing() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;

    // 1. Pre-rebuild ENCODE. WaitMode::Ack ⇒ committed to redb, which is
    //    what the rebuild reconstructs from.
    let (_, body) = round_trip(
        &mut client,
        1,
        encode_request("ticket ACME-1247 reproduces under load"),
    )
    .await;
    let mem1 = match body {
        ResponseBody::Encode(r) => brain_core::MemoryId::from(r.memory_id),
        other => panic!("expected EncodeResp, got {other:?}"),
    };

    // 2. Live rebuild of the lexical indexes on shard 0.
    server.handles[0]
        .rebuild_index(shard::RebuildTarget::TantivyMemory)
        .await
        .expect("live tantivy rebuild succeeds");

    // 3. Post-rebuild ENCODE — must be indexed by the resumed indexer.
    let (_, body2) = round_trip(
        &mut client,
        3,
        encode_request("followup SPROCKET-9 diagnostic run"),
    )
    .await;
    let mem2 = match body2 {
        ResponseBody::Encode(r) => brain_core::MemoryId::from(r.memory_id),
        other => panic!("expected EncodeResp, got {other:?}"),
    };

    // 4. Stop (flushes the resumed indexer) and read the on-disk index.
    let space = server.default_space;
    server.stop().await;

    let acme = retrieve_memory_hits(
        &data_dir.path().join("0"),
        mem1,
        brain_core::SpaceId::from(space),
        "acme-1247",
    );
    assert_eq!(
        acme,
        vec![RankedItemId::Memory(mem1)],
        "pre-rebuild memory survives the live rebuild (rebuilt from redb)",
    );
    let sprocket = retrieve_memory_hits(
        &data_dir.path().join("0"),
        mem2,
        brain_core::SpaceId::from(space),
        "sprocket-9",
    );
    assert_eq!(
        sprocket,
        vec![RankedItemId::Memory(mem2)],
        "post-rebuild memory indexed by the resumed indexer",
    );

    drop(data_dir);
}

/// A wire ENCODE on exact space storage is found by a keyword search of its
/// own space, and a search of another space neither finds it nor creates that
/// space's index directories.
#[tokio::test(flavor = "current_thread")]
async fn resident_encode_is_found_only_in_its_own_space() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;
    let memory = brain_core::MemoryId::from_raw(
        encode(
            &mut client,
            1,
            encode_request("quarterly ZEPHYR-77 forecast"),
        )
        .await,
    );
    let space = brain_core::SpaceId::from(server.default_space);
    server.stop().await;

    let shard_dir = data_dir.path().join("0");
    let (own, _) = read_only_hits(&shard_dir, memory.namespace(), space, "zephyr-77");
    assert_eq!(own, vec![RankedItemId::Memory(memory)]);

    let other = brain_core::SpaceId::from(*uuid::Uuid::now_v7().as_bytes());
    let (elsewhere, other_dir_exists) =
        read_only_hits(&shard_dir, memory.namespace(), other, "zephyr-77");
    assert!(
        elsewhere.is_empty(),
        "another space must not find it: {elsewhere:?}"
    );
    assert!(
        !other_dir_exists,
        "a search of an unwritten space must not create its directories",
    );
}

/// Memories a transaction commits are indexed; one the same transaction
/// encodes and then hard-forgets is not.
#[tokio::test(flavor = "current_thread")]
async fn transaction_committed_memories_are_indexed() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;
    let txn_id = begin(&mut client, 1).await;
    let kept = brain_core::MemoryId::from_raw(
        encode(
            &mut client,
            3,
            encode_request_in("committed GALLEON-5 manifest", Some(txn_id)),
        )
        .await,
    );
    let dropped = encode(
        &mut client,
        5,
        encode_request_in("discarded KESTREL-8 draft", Some(txn_id)),
    )
    .await;
    let (opcode, body) = round_trip(
        &mut client,
        7,
        forget_request(dropped, ForgetMode::Hard, Some(txn_id)),
    )
    .await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16(), "{body:?}");
    assert_eq!(commit(&mut client, 9, txn_id).await, 3);
    let space = brain_core::SpaceId::from(server.default_space);
    server.stop().await;

    let shard_dir = data_dir.path().join("0");
    let hits = retrieve_memory_hits(&shard_dir, kept, space, "galleon-5");
    assert_eq!(hits, vec![RankedItemId::Memory(kept)]);
    let (gone, _) = read_only_hits(&shard_dir, kept.namespace(), space, "kestrel-8");
    assert!(
        gone.is_empty(),
        "a forgotten memory must not be found: {gone:?}"
    );
}
