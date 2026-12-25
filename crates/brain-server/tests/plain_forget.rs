//! FORGET, LINK and UNLINK outside a transaction on a created space commit
//! in that space's exact generation: what they report is what RECALL,
//! MEMORY_INSPECT and the keyword index then see, across a restart too.
//!
//! Linux-only because the shard runtime uses Glommio.

#![cfg(target_os = "linux")]

use brain_index::{
    LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItemId,
    TantivyLexicalRetriever,
};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EdgeKindWire, EncodeRequest, ForgetMode, ForgetRequest, LinkRequest, RequestBody,
    SpaceCreateRequest, UnlinkRequest,
};
use brain_protocol::envelope::response::{ForgetResponse, ResponseBody};
use brain_protocol::ops::memory::RecallRequest;
use brain_protocol::shared::enums::ErrorCodeWire;
use brain_protocol::{Frame, MemoryInspectRequest};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_derived;
mod support_harness;

use support_harness::{
    start_with_real_keystore, start_with_real_keystore_from_config, stub_dispatcher, Server,
};
use tempfile::TempDir;

const FLAG_EOS: u8 = 1 << 7;

async fn read_one_frame(stream: &mut TcpStream) -> Frame {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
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

async fn connect(server: &Server, token: &[u8]) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    let hello = HelloPayload {
        client_id: "plain-forget".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    };
    let hello = RequestBody::Hello(hello).encode();
    send_frame(
        &mut client,
        Frame::new(Opcode::Hello.as_u16(), FLAG_EOS, 0, hello),
    )
    .await;
    assert_eq!(
        read_one_frame(&mut client).await.header.opcode_u16(),
        Opcode::Welcome.as_u16()
    );
    let auth = RequestBody::Auth(AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token.to_vec()),
    })
    .encode();
    send_frame(
        &mut client,
        Frame::new(Opcode::Auth.as_u16(), FLAG_EOS, 0, auth),
    )
    .await;
    assert_eq!(
        read_one_frame(&mut client).await.header.opcode_u16(),
        Opcode::AuthOk.as_u16()
    );
    client
}

async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    round_trip_keyed(client, stream_id, req, None).await
}

async fn round_trip_keyed(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
    key: Option<[u8; 16]>,
) -> (u16, ResponseBody) {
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

fn request_id() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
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

async fn create_space(client: &mut TcpStream) {
    let response = round_trip(
        client,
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
}

/// Boot one shard and create the default caller's space.
async fn start_active_space(data_dir: &std::path::Path) -> (Server, TcpStream) {
    prepare_namespace(data_dir);
    let server = start_with_real_keystore(data_dir).await;
    let mut client = connect(&server, &server.token.clone()).await;
    create_space(&mut client).await;
    (server, client)
}

/// [`start_active_space`] on a shard that derives no `SimilarTo` or
/// `FollowedBy` edge, so every memory edge in the space is one a caller
/// linked.
async fn start_active_space_with_caller_edges_only(
    data_dir: &std::path::Path,
) -> (Server, TcpStream) {
    prepare_namespace(data_dir);
    let server = start_with_real_keystore_from_config(data_dir, stub_dispatcher(), |cfg| {
        cfg.workers.auto_edge.enabled = false;
        cfg.workers.temporal_edge.enabled = false;
    })
    .await;
    let mut client = connect(&server, &server.token.clone()).await;
    create_space(&mut client).await;
    (server, client)
}

async fn encode(client: &mut TcpStream, stream_id: u32, text: &str) -> u128 {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }),
    )
    .await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("expected EncodeResp, got {other:?}"),
    }
}

fn forget_request(memory_id: u128, mode: ForgetMode) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id,
        mode,
        txn_id: None,
        act_as: None,
    })
}

async fn forget(client: &mut TcpStream, stream_id: u32, memory_id: u128) -> ForgetResponse {
    forget_with(client, stream_id, memory_id, request_id()).await
}

async fn forget_with(
    client: &mut TcpStream,
    stream_id: u32,
    memory_id: u128,
    request_id: [u8; 16],
) -> ForgetResponse {
    let (opcode, body) = round_trip_keyed(
        client,
        stream_id,
        forget_request(memory_id, ForgetMode::Soft),
        Some(request_id),
    )
    .await;
    match body {
        ResponseBody::Forget(r) if opcode == Opcode::ForgetResp.as_u16() => r,
        other => panic!("expected ForgetResp, got {other:?}"),
    }
}

fn error_code(response: (u16, ResponseBody)) -> u16 {
    let (opcode, body) = response;
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("expected an error, got {body:?}");
    };
    error.code as u16
}

async fn recall(client: &mut TcpStream, stream_id: u32, cue: &str) -> Vec<u128> {
    let request = RecallRequest {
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
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Recall(request)).await;
    assert_eq!(opcode, Opcode::RecallResp.as_u16(), "{body:?}");
    let ResponseBody::Recall(result) = body else {
        panic!("expected RECALL response")
    };
    result.memories.iter().map(|m| m.memory_id).collect()
}

async fn inspect_found(client: &mut TcpStream, stream_id: u32, memory_id: u128) -> bool {
    let (_, body) = round_trip(
        client,
        stream_id,
        RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            trace: false,
            memory_id,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    matches!(body, ResponseBody::MemoryInspect(_))
}

/// Keyword hits of `term` in `space`'s memory-text index, read after stop.
fn keyword_hits(
    shard_dir: &std::path::Path,
    namespace: brain_core::NamespaceId,
    space: brain_core::SpaceId,
    term: &str,
) -> Vec<RankedItemId> {
    let shard = std::sync::Arc::new(
        brain_metadata::MetadataDb::open(brain_storage::ShardPaths::at(shard_dir).metadata_db())
            .expect("open shard metadata post-stop"),
    );
    let stores = brain_planner::executor::context::NamespaceStores::try_new(shard, shard_dir)
        .expect("reconcile shard catalog post-stop");
    let dirs = support_harness::offline_lexical_dirs(stores, shard_dir.parent().unwrap());
    TantivyLexicalRetriever::new(brain_ops::index::text_indexer::lexical_indexes(dirs))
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

#[tokio::test(flavor = "current_thread")]
async fn plain_forget_removes_the_memory_from_recall_inspect_and_keywords() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;
    let forgotten = encode(&mut client, 1, "pineapple ZEBRA-11 shipment").await;
    let kept = encode(&mut client, 3, "walrus ZEBRA-11 inventory").await;
    let before = recall(&mut client, 5, "zebra-11").await;
    assert!(
        before.contains(&forgotten) && before.contains(&kept),
        "{before:?}"
    );

    let response = forget(&mut client, 7, forgotten).await;
    assert!(!response.was_already_forgotten, "{response:?}");
    assert_eq!(response.memory_id, forgotten);

    let after = recall(&mut client, 9, "zebra-11").await;
    assert!(
        !after.contains(&forgotten),
        "RECALL still returns it: {after:?}"
    );
    assert!(after.contains(&kept), "{after:?}");
    assert!(!inspect_found(&mut client, 11, forgotten).await);
    assert!(inspect_found(&mut client, 13, kept).await);

    let space = brain_core::SpaceId::from(server.default_space);
    server.stop().await;
    let namespace = brain_core::MemoryId::from_raw(forgotten).namespace();
    let hits = keyword_hits(&data_dir.path().join("0"), namespace, space, "pineappl");
    assert!(hits.is_empty(), "keyword index still holds it: {hits:?}");
    let hits = keyword_hits(&data_dir.path().join("0"), namespace, space, "walrus");
    assert_eq!(
        hits,
        vec![RankedItemId::Memory(brain_core::MemoryId::from_raw(kept))]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn repeated_forget_is_already_forgotten_and_a_retry_replays() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;
    let memory = encode(&mut client, 1, "repeatable note").await;
    let other = encode(&mut client, 3, "another note").await;
    let first_request = request_id();

    let first = forget_with(&mut client, 5, memory, first_request).await;
    assert!(!first.was_already_forgotten);
    let retry = round_trip_keyed(
        &mut client,
        7,
        forget_request(memory, ForgetMode::Soft),
        Some(first_request),
    )
    .await;
    assert_eq!(error_code(retry), ErrorCodeWire::IdempotencyConflict as u16);
    let again = forget(&mut client, 9, memory).await;
    assert!(again.was_already_forgotten, "{again:?}");
    assert_eq!(again.edges_removed, 0);

    let reused = round_trip_keyed(
        &mut client,
        11,
        forget_request(other, ForgetMode::Soft),
        Some(first_request),
    )
    .await;
    assert_eq!(
        error_code(reused),
        ErrorCodeWire::IdempotencyConflict as u16
    );
    assert!(
        inspect_found(&mut client, 13, other).await,
        "a conflict changes nothing"
    );

    let later = forget(&mut client, 15, other).await;
    assert!(!later.was_already_forgotten);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn forget_of_an_unknown_or_foreign_memory_is_not_found() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;
    let own = encode(&mut client, 1, "own CORAL-3 note").await;

    let other_space = request_id();
    let other_token = server.mint("test", other_space, brain_metadata::api_keys::bits::FULL);
    let mut other = connect(&server, &other_token).await;
    create_space(&mut other).await;
    let foreign = encode(&mut other, 1, "foreign CORAL-3 note").await;

    let unknown = brain_core::MemoryId::from_raw(own);
    let unknown = brain_core::MemoryId::pack(unknown.namespace().raw(), 4_000_000, 1).raw();
    for (stream, memory) in [(3, unknown), (5, foreign)] {
        let response = round_trip(
            &mut client,
            stream,
            forget_request(memory, ForgetMode::Hard),
        )
        .await;
        assert_eq!(error_code(response), ErrorCodeWire::MemoryNotFound as u16);
    }
    assert!(recall(&mut other, 7, "coral-3").await.contains(&foreign));
    assert!(recall(&mut client, 9, "coral-3").await.contains(&own));
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn plain_forget_survives_a_restart() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;
    let forgotten = encode(&mut client, 1, "durable OTTER-4 forget").await;
    let kept = encode(&mut client, 3, "durable OTTER-4 keep").await;
    assert!(
        !forget(&mut client, 5, forgotten)
            .await
            .was_already_forgotten
    );
    let space = server.default_space;
    drop(client);
    server.stop().await;

    let server = start_with_real_keystore(data_dir.path()).await;
    let token = server.mint("test", space, brain_metadata::api_keys::bits::FULL);
    let mut client = connect(&server, &token).await;
    let found = recall(&mut client, 1, "otter-4").await;
    assert!(!found.contains(&forgotten), "{found:?}");
    assert!(found.contains(&kept), "{found:?}");
    assert!(!inspect_found(&mut client, 3, forgotten).await);
    assert!(
        forget(&mut client, 5, forgotten)
            .await
            .was_already_forgotten
    );
    server.stop().await;
}

fn link_request(source: u128, target: u128) -> RequestBody {
    RequestBody::Link(LinkRequest {
        source,
        target,
        kind: EdgeKindWire::Supports,
        weight: 0.5,
        txn_id: None,
        act_as: None,
    })
}

fn unlink_request(source: u128, target: u128) -> RequestBody {
    RequestBody::Unlink(UnlinkRequest {
        source,
        target,
        kind: EdgeKindWire::Supports,
        txn_id: None,
        act_as: None,
    })
}

#[tokio::test(flavor = "current_thread")]
async fn plain_link_and_unlink_commit_in_the_space() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space_with_caller_edges_only(data_dir.path()).await;
    let source = encode(&mut client, 1, "link source").await;
    let target = encode(&mut client, 3, "link target").await;

    let linked = |response: (u16, ResponseBody)| match response.1 {
        ResponseBody::Link(r) => r.already_existed,
        other => panic!("expected LinkResp, got {other:?}"),
    };
    let removed = |response: (u16, ResponseBody)| match response.1 {
        ResponseBody::Unlink(r) => r.removed,
        other => panic!("expected UnlinkResp, got {other:?}"),
    };
    assert!(!linked(
        round_trip(&mut client, 5, link_request(source, target)).await
    ));
    assert!(linked(
        round_trip(&mut client, 7, link_request(source, target)).await
    ));
    assert!(removed(
        round_trip(&mut client, 9, unlink_request(source, target)).await
    ));
    assert!(!removed(
        round_trip(&mut client, 11, unlink_request(source, target)).await
    ));

    let unknown = brain_core::MemoryId::from_raw(source);
    let unknown = brain_core::MemoryId::pack(unknown.namespace().raw(), 4_000_000, 1).raw();
    let response = round_trip(&mut client, 13, link_request(source, unknown)).await;
    assert_eq!(error_code(response), ErrorCodeWire::MemoryNotFound as u16);

    // FORGET counts the live edge it hides.
    assert!(!linked(
        round_trip(&mut client, 15, link_request(source, target)).await
    ));
    let response = forget(&mut client, 17, source).await;
    assert_eq!(response.edges_removed, 1, "{response:?}");
    server.stop().await;
}

fn removed_flag(response: (u16, ResponseBody)) -> bool {
    match response.1 {
        ResponseBody::Unlink(r) => r.removed,
        other => panic!("expected UnlinkResp, got {other:?}"),
    }
}

fn already_existed_flag(response: (u16, ResponseBody)) -> bool {
    match response.1 {
        ResponseBody::Link(r) => r.already_existed,
        other => panic!("expected LinkResp, got {other:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn unlink_noop_retry_does_not_delete_a_later_edge() {
    let data_dir = TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;
    let source = encode(&mut client, 1, "noop unlink source").await;
    let target = encode(&mut client, 3, "noop unlink target").await;
    let first = request_id();

    assert!(!removed_flag(
        round_trip_keyed(&mut client, 5, unlink_request(source, target), Some(first)).await
    ));
    assert!(!already_existed_flag(
        round_trip(&mut client, 7, link_request(source, target)).await
    ));
    let retry = round_trip_keyed(&mut client, 9, unlink_request(source, target), Some(first)).await;
    assert_eq!(error_code(retry), ErrorCodeWire::IdempotencyConflict as u16);
    assert!(
        already_existed_flag(round_trip(&mut client, 11, link_request(source, target)).await),
        "the later edge survives the retry"
    );

    let other_target = encode(&mut client, 13, "noop unlink other target").await;
    let response = round_trip_keyed(
        &mut client,
        15,
        unlink_request(source, other_target),
        Some(first),
    )
    .await;
    assert_eq!(
        error_code(response),
        ErrorCodeWire::IdempotencyConflict as u16
    );

    let space = server.default_space;
    drop(client);
    server.stop().await;

    let server = start_with_real_keystore(data_dir.path()).await;
    let token = server.mint("test", space, brain_metadata::api_keys::bits::FULL);
    let mut client = connect(&server, &token).await;
    assert_eq!(
        error_code(
            round_trip_keyed(&mut client, 1, unlink_request(source, target), Some(first)).await
        ),
        ErrorCodeWire::IdempotencyConflict as u16,
        "the completed key survives a restart"
    );
    assert!(
        already_existed_flag(round_trip(&mut client, 3, link_request(source, target)).await),
        "the later edge survives the restarted retry"
    );
    let response = round_trip_keyed(
        &mut client,
        5,
        unlink_request(source, other_target),
        Some(first),
    )
    .await;
    assert_eq!(
        error_code(response),
        ErrorCodeWire::IdempotencyConflict as u16
    );
    server.stop().await;
}

#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_CHILD_DATA_ENV: &str = "BRAIN_PLAIN_FORGET_CRASH_DATA";
#[cfg(feature = "wal-crash-test-hooks")]
const CRASH_CHILD_SPACE: [u8; 16] = [0xA7; 16];

/// Run only by `plain_forget_synced_before_apply_replays_after_crash`: forgets
/// the memory the parent named and stops at the barrier after the WAL sync,
/// before the generation applies it. The parent kills the process there.
#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plain_forget_crash_child() {
    let Some(data_dir) = std::env::var_os(CRASH_CHILD_DATA_ENV) else {
        return;
    };
    let data_dir = std::path::PathBuf::from(data_dir);
    let memory: u128 = std::env::var("BRAIN_PLAIN_FORGET_CRASH_MEMORY")
        .expect("memory to forget")
        .parse()
        .expect("memory id");
    let marker = data_dir.join("post-sync.marker");
    let server =
        support_harness::start_with_real_keystore_paused_after_sync(&data_dir, &marker).await;
    let token = server.mint(
        "test",
        CRASH_CHILD_SPACE,
        brain_metadata::api_keys::bits::FULL,
    );
    let mut client = connect(&server, &token).await;
    let _ = round_trip(&mut client, 1, forget_request(memory, ForgetMode::Hard)).await;
    panic!("the post-sync barrier must keep the FORGET pending");
}

/// A FORGET whose WAL record was synced but never applied to the generation
/// is applied by recovery: after the crash the memory is gone.
#[cfg(feature = "wal-crash-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plain_forget_synced_before_apply_replays_after_crash() {
    struct KillOnDrop(std::process::Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let data_dir = TempDir::new().expect("tmp");
    prepare_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await;
    let token = server.mint(
        "test",
        CRASH_CHILD_SPACE,
        brain_metadata::api_keys::bits::FULL,
    );
    let mut client = connect(&server, &token).await;
    create_space(&mut client).await;
    let forgotten = encode(&mut client, 1, "crash HERON-6 forget").await;
    let kept = encode(&mut client, 3, "crash HERON-6 keep").await;
    drop(client);
    // No follow-up work of the two ENCODEs is left, so the child's first
    // synced space write is its FORGET.
    let scratch = TempDir::new().expect("scratch for store copies");
    support_derived::wait_encode_follow_ups_settled(
        data_dir.path(),
        "test",
        &[CRASH_CHILD_SPACE],
        scratch.path(),
    )
    .await;
    server.stop().await;

    let marker = data_dir.path().join("post-sync.marker");
    let mut child = KillOnDrop(
        std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", "plain_forget_crash_child", "--nocapture"])
            .env(CRASH_CHILD_DATA_ENV, data_dir.path())
            .env("BRAIN_PLAIN_FORGET_CRASH_MEMORY", forgotten.to_string())
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("start crash child"),
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(45);
    while !marker.exists() {
        assert!(
            child.0.try_wait().expect("poll crash child").is_none(),
            "crash child exited before the WAL sync barrier"
        );
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for the WAL sync barrier"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    child.0.kill().expect("kill crash child at the barrier");
    child.0.wait().expect("reap crash child");
    drop(child);
    assert_eq!(
        support_derived::held_record_kind(data_dir.path(), &marker),
        brain_storage::wal::WalRecordKind::SpaceTransaction,
        "the record synced and never applied is the child's FORGET"
    );

    let server = start_with_real_keystore(data_dir.path()).await;
    let token = server.mint(
        "test",
        CRASH_CHILD_SPACE,
        brain_metadata::api_keys::bits::FULL,
    );
    let mut client = connect(&server, &token).await;
    let found = recall(&mut client, 1, "heron-6").await;
    assert!(!found.contains(&forgotten), "{found:?}");
    assert!(found.contains(&kept), "{found:?}");
    assert!(!inspect_found(&mut client, 3, forgotten).await);
    assert!(
        forget(&mut client, 5, forgotten)
            .await
            .was_already_forgotten
    );
    server.stop().await;
}
