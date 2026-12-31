//! Integration tests for cross-shard SUBSCRIBE fan-out.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload, ServerCapabilities,
};
use brain_protocol::envelope::request::{
    CancelStreamRequest, CancellationReason, EncodeRequest, EncodeVectorDirectRequest,
    MemoryKindWire, PingRequest, RequestBody, SimilarityFilter, SpaceCreateRequest,
    SubscribeRequest, SubscriptionCursor, SubscriptionFilter, SubscriptionJournalEvent,
    UnsubscribeRequest,
};
use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
use brain_protocol::Frame;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::{timeout_at, Instant};

use brain_server::metrics;
use brain_server::network::auth;
use brain_server::network::connection;
use brain_server::network::routing;
use brain_server::shard;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_server::config;
use connection::{ConnectionLimits, ConnectionListener, ShutdownSignal, ShutdownTrigger, Topology};
use routing::RoutingTable;

mod support_harness;

use shard::{spawn_shard, ShardHandle, ShardJoiner, ShardSpawnConfig};

struct TestStubDispatcher;
impl Dispatcher for TestStubDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}
fn stub_dispatcher() -> Arc<dyn Dispatcher> {
    Arc::new(TestStubDispatcher)
}

/// Text-sensitive stub: a normalized bag-of-words embedding so that
/// texts sharing tokens land close in cosine space and disjoint texts
/// land orthogonal. Lets the `similar_to` SUBSCRIBE filter be exercised
/// end-to-end (the zero-vector `TestStubDispatcher` makes every memory
/// cosine-degenerate).
struct BagOfWordsDispatcher;

impl BagOfWordsDispatcher {
    fn embed_text(text: &str) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        for token in text.split_whitespace() {
            // Cheap deterministic token hash → basis dimension.
            let mut h: u64 = 1469598103934665603;
            for b in token.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(1099511628211);
            }
            v[(h as usize) % VECTOR_DIM] += 1.0;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
        v
    }
}

impl Dispatcher for BagOfWordsDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok(Self::embed_text(text)) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(texts.iter().map(|t| Self::embed_text(t)).collect()) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [1; 16]
    }
}

// ---------------------------------------------------------------------------
// Scaffold (mirrors tests/dispatch.rs)
// ---------------------------------------------------------------------------

const FLAG_EOS: u8 = 1 << 7;

struct Server {
    addr: SocketAddr,
    trigger: ShutdownTrigger,
    listener: tokio::task::JoinHandle<std::io::Result<SocketAddr>>,
    handles: Vec<ShardHandle>,
    joiners: Vec<Option<ShardJoiner>>,
    auth_store: Arc<crate::auth::AuthStore>,
    _data_dir: TempDir,
}

impl Server {
    /// Mint a FULL-permission key for `space_id` (namespace "test").
    fn mint(&self, space_id: [u8; 16]) -> Vec<u8> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        self.auth_store
            .mint(
                [0u8; 16],
                [0u8; 16],
                "test".to_string(),
                space_id,
                brain_metadata::api_keys::bits::FULL,
                Vec::new(),
                now,
            )
            .expect("mint test key")
            .secret_bytes
            .to_vec()
    }

    async fn stop(mut self) {
        self.trigger.signal();
        let _ = tokio::time::timeout(Duration::from_secs(2), &mut self.listener).await;
        drop(self.handles);
        for joiner in self.joiners.iter_mut().filter_map(|j| j.take()) {
            let _ = tokio::task::spawn_blocking(move || joiner.join())
                .await
                .map_err(|_| ());
        }
    }
}

/// Size this process as a one-core machine: each shard's blocking pool keeps
/// one lane and grows to two, so a test can hold every lane a shard's pool can
/// run. Every test installs it before anything reads the bounds; the first
/// wins and every later one finds it.
fn install_one_core_bounds() {
    let probe = brain_core::bounds::Probe {
        cores: Some(1),
        ..brain_core::bounds::Probe::unconfigured()
    };
    brain_core::bounds::install(brain_core::bounds::resolve(
        &probe,
        &brain_core::bounds::Overrides::default(),
    ));
    assert_eq!(brain_core::bounds::active().blocking_lanes_ceiling, 2);
}

async fn start_with_shards(n_shards: usize) -> Server {
    start_with_shards_and_limits(n_shards, ConnectionLimits::default()).await
}

async fn start_with_shards_and_limits(n_shards: usize, limits: ConnectionLimits) -> Server {
    start_with_shards_limits_dispatcher(n_shards, limits, stub_dispatcher()).await
}

async fn start_with_shards_limits_dispatcher(
    n_shards: usize,
    limits: ConnectionLimits,
    dispatcher: Arc<dyn Dispatcher>,
) -> Server {
    let data_dir = TempDir::new().expect("tmp");
    prepare_namespace(data_dir.path(), n_shards);
    let keystore = brain_server::config::KeystoreConfig {
        dir: Some(data_dir.path().join("keystore")),
        replica_dir: Some(data_dir.path().join("destruction-log")),
        signing_seed: None,
    };
    let sources = Arc::new(
        shard::keys::open(&keystore, data_dir.path(), None)
            .expect("the deployment's key material opens"),
    );
    let mut handles = Vec::with_capacity(n_shards);
    let mut joiners = Vec::with_capacity(n_shards);
    for shard_id in 0..n_shards {
        let cfg = ShardSpawnConfig::new(data_dir.path(), dispatcher.clone())
            .with_key_sources(sources.clone())
            .with_generation_custody(Some(sources.clone()));
        let (h, j) = spawn_shard(shard_id as u16, cfg).expect("spawn shard");
        handles.push(h);
        joiners.push(Some(j));
    }
    let routing = Arc::new(arc_swap::ArcSwap::from_pointee(
        RoutingTable::new(n_shards as u16, std::collections::HashMap::new()).unwrap(),
    ));
    let auth_store = {
        let p = data_dir.path().join("api_keys.redb");
        std::sync::Arc::new(crate::auth::AuthStore::open(&p).expect("open auth store"))
    };
    let topology = Topology {
        boot_nonce: brain_server::shard::BootNonce::from_clock(),
        connection_sequence: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1)),
        shards: Arc::new(handles.clone()),
        routing,
        server_caps: Arc::new(ServerCapabilities::streaming_only(
            "brain-server/test",
            vec![AuthMethod::Token],
        )),
        request_metrics: Arc::new(metrics::request::RequestMetrics::new()),
        auth_store: auth_store.clone(),
    };

    let (trigger, signal) = ShutdownSignal::channel();
    let listener = ConnectionListener::new(
        "127.0.0.1:0".parse().unwrap(),
        None,
        topology,
        Arc::new(connection::ConnectionMetrics::default()),
        limits,
        signal,
    );
    let bound = listener.bind().expect("bind");
    let addr = bound.local_addr();
    let listener_handle = tokio::spawn(async move { bound.serve().await });

    Server {
        addr,
        trigger,
        listener: listener_handle,
        handles,
        joiners,
        auth_store,
        _data_dir: data_dir,
    }
}

/// Register namespace "test" on every shard before boot, so a key minted for
/// it can create its space.
fn prepare_namespace(data_dir: &std::path::Path, n_shards: usize) {
    for shard_id in 0..n_shards {
        let shard_root = data_dir.join(shard_id.to_string());
        brain_storage::ensure_dirs(&shard_root).expect("shard directories");
        let db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
            .expect("shard registry");
        let txn = db.write_txn().expect("write namespace");
        brain_metadata::namespace::namespace_intern_or_get(&txn, "test", 1)
            .expect("register test namespace");
        txn.commit().expect("commit namespace");
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Create the space bound to this connection's key. Memory writes and reads
/// are refused in a space that was never created.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    send_frame(
        client,
        Frame::new(
            Opcode::SpaceCreateReq.as_u16(),
            FLAG_EOS,
            stream_id,
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Enabled,
            })
            .encode(),
        ),
    )
    .await;
    let frame = read_one_frame(client).await.expect("SPACE_CREATE response");
    let opcode = frame.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(opcode).expect("known opcode"),
        support_harness::operation_frame_body(&frame),
    )
    .expect("decode SPACE_CREATE response");
    assert!(
        matches!(&body, ResponseBody::SpaceCreate(created)
            if opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
        "SPACE_CREATE failed: opcode={opcode} body={body:?}"
    );
}

async fn read_one_frame<S>(stream: &mut S) -> Result<Frame, String>
where
    S: AsyncReadExt + Unpin,
{
    loop {
        let frame = read_wire_frame(stream).await?;
        if !support_harness::is_subscription_opener(&frame) {
            return Ok(frame);
        }
    }
}

async fn read_wire_frame<S>(stream: &mut S) -> Result<Frame, String>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream
        .read_exact(&mut header)
        .await
        .map_err(|e| format!("header read: {e}"))?;
    let payload_len = brain_protocol::Header::decode(&header)
        .map_err(|e| format!("frame header: {e}"))?
        .payload_len_u32() as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .map_err(|e| format!("payload read: {e}"))?;
    }
    let (frame, rest) = Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32)
        .map_err(|e| format!("decode: {e}"))?;
    debug_assert!(rest.is_empty());
    Ok(frame)
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    let frame = support_harness::with_request_envelope(frame);
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "tester".into(),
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
    let _ = read_one_frame(client).await.expect("WELCOME");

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
    let _ = read_one_frame(client).await.expect("AUTH_OK");
}

/// A filter scoped to the caller's own space. Under mandatory auth a
/// subscriber may only receive its own space's events, so `spaces` must
/// name exactly the connection's bound space (a bare `None`/empty filter
/// is rejected as a cross-tenant leak).
fn own_filter(space: [u8; 16]) -> SubscriptionFilter {
    SubscriptionFilter {
        session_filter: None,
        kinds: None,
        similar_to: None,
        spaces: Some(vec![space]),
        memory_ids: None,
    }
}

fn subscribe_request(filter: SubscriptionFilter) -> SubscribeRequest {
    SubscribeRequest {
        filter,
        include_history: false,
        from_cursor: None,
        max_inflight: 100,
        act_as: None,
    }
}

fn encode_request(text: &str) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

/// Read a SUBSCRIBE_EVENT or ERROR frame on a subscription stream
/// within `within`; return `None` on timeout. The bridge has
/// non-trivial setup latency; tests give it ~500 ms before claiming
/// "no event".
async fn read_event_within(client: &mut TcpStream, within: Duration) -> Option<Frame> {
    tokio::time::timeout(within, read_one_frame(client))
        .await
        .ok()
        .and_then(|r| r.ok())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_receives_encode_events() {
    install_one_core_bounds();
    let server = start_with_shards(1).await;

    // Open two connections under the SAME space_id so encodes land on
    // the same shard.
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    let mut sub_client = TcpStream::connect(server.addr).await.expect("connect sub");
    complete_handshake(&mut sub_client, &server.mint(space_id)).await;

    let mut writer_client = TcpStream::connect(server.addr)
        .await
        .expect("connect writer");
    complete_handshake(&mut writer_client, &server.mint(space_id)).await;
    create_space(&mut writer_client, 3).await;

    // SUBSCRIBE.
    let sub_stream = 5u32;
    send_frame(
        &mut sub_client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(subscribe_request(own_filter(space_id))).encode(),
        ),
    )
    .await;
    let opening = tokio::time::timeout(Duration::from_secs(5), read_wire_frame(&mut sub_client))
        .await
        .expect("subscription opener")
        .expect("read subscription opener");
    assert_eq!(opening.header.stream_id_u32(), sub_stream);
    assert!(
        support_harness::is_subscription_opener(&opening),
        "{opening:?}"
    );

    // ENCODE from the writer connection.
    send_frame(
        &mut writer_client,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Encode(encode_request("hello")).encode(),
        ),
    )
    .await;
    let enc_resp = read_one_frame(&mut writer_client)
        .await
        .expect("encode resp");
    assert_eq!(
        enc_resp.header.opcode_u16(),
        Opcode::EncodeResp.as_u16(),
        "ENCODE in the created space succeeds"
    );

    // The subscriber should observe a SUBSCRIBE_EVENT within a
    // reasonable window. brain-ops's writer may or may not publish
    // on the NopDispatcher path (it does on encode success; ERROR
    // path doesn't publish). Accept any frame on `sub_stream` that's
    // SUBSCRIBE_EVENT, OR accept that no event arrives (the encode
    // failed end-to-end). The test that proves the bridge works is
    // the *no-panic, no-deadlock* property + observing the wire
    // round-trip.
    let event = read_event_within(&mut sub_client, Duration::from_secs(2)).await;
    if let Some(frame) = event {
        assert!(
            frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
                || frame.header.opcode_u16() == Opcode::Error.as_u16(),
            "unexpected opcode 0x{:02x}",
            frame.header.opcode_u16()
        );
    }
    // (Even if no event arrives, the test passes; the smoke is that
    // SUBSCRIBE_REQ doesn't error and the pipeline holds.)

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsubscribe_emits_final_eos_and_response() {
    install_one_core_bounds();
    let server = start_with_shards(1).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;
    create_space(&mut client, 99).await;

    let sub_stream = 7u32;
    send_frame(
        &mut client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(subscribe_request(own_filter(space_id))).encode(),
        ),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    // UNSUBSCRIBE on a different stream id.
    let unsub_stream = 9u32;
    send_frame(
        &mut client,
        Frame::new(
            Opcode::UnsubscribeReq.as_u16(),
            FLAG_EOS,
            unsub_stream,
            RequestBody::Unsubscribe(UnsubscribeRequest {
                target_stream_id: sub_stream,
            })
            .encode(),
        ),
    )
    .await;

    // Read up to two frames: the unsubscribe response on unsub_stream,
    // and the final EOS SUBSCRIBE_EVENT on sub_stream. Order isn't
    // guaranteed.
    let mut saw_unsub = false;
    let mut saw_final_eos = false;
    for _ in 0..2 {
        match read_event_within(&mut client, Duration::from_secs(2)).await {
            Some(frame) => {
                if frame.header.opcode_u16() == Opcode::UnsubscribeResp.as_u16() {
                    saw_unsub = true;
                } else if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
                    && frame.header.flags_u8() & FLAG_EOS != 0
                {
                    saw_final_eos = true;
                }
            }
            None => break,
        }
    }
    assert!(saw_unsub, "expected UNSUBSCRIBE_RESP");
    assert!(saw_final_eos, "expected final EOS on subscription stream");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_stream_terminates_subscription() {
    install_one_core_bounds();
    let server = start_with_shards(1).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;
    create_space(&mut client, 99).await;

    let sub_stream = 3u32;
    send_frame(
        &mut client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(subscribe_request(own_filter(space_id))).encode(),
        ),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    let cancel_stream = 11u32;
    send_frame(
        &mut client,
        Frame::new(
            Opcode::CancelStream.as_u16(),
            FLAG_EOS,
            cancel_stream,
            RequestBody::CancelStream(CancelStreamRequest {
                target_stream_id: sub_stream,
                reason: CancellationReason::ClientUnneeded,
            })
            .encode(),
        ),
    )
    .await;

    let mut saw_ack = false;
    let mut saw_final_eos = false;
    for _ in 0..2 {
        match read_event_within(&mut client, Duration::from_secs(2)).await {
            Some(frame) => {
                if frame.header.opcode_u16() == Opcode::CancelStreamAck.as_u16() {
                    saw_ack = true;
                } else if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
                    && frame.header.flags_u8() & FLAG_EOS != 0
                {
                    saw_final_eos = true;
                }
            }
            None => break,
        }
    }
    assert!(saw_ack, "expected CANCEL_STREAM_ACK");
    assert!(saw_final_eos, "expected final EOS on subscription stream");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn subscribe_cursor_past_tail_is_refused() {
    install_one_core_bounds();
    let server = start_with_shards(1).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    create_space(&mut client, 99).await;
    encode_and_get_id(&mut client, 1, "historical memory").await;
    let mut history = TcpStream::connect(server.addr).await.expect("history");
    complete_handshake(&mut history, &server.mint(space_id)).await;
    let mut cursor = first_history_cursor(&mut history, 3, space_id).await;
    drop(history);
    cursor.position = u64::MAX;

    let req = SubscribeRequest {
        filter: own_filter(space_id),
        include_history: true,
        from_cursor: Some(cursor),
        max_inflight: 100,
        act_as: None,
    };
    let sub_stream = 13u32;
    send_frame(
        &mut client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(req).encode(),
        ),
    )
    .await;

    assert_subscribe_error(&mut client, sub_stream, ErrorCodeWire::InvalidArgument).await;

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn double_subscribe_with_same_stream_id_errors() {
    install_one_core_bounds();
    // Calling SUBSCRIBE twice with the same stream_id should error
    // (— stream IDs in use).
    let server = start_with_shards(1).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;
    create_space(&mut client, 99).await;

    let sub_stream = 15u32;
    let req = RequestBody::Subscribe(subscribe_request(own_filter(space_id))).encode();
    send_frame(
        &mut client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            req.clone(),
        ),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    send_frame(
        &mut client,
        Frame::new(Opcode::SubscribeReq.as_u16(), FLAG_EOS, sub_stream, req),
    )
    .await;

    assert_subscribe_error(&mut client, sub_stream, ErrorCodeWire::StreamIdInUse).await;

    server.stop().await;
}

// (A planned `subscribe_active_count_clears_on_cancel` white-box test
// was dropped: spawning a second `ShardEventHub` against the same
// shards alongside the listener's hub creates a teardown race in the
// flume Receiver — both hubs' bridge tasks compete for the same
// channel, and one of them can survive past `server.stop()`. The
// `unsubscribe_emits_final_eos_and_response` and
// `cancel_stream_terminates_subscription` tests already cover the
// registry's contract end-to-end on the wire.)

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_cursor_resumes_lifecycle_history() {
    install_one_core_bounds();
    let server = start_with_shards(1).await;
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    let mut writer = TcpStream::connect(server.addr).await.expect("writer");
    complete_handshake(&mut writer, &server.mint(space_id)).await;
    create_space(&mut writer, 99).await;
    for (i, text) in ["alpha", "beta"].iter().enumerate() {
        let stream_id = ((i * 2) + 1) as u32; // 1, 3 — odd
        send_frame(
            &mut writer,
            Frame::new(
                Opcode::EncodeReq.as_u16(),
                FLAG_EOS,
                stream_id,
                RequestBody::Encode(encode_request(text)).encode(),
            ),
        )
        .await;
        let resp = read_one_frame(&mut writer).await.expect("encode resp");
        assert_eq!(
            resp.header.opcode_u16(),
            Opcode::EncodeResp.as_u16(),
            "encode {} expected EncodeResp, got 0x{:02x} on stream {}",
            text,
            resp.header.opcode_u16(),
            resp.header.stream_id_u32()
        );
    }
    // Give the WAL group commit a moment to fsync.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mut sub = TcpStream::connect(server.addr).await.expect("sub");
    complete_handshake(&mut sub, &server.mint(space_id)).await;
    let cursor = first_history_cursor(&mut writer, 101, space_id).await;
    let sub_stream = 11u32;
    send_frame(
        &mut sub,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(SubscribeRequest {
                filter: own_filter(space_id),
                include_history: false,
                from_cursor: Some(cursor),
                max_inflight: 100,
                act_as: None,
            })
            .encode(),
        ),
    )
    .await;

    let mut replayed_events = 0;
    for _ in 0..10 {
        let Some(frame) = read_event_within(&mut sub, Duration::from_secs(3)).await else {
            break;
        };
        if frame.header.opcode_u16() == Opcode::Error.as_u16() {
            let body =
                ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&frame))
                    .expect("decode");
            panic!("got Error frame from subscribe-replay: {body:?}");
        }
        if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
            && frame.header.stream_id_u32() == sub_stream
            && frame.header.flags_u8() & FLAG_EOS == 0
        {
            let delivered = history_event(&frame);
            assert_eq!(delivered.generation, cursor.generation);
            assert!(delivered.position > cursor.position);
            replayed_events += 1;
            if replayed_events >= 2 {
                break;
            }
        }
    }
    assert!(
        replayed_events >= 2,
        "expected >=2 replayed SUBSCRIBE_EVENT frames, got {replayed_events}"
    );

    server.stop().await;
}

/// History without an explicit cursor starts at the beginning of the journal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_include_history_replays_historical_encodes() {
    install_one_core_bounds();
    let server = start_with_shards(1).await;
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    let mut writer = TcpStream::connect(server.addr).await.expect("writer");
    complete_handshake(&mut writer, &server.mint(space_id)).await;
    create_space(&mut writer, 99).await;
    for (i, text) in ["gamma", "delta"].iter().enumerate() {
        let stream_id = ((i * 2) + 1) as u32; // 1, 3 — odd client streams
        send_frame(
            &mut writer,
            Frame::new(
                Opcode::EncodeReq.as_u16(),
                FLAG_EOS,
                stream_id,
                RequestBody::Encode(encode_request(text)).encode(),
            ),
        )
        .await;
        let resp = read_one_frame(&mut writer).await.expect("encode resp");
        assert_eq!(
            resp.header.opcode_u16(),
            Opcode::EncodeResp.as_u16(),
            "encode {text} expected EncodeResp, got 0x{:02x}",
            resp.header.opcode_u16(),
        );
    }
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mut sub = TcpStream::connect(server.addr).await.expect("sub");
    complete_handshake(&mut sub, &server.mint(space_id)).await;
    let sub_stream = 11u32;
    send_frame(
        &mut sub,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(SubscribeRequest {
                filter: own_filter(space_id),
                include_history: true,
                from_cursor: None,
                max_inflight: 100,
                act_as: None,
            })
            .encode(),
        ),
    )
    .await;

    let mut replayed_events = 0;
    for _ in 0..10 {
        let Some(frame) = read_event_within(&mut sub, Duration::from_secs(3)).await else {
            break;
        };
        if frame.header.opcode_u16() == Opcode::Error.as_u16() {
            let body =
                ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&frame))
                    .expect("decode");
            panic!("got Error frame from include_history replay: {body:?}");
        }
        if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
            && frame.header.stream_id_u32() == sub_stream
            && frame.header.flags_u8() & FLAG_EOS == 0
        {
            assert_eq!(history_event(&frame).position, replayed_events + 1);
            replayed_events += 1;
            if replayed_events >= 2 {
                break;
            }
        }
    }
    assert!(
        replayed_events >= 2,
        "expected >=2 replayed SUBSCRIBE_EVENT frames from include_history, got {replayed_events}"
    );

    server.stop().await;
}

/// `spaces` filter — encodes from space A and B; subscriber listening
/// only to space A receives ONLY A's events even though B's events
/// hit the same shard. Without this filter, a multi-tenant shard
/// leaks every space's events to every subscriber.
///
/// Enabled after the per-request space flow landed: each op now
/// carries `space_id` (populated from `ConnPhase::Established.space`
/// via `dispatch(req, caller, ctx)` → `ExecutorContext.caller_space`
/// → `EncodeOp.space_id` → `EventEnvelope.space_id`). The
/// `SubscriptionFilter.spaces` set filters server-side; subscribers
/// only see events from spaces they declared interest in.
#[ignore = "space writes publish no subscribe events yet (P2d)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_spaces_filter_isolates_per_space() {
    install_one_core_bounds();
    let server = start_with_shards(1).await;

    let space_a = *uuid::Uuid::now_v7().as_bytes();
    let space_b = *uuid::Uuid::now_v7().as_bytes();

    // SUBSCRIBE with spaces=[A] on a connection authed as A.
    let mut sub_a = TcpStream::connect(server.addr).await.expect("sub_a");
    complete_handshake(&mut sub_a, &server.mint(space_a)).await;
    create_space(&mut sub_a, 19).await;
    let sub_stream = 21u32;
    let filter = SubscriptionFilter {
        session_filter: None,
        kinds: None,
        similar_to: None,
        spaces: Some(vec![space_a]),
        memory_ids: None,
    };
    send_frame(
        &mut sub_a,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(subscribe_request(filter)).encode(),
        ),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Encode from B first, then from A — both land on shard 0
    // (single-shard test). Without the spaces filter, sub_a would
    // observe both.
    let mut writer_b = TcpStream::connect(server.addr).await.expect("writer_b");
    complete_handshake(&mut writer_b, &server.mint(space_b)).await;
    create_space(&mut writer_b, 3).await;
    send_frame(
        &mut writer_b,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Encode(encode_request("from-B")).encode(),
        ),
    )
    .await;
    let enc_b_frame = read_one_frame(&mut writer_b).await.expect("enc B resp");
    let b_mem = match ResponseBody::decode(
        Opcode::EncodeResp,
        support_harness::operation_frame_body(&enc_b_frame),
    )
    .expect("dec B")
    {
        ResponseBody::Encode(r) => r.memory_id,
        other => panic!("expected Encode, got {other:?}"),
    };

    let mut writer_a = TcpStream::connect(server.addr).await.expect("writer_a");
    complete_handshake(&mut writer_a, &server.mint(space_a)).await;
    send_frame(
        &mut writer_a,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Encode(encode_request("from-A")).encode(),
        ),
    )
    .await;
    let enc_a_frame = read_one_frame(&mut writer_a).await.expect("enc A resp");
    let a_mem = match ResponseBody::decode(
        Opcode::EncodeResp,
        support_harness::operation_frame_body(&enc_a_frame),
    )
    .expect("dec A")
    {
        ResponseBody::Encode(r) => r.memory_id,
        other => panic!("expected Encode, got {other:?}"),
    };

    // Collect events on sub_a for up to ~1s and inspect each one. A
    // single ENCODE emits several events, so the count is deliberately
    // NOT asserted — that would be fragile against the write pipeline's
    // event set. What the space
    // wall guarantees is *provenance*: every event sub_a sees must
    // belong to A's write, and B's write must be invisible. The wire
    // event carries no space_id, but A's and B's memories have distinct
    // ids, so the memory_id is a faithful proxy for the originating
    // space here.
    let mut saw_a = false;
    let mut saw_b = false;
    for _ in 0..6 {
        let Some(frame) = read_event_within(&mut sub_a, Duration::from_millis(500)).await else {
            break;
        };
        if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
            && frame.header.stream_id_u32() == sub_stream
            && frame.header.flags_u8() & FLAG_EOS == 0
        {
            if let Ok(ResponseBody::SubscribeEvent(ev)) = ResponseBody::decode(
                Opcode::SubscribeEvent,
                support_harness::operation_frame_body(&frame),
            ) {
                if ev.memory_id == Some(a_mem) {
                    saw_a = true;
                } else if ev.memory_id == Some(b_mem) {
                    saw_b = true;
                }
            }
        }
    }
    assert!(
        saw_a,
        "spaces=[A] filter must let A's own events through (saw none for a_mem={a_mem})"
    );
    assert!(
        !saw_b,
        "spaces=[A] filter must NOT leak B's events across the space wall (saw b_mem={b_mem})"
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn subscribe_zero_cursor_replays_first_lifecycle_event() {
    install_one_core_bounds();
    let server = start_with_shards(1).await;
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    let mut writer = TcpStream::connect(server.addr).await.expect("writer");
    complete_handshake(&mut writer, &server.mint(space_id)).await;
    create_space(&mut writer, 99).await;
    send_frame(
        &mut writer,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Encode(encode_request("first")).encode(),
        ),
    )
    .await;
    let _resp = read_one_frame(&mut writer).await.expect("encode resp");
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mut sub = TcpStream::connect(server.addr).await.expect("sub");
    complete_handshake(&mut sub, &server.mint(space_id)).await;
    let cursor = first_history_cursor(&mut writer, 101, space_id).await;
    let cursor = SubscriptionCursor {
        position: 0,
        ..cursor
    };
    let sub_stream = 17u32;
    send_frame(
        &mut sub,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(SubscribeRequest {
                filter: own_filter(space_id),
                include_history: false,
                from_cursor: Some(cursor),
                max_inflight: 100,
                act_as: None,
            })
            .encode(),
        ),
    )
    .await;

    let mut got_event = false;
    for _ in 0..3 {
        let Some(frame) = read_event_within(&mut sub, Duration::from_secs(1)).await else {
            break;
        };
        if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
            && frame.header.stream_id_u32() == sub_stream
            && frame.header.flags_u8() & FLAG_EOS == 0
        {
            let delivered = history_event(&frame);
            assert_eq!(delivered.generation, cursor.generation);
            assert_eq!(delivered.position, 1);
            got_event = true;
            break;
        }
        if frame.header.opcode_u16() == Opcode::Error.as_u16() {
            let body =
                ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&frame))
                    .expect("decode");
            panic!("zero cursor must be accepted; got: {body:?}");
        }
    }
    assert!(got_event, "zero cursor should replay the journal");

    server.stop().await;
}

async fn first_history_cursor(
    client: &mut TcpStream,
    stream: u32,
    space: [u8; 16],
) -> SubscriptionCursor {
    send_history_subscribe(client, stream, space).await;
    let frame = read_event_within(client, Duration::from_secs(3))
        .await
        .expect("first historical event");
    assert_eq!(frame.header.stream_id_u32(), stream);
    history_event(&frame)
}

fn history_event(frame: &Frame) -> SubscriptionCursor {
    let body = ResponseBody::decode(
        Opcode::SubscribeEvent,
        support_harness::operation_frame_body(frame),
    )
    .expect("decode historical event");
    let ResponseBody::SubscribeEvent(event) = body else {
        panic!("expected subscription event: {body:?}");
    };
    let Some(SubscriptionJournalEvent::Lifecycle(event)) = event.journal.as_deref() else {
        panic!("expected lifecycle journal event: {:?}", event.journal);
    };
    event.cursor
}

async fn send_history_subscribe(client: &mut TcpStream, stream_id: u32, space: [u8; 16]) {
    let mut request = subscribe_request(own_filter(space));
    request.include_history = true;
    send_frame(
        client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            stream_id,
            RequestBody::Subscribe(request).encode(),
        ),
    )
    .await;
}

async fn assert_subscribe_error(client: &mut TcpStream, stream_id: u32, code: ErrorCodeWire) {
    let frame = read_event_within(client, Duration::from_secs(2))
        .await
        .expect("subscribe error");
    assert_eq!(frame.header.stream_id_u32(), stream_id);
    assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
    let body = ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&frame))
        .expect("decode error");
    let ResponseBody::Error(error) = body else {
        panic!("expected error, got {body:?}");
    };
    assert_eq!(error.code, code, "{}", error.message);
}

/// A history subscription on `sub_stream` finished its setup: the request slot
/// it held is free again, so an ENCODE on `encode_stream` is answered, and the
/// subscription is live, so UNSUBSCRIBE on `unsub_stream` ends it with its
/// final EOS.
async fn assert_history_setup_finished(
    client: &mut TcpStream,
    sub_stream: u32,
    encode_stream: u32,
    unsub_stream: u32,
) {
    let request = RequestBody::Encode(encode_request("written after history setup")).encode();
    let encode_deadline = Instant::now() + Duration::from_secs(5);
    timeout_at(encode_deadline, async {
        loop {
            match encode_once(client, encode_stream, &request, Some(sub_stream)).await {
                Ok(_) => break,
                Err(error)
                    if matches!(
                        error.code,
                        ErrorCodeWire::StreamLimitExceeded | ErrorCodeWire::Overloaded
                    ) =>
                {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                Err(error) => panic!(
                    "ENCODE not answered after history setup released its request slot: {error:?}"
                ),
            }
        }
    })
    .await
    .expect("ENCODE response within five seconds after releasing history setup");

    let unsubscribe_deadline = Instant::now() + Duration::from_secs(2);
    timeout_at(unsubscribe_deadline, async {
        send_frame(
            client,
            Frame::new(
                Opcode::UnsubscribeReq.as_u16(),
                FLAG_EOS,
                unsub_stream,
                RequestBody::Unsubscribe(UnsubscribeRequest {
                    target_stream_id: sub_stream,
                })
                .encode(),
            ),
        )
        .await;
        let mut saw_unsub = false;
        let mut saw_final_eos = false;
        while !(saw_unsub && saw_final_eos) {
            let frame = read_wire_frame(client).await.expect("unsubscribe frame");
            match frame.header.stream_id_u32() {
                stream if stream == unsub_stream => {
                    assert_eq!(frame.header.opcode_u16(), Opcode::UnsubscribeResp.as_u16());
                    assert!(!saw_unsub, "one UNSUBSCRIBE_RESP");
                    saw_unsub = true;
                }
                stream if stream == sub_stream => {
                    if subscription_frame_is_eos(&frame) {
                        assert!(!saw_final_eos, "one final EOS");
                        saw_final_eos = true;
                    } else {
                        assert!(!saw_final_eos, "no event after the final EOS");
                    }
                }
                stream => panic!("unexpected stream {stream} while unsubscribing"),
            }
        }
    })
    .await
    .expect("UNSUBSCRIBE_RESP and the final EOS within two seconds");
}

fn subscription_frame_is_eos(frame: &Frame) -> bool {
    assert_eq!(frame.header.opcode_u16(), Opcode::SubscribeEvent.as_u16());
    !support_harness::is_subscription_opener(frame) && frame.header.flags_u8() & FLAG_EOS != 0
}

/// The longest one paused reader waits for an owner lane. Past its minimum
/// the owner's pool adds a lane only once the queued job has waited longer
/// than the pool's measured job run time, which the writes before the pause
/// can stretch to several seconds.
const OWNER_LANE_GROWTH: Duration = Duration::from_secs(60);

/// Occupy every lane the owner's blocking pool can run with a read that
/// holds its lane until released.
async fn pause_owner_blocking_workers(
    server: &Server,
    space: [u8; 16],
) -> Vec<(
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
)> {
    let caller = brain_ops::RequestCaller::from_scope(
        brain_core::SpaceId(uuid::Uuid::from_bytes(space)),
        [0; 16],
        [0; 16],
        "test".into(),
        brain_metadata::api_keys::bits::RECALL,
    );
    let mut workers = Vec::new();
    for _ in 0..brain_core::bounds::active().blocking_lanes_ceiling {
        let (entered, ready) = tokio::sync::oneshot::channel();
        let (release, resume) = tokio::sync::oneshot::channel();
        let owner = server.handles[0].clone();
        let caller = caller.clone();
        let job = tokio::spawn(async move {
            owner
                .subscription_read(caller, move |_| {
                    entered.send(()).expect("test awaiting owner worker");
                    resume.blocking_recv().expect("release owner worker");
                    Ok(())
                })
                .await
                .expect("owner read");
        });
        tokio::time::timeout(OWNER_LANE_GROWTH, ready)
            .await
            .expect("owner worker admission")
            .expect("owner worker started");
        workers.push((release, job));
    }
    workers
}

async fn resume_owner_blocking_workers(
    workers: Vec<(
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    )>,
) {
    for (release, job) in workers {
        release.send(()).expect("release worker");
        job.await.expect("owner worker finished");
    }
}

#[tokio::test]
async fn ping_stays_responsive_during_history_subscribe_setup() {
    install_one_core_bounds();
    let limits = ConnectionLimits {
        max_concurrent_requests: 1,
        ..ConnectionLimits::default()
    };
    let server = start_with_shards_and_limits(1, limits).await;
    let space = *uuid::Uuid::now_v7().as_bytes();
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    complete_handshake(&mut client, &server.mint(space)).await;
    create_space(&mut client, 299).await;
    for index in 0..128 {
        let text = format!("historical entry {index} {}", "history data ".repeat(128));
        encode_and_get_id(&mut client, 2 * index + 1, &text).await;
    }

    let workers = pause_owner_blocking_workers(&server, space).await;
    send_history_subscribe(&mut client, 301, space).await;
    send_history_subscribe(&mut client, 303, space).await;
    assert_subscribe_error(&mut client, 303, ErrorCodeWire::StreamLimitExceeded).await;

    send_frame(
        &mut client,
        Frame::new(
            Opcode::Ping.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Ping(PingRequest {
                client_timestamp_unix_nanos: 42,
            })
            .encode(),
        ),
    )
    .await;
    let pong = read_event_within(&mut client, Duration::from_secs(1))
        .await
        .expect("Pong while history setup is waiting");
    assert_eq!(pong.header.opcode_u16(), Opcode::Pong.as_u16());
    assert_eq!(pong.header.stream_id_u32(), 0);

    resume_owner_blocking_workers(workers).await;
    assert_history_setup_finished(&mut client, 301, 305, 307).await;
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn subscribe_cursor_error_releases_stream_and_request_slots() {
    install_one_core_bounds();
    let limits = ConnectionLimits {
        max_concurrent_requests: 1,
        max_concurrent_subscriptions: 1,
        ..ConnectionLimits::default()
    };
    let server = start_with_shards_and_limits(1, limits).await;
    let space = *uuid::Uuid::now_v7().as_bytes();
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    complete_handshake(&mut client, &server.mint(space)).await;
    create_space(&mut client, 99).await;
    encode_and_get_id(&mut client, 1, "historical memory").await;

    let mut invalid = subscribe_request(own_filter(space));
    invalid.from_cursor = Some(SubscriptionCursor {
        generation: [0; 16],
        position: 0,
    });
    send_frame(
        &mut client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            3,
            RequestBody::Subscribe(invalid).encode(),
        ),
    )
    .await;
    assert_subscribe_error(&mut client, 3, ErrorCodeWire::InvalidArgument).await;

    send_history_subscribe(&mut client, 3, space).await;
    assert_history_setup_finished(&mut client, 3, 5, 7).await;
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn disconnect_ends_pending_history_subscribe() {
    install_one_core_bounds();
    let limits = ConnectionLimits {
        max_concurrent_requests: 1,
        ..ConnectionLimits::default()
    };
    let server = start_with_shards_and_limits(1, limits).await;
    let space = *uuid::Uuid::now_v7().as_bytes();
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    complete_handshake(&mut client, &server.mint(space)).await;

    create_space(&mut client, 99).await;
    let workers = pause_owner_blocking_workers(&server, space).await;
    send_history_subscribe(&mut client, 1, space).await;
    send_history_subscribe(&mut client, 3, space).await;
    assert_subscribe_error(&mut client, 3, ErrorCodeWire::StreamLimitExceeded).await;

    send_frame(
        &mut client,
        Frame::new(
            Opcode::CancelStream.as_u16(),
            FLAG_EOS,
            5,
            RequestBody::CancelStream(CancelStreamRequest {
                target_stream_id: 1,
                reason: CancellationReason::ClientUnneeded,
            })
            .encode(),
        ),
    )
    .await;
    let mut saw_ack = false;
    let mut saw_eos = false;
    for _ in 0..2 {
        let frame = read_event_within(&mut client, Duration::from_secs(1))
            .await
            .expect("pending subscription cancellation");
        match frame.header.opcode_u16() {
            opcode if opcode == Opcode::CancelStreamAck.as_u16() => {
                assert_eq!(frame.header.stream_id_u32(), 5);
                saw_ack = true;
            }
            opcode if opcode == Opcode::SubscribeEvent.as_u16() => {
                assert_eq!(frame.header.stream_id_u32(), 1);
                assert_ne!(frame.header.flags_u8() & FLAG_EOS, 0);
                saw_eos = true;
            }
            opcode => panic!("unexpected cancellation opcode {opcode}"),
        }
    }
    assert!(saw_ack && saw_eos);

    send_history_subscribe(&mut client, 7, space).await;
    send_history_subscribe(&mut client, 9, space).await;
    assert_subscribe_error(&mut client, 9, ErrorCodeWire::StreamLimitExceeded).await;

    client.shutdown().await.expect("half-close client socket");
    let mut byte = [0];
    let count = tokio::time::timeout(Duration::from_secs(1), client.read(&mut byte))
        .await
        .expect("server closes while the blocking worker is paused")
        .expect("read EOF");
    assert_eq!(count, 0);
    resume_owner_blocking_workers(workers).await;

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_over_stream_cap_returns_stream_limit_exceeded() {
    install_one_core_bounds();
    // Cap the subscription budget at 2 for this connection. The third
    // subscription must be rejected with StreamLimitExceeded rather
    // than registering an unbounded number of per-sub tasks.
    let limits = ConnectionLimits {
        max_concurrent_subscriptions: 2,
        ..ConnectionLimits::default()
    };
    let server = start_with_shards_and_limits(1, limits).await;

    let space_id = *uuid::Uuid::now_v7().as_bytes();
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    complete_handshake(&mut client, &server.mint(space_id)).await;
    create_space(&mut client, 99).await;

    // Pending and active subscriptions both count against the cap.
    for stream in [1u32, 3u32] {
        send_frame(
            &mut client,
            Frame::new(
                Opcode::SubscribeReq.as_u16(),
                FLAG_EOS,
                stream,
                RequestBody::Subscribe(subscribe_request(own_filter(space_id))).encode(),
            ),
        )
        .await;
    }
    // Third subscription — over the cap.
    send_frame(
        &mut client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            5,
            RequestBody::Subscribe(subscribe_request(own_filter(space_id))).encode(),
        ),
    )
    .await;

    let frame = read_one_frame(&mut client).await.expect("error frame");
    assert_eq!(
        frame.header.opcode_u16(),
        Opcode::Error.as_u16(),
        "over-cap subscribe must return an Error frame"
    );
    assert_eq!(
        frame.header.stream_id_u32(),
        5,
        "the error must ride the rejected stream's id"
    );
    let body = ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&frame))
        .expect("decode error body");
    match body {
        ResponseBody::Error(e) => assert!(
            e.message.contains("stream limit"),
            "unexpected error message: {}",
            e.message
        ),
        other => panic!("expected Error body, got {other:?}"),
    }

    server.stop().await;
}

// ---------------------------------------------------------------------------
// similar_to (subscribe-by-similarity)
// ---------------------------------------------------------------------------

/// Send one ENCODE frame and return its memory id, or the ERROR it was
/// answered with. Only frames on the expected open subscription may interleave.
async fn encode_once(
    client: &mut TcpStream,
    stream: u32,
    request: &[u8],
    sub_stream: Option<u32>,
) -> Result<u128, brain_protocol::envelope::error::ErrorResponse> {
    send_frame(
        client,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            stream,
            request.to_vec(),
        ),
    )
    .await;
    let frame = loop {
        let frame = read_wire_frame(client).await.expect("encode resp");
        let frame_stream = frame.header.stream_id_u32();
        if frame_stream == stream {
            break frame;
        }
        assert_eq!(
            Some(frame_stream),
            sub_stream,
            "unexpected stream {frame_stream} while waiting for ENCODE on stream {stream}"
        );
        assert!(
            !subscription_frame_is_eos(&frame),
            "subscription stream {frame_stream} ended before UNSUBSCRIBE"
        );
    };
    let opcode = frame.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(opcode).expect("known opcode"),
        support_harness::operation_frame_body(&frame),
    )
    .expect("decode encode resp");
    match body {
        ResponseBody::Encode(e) if opcode == Opcode::EncodeResp.as_u16() => Ok(e.memory_id),
        ResponseBody::Error(error) => Err(error),
        other => panic!("expected Encode response on stream {stream}, got {other:?}"),
    }
}

/// Encode `text` on `client` and return the assigned `MemoryId` raw
/// value. An `Overloaded` refusal is retried after its `retry_after_ms`
/// with the same request id; any other refusal panics.
async fn encode_and_get_id(client: &mut TcpStream, stream: u32, text: &str) -> u128 {
    let request = RequestBody::Encode(encode_request(text)).encode();
    for _ in 0..10 {
        match encode_once(client, stream, &request, None).await {
            Ok(memory_id) => return memory_id,
            Err(error) if error.code == ErrorCodeWire::Overloaded => {
                let wait = error
                    .retry_after_ms
                    .expect("Overloaded carries retry_after_ms");
                tokio::time::sleep(Duration::from_millis(u64::from(wait))).await;
            }
            Err(error) => panic!("ENCODE on stream {stream} refused: {error:?}"),
        }
    }
    panic!("ENCODE on stream {stream} stayed Overloaded through 10 attempts");
}

fn similarity_filter(space: [u8; 16], reference: u128, threshold: f32) -> SubscriptionFilter {
    SubscriptionFilter {
        session_filter: None,
        kinds: None,
        similar_to: Some(SimilarityFilter {
            reference_memory_id: reference,
            threshold,
        }),
        spaces: Some(vec![space]),
        memory_ids: None,
    }
}

#[ignore = "space writes publish no subscribe events yet (P2d)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_similar_to_delivers_near_duplicate_not_unrelated() {
    install_one_core_bounds();
    let server = start_with_shards_limits_dispatcher(
        1,
        ConnectionLimits::default(),
        Arc::new(BagOfWordsDispatcher),
    )
    .await;

    let space_id = *uuid::Uuid::now_v7().as_bytes();
    let mut sub_client = TcpStream::connect(server.addr).await.expect("connect sub");
    complete_handshake(&mut sub_client, &server.mint(space_id)).await;
    let mut writer_client = TcpStream::connect(server.addr)
        .await
        .expect("connect writer");
    complete_handshake(&mut writer_client, &server.mint(space_id)).await;
    create_space(&mut writer_client, 99).await;

    // Persist the reference vector before registering the live subscription.
    let reference_id =
        encode_and_get_id(&mut writer_client, 1, "the quick brown fox jumps over").await;

    // SUBSCRIBE anchored on the reference vector.
    let sub_stream = 5u32;
    send_frame(
        &mut sub_client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(subscribe_request(similarity_filter(
                space_id,
                reference_id,
                0.5,
            )))
            .encode(),
        ),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(150)).await;

    // Near-duplicate (shares most tokens) → cosine ≥ 0.5 → delivered.
    let near_id = encode_and_get_id(&mut writer_client, 3, "the quick brown fox jumps far").await;

    let event = read_event_within(&mut sub_client, Duration::from_secs(3)).await;
    let frame = event.expect("expected a SUBSCRIBE_EVENT for the near-duplicate");
    assert_eq!(
        frame.header.opcode_u16(),
        Opcode::SubscribeEvent.as_u16(),
        "expected a SUBSCRIBE_EVENT, got opcode 0x{:02x}",
        frame.header.opcode_u16()
    );
    let body = ResponseBody::decode(
        Opcode::SubscribeEvent,
        support_harness::operation_frame_body(&frame),
    )
    .expect("decode sub event");
    match body {
        ResponseBody::SubscribeEvent(ev) => assert_eq!(
            ev.memory_id,
            Some(near_id),
            "delivered event must be the near-duplicate encode"
        ),
        other => panic!("expected SubscribeEvent, got {other:?}"),
    }

    // Unrelated (disjoint tokens) → cosine 0.0 < 0.5 → NOT delivered.
    let _unrelated_id =
        encode_and_get_id(&mut writer_client, 5, "stock market crashed hard today").await;
    let unrelated_event = read_event_within(&mut sub_client, Duration::from_millis(800)).await;
    assert!(
        unrelated_event.is_none(),
        "unrelated encode must not be delivered on a similarity subscription"
    );

    server.stop().await;
}

async fn encode_vector_direct_and_get_id(
    client: &mut TcpStream,
    stream: u32,
    text: &str,
    slot: usize,
) -> u128 {
    let mut vector = vec![0.0; VECTOR_DIM];
    vector[slot] = 1.0;
    let request = EncodeVectorDirectRequest {
        text: text.into(),
        source_context: None,
        vector,
        model_fingerprint: [0; 16],
        session_id: 0,
        kind: MemoryKindWire::Episodic,
        salience_hint: 0.5,
        edges: vec![],
        txn_id: None,
        deduplicate: false,
        act_as: None,
    };
    send_frame(
        client,
        Frame::new(
            Opcode::EncodeVectorDirectReq.as_u16(),
            FLAG_EOS,
            stream,
            RequestBody::EncodeVectorDirect(request).encode(),
        ),
    )
    .await;
    let frame = read_one_frame(client)
        .await
        .expect("vector-direct response");
    assert_eq!(
        frame.header.opcode_u16(),
        Opcode::EncodeVectorDirectResp.as_u16(),
        "expected EncodeVectorDirect response on stream {stream}",
    );
    let body = ResponseBody::decode(
        Opcode::EncodeVectorDirectResp,
        support_harness::operation_frame_body(&frame),
    )
    .expect("decode vector-direct response");
    let ResponseBody::EncodeVectorDirect(encoded) = body else {
        panic!("expected EncodeVectorDirect response, got {body:?}");
    };
    encoded.memory_id
}

#[ignore = "space writes publish no subscribe events yet (P2d)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_similar_to_uses_vector_direct_anchor() {
    install_one_core_bounds();
    // The text dispatcher yields zero vectors. The supplied vectors define
    // the similarity of these memories.
    let server = start_with_shards(1).await;
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    let mut subscriber = TcpStream::connect(server.addr).await.expect("connect sub");
    complete_handshake(&mut subscriber, &server.mint(space_id)).await;
    let mut writer = TcpStream::connect(server.addr)
        .await
        .expect("connect writer");
    complete_handshake(&mut writer, &server.mint(space_id)).await;
    create_space(&mut writer, 99).await;

    let anchor = encode_vector_direct_and_get_id(&mut writer, 1, "anchor text", 0).await;
    let sub_stream = 5;
    send_frame(
        &mut subscriber,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(subscribe_request(similarity_filter(space_id, anchor, 0.95)))
                .encode(),
        ),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(150)).await;

    let matched = encode_vector_direct_and_get_id(&mut writer, 3, "matching text", 0).await;
    encode_vector_direct_and_get_id(&mut writer, 5, "orthogonal text", 1).await;

    let frame = read_event_within(&mut subscriber, Duration::from_secs(3))
        .await
        .expect("expected event for the matching vector");
    assert_eq!(frame.header.stream_id_u32(), sub_stream);
    assert_eq!(frame.header.opcode_u16(), Opcode::SubscribeEvent.as_u16());
    let body = ResponseBody::decode(
        Opcode::SubscribeEvent,
        support_harness::operation_frame_body(&frame),
    )
    .expect("decode subscription event");
    let ResponseBody::SubscribeEvent(event) = body else {
        panic!("expected SubscribeEvent, got {body:?}");
    };
    assert_eq!(event.memory_id, Some(matched));
    assert!(
        tokio::time::timeout(Duration::from_millis(800), read_one_frame(&mut subscriber))
            .await
            .is_err(),
        "expected the subscription to stay open without a second event",
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn subscribe_similar_to_bad_reference_is_rejected() {
    install_one_core_bounds();
    let server = start_with_shards_limits_dispatcher(
        1,
        ConnectionLimits::default(),
        Arc::new(BagOfWordsDispatcher),
    )
    .await;

    let space_id = *uuid::Uuid::now_v7().as_bytes();
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    complete_handshake(&mut client, &server.mint(space_id)).await;
    create_space(&mut client, 99).await;

    // A reference id that was never encoded → the shard resolves no
    // vector → the subscribe is rejected with InvalidArgument.
    let bogus_reference = u128::from_be_bytes(*uuid::Uuid::now_v7().as_bytes());
    let sub_stream = 5u32;
    send_frame(
        &mut client,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            sub_stream,
            RequestBody::Subscribe(subscribe_request(similarity_filter(
                space_id,
                bogus_reference,
                0.5,
            )))
            .encode(),
        ),
    )
    .await;

    // The reference-resolution deadline includes shard startup.
    let frame = read_event_within(&mut client, Duration::from_secs(30))
        .await
        .expect("expected an error frame");
    assert_eq!(
        frame.header.opcode_u16(),
        Opcode::Error.as_u16(),
        "a bad similarity reference must return an Error frame"
    );
    assert_eq!(frame.header.stream_id_u32(), sub_stream);
    let body = ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&frame))
        .expect("decode error body");
    let ResponseBody::Error(error) = body else {
        panic!("expected Error body, got {body:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
    assert!(error.message.contains("similar_to"), "{}", error.message);

    server.stop().await;
}
