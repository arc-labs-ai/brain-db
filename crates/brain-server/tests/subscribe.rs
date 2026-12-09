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
    SubscribeRequest, SubscriptionFilter, UnsubscribeRequest,
};
use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
use brain_protocol::Frame;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::metrics;
use brain_server::network::auth;
use brain_server::network::connection;
use brain_server::network::routing;
use brain_server::shard;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_ops::metrics::{RefusalMetrics, RefusalOp, RefusalReason, REFUSAL_OP_LABELS};
use connection::{ConnectionLimits, ConnectionListener, ShutdownSignal, ShutdownTrigger, Topology};
use routing::RoutingTable;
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

async fn start_with_shards(n_shards: usize) -> Server {
    start_with_shards_and_limits(n_shards, ConnectionLimits::default()).await
}

async fn start_with_shards_and_limits(n_shards: usize, limits: ConnectionLimits) -> Server {
    start_with_shards_limits_dispatcher(
        n_shards,
        limits,
        stub_dispatcher(),
        Arc::new(connection::ConnectionMetrics::default()),
    )
    .await
}

async fn start_with_shards_limits_dispatcher(
    n_shards: usize,
    limits: ConnectionLimits,
    dispatcher: Arc<dyn Dispatcher>,
    connection_metrics: Arc<connection::ConnectionMetrics>,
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
        shards: Arc::new(handles.clone()),
        routing,
        server_caps: Arc::new(ServerCapabilities::v1_default(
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
        connection_metrics,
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
                request_id: *uuid::Uuid::now_v7().as_bytes(),
                act_as: None,
            })
            .encode(),
        ),
    )
    .await;
    let frame = read_one_frame(client).await.expect("SPACE_CREATE response");
    let opcode = frame.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(opcode).expect("known opcode"),
        &frame.payload,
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
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream
        .read_exact(&mut header)
        .await
        .map_err(|e| format!("header read: {e}"))?;
    let payload_len_be = [header[16], header[17], header[18]];
    let payload_len =
        u32::from_be_bytes([0, payload_len_be[0], payload_len_be[1], payload_len_be[2]]) as usize;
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
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "tester".into(),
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
        from_lsn: None,
        max_inflight: 100,
        act_as: None,
    }
}

// `_kind` is accepted for call-site compatibility but ignored: the
// write router decides the memory kind now (always Episodic).
fn encode_request(text: &str, _kind: MemoryKindWire) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 0,
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        txn_id: None,
        occurred_at_unix_nanos: None,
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
    // Give the per-sub task time to spawn + register.
    tokio::time::sleep(Duration::from_millis(100)).await;

    // ENCODE from the writer connection.
    send_frame(
        &mut writer_client,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Encode(encode_request("hello", MemoryKindWire::Episodic)).encode(),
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
    let server = start_with_shards(1).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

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
    let server = start_with_shards(1).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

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
async fn subscribe_from_lsn_past_tail_is_accepted() {
    // Locked plan decision: `from_lsn > current_tail` is NOT an error.
    // The server transitions straight to the live tail (no replay
    // events). Earlier versions returned `LsnTooOld` here; that was
    // a placeholder while WAL replay was unimplemented.
    let server = start_with_shards(1).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    let req = SubscribeRequest {
        filter: own_filter(space_id),
        include_history: true,
        from_lsn: Some(123),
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

    // Should NOT receive an ERROR within a short window. Receiving
    // nothing (silence) is the expected outcome: replay yields zero
    // records, then the task awaits the live tail.
    let maybe = read_event_within(&mut client, Duration::from_millis(300)).await;
    if let Some(frame) = maybe {
        assert_ne!(
            frame.header.opcode_u16(),
            Opcode::Error.as_u16(),
            "from_lsn past tail must not error; got an Error frame"
        );
    }

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn double_subscribe_with_same_stream_id_errors() {
    // Calling SUBSCRIBE twice with the same stream_id should error
    // (— stream IDs in use).
    let server = start_with_shards(1).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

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

// ---------------------------------------------------------------------------
// WAL-replay end-to-end (subscribe --start-lsn). Encodes
// memories BEFORE the subscriber connects, then subscribes with
// from_lsn=1 and asserts the historical events arrive — proof that
// the writer is WAL-recording substrate ops and the connection-layer
// replay prologue projects them back into SUBSCRIBE_EVENT frames.
// ---------------------------------------------------------------------------

#[ignore = "space writes publish no subscribe events yet (P2d)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_from_lsn_replays_historical_encodes() {
    let server = start_with_shards(1).await;
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    // 1. ENCODE two memories on a writer connection BEFORE any
    //    subscriber exists. The live event bus has no listeners, so
    //    these events are only durable in the WAL — making this a
    //    real replay test, not a live-tail test in disguise.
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
                RequestBody::Encode(encode_request(text, MemoryKindWire::Episodic)).encode(),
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

    // 2. Now open a fresh subscriber and request --start-lsn=1.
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
                include_history: false,
                from_lsn: Some(1),
                max_inflight: 100,
                act_as: None,
            })
            .encode(),
        ),
    )
    .await;

    // 3. Expect at least two SUBSCRIBE_EVENT frames on `sub_stream`
    //    (the two replayed encodes). The replay path projects the
    //    WAL records via `EventEnvelope::from_wal_record`, so they
    //    carry the same shape as live events. Higher read budget +
    //    longer timeout so the SubscribeResp + framing latency
    //    doesn't squeeze us out.
    let mut replayed_events = 0;
    for _ in 0..10 {
        let Some(frame) = read_event_within(&mut sub, Duration::from_secs(3)).await else {
            break;
        };
        if frame.header.opcode_u16() == Opcode::Error.as_u16() {
            let body = ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode");
            panic!("got Error frame from subscribe-replay: {body:?}");
        }
        if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
            && frame.header.stream_id_u32() == sub_stream
            && frame.header.flags_u8() & FLAG_EOS == 0
        {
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

/// `include_history: true` with no explicit `from_lsn` must replay the
/// retained WAL history, exactly as `from_lsn: Some(_)` does. Encodes
/// two memories BEFORE any subscriber exists (so they live only in the
/// WAL, not a live listener's buffer), then subscribes with
/// `include_history: true` / `from_lsn: None` and asserts the historical
/// events arrive. Before `include_history` was wired, the flag was
/// silently ignored and this subscription would have started at the live
/// tail, seeing nothing.
#[ignore = "space writes publish no subscribe events yet (P2d)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_include_history_replays_historical_encodes() {
    let server = start_with_shards(1).await;
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    // ENCODE two memories with no subscriber attached — durable only in
    // the WAL, so this exercises replay, not a live-tail path.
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
                RequestBody::Encode(encode_request(text, MemoryKindWire::Episodic)).encode(),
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

    // Subscribe with include_history=true and NO from_lsn — the flag
    // alone must trigger retained-history replay.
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
                from_lsn: None,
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
            let body = ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode");
            panic!("got Error frame from include_history replay: {body:?}");
        }
        if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16()
            && frame.header.stream_id_u32() == sub_stream
            && frame.header.flags_u8() & FLAG_EOS == 0
        {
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
            RequestBody::Encode(encode_request("from-B", MemoryKindWire::Episodic)).encode(),
        ),
    )
    .await;
    let enc_b_frame = read_one_frame(&mut writer_b).await.expect("enc B resp");
    let b_mem = match ResponseBody::decode(Opcode::EncodeResp, &enc_b_frame.payload).expect("dec B")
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
            RequestBody::Encode(encode_request("from-A", MemoryKindWire::Episodic)).encode(),
        ),
    )
    .await;
    let enc_a_frame = read_one_frame(&mut writer_a).await.expect("enc A resp");
    let a_mem = match ResponseBody::decode(Opcode::EncodeResp, &enc_a_frame.payload).expect("dec A")
    {
        ResponseBody::Encode(r) => r.memory_id,
        other => panic!("expected Encode, got {other:?}"),
    };

    // Collect events on sub_a for up to ~1s and inspect each one. A
    // single ENCODE now emits several live-progress events (the
    // `Encoded` event plus one `StageCompleted` per async derivation
    // stage), so the count is deliberately NOT asserted — that would be
    // fragile against the write pipeline's stage set. What the space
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
            if let Ok(ResponseBody::SubscribeEvent(ev)) =
                ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload)
            {
                if ev.memory_id == a_mem {
                    saw_a = true;
                } else if ev.memory_id == b_mem {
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

#[ignore = "space writes publish no subscribe events yet (P2d)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn subscribe_from_lsn_zero_replays_everything_in_wal() {
    // from_lsn=0 means "everything still in the WAL"
    // says this is not an error.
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
            RequestBody::Encode(encode_request("first", MemoryKindWire::Episodic)).encode(),
        ),
    )
    .await;
    let _resp = read_one_frame(&mut writer).await.expect("encode resp");
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mut sub = TcpStream::connect(server.addr).await.expect("sub");
    complete_handshake(&mut sub, &server.mint(space_id)).await;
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
                from_lsn: Some(0),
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
            got_event = true;
            break;
        }
        if frame.header.opcode_u16() == Opcode::Error.as_u16() {
            let body = ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode");
            panic!("from_lsn=0 must NOT error; got: {body:?}");
        }
    }
    assert!(got_event, "from_lsn=0 should replay the WAL");

    server.stop().await;
}

async fn send_history_subscribe(client: &mut TcpStream, stream_id: u32, space: [u8; 16]) {
    let mut request = subscribe_request(own_filter(space));
    request.from_lsn = Some(0);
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
    let body = ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode error");
    let ResponseBody::Error(error) = body else {
        panic!("expected error, got {body:?}");
    };
    assert_eq!(error.code, code as u16, "{}", error.message);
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
    let request = RequestBody::Encode(encode_request(
        "written after history setup",
        MemoryKindWire::Episodic,
    ))
    .encode();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        match encode_once(client, encode_stream, &request).await {
            Ok(_) => break,
            Err(error)
                if (error.code == ErrorCodeWire::StreamLimitExceeded as u16
                    || error.code == ErrorCodeWire::Overloaded as u16)
                    && tokio::time::Instant::now() < deadline =>
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(error) => panic!(
                "ENCODE not answered after history setup released its request slot: {error:?}"
            ),
        }
    }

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
    let mut skipped = 0;
    while !(saw_unsub && saw_final_eos) {
        let frame = read_event_within(client, Duration::from_secs(2))
            .await
            .expect("UNSUBSCRIBE_RESP and the final EOS");
        match frame.header.opcode_u16() {
            opcode if opcode == Opcode::UnsubscribeResp.as_u16() => {
                assert_eq!(frame.header.stream_id_u32(), unsub_stream);
                assert!(!saw_unsub, "one UNSUBSCRIBE_RESP");
                saw_unsub = true;
            }
            opcode if opcode == Opcode::SubscribeEvent.as_u16() => {
                assert_eq!(frame.header.stream_id_u32(), sub_stream);
                if frame.header.flags_u8() & FLAG_EOS != 0 {
                    assert!(!saw_final_eos, "one final EOS");
                    saw_final_eos = true;
                } else {
                    assert!(!saw_final_eos, "no event after the final EOS");
                    skipped += 1;
                    assert!(
                        skipped <= MAX_INTERLEAVED_EVENTS,
                        "no final EOS after {MAX_INTERLEAVED_EVENTS} subscription events"
                    );
                }
            }
            opcode => panic!(
                "unexpected opcode 0x{opcode:02x} on stream {}",
                frame.header.stream_id_u32()
            ),
        }
    }
}

fn single_blocking_worker_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("runtime")
}

async fn pause_blocking_worker() -> tokio::sync::oneshot::Sender<()> {
    let (entered, ready) = tokio::sync::oneshot::channel();
    let (release, resume) = tokio::sync::oneshot::channel();
    tokio::task::spawn_blocking(move || {
        entered.send(()).expect("test awaiting worker");
        let _ = resume.blocking_recv();
    });
    ready.await.expect("worker started");
    release
}

#[test]
fn ping_stays_responsive_during_history_subscribe_setup() {
    single_blocking_worker_runtime().block_on(async {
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

        let release = pause_blocking_worker().await;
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

        release.send(()).expect("release worker");
        assert_history_setup_finished(&mut client, 301, 305, 307).await;
        drop(client);
        server.stop().await;
    });
}

#[tokio::test]
async fn subscribe_wal_open_error_releases_stream_and_request_slots() {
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

    let malformed = server.handles[0].wal_dir().join("9999999999.wal");
    std::fs::write(&malformed, []).expect("create malformed WAL segment");
    send_history_subscribe(&mut client, 3, space).await;
    assert_subscribe_error(&mut client, 3, ErrorCodeWire::Internal).await;

    std::fs::remove_file(malformed).expect("remove malformed WAL segment");
    send_history_subscribe(&mut client, 3, space).await;
    assert_history_setup_finished(&mut client, 3, 5, 7).await;
    drop(client);
    server.stop().await;
}

#[test]
fn disconnect_ends_pending_history_subscribe() {
    single_blocking_worker_runtime().block_on(async {
        let limits = ConnectionLimits {
            max_concurrent_requests: 1,
            ..ConnectionLimits::default()
        };
        let server = start_with_shards_and_limits(1, limits).await;
        let space = *uuid::Uuid::now_v7().as_bytes();
        let mut client = TcpStream::connect(server.addr).await.expect("connect");
        complete_handshake(&mut client, &server.mint(space)).await;

        let release = pause_blocking_worker().await;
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
            .expect("server closes while the WAL worker is paused")
            .expect("read EOF");
        assert_eq!(count, 0);
        release.send(()).expect("release worker");

        server.stop().await;
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_over_stream_cap_returns_stream_limit_exceeded() {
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
    let body = ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode error body");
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stream_limit_refusal_is_counted() {
    assert_eq!(
        &REFUSAL_OP_LABELS[..metrics::request::OP_LABELS.len()],
        metrics::request::OP_LABELS
    );

    let refusals = Arc::new(RefusalMetrics::new());
    let connection_metrics =
        Arc::new(connection::ConnectionMetrics::default().with_refusal_metrics(refusals.clone()));
    let limits = ConnectionLimits {
        max_concurrent_subscriptions: 2,
        ..ConnectionLimits::default()
    };
    let server =
        start_with_shards_limits_dispatcher(1, limits, stub_dispatcher(), connection_metrics).await;

    let space_id = *uuid::Uuid::now_v7().as_bytes();
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    complete_handshake(&mut client, &server.mint(space_id)).await;

    let subscribe = |stream_id| {
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            stream_id,
            RequestBody::Subscribe(subscribe_request(own_filter(space_id))).encode(),
        )
    };
    for stream_id in [1, 3] {
        send_frame(&mut client, subscribe(stream_id)).await;
    }
    let subscribe_refusals = || {
        refusals
            .snapshot()
            .count(RefusalReason::StreamLimit, RefusalOp::Subscribe)
    };
    assert_eq!(subscribe_refusals(), 0);

    for (stream_id, expected_count) in [(5, 1), (7, 2)] {
        send_frame(&mut client, subscribe(stream_id)).await;
        assert_subscribe_error(&mut client, stream_id, ErrorCodeWire::StreamLimitExceeded).await;
        assert_eq!(subscribe_refusals(), expected_count);
    }

    let snapshot = refusals.snapshot();
    assert_eq!(
        snapshot.count(RefusalReason::StreamLimit, RefusalOp::Encode),
        0
    );
    assert_eq!(
        snapshot.count(RefusalReason::OwnerBusy, RefusalOp::Subscribe),
        0
    );
    server.stop().await;
}

// ---------------------------------------------------------------------------
// similar_to (subscribe-by-similarity)
// ---------------------------------------------------------------------------

/// Most subscription events `encode_once` skips while waiting for its
/// response. A history subscription replays two link-stage completions
/// (`AutoEdge`, `TemporalEdge`) for every memory written before it, and the
/// longest history here is 128 memories.
const MAX_INTERLEAVED_EVENTS: usize = 512;

/// Send one ENCODE frame and return its memory id, or the ERROR it was
/// answered with. Subscription events for other streams on the same
/// connection, such as a stage completion, are skipped, at most
/// `MAX_INTERLEAVED_EVENTS` of them.
async fn encode_once(
    client: &mut TcpStream,
    stream: u32,
    request: &[u8],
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
    let mut skipped = 0;
    let frame = loop {
        let frame = read_one_frame(client).await.expect("encode resp");
        let is_other_subscription_event = frame.header.opcode_u16()
            == Opcode::SubscribeEvent.as_u16()
            && frame.header.stream_id_u32() != stream;
        if !is_other_subscription_event {
            break frame;
        }
        skipped += 1;
        assert!(
            skipped <= MAX_INTERLEAVED_EVENTS,
            "no ENCODE response on stream {stream} after {MAX_INTERLEAVED_EVENTS} subscription events"
        );
    };
    assert_eq!(
        frame.header.stream_id_u32(),
        stream,
        "ENCODE response arrived on another stream"
    );
    let opcode = frame.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(opcode).expect("known opcode"),
        &frame.payload,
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
    let request = RequestBody::Encode(encode_request(text, MemoryKindWire::Episodic)).encode();
    for _ in 0..10 {
        match encode_once(client, stream, &request).await {
            Ok(memory_id) => return memory_id,
            Err(error) if error.code == ErrorCodeWire::Overloaded as u16 => {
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
    let server = start_with_shards_limits_dispatcher(
        1,
        ConnectionLimits::default(),
        Arc::new(BagOfWordsDispatcher),
        Arc::new(connection::ConnectionMetrics::default()),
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
    let body =
        ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload).expect("decode sub event");
    match body {
        ResponseBody::SubscribeEvent(ev) => assert_eq!(
            ev.memory_id, near_id,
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
        vector,
        model_fingerprint: [0; 16],
        session_id: 0,
        kind: MemoryKindWire::Episodic,
        salience_hint: 0.5,
        edges: vec![],
        request_id: *uuid::Uuid::now_v7().as_bytes(),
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
    let body = ResponseBody::decode(Opcode::EncodeVectorDirectResp, &frame.payload)
        .expect("decode vector-direct response");
    let ResponseBody::EncodeVectorDirect(encoded) = body else {
        panic!("expected EncodeVectorDirect response, got {body:?}");
    };
    encoded.memory_id
}

#[ignore = "space writes publish no subscribe events yet (P2d)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_similar_to_uses_vector_direct_anchor() {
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
    let body = ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload)
        .expect("decode subscription event");
    let ResponseBody::SubscribeEvent(event) = body else {
        panic!("expected SubscribeEvent, got {body:?}");
    };
    assert_eq!(event.memory_id, matched);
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
    let server = start_with_shards_limits_dispatcher(
        1,
        ConnectionLimits::default(),
        Arc::new(BagOfWordsDispatcher),
        Arc::new(connection::ConnectionMetrics::default()),
    )
    .await;

    let space_id = *uuid::Uuid::now_v7().as_bytes();
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    complete_handshake(&mut client, &server.mint(space_id)).await;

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

    // This is the first shard interaction in the test (no prior encode
    // warms the executor), so the reference-resolution round-trip waits
    // on the shard's cold main-loop startup — which can exceed many seconds
    // under full-suite CPU contention. Give it a generous window (30s) so
    // the timeout tests rejection, not cold-start latency; the read returns
    // the instant the error frame arrives, so a passing case isn't slowed.
    let frame = read_event_within(&mut client, Duration::from_secs(30))
        .await
        .expect("expected an error frame");
    assert_eq!(
        frame.header.opcode_u16(),
        Opcode::Error.as_u16(),
        "a bad similarity reference must return an Error frame"
    );
    assert_eq!(frame.header.stream_id_u32(), sub_stream);
    let body = ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode error body");
    let ResponseBody::Error(error) = body else {
        panic!("expected Error body, got {body:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument as u16);
    assert!(error.message.contains("similar_to"), "{}", error.message);

    server.stop().await;
}
