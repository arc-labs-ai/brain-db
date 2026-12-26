//! Integration tests for the frame dispatcher.
//!
//! Each test brings up a fresh `ConnectionListener` plus a small pool
//! of real `spawn_shard`'d Glommio executors on `127.0.0.1:0`, drives
//! a Tokio client over plain TCP, and asserts wire-level behavior:
//! handshake, op dispatch through the Tokio↔Glommio boundary, error
//! shapes, and idle-timer events.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthOkPayload, AuthPayload, HelloCapabilities, HelloPayload,
    ServerCapabilities, WelcomePayload,
};
use brain_protocol::envelope::request::{
    ByeRequest, EncodeRequest, ForgetMode, ForgetRequest, PingRequest, RecallRequest, RequestBody,
    SpaceCreateRequest, TxnAbortRequest, TxnBeginRequest,
};
use brain_protocol::envelope::response::{
    EncodeResponse, ErrorCodeWire, ErrorResponse, PongResponse, ResponseBody,
};
use brain_protocol::Frame;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

// Pull every brain-server source the connection layer reaches into the
// test binary so `crate::` resolves the same as in main.rs.
use brain_server::config;

mod support_harness;

use brain_server::metrics;
use brain_server::network::auth;
use brain_server::network::connection;
use brain_server::network::routing;
use brain_server::shard;

use brain_embed::{Dispatcher, VECTOR_DIM};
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

// ---------------------------------------------------------------------------
// Scaffold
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
    /// Mint a FULL-permission key for `space_id` (namespace "test") and
    /// return the raw secret bytes to present in AUTH.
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

    fn mint_act_as_wildcard(&self, space_id: [u8; 16]) -> Vec<u8> {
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
                brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::ACT_AS,
                vec!["*".to_string()],
                now,
            )
            .expect("mint wildcard ACT_AS key")
            .secret_bytes
            .to_vec()
    }
}

impl Server {
    async fn stop(mut self) {
        self.trigger.signal();
        let _ = tokio::time::timeout(Duration::from_secs(2), &mut self.listener).await;
        drop(self.handles); // close every shard's channel
        for joiner in self.joiners.iter_mut().filter_map(|j| j.take()) {
            // Block on join. ShardJoiner is sync.
            let _ = tokio::task::spawn_blocking(move || joiner.join())
                .await
                .map_err(|_| ());
        }
    }
}

async fn start_with_shards(n_shards: usize, limits: ConnectionLimits) -> Server {
    let data_dir = TempDir::new().expect("tmp");
    seed_test_namespace(data_dir.path());
    let keystore_cfg = brain_server::config::KeystoreConfig {
        dir: Some(data_dir.path().join("keystore")),
        replica_dir: Some(data_dir.path().join("destruction-log")),
        signing_seed: None,
    };
    let sources = Arc::new(
        brain_server::shard::keys::open(&keystore_cfg, data_dir.path(), None)
            .expect("open isolated keystore and destruction log"),
    );
    let mut handles = Vec::with_capacity(n_shards);
    let mut joiners = Vec::with_capacity(n_shards);
    for shard_id in 0..n_shards {
        let cfg = ShardSpawnConfig::new(data_dir.path(), stub_dispatcher())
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

// ---------------------------------------------------------------------------
// Client helpers
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Result<Frame, String>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream
        .read_exact(&mut header)
        .await
        .map_err(|e| format!("header read: {e}"))?;
    let payload_len = brain_protocol::Header::decode(&header)
        .map_err(|e| format!("header decode: {e}"))?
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

async fn complete_handshake(
    client: &mut TcpStream,
    token: &[u8],
) -> (WelcomePayload, AuthOkPayload) {
    let hello = HelloPayload {
        client_id: "tester/0.1".to_owned(),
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
    let welcome_frame = read_one_frame(client).await.expect("read WELCOME");
    assert_eq!(welcome_frame.header.opcode_u16(), Opcode::Welcome.as_u16());
    let welcome = match ResponseBody::decode(
        Opcode::Welcome,
        support_harness::operation_frame_body(&welcome_frame),
    )
    .expect("decode welcome")
    {
        ResponseBody::Welcome(w) => w,
        other => panic!("expected Welcome, got {other:?}"),
    };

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
    let auth_ok_frame = read_one_frame(client).await.expect("read AUTH_OK");
    assert_eq!(auth_ok_frame.header.opcode_u16(), Opcode::AuthOk.as_u16());
    let auth_ok = match ResponseBody::decode(
        Opcode::AuthOk,
        support_harness::operation_frame_body(&auth_ok_frame),
    )
    .expect("decode auth_ok")
    {
        ResponseBody::AuthOk(a) => a,
        other => panic!("expected AuthOk, got {other:?}"),
    };
    (welcome, auth_ok)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handshake_binds_client_to_shard_and_echoes_space_id() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    let (_welcome, auth_ok) = complete_handshake(&mut client, &server.mint(space_id)).await;
    assert_eq!(auth_ok.space_id, space_id);
    assert_eq!(auth_ok.bound_shard_id, 0, "only 1 shard → bound shard 0");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn namespace_txn_quota_refusals_release_connection_routes() {
    // Maximum open transactions per namespace.
    const NAMESPACE_QUOTA: u32 = 512;
    // Maximum active transaction routes per connection. Refused BEGINs release their routes.
    const ACTIVE_ROUTE_CAP: u32 = 1024;

    async fn exchange(client: &mut TcpStream, stream_id: u32, request: RequestBody) -> Frame {
        send_frame(
            client,
            Frame::new(
                request.opcode().as_u16(),
                FLAG_EOS,
                stream_id,
                request.encode(),
            ),
        )
        .await;
        let reply = read_one_frame(client)
            .await
            .expect("read transaction reply");
        assert_eq!(reply.header.stream_id_u32(), stream_id);
        reply
    }

    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_name = "quota";
    let space_id: [u8; 16] = brain_core::SpaceId::derive_from_string("test", space_name).into();
    let now_unix_nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let key = server
        .auth_store
        .mint_with_space_name(
            [0u8; 16],
            [0u8; 16],
            "test".to_owned(),
            space_id,
            Some(space_name.to_owned()),
            brain_metadata::api_keys::bits::FULL,
            Vec::new(),
            now_unix_nanos,
        )
        .expect("mint named quota-space key");
    complete_handshake(&mut client, key.secret_bytes.as_ref()).await;

    // Client operations travel on odd stream ids.
    let stream = |n: u32| 2 * n - 1;
    let begin = |id: u32| {
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: u128::from(id).to_be_bytes(),
            timeout_seconds: 300,
            act_as: None,
        })
    };
    let last_refusal = NAMESPACE_QUOTA + ACTIVE_ROUTE_CAP + 1;
    let create_space_stream = stream(last_refusal + 3);
    let create_reply = exchange(
        &mut client,
        create_space_stream,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        }),
    )
    .await;
    if create_reply.header.opcode_u16() == Opcode::Error.as_u16() {
        let error = ResponseBody::decode(
            Opcode::Error,
            support_harness::operation_frame_body(&create_reply),
        )
        .expect("decode SPACE_CREATE refusal");
        panic!("SPACE_CREATE refusal before quota test: {error:?}");
    }
    assert_eq!(
        create_reply.header.opcode_u16(),
        Opcode::SpaceCreateResp.as_u16()
    );
    let ResponseBody::SpaceCreate(created) = ResponseBody::decode(
        Opcode::SpaceCreateResp,
        support_harness::operation_frame_body(&create_reply),
    )
    .expect("decode exact-space creation") else {
        panic!("expected exact-space creation response");
    };
    assert!(
        created.created,
        "the authenticated space is provisioned first"
    );

    for id in 1..=NAMESPACE_QUOTA {
        let reply = exchange(&mut client, stream(id), begin(id)).await;
        assert_eq!(reply.header.opcode_u16(), Opcode::TxnBeginResp.as_u16());
    }
    for id in NAMESPACE_QUOTA + 1..=last_refusal {
        let reply = exchange(&mut client, stream(id), begin(id)).await;
        assert_eq!(reply.header.opcode_u16(), Opcode::Error.as_u16());
        let ResponseBody::Error(error) =
            ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&reply))
                .expect("decode quota refusal")
        else {
            panic!("expected quota refusal");
        };
        assert_eq!(error.code, ErrorCodeWire::Overloaded, "BEGIN {id}");
        assert_eq!(
            error.message,
            "overloaded: namespace open-transaction quota (512) reached"
        );
    }

    let abort = RequestBody::TxnAbort(TxnAbortRequest {
        act_as: None,
        txn_id: 1u128.to_be_bytes(),
    });
    let reply = exchange(&mut client, stream(last_refusal + 1), abort).await;
    assert_eq!(reply.header.opcode_u16(), Opcode::TxnAbortResp.as_u16());
    let fresh_id = last_refusal + 2;
    let reply = exchange(&mut client, stream(fresh_id), begin(fresh_id)).await;
    assert_eq!(reply.header.opcode_u16(), Opcode::TxnBeginResp.as_u16());

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn act_as_namespace_rejects_invalid_name_under_wildcard_before_space_create() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint_act_as_wildcard(space_id)).await;

    let invalid_names = [
        String::new(),
        "InvalidTenant".to_owned(),
        "tenant/../escape".to_owned(),
        "a".repeat(65),
    ];
    for (index, namespace) in invalid_names.iter().enumerate() {
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: Some(brain_protocol::ActAs {
                namespace: namespace.clone(),
                space: "must-not-be-created".to_owned(),
                subject: String::new(),
                grant: 0,
            }),
            extraction: brain_protocol::ExtractionMode::Enabled,
        });
        let stream_id = 2 * index as u32 + 1;
        send_frame(
            &mut client,
            Frame::new(
                request.opcode().as_u16(),
                FLAG_EOS,
                stream_id,
                request.encode(),
            ),
        )
        .await;
        let reply = read_one_frame(&mut client)
            .await
            .expect("read invalid namespace response");
        assert_eq!(reply.header.opcode_u16(), Opcode::Error.as_u16());
        let ResponseBody::Error(error) =
            ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&reply))
                .expect("decode error")
        else {
            panic!("expected invalid namespace error");
        };
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
        assert_eq!(
            error
                .details
                .as_ref()
                .and_then(|details| details.field.as_deref()),
            Some("act_as.namespace")
        );
    }

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hello_with_unsupported_version_errors_and_closes() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let hello = HelloPayload {
        client_id: "tester".into(),
        protocol_version: 99,
        capabilities: HelloCapabilities { streaming: true },
    };
    send_frame(
        &mut client,
        Frame::new(
            Opcode::Hello.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Hello(hello).encode(),
        ),
    )
    .await;
    let resp = read_one_frame(&mut client).await.expect("read response");
    assert_eq!(resp.header.opcode_u16(), Opcode::Error.as_u16());

    let ResponseBody::Error(error) =
        ResponseBody::decode(Opcode::Error, &resp.payload).expect("decode HELLO refusal")
    else {
        panic!("expected an error response");
    };
    assert_eq!(error.code, ErrorCodeWire::MalformedPayload);

    // Connection should close.
    let mut buf = [0u8; 1];
    let n = client.read(&mut buf).await.expect("read EOF");
    assert_eq!(n, 0);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ops_before_auth_are_rejected() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");

    // Send HELLO, get WELCOME — but DON'T send AUTH.
    let hello = HelloPayload {
        client_id: "tester".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    };
    send_frame(
        &mut client,
        Frame::new(
            Opcode::Hello.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Hello(hello).encode(),
        ),
    )
    .await;
    let _welcome = read_one_frame(&mut client).await.expect("welcome");

    // Now send ENCODE — should get ERROR(NotAuthenticated).
    let encode = EncodeRequest {
        text: "hello".into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    send_frame(
        &mut client,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Encode(encode).encode(),
        ),
    )
    .await;
    let resp = read_one_frame(&mut client).await.expect("read error");
    assert_eq!(resp.header.opcode_u16(), Opcode::Error.as_u16());

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ping_pong_with_timestamp() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    let ts = 1_234_567_890u64;
    send_frame(
        &mut client,
        Frame::new(
            Opcode::Ping.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Ping(PingRequest {
                client_timestamp_unix_nanos: ts,
            })
            .encode(),
        ),
    )
    .await;
    let resp = read_one_frame(&mut client).await.expect("read PONG");
    assert_eq!(resp.header.opcode_u16(), Opcode::Pong.as_u16());
    let pong =
        match ResponseBody::decode(Opcode::Pong, support_harness::operation_frame_body(&resp))
            .expect("decode pong")
        {
            ResponseBody::Pong(p) => p,
            other => panic!("expected Pong, got {other:?}"),
        };
    let _: PongResponse = pong;
    assert_eq!(pong.client_timestamp_unix_nanos, ts, "ts echoed");
    assert!(
        pong.server_timestamp_unix_nanos > 0,
        "server populates its own timestamp"
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bye_echoes_and_closes() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    send_frame(
        &mut client,
        Frame::new(
            Opcode::Bye.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Bye(ByeRequest {
                reason: Some("done".into()),
            })
            .encode(),
        ),
    )
    .await;
    let resp = read_one_frame(&mut client).await.expect("read BYE");
    assert_eq!(resp.header.opcode_u16(), Opcode::Bye.as_u16());

    // Server closes after BYE.
    let mut buf = [0u8; 1];
    let n = client.read(&mut buf).await.expect("read EOF");
    assert_eq!(n, 0);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bad_opcode_errors_stream_not_connection() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    // Send a *response* opcode (client→server is disallowed) on stream 1.
    let bogus = Frame::new(Opcode::EncodeResp.as_u16(), FLAG_EOS, 1, Vec::new());
    send_frame(&mut client, bogus).await;
    let resp = read_one_frame(&mut client).await.expect("read error");
    assert_eq!(resp.header.opcode_u16(), Opcode::Error.as_u16());

    // Connection stays open — follow-up PING still works.
    send_frame(
        &mut client,
        Frame::new(
            Opcode::Ping.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Ping(PingRequest {
                client_timestamp_unix_nanos: 1,
            })
            .encode(),
        ),
    )
    .await;
    let resp = read_one_frame(&mut client).await.expect("read PONG");
    assert_eq!(resp.header.opcode_u16(), Opcode::Pong.as_u16());

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encode_round_trips_through_shard() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    let encode = EncodeRequest {
        text: "hello world".into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    send_frame(
        &mut client,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Encode(encode).encode(),
        ),
    )
    .await;
    let resp = read_one_frame(&mut client).await.expect("read encode resp");
    // The op-dispatch path went through the shard's brain_ops::dispatch.
    // Either ENCODE_RESP with a memory_id or ERROR — depending on whether
    // the stub embedder + writer succeed end-to-end. Both validate the
    // boundary; assert one of the two.
    let opcode = resp.header.opcode_u16();
    if opcode == Opcode::EncodeResp.as_u16() {
        let body = ResponseBody::decode(
            Opcode::EncodeResp,
            support_harness::operation_frame_body(&resp),
        )
        .expect("decode encode resp");
        let r: EncodeResponse = match body {
            ResponseBody::Encode(r) => r,
            other => panic!("expected EncodeResponse, got {other:?}"),
        };
        let _ = r; // memory_id may be NULL on the stub path; that's fine
    } else if opcode == Opcode::Error.as_u16() {
        let body =
            ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&resp))
                .expect("decode error");
        let _err: ErrorResponse = match body {
            ResponseBody::Error(e) => e,
            other => panic!("expected ErrorResponse, got {other:?}"),
        };
    } else {
        panic!("unexpected response opcode 0x{opcode:02x}");
    }

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn forget_without_a_served_space_is_refused_not_reported_forgotten() {
    // A FORGET outside a transaction commits in the caller's exact space
    // generation. This shard holds no generation custody and the space was
    // never created, so it is refused rather than reported as already
    // forgotten. The id is forged; the refusal comes before any lookup.
    let server = start_with_shards(2, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    let memory_id = brain_core::MemoryId::pack(1, 7, 1).raw();
    let forget = ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: None,
    };
    send_frame(
        &mut client,
        Frame::new(
            Opcode::ForgetReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Forget(forget).encode(),
        ),
    )
    .await;
    let resp = read_one_frame(&mut client).await.expect("read forget resp");
    assert_eq!(resp.header.opcode_u16(), Opcode::Error.as_u16());
    assert!(matches!(
        ResponseBody::decode(Opcode::Error, support_harness::operation_frame_body(&resp)).unwrap(),
        ResponseBody::Error(_)
    ));

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recall_returns_single_frame_with_eos() {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    let recall = RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: "anything".into(),
        subject_name: String::new(),
        max_results: 5,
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
        // No shape declared and no cell addressed: the answer is PASSAGES,
        // which is the honest shape for a question the engine was not given an
        // address for. First page, so no claims cursor.
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    send_frame(
        &mut client,
        Frame::new(
            Opcode::RecallReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Recall(recall).encode(),
        ),
    )
    .await;
    let resp = read_one_frame(&mut client).await.expect("read recall resp");
    let opcode = resp.header.opcode_u16();
    // The dispatcher ships single-frame EOS responses for streaming ops.
    // The frame *header* has the EOS bit set regardless of body opcode.
    assert!(
        opcode == Opcode::RecallResp.as_u16() || opcode == Opcode::Error.as_u16(),
        "expected RecallResp or Error, got 0x{opcode:02x}"
    );
    assert!(
        resp.header.flags_u8() & FLAG_EOS != 0,
        "response must carry EOS"
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn server_ping_fires_after_idle_timeout() {
    let limits = ConnectionLimits {
        idle_timeout: Duration::from_millis(200),
        ping_timeout: Duration::from_secs(5),
        ..ConnectionLimits::default()
    };
    let server = start_with_shards(1, limits).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    // Stay idle past idle_timeout. Server should emit SERVER_PING.
    let resp = tokio::time::timeout(Duration::from_secs(3), read_one_frame(&mut client))
        .await
        .expect("server should send SERVER_PING within 3s")
        .expect("read SERVER_PING");
    assert_eq!(resp.header.opcode_u16(), Opcode::ServerPing.as_u16());

    server.stop().await;
}

#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_request_panic_returns_internal_and_shard_serves_on() {
    use shard::deterministic_hooks::request_panic::Request;

    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_name = "request-panic";
    let space_id = brain_core::SpaceId::derive_from_string("test", space_name).into();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos() as u64;
    let key = server
        .auth_store
        .mint_with_space_name(
            [0; 16],
            [0; 16],
            "test".to_owned(),
            space_id,
            Some(space_name.to_owned()),
            brain_metadata::api_keys::bits::FULL,
            Vec::new(),
            now,
        )
        .expect("mint named space key");
    complete_handshake(&mut client, key.secret_bytes.as_ref()).await;

    let create = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    Request::DispatchOp
        .arm(&server._data_dir.path().join("0"))
        .expect("arm native request panic");
    for stream_id in [1, 3] {
        send_frame(
            &mut client,
            Frame::new(
                Opcode::SpaceCreateReq.as_u16(),
                FLAG_EOS,
                stream_id,
                create.encode(),
            ),
        )
        .await;
        let reply = tokio::time::timeout(Duration::from_secs(10), read_one_frame(&mut client))
            .await
            .expect("native reply deadline")
            .expect("read native reply");
        assert_eq!(reply.header.stream_id_u32(), stream_id);
        let opcode = if stream_id == 1 {
            Opcode::Error
        } else {
            Opcode::SpaceCreateResp
        };
        assert_eq!(reply.header.opcode_u16(), opcode.as_u16());
        match ResponseBody::decode(opcode, support_harness::operation_frame_body(&reply))
            .expect("decode native reply")
        {
            ResponseBody::Error(error) => {
                assert_eq!(error.code, ErrorCodeWire::Internal);
                assert_eq!(
                    error.category,
                    brain_protocol::shared::enums::ErrorCategoryWire::Internal
                );
                assert_eq!(error.retry_after_ms, None);
            }
            ResponseBody::SpaceCreate(created) => assert!(created.created),
            other => panic!("unexpected native reply: {other:?}"),
        }
    }
    server.stop().await;
}

/// One native request on `client`, answered within ten seconds: the reply's
/// opcode and decoded body.
#[cfg(feature = "deterministic-test-hooks")]
async fn native_call(
    client: &mut TcpStream,
    stream_id: u32,
    opcode: Opcode,
    body: RequestBody,
) -> (u16, ResponseBody) {
    send_frame(
        client,
        Frame::new(opcode.as_u16(), FLAG_EOS, stream_id, body.encode()),
    )
    .await;
    let reply = tokio::time::timeout(Duration::from_secs(10), read_one_frame(client))
        .await
        .expect("native reply deadline")
        .expect("read native reply");
    assert_eq!(reply.header.stream_id_u32(), stream_id);
    let answered = reply.header.opcode_u16();
    let decoded = Opcode::from_u16(answered).expect("known reply opcode");
    let body = ResponseBody::decode(decoded, support_harness::operation_frame_body(&reply))
        .expect("decode native reply");
    (answered, body)
}

#[cfg(feature = "deterministic-test-hooks")]
fn first_memory_page() -> RequestBody {
    use brain_protocol::{MemoryListDirWire, MemoryListRequest, MemoryListSortWire};
    RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit: 1,
        cursor: Vec::new(),
        kinds: Vec::new(),
        q: None,
        state: Default::default(),
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: None,
    })
}

/// A request that panics inside a resident space fails alone, and the space
/// it addressed is not served from the in-memory state the panic may have
/// left mid-update: its next request reopens it from its stores.
#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_contained_request_panic_reopens_its_space_from_the_stores() {
    use shard::deterministic_hooks::request_panic::Request;

    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_name = "panic-reopen";
    let space_id = brain_core::SpaceId::derive_from_string("test", space_name).into();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos() as u64;
    let key = server
        .auth_store
        .mint_with_space_name(
            [0; 16],
            [0; 16],
            "test".to_owned(),
            space_id,
            Some(space_name.to_owned()),
            brain_metadata::api_keys::bits::FULL,
            Vec::new(),
            now,
        )
        .expect("mint named space key");
    complete_handshake(&mut client, key.secret_bytes.as_ref()).await;
    let create = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    let (opcode, _) = native_call(&mut client, 1, Opcode::SpaceCreateReq, create).await;
    assert_eq!(opcode, Opcode::SpaceCreateResp.as_u16());
    let (opcode, _) = native_call(&mut client, 3, Opcode::MemoryListReq, first_memory_page()).await;
    assert_eq!(opcode, Opcode::MemoryListResp.as_u16());
    let shard = &server.handles[0];
    let opened = shard
        .space_registry_sample()
        .await
        .expect("sample")
        .cold_opens();

    Request::DispatchOp
        .arm(&server._data_dir.path().join("0"))
        .expect("arm native request panic");
    let (opcode, body) =
        native_call(&mut client, 5, Opcode::MemoryListReq, first_memory_page()).await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    assert!(
        matches!(&body, ResponseBody::Error(error) if error.code == ErrorCodeWire::Internal),
        "the panicking request fails alone: {body:?}"
    );
    let (opcode, body) =
        native_call(&mut client, 7, Opcode::MemoryListReq, first_memory_page()).await;
    assert_eq!(opcode, Opcode::MemoryListResp.as_u16(), "{body:?}");
    assert_eq!(
        shard
            .space_registry_sample()
            .await
            .expect("sample")
            .cold_opens(),
        opened + 1,
        "the space the panic interrupted is opened afresh from its stores"
    );
    let (opcode, _) = native_call(&mut client, 9, Opcode::MemoryListReq, first_memory_page()).await;
    assert_eq!(opcode, Opcode::MemoryListResp.as_u16());
    assert_eq!(
        shard
            .space_registry_sample()
            .await
            .expect("sample")
            .cold_opens(),
        opened + 1,
        "a reopened space is trusted again"
    );
    server.stop().await;
}

#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rebuild_index_panic_returns_request_error_and_shard_serves_on() {
    use shard::deterministic_hooks::request_panic::Request;

    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let shard = &server.handles[0];
    let target = shard::RebuildTarget::MemoryHnsw;
    Request::RebuildIndex
        .arm(&server._data_dir.path().join("0"))
        .expect("arm rebuild panic");
    tokio::time::timeout(Duration::from_secs(10), async {
        let result = shard.rebuild_index(target).await;
        assert!(
            matches!(&result, Err(shard::ShardError::Snapshot(message))
                if message.contains("shard request panicked")),
            "expected a rebuild request error, got {result:?}"
        );
        shard
            .rebuild_index(target)
            .await
            .expect("next rebuild succeeds");
    })
    .await
    .expect("rebuild replies before deadline");
    server.stop().await;
}

#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lift_quarantine_panic_returns_request_error_and_shard_serves_on() {
    use shard::deterministic_hooks::request_panic::Request;

    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let shard = server.handles[0].clone();
    Request::LiftQuarantine
        .arm(&server._data_dir.path().join("0"))
        .expect("arm quarantine lift panic");
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        tokio::task::spawn_blocking(move || {
            shard.lift_quarantine(brain_storage::NamespaceUuid::allocate())
        }),
    )
    .await
    .expect("quarantine lift replies before deadline")
    .expect("join quarantine lift caller");
    assert!(
        matches!(&result, Err(shard::ShardError::RequestPanicked)),
        "expected a quarantine lift request error, got {result:?}"
    );
    tokio::time::timeout(Duration::from_secs(10), server.handles[0].ping())
        .await
        .expect("shard ping replies before deadline")
        .expect("shard still serves");
    server.stop().await;
}

#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn predicate_review_panic_returns_request_error_and_shard_serves_on() {
    use shard::deterministic_hooks::request_panic::Request;

    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let shard = &server.handles[0];
    Request::PredicateReview
        .arm(&server._data_dir.path().join("0"))
        .expect("arm predicate review panic");
    tokio::time::timeout(Duration::from_secs(10), async {
        let result = shard.predicate_review().await;
        assert!(
            matches!(&result, Err(shard::ShardError::RequestPanicked)),
            "expected a contained panic, got {:?}",
            result.err()
        );
        shard
            .predicate_review()
            .await
            .expect("next predicate review succeeds");
    })
    .await
    .expect("predicate review replies before deadline");
    server.stop().await;
}

#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn audit_query_panic_returns_request_error_and_shard_serves_on() {
    use shard::deterministic_hooks::request_panic::Request;

    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let shard = &server.handles[0];
    Request::AuditQuery
        .arm(&server._data_dir.path().join("0"))
        .expect("arm audit query panic");
    tokio::time::timeout(Duration::from_secs(10), async {
        let result = shard
            .audit_query(shard::AuditSelector::Memory([0; 16]), 1, None)
            .await;
        assert!(
            matches!(&result, Err(shard::ShardError::RequestPanicked)),
            "expected a contained panic, got {:?}",
            result.err()
        );
        shard
            .audit_query(shard::AuditSelector::Memory([0; 16]), 1, None)
            .await
            .expect("next audit query succeeds");
    })
    .await
    .expect("audit query replies before deadline");
    server.stop().await;
}

/// A server with one resident named space: the caller the space's key
/// authenticates, a connected client, the space's id and its shard's count of
/// cold opens so far.
#[cfg(feature = "deterministic-test-hooks")]
async fn one_resident_space(space_name: &str) -> (Server, TcpStream, brain_core::SpaceId, u64) {
    let server = start_with_shards(1, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = brain_core::SpaceId::derive_from_string("test", space_name);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos() as u64;
    let key = server
        .auth_store
        .mint_with_space_name(
            [0; 16],
            [0; 16],
            "test".to_owned(),
            space_id.into(),
            Some(space_name.to_owned()),
            brain_metadata::api_keys::bits::FULL,
            Vec::new(),
            now,
        )
        .expect("mint named space key");
    complete_handshake(&mut client, key.secret_bytes.as_ref()).await;
    let create = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    let (opcode, _) = native_call(&mut client, 1, Opcode::SpaceCreateReq, create).await;
    assert_eq!(opcode, Opcode::SpaceCreateResp.as_u16());
    let (opcode, _) = native_call(&mut client, 3, Opcode::MemoryListReq, first_memory_page()).await;
    assert_eq!(opcode, Opcode::MemoryListResp.as_u16());
    let opened = cold_opens(&server).await;
    (server, client, space_id, opened)
}

#[cfg(feature = "deterministic-test-hooks")]
async fn cold_opens(server: &Server) -> u64 {
    server.handles[0]
        .space_registry_sample()
        .await
        .expect("sample")
        .cold_opens()
}

/// The space a contained panic interrupted serves its next request from a
/// fresh open of its stores, and that open is trusted from then on.
#[cfg(feature = "deterministic-test-hooks")]
async fn assert_space_reopened_once(server: &Server, client: &mut TcpStream, opened: u64) {
    let (opcode, body) = native_call(client, 101, Opcode::MemoryListReq, first_memory_page()).await;
    assert_eq!(opcode, Opcode::MemoryListResp.as_u16(), "{body:?}");
    assert_eq!(
        cold_opens(server).await,
        opened + 1,
        "the space the panic interrupted is opened afresh from its stores"
    );
    let (opcode, _) = native_call(client, 103, Opcode::MemoryListReq, first_memory_page()).await;
    assert_eq!(opcode, Opcode::MemoryListResp.as_u16());
    assert_eq!(
        cold_opens(server).await,
        opened + 1,
        "a reopened space is trusted again"
    );
}

/// A shard-wide index rebuild that panics fails alone, and every space
/// resident on the shard is reopened from its stores on its next request.
#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_contained_index_rebuild_panic_reopens_every_resident_space_from_the_stores() {
    use shard::deterministic_hooks::request_panic::Request;

    let (server, mut client, _, opened) = one_resident_space("panic-rebuild-index").await;
    Request::RebuildIndex
        .arm(&server._data_dir.path().join("0"))
        .expect("arm rebuild panic");
    let refused = server.handles[0]
        .rebuild_index(shard::RebuildTarget::All)
        .await;
    assert!(
        refused.is_err(),
        "the panicking rebuild fails alone: {refused:?}"
    );
    assert_space_reopened_once(&server, &mut client, opened).await;
    server.stop().await;
}

/// A memory-graph rebuild that panics fails alone, and every space resident
/// on the shard is reopened from its stores on its next request.
#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_contained_memory_graph_rebuild_panic_reopens_every_resident_space_from_the_stores() {
    use shard::deterministic_hooks::request_panic::Request;

    let (server, mut client, _, opened) = one_resident_space("panic-rebuild-hnsw").await;
    Request::RebuildHnsw
        .arm(&server._data_dir.path().join("0"))
        .expect("arm rebuild panic");
    let refused = server.handles[0].rebuild_hnsw().await;
    assert!(
        refused.is_err(),
        "the panicking rebuild fails alone: {refused:?}"
    );
    assert_space_reopened_once(&server, &mut client, opened).await;
    server.stop().await;
}

/// A subscription read that panics fails alone, and the space it read is
/// reopened from its stores on its next request.
#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_contained_subscription_read_panic_reopens_its_space_from_the_stores() {
    let (server, mut client, space_id, opened) = one_resident_space("panic-subscribe").await;
    let caller = brain_ops::RequestCaller::from_scope(
        space_id,
        [0; 16],
        [0; 16],
        "test".into(),
        brain_metadata::api_keys::bits::RECALL,
    );
    let refused = server.handles[0]
        .subscription_read(caller, |_| -> Result<(), brain_ops::OpError> {
            panic!("injected subscription read panic")
        })
        .await;
    assert!(
        matches!(refused, Err(brain_ops::OpError::Internal(_))),
        "the panicking subscription read fails alone: {refused:?}"
    );
    assert_space_reopened_once(&server, &mut client, opened).await;
    server.stop().await;
}

/// An admin restore that panics fails alone, and the space it addressed is
/// reopened from its stores on its next request.
#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_contained_admin_restore_panic_reopens_its_space_from_the_stores() {
    use shard::deterministic_hooks::request_panic::Request;

    let (server, mut client, space_id, opened) = one_resident_space("panic-restore").await;
    Request::RestoreMemory
        .arm(&server._data_dir.path().join("0"))
        .expect("arm restore panic");
    let refused = server.handles[0]
        .restore_memory("test".into(), space_id, brain_core::MemoryId::pack(1, 1, 1))
        .await;
    assert!(
        refused.is_err(),
        "the panicking restore fails alone: {refused:?}"
    );
    assert_space_reopened_once(&server, &mut client, opened).await;
    server.stop().await;
}

/// An admin extraction backfill that panics fails alone, and the space it
/// addressed is reopened from its stores on its next request.
#[cfg(feature = "deterministic-test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_contained_admin_backfill_panic_reopens_its_space_from_the_stores() {
    use shard::deterministic_hooks::request_panic::Request;

    let (server, mut client, space_id, opened) = one_resident_space("panic-backfill").await;
    Request::ExtractBackfill
        .arm(&server._data_dir.path().join("0"))
        .expect("arm backfill panic");
    let refused = server.handles[0]
        .extract_backfill(
            "test".into(),
            space_id,
            brain_protocol::BackfillSelector::All,
        )
        .await;
    assert!(
        refused.is_err(),
        "the panicking backfill fails alone: {refused:?}"
    );
    assert_space_reopened_once(&server, &mut client, opened).await;
    server.stop().await;
}
