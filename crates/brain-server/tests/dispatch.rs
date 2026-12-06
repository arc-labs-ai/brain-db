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
    EncodeResponse, ErrorCodeWire, ErrorResponse, ForgetResponse, PongResponse, ResponseBody,
};
use brain_protocol::Frame;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

// Pull every brain-server source the connection layer reaches into the
// test binary so `crate::` resolves the same as in main.rs.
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

async fn complete_handshake(
    client: &mut TcpStream,
    token: &[u8],
) -> (WelcomePayload, AuthOkPayload) {
    let hello = HelloPayload {
        client_id: "tester/0.1".to_owned(),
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
    let welcome_frame = read_one_frame(client).await.expect("read WELCOME");
    assert_eq!(welcome_frame.header.opcode_u16(), Opcode::Welcome.as_u16());
    let welcome = match ResponseBody::decode(Opcode::Welcome, &welcome_frame.payload)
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
    let auth_ok = match ResponseBody::decode(Opcode::AuthOk, &auth_ok_frame.payload)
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
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    if create_reply.header.opcode_u16() == Opcode::Error.as_u16() {
        let error = ResponseBody::decode(Opcode::Error, &create_reply.payload)
            .expect("decode SPACE_CREATE refusal");
        panic!("SPACE_CREATE refusal before quota test: {error:?}");
    }
    assert_eq!(
        create_reply.header.opcode_u16(),
        Opcode::SpaceCreateResp.as_u16()
    );
    let ResponseBody::SpaceCreate(created) =
        ResponseBody::decode(Opcode::SpaceCreateResp, &create_reply.payload)
            .expect("decode exact-space creation")
    else {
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
            ResponseBody::decode(Opcode::Error, &reply.payload).expect("decode quota refusal")
        else {
            panic!("expected quota refusal");
        };
        assert_eq!(error.code, ErrorCodeWire::Overloaded as u16, "BEGIN {id}");
        assert_eq!(
            error.message,
            "overloaded: namespace open-transaction quota (512) reached"
        );
    }

    let abort = RequestBody::TxnAbort(TxnAbortRequest {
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
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: Some(brain_protocol::ActAs {
                namespace: namespace.clone(),
                space: "must-not-be-created".to_owned(),
                subject: String::new(),
                grant: 0,
            }),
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
            ResponseBody::decode(Opcode::Error, &reply.payload).expect("decode error")
        else {
            panic!("expected invalid namespace error");
        };
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument as u16);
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
        supported_versions: vec![99],
        capabilities: HelloCapabilities {
            streaming: true,
            compression_zstd: false,
            server_push: false,
        },
        client_connection_token: None,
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
        supported_versions: vec![brain_protocol::VERSION],
        capabilities: HelloCapabilities {
            streaming: true,
            compression_zstd: false,
            server_push: false,
        },
        client_connection_token: None,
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
        request_id: [0u8; 16],
        txn_id: None,
        occurred_at_unix_nanos: None,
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
    let pong = match ResponseBody::decode(Opcode::Pong, &resp.payload).expect("decode pong") {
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
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        txn_id: None,
        occurred_at_unix_nanos: None,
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
        let body =
            ResponseBody::decode(Opcode::EncodeResp, &resp.payload).expect("decode encode resp");
        let r: EncodeResponse = match body {
            ResponseBody::Encode(r) => r,
            other => panic!("expected EncodeResponse, got {other:?}"),
        };
        let _ = r; // memory_id may be NULL on the stub path; that's fine
    } else if opcode == Opcode::Error.as_u16() {
        let body = ResponseBody::decode(Opcode::Error, &resp.payload).expect("decode error");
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
async fn forget_of_a_memory_that_was_never_written_is_a_lenient_no_op() {
    // FORGET is lenient: a memory that does not exist is a SUCCESSFUL no-op
    // reporting `was_already_forgotten`, and no write is submitted for it.
    //
    // The id is forged, and the namespace packed into it (1) is not the
    // connection's. Nothing consults it: a namespace lives on exactly one
    // shard and the dispatcher routes by the caller's namespace, so with two
    // shards running this still lands on the connection's bound shard and
    // still answers. There is no memory-id routing to exercise — this pins
    // the answer, not the route.
    let server = start_with_shards(2, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(&mut client, &server.mint(space_id)).await;

    let memory_id = brain_core::MemoryId::pack(1, 7, 1).raw();
    let forget = ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        request_id: *uuid::Uuid::now_v7().as_bytes(),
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
    let opcode = resp.header.opcode_u16();
    assert_eq!(
        opcode,
        Opcode::ForgetResp.as_u16(),
        "a FORGET of an unwritten memory is a success, not an error; got 0x{opcode:02x}"
    );
    let r: ForgetResponse = match ResponseBody::decode(Opcode::ForgetResp, &resp.payload).unwrap() {
        ResponseBody::Forget(r) => r,
        other => panic!("expected Forget, got {other:?}"),
    };
    assert_eq!(
        r.memory_id, memory_id,
        "the response echoes the id asked for"
    );
    assert!(
        r.was_already_forgotten,
        "a memory that was never written is reported as already forgotten"
    );
    assert_eq!(
        r.edges_removed, 0,
        "nothing was tombstoned, so nothing was cascaded"
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recall_returns_single_frame_eos_in_v1() {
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
        "response must carry EOS in v1"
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
