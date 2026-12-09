//! Integration tests for the connection layer.
//!
//! Linux-only — `brain-server` only links Tokio + rustls on Linux. Each
//! test binds a listener to `127.0.0.1:0`, drives a Tokio client task,
//! and asserts wire-level behavior. Cancellation coverage uses a Glommio shard.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;
#[cfg(feature = "wal-crash-test-hooks")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
#[cfg(feature = "wal-crash-test-hooks")]
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use brain_embed::{Dispatcher, VECTOR_DIM};
#[cfg(feature = "telemetry")]
use brain_ops::metrics::{RefusalMetrics, RefusalOp, RefusalReason};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload, ServerCapabilities,
};
use brain_protocol::envelope::request::{
    CancelStreamRequest, CancellationReason, EncodeRequest, MemoryInspectRequest, RecallRequest,
    RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
use brain_protocol::error::{ErrorCode, ProtocolError};
use brain_protocol::ops::memory::RecallScopeWire;
use brain_protocol::{Frame, Header, HEADER_SIZE, MAX_PAYLOAD_BYTES};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{Notify, Semaphore};
use tracing::field::{Field, Visit};
use tracing::{Event, Instrument as _, Level, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::Layer;

// shard.rs uses `crate::shard_adapters::…`. connection.rs uses
// `crate::dispatch::…`. Pull every source file the connection layer
// reaches into the test binary so `crate::` resolves the same as in
// main.rs. The connection tests don't exercise the shard / adapter /
// dispatch surface directly; silence dead-code noise.
use brain_server::bootstrap::tls;
use brain_server::metrics;
use brain_server::network::auth;
use brain_server::network::connection;
use brain_server::network::routing;
use brain_server::shard;

use connection::{ConnectionLimits, ConnectionListener, ShutdownSignal, ShutdownTrigger, Topology};
use routing::RoutingTable;
use shard::ShardHandle;
use tls::load_server_tls_config;

// ---------------------------------------------------------------------------
// Test scaffold
// ---------------------------------------------------------------------------

struct Server {
    addr: SocketAddr,
    trigger: ShutdownTrigger,
    handle: tokio::task::JoinHandle<std::io::Result<SocketAddr>>,
}

impl Server {
    fn signal(&self) {
        self.trigger.signal();
    }

    async fn stop(self) {
        self.trigger.signal();
        let _ = tokio::time::timeout(Duration::from_secs(2), self.handle)
            .await
            .expect("server task did not exit within 2s");
    }
}

fn empty_topology() -> Topology {
    let auth_store = {
        let tmp = tempfile::TempDir::new().expect("tmpdir");
        let p = tmp.path().join("api_keys.redb");
        let store = Arc::new(crate::auth::AuthStore::open(&p).expect("open auth store"));
        std::mem::forget(tmp);
        store
    };
    Topology {
        shards: Arc::new(Vec::<ShardHandle>::new()),
        routing: Arc::new(arc_swap::ArcSwap::from_pointee(
            RoutingTable::new(1, std::collections::HashMap::new()).expect("routing table"),
        )),
        server_caps: Arc::new(ServerCapabilities::v1_default(
            "brain-server/test",
            vec![AuthMethod::Token],
        )),
        request_metrics: Arc::new(metrics::request::RequestMetrics::new()),
        auth_store,
    }
}

async fn start(
    tls: Option<Arc<tokio_rustls::rustls::ServerConfig>>,
    limits: ConnectionLimits,
) -> Server {
    start_with_topology(tls, limits, empty_topology())
}

fn start_with_topology(
    tls: Option<Arc<tokio_rustls::rustls::ServerConfig>>,
    limits: ConnectionLimits,
    topology: Topology,
) -> Server {
    start_with_connection_metrics(
        tls,
        limits,
        topology,
        Arc::new(connection::ConnectionMetrics::default()),
    )
}

fn start_with_connection_metrics(
    tls: Option<Arc<tokio_rustls::rustls::ServerConfig>>,
    limits: ConnectionLimits,
    topology: Topology,
    connection_metrics: Arc<connection::ConnectionMetrics>,
) -> Server {
    let (trigger, signal) = ShutdownSignal::channel();
    let listener = ConnectionListener::new(
        "127.0.0.1:0".parse().unwrap(),
        tls,
        topology,
        connection_metrics,
        limits,
        signal,
    );
    let bound = listener.bind().expect("bind");
    let addr = bound.local_addr();
    let handle = tokio::spawn(async move { bound.serve().await }.in_current_span());
    Server {
        addr,
        trigger,
        handle,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bind_and_accept_succeeds() {
    let server = start(None, ConnectionLimits::default()).await;

    let client = TcpStream::connect(server.addr).await.expect("connect");
    drop(client);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ping_works_pre_handshake_and_keeps_connection_alive() {
    // PING is a stream_id=0 control frame doesn't gate it
    // behind AUTH_OK. The frame dispatcher replies with PONG and
    // resets the idle timer. After the reply, the connection stays
    // open — the handshake-deadline timer kicks in eventually, but
    // a follow-up PING within the auth_timeout works.
    let server = start(None, ConnectionLimits::default()).await;

    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let ping = brain_protocol::envelope::request::PingRequest {
        client_timestamp_unix_nanos: 1234,
    };
    let body = brain_protocol::envelope::request::RequestBody::Ping(ping);
    let frame = Frame::new(Opcode::Ping.as_u16(), 0, 0, body.encode());
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");

    let resp = read_one_frame(&mut client).await.expect("read response");
    assert_eq!(
        resp.header.opcode_u16(),
        Opcode::Pong.as_u16(),
        "PING should return PONG, not ERROR"
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_header_is_rejected_without_payload() {
    let server = start(None, ConnectionLimits::default()).await;
    let encoded = Frame::new(Opcode::Ping.as_u16(), 0, 0, vec![0; 64 * 1024]).encode();
    let valid_header: [u8; HEADER_SIZE] = encoded[..HEADER_SIZE].try_into().unwrap();

    let mut bad_magic = valid_header;
    bad_magic[0] ^= 1;
    // The u24 field tops out one byte below 16 MiB.
    let mut bad_magic_max_len = bad_magic;
    bad_magic_max_len[16..19].copy_from_slice(&[0xff; 3]);
    let mut bad_version = valid_header;
    bad_version[4] = 0;
    let mut bad_reserved = valid_header;
    bad_reserved[19] = 1;
    let mut bad_crc = valid_header;
    bad_crc[8] ^= 1;

    for (header, error) in [
        (bad_magic, ProtocolError::BadMagic),
        (bad_magic_max_len, ProtocolError::BadMagic),
        (
            bad_version,
            ProtocolError::BadVersion {
                got: 0,
                expected: brain_protocol::VERSION,
            },
        ),
        (bad_reserved, ProtocolError::ReservedFieldNonZero),
        (bad_crc, ProtocolError::BadHeaderCrc),
    ] {
        let mut client = TcpStream::connect(server.addr).await.expect("connect");
        assert_header_refused(&mut client, &header, &format!("frame decode: {error}")).await;
    }

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn read_timeout_closes_silent_connection() {
    let limits = ConnectionLimits {
        read_timeout: Duration::from_millis(150),
        ..ConnectionLimits::default()
    };
    let server = start(None, limits).await;

    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    // Send half a header, then go silent.
    client.write_all(&[0u8; 16]).await.expect("send");
    client.flush().await.expect("flush");

    // Per-frame read timeout (150 ms) fires and closes the connection.
    let mut buf = [0u8; 1];
    let read = tokio::time::timeout(Duration::from_secs(2), client.read(&mut buf)).await;
    match read {
        Ok(Ok(0)) => {} // EOF as expected
        Ok(Ok(n)) => panic!("expected EOF, read {n} bytes"),
        Ok(Err(_)) => {} // Connection reset also acceptable
        Err(_) => panic!("timeout: server did not close idle connection"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_signal_stops_accept_loop() {
    let server = start(None, ConnectionLimits::default()).await;

    // Touch the listener once to prove it's serving.
    let _client = TcpStream::connect(server.addr).await.expect("connect");

    // Signal shutdown; `serve()` must return promptly.
    server.signal();
    let result = tokio::time::timeout(Duration::from_secs(2), server.handle)
        .await
        .expect("listener did not exit after shutdown")
        .expect("join")
        .expect("serve returned err");
    assert_eq!(result, server.addr, "serve returned the bound addr");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_round_trip_smoke() {
    // Self-signed cert via rcgen; trusted directly on the client side.
    let cert =
        rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).expect("self-signed");
    let cert_pem = cert.cert.pem();
    let key_pem = cert.key_pair.serialize_pem();
    let tmp = tempfile::TempDir::new().unwrap();
    let cert_path = tmp.path().join("cert.pem");
    let key_path = tmp.path().join("key.pem");
    std::fs::write(&cert_path, &cert_pem).unwrap();
    std::fs::write(&key_path, &key_pem).unwrap();

    let server_cfg = load_server_tls_config(&cert_path, &key_path).expect("server TLS config");
    let server = start(Some(server_cfg), ConnectionLimits::default()).await;

    // Build a client TLS config that trusts the rcgen cert directly.
    use rustls::pki_types::{CertificateDer, ServerName};
    use rustls::RootCertStore;
    let cert_der = CertificateDer::from(cert.cert.der().to_vec());
    let mut roots = RootCertStore::empty();
    roots.add(cert_der).expect("trust rcgen cert");
    let client_cfg = rustls::ClientConfig::builder()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let client_cfg = Arc::new(client_cfg);
    let connector = tokio_rustls::TlsConnector::from(client_cfg);

    let tcp = TcpStream::connect(server.addr).await.expect("tcp connect");
    let dns = ServerName::try_from("localhost").unwrap();
    let mut tls_stream = connector.connect(dns, tcp).await.expect("tls handshake");

    // Send a valid PING — same shape as the plain-text test.
    let frame = Frame::new(Opcode::Ping.as_u16(), 0, 0, Vec::new());
    tls_stream
        .write_all(&frame.encode())
        .await
        .expect("tls send");
    tls_stream.flush().await.expect("flush");

    let resp = read_one_frame(&mut tls_stream)
        .await
        .expect("read response over TLS");
    assert_eq!(resp.header.opcode_u16(), Opcode::Error.as_u16());

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn global_connection_cap_rejects_beyond_max() {
    // Isolate the global cap by disabling the per-IP cap (all test
    // connections share 127.0.0.1, so a per-IP cap would fire first).
    let limits = ConnectionLimits {
        max_connections: 2,
        max_connections_per_ip: 0,
        ..ConnectionLimits::default()
    };
    let server = start(None, limits).await;

    // Open the two admitted connections and confirm each is live: a PONG
    // proves the per-connection task is running, so its admission slot is held.
    let mut held = Vec::new();
    for _ in 0..2 {
        let mut c = TcpStream::connect(server.addr).await.expect("connect");
        c.write_all(&ping_frame().encode()).await.expect("send");
        c.flush().await.expect("flush");
        let resp = read_one_frame(&mut c).await.expect("admitted conn answers");
        assert_eq!(resp.header.opcode_u16(), Opcode::Pong.as_u16());
        held.push(c);
    }

    // The third connection exceeds the cap. The kernel still completes the
    // TCP handshake from its backlog, but the server drops the socket at
    // accept — before any frame work — so the client observes EOF, never a
    // reply.
    let mut over = TcpStream::connect(server.addr).await.expect("connect");
    over.write_all(&ping_frame().encode()).await.expect("send");
    over.flush().await.expect("flush");
    assert!(
        closed_without_reply(&mut over).await,
        "over-cap connection must be dropped, not served"
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn per_ip_connection_cap_rejects_beyond_max() {
    // Unlimited globally; the per-IP cap is what must fire.
    let limits = ConnectionLimits {
        max_connections: 0,
        max_connections_per_ip: 1,
        ..ConnectionLimits::default()
    };
    let server = start(None, limits).await;

    let mut held = TcpStream::connect(server.addr).await.expect("connect");
    held.write_all(&ping_frame().encode()).await.expect("send");
    held.flush().await.expect("flush");
    let resp = read_one_frame(&mut held).await.expect("first conn answers");
    assert_eq!(resp.header.opcode_u16(), Opcode::Pong.as_u16());

    // Second connection from the same IP exceeds the per-IP cap.
    let mut over = TcpStream::connect(server.addr).await.expect("connect");
    over.write_all(&ping_frame().encode()).await.expect("send");
    over.flush().await.expect("flush");
    assert!(
        closed_without_reply(&mut over).await,
        "second connection from the same IP must be rejected"
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_frame_is_rejected_before_alloc() {
    let limits = ConnectionLimits {
        max_payload_bytes: 16,
        ..ConnectionLimits::default()
    };
    let server = start(None, limits).await;

    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let encoded = Frame::new(Opcode::Ping.as_u16(), 0, 0, vec![0; 100]).encode();
    assert_header_refused(
        &mut client,
        &encoded[..HEADER_SIZE],
        "payload_len 100 exceeds server max 16",
    )
    .await;

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pre_auth_payload_over_64_kib_is_rejected_without_body() {
    let server = start(None, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let encoded = Frame::new(Opcode::Bye.as_u16(), 0, 0, vec![0; 64 * 1024 + 1]).encode();
    assert_header_refused(
        &mut client,
        &encoded[..HEADER_SIZE],
        "payload_len 65537 exceeds server max 65536",
    )
    .await;

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hello_client_id_over_256_bytes_is_refused_and_closed() {
    let server = start(None, ConnectionLimits::default()).await;
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let hello = hello_frame(format!("{}x", "é".repeat(128)));

    tokio::time::timeout(Duration::from_secs(2), async {
        client.write_all(&hello.encode()).await.expect("send HELLO");
        let response = read_one_frame(&mut client).await.expect("read refusal");
        assert_eq!(response.header.opcode_u16(), Opcode::Error.as_u16());
        let ResponseBody::Error(error) =
            ResponseBody::decode(Opcode::Error, &response.payload).expect("decode refusal")
        else {
            panic!("expected an error response");
        };
        assert_eq!(
            error.code,
            ErrorCodeWire::from(ErrorCode::MalformedPayload) as u16
        );
        assert_eq!(client.read(&mut [0; 1]).await.expect("read EOF"), 0);
    })
    .await
    .expect("HELLO refused and connection closed within 2s");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn authenticated_payload_at_configured_limit_is_accepted() {
    let payload_len = 1024 * 1024;
    let topology = empty_topology();
    let key = topology
        .auth_store
        .mint(
            [1; 16],
            [2; 16],
            "test".to_owned(),
            [3; 16],
            brain_metadata::api_keys::bits::FULL,
            Vec::new(),
            1,
        )
        .expect("mint test key");
    let server = start_with_topology(
        None,
        ConnectionLimits {
            max_payload_bytes: payload_len,
            ..ConnectionLimits::default()
        },
        topology,
    );

    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    let hello = hello_frame("é".repeat(128));
    let auth = RequestBody::Auth(AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(key.secret_bytes.to_vec()),
    });
    for (request, reply) in [
        (hello, Opcode::Welcome),
        (
            Frame::new(Opcode::Auth.as_u16(), 0, 0, auth.encode()),
            Opcode::AuthOk,
        ),
    ] {
        client.write_all(&request.encode()).await.expect("send");
        let response = tokio::time::timeout(Duration::from_secs(1), read_one_frame(&mut client))
            .await
            .expect("response within 1s")
            .expect("read response");
        assert_eq!(response.header.opcode_u16(), reply.as_u16());
    }

    let bye = Frame::new(Opcode::Bye.as_u16(), 0, 0, vec![0; payload_len as usize]);
    tokio::time::timeout(Duration::from_secs(2), async {
        client.write_all(&bye.encode()).await.expect("send BYE");
        let response = read_one_frame(&mut client).await.expect("read BYE reply");
        assert_eq!(response.header.opcode_u16(), Opcode::Bye.as_u16());
        assert!(response.payload.is_empty());
        assert_eq!(client.read(&mut [0; 1]).await.expect("read EOF"), 0);
    })
    .await
    .expect("BYE acknowledged and connection closed within 2s");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auth_timeout_closes_unauthenticated_connection() {
    // A client that connects and never authenticates must not hold a slot
    // indefinitely — the handshake deadline closes it.
    let limits = ConnectionLimits {
        auth_timeout: Duration::from_millis(150),
        ..ConnectionLimits::default()
    };
    let server = start(None, limits).await;

    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    // Send nothing. The server sends an Unauthenticated ERROR then closes;
    // accept either that diagnostic-frame-then-EOF, or a bare close.
    let mut buf = vec![0u8; 1024];
    let read = tokio::time::timeout(Duration::from_secs(2), client.read(&mut buf)).await;
    match read {
        Ok(Ok(0)) => {} // closed without a diagnostic frame
        Ok(Ok(n)) => {
            let (frame, _) =
                Frame::decode_with_max(&buf[..n], brain_protocol::MAX_PAYLOAD_BYTES as u32)
                    .expect("decode error frame");
            assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
            let n2 = client.read(&mut buf).await.expect("read EOF");
            assert_eq!(n2, 0, "connection closes after auth timeout");
        }
        Ok(Err(_)) => {} // reset — also acceptable
        Err(_) => panic!("server did not close unauthenticated connection within auth_timeout"),
    }

    server.stop().await;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const FLAG_EOS: u8 = 1 << 7;
const WRITE_TEXT: &str = "The fixture memory survives cancellation of its write.";
const READ_CUE: &str = "Find the fixture memory.";

struct EmbedGate {
    entered: Notify,
    stopped: Notify,
    release: Semaphore,
}

impl Default for EmbedGate {
    fn default() -> Self {
        Self {
            entered: Notify::new(),
            stopped: Notify::new(),
            release: Semaphore::new(0),
        }
    }
}

struct PendingEmbedding<'a>(Option<&'a Notify>);

impl Drop for PendingEmbedding<'_> {
    fn drop(&mut self) {
        if let Some(stopped) = self.0 {
            stopped.notify_one();
        }
    }
}

#[derive(Default)]
struct GatedDispatcher {
    write: EmbedGate,
    read: EmbedGate,
}

impl Dispatcher for GatedDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let gate = match text {
                WRITE_TEXT => Some(&self.write),
                READ_CUE => Some(&self.read),
                _ => None,
            };
            if let Some(gate) = gate {
                let mut pending = PendingEmbedding(Some(&gate.stopped));
                gate.entered.notify_one();
                let _permit = gate.release.acquire().await.expect("embedding gate");
                pending.0 = None;
            }
            let mut vector = [0.0; VECTOR_DIM];
            vector[0] = 1.0;
            Ok(vector)
        })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut vectors = Vec::with_capacity(texts.len());
            for text in texts {
                vectors.push(self.embed(text).await?);
            }
            Ok(vectors)
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [1; 16]
    }

    fn occupies_calling_thread(&self) -> bool {
        false
    }
}

#[derive(Default)]
struct ShardCancellationEvents {
    cancelled: AtomicUsize,
    warnings: AtomicUsize,
    #[cfg(feature = "wal-crash-test-hooks")]
    worker: RecallWorkerEvents,
}

#[cfg(feature = "wal-crash-test-hooks")]
#[derive(Default)]
struct RecallWorkerEvents {
    armed: AtomicBool,
    key_entries: AtomicUsize,
    entered: Notify,
    signalled: Notify,
    finished: Notify,
    cancelled: AtomicBool,
    gate_timed_out: AtomicBool,
    released: Mutex<bool>,
    release: Condvar,
}

#[cfg(feature = "wal-crash-test-hooks")]
impl RecallWorkerEvents {
    fn key_lookup(&self) {
        if self.key_entries.fetch_add(1, Ordering::Relaxed) != 0 {
            return;
        }
        let released = self.released.lock().expect("worker gate lock");
        self.entered.notify_one();
        let (released, _) = self
            .release
            .wait_timeout_while(released, Duration::from_secs(5), |released| !*released)
            .expect("worker gate wait");
        self.gate_timed_out.store(!*released, Ordering::Relaxed);
    }

    fn release_key_lookup(&self) {
        *self.released.lock().expect("worker gate lock") = true;
        self.release.notify_one();
    }
}

struct ShardCancellationLayer(Arc<ShardCancellationEvents>);

impl<S: Subscriber> Layer<S> for ShardCancellationLayer {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        let metadata = event.metadata();
        let shard_event = metadata.target() == "brain_server::shard";
        #[cfg(feature = "wal-crash-test-hooks")]
        let worker_event = metadata.target() == "brain_server::shard::space_operations"
            && *metadata.level() == Level::DEBUG
            && self.0.worker.armed.load(Ordering::Acquire);
        #[cfg(not(feature = "wal-crash-test-hooks"))]
        let worker_event = false;
        if !shard_event && !worker_event {
            return;
        }

        #[derive(Default)]
        struct Fields {
            message: String,
            #[cfg(feature = "wal-crash-test-hooks")]
            cancelled: Option<bool>,
        }

        impl Visit for Fields {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.message = format!("{value:?}");
                }
            }

            #[cfg(feature = "wal-crash-test-hooks")]
            fn record_bool(&mut self, field: &Field, value: bool) {
                if field.name() == "cancelled" {
                    self.cancelled = Some(value);
                }
            }
        }

        let mut fields = Fields::default();
        event.record(&mut fields);
        if shard_event {
            if *metadata.level() == Level::DEBUG && fields.message.contains("shard read cancelled")
            {
                self.0.cancelled.fetch_add(1, Ordering::Relaxed);
            }
            if *metadata.level() == Level::WARN
                && (fields.message.contains("reply dropped")
                    || fields.message.contains("cancelled"))
            {
                self.0.warnings.fetch_add(1, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "wal-crash-test-hooks")]
        if worker_event {
            let worker = &self.0.worker;
            match fields.message.as_str() {
                "recall worker key lookup" => worker.key_lookup(),
                "recall worker cancellation signalled" => worker.signalled.notify_one(),
                "recall worker finished" => {
                    worker
                        .cancelled
                        .store(fields.cancelled == Some(true), Ordering::Relaxed);
                    worker.finished.notify_one();
                }
                _ => {}
            }
        }
    }
}

struct GatedRequestFixture {
    _data_dir: tempfile::TempDir,
    dispatcher: Arc<GatedDispatcher>,
    joiner: shard::ShardJoiner,
    server: Server,
    key: auth::MintedKey,
}

impl GatedRequestFixture {
    fn start(connection_metrics: Arc<connection::ConnectionMetrics>) -> Self {
        let data_dir = tempfile::TempDir::new().expect("shard directory");
        let shard_root = data_dir.path().join("0");
        brain_storage::ensure_dirs(&shard_root).expect("create isolated shard directories");
        let namespace = {
            let db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
                .expect("open isolated namespace registry");
            let txn = db.write_txn().expect("begin namespace seed");
            let namespace = brain_metadata::namespace::namespace_intern_or_get(&txn, "test", 0)
                .expect("intern test namespace");
            txn.commit().expect("commit namespace seed");
            namespace
        };
        brain_storage::NamespaceCatalog::reconcile(
            &shard_root,
            &[(namespace.raw(), "test".to_owned())],
        )
        .expect("publish namespace storage address");
        let keystore = brain_server::config::KeystoreConfig {
            dir: Some(data_dir.path().join("keystore")),
            replica_dir: Some(data_dir.path().join("destruction-log")),
            signing_seed: None,
        };
        let sources = Arc::new(
            shard::keys::open(&keystore, data_dir.path(), None)
                .expect("open isolated keystore and destruction log"),
        );
        let dispatcher = Arc::new(GatedDispatcher::default());
        let config = shard::ShardSpawnConfig::new(data_dir.path(), dispatcher.clone())
            .with_key_sources(sources.clone())
            .with_generation_custody(Some(sources))
            .with_fixture_extractor_drain_disabled();
        let (handle, joiner) = shard::spawn_shard(0, config).expect("start shard");
        let mut topology = empty_topology();
        let key = topology
            .auth_store
            .mint(
                [1; 16],
                [2; 16],
                "test".to_owned(),
                [3; 16],
                brain_metadata::api_keys::bits::FULL,
                Vec::new(),
                1,
            )
            .expect("mint test key");
        topology.shards = Arc::new(vec![handle]);
        let server = start_with_connection_metrics(
            None,
            ConnectionLimits {
                max_concurrent_requests: 1,
                ..ConnectionLimits::default()
            },
            topology,
            connection_metrics,
        );
        Self {
            _data_dir: data_dir,
            dispatcher,
            joiner,
            server,
            key,
        }
    }
}

async fn connect_gated_client(
    server: &Server,
    key: &auth::MintedKey,
    client_name: &str,
) -> TcpStream {
    let mut client = TcpStream::connect(server.addr).await.expect("connect");
    client.set_nodelay(true).expect("set TCP_NODELAY");
    client
        .write_all(&hello_frame(client_name.into()).encode())
        .await
        .expect("send HELLO");
    cancellation_reply(&mut client, 0, Opcode::Welcome).await;
    send_request(
        &mut client,
        0,
        RequestBody::Auth(AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(key.secret_bytes.to_vec()),
        }),
    )
    .await;
    cancellation_reply(&mut client, 0, Opcode::AuthOk).await;
    client
}

async fn create_gated_space(client: &mut TcpStream) {
    send_request(
        client,
        15,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    let frame = cancellation_reply(client, 15, Opcode::SpaceCreateResp).await;
    let ResponseBody::SpaceCreate(space) =
        ResponseBody::decode(Opcode::SpaceCreateResp, &frame.payload)
            .expect("decode space creation")
    else {
        panic!("expected space creation response");
    };
    assert!(space.created, "authenticated space was created");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_stream_aborts_reads_preserves_writes_and_acks_idle_streams() {
    let events = Arc::new(ShardCancellationEvents::default());
    tracing::subscriber::set_global_default(
        tracing_subscriber::registry().with(ShardCancellationLayer(events.clone())),
    )
    .expect("install shard cancellation event capture");
    let GatedRequestFixture {
        _data_dir,
        dispatcher,
        joiner,
        server,
        key,
    } = GatedRequestFixture::start(Arc::new(connection::ConnectionMetrics::default()));
    let mut client = connect_gated_client(&server, &key, "cancel-stream-test").await;
    create_gated_space(&mut client).await;

    cancel_target(&mut client, 3, 1).await;
    assert_cancel_ack(&mut client, 3, 1).await;

    start_gated_write(&mut client, &dispatcher).await;
    cancel_target(&mut client, 5, 1).await;
    assert_cancel_ack(&mut client, 5, 1).await;
    send_request(
        &mut client,
        11,
        RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: Default::default(),
            act_as: None,
        }),
    )
    .await;
    let frame = cancellation_reply(&mut client, 11, Opcode::Error).await;
    assert_wire_error(
        &frame,
        ErrorCodeWire::from(ErrorCode::StreamLimitExceeded) as u16,
    );
    dispatcher.write.release.add_permits(1);
    let frame = cancellation_reply(&mut client, 1, Opcode::EncodeResp).await;
    let ResponseBody::Encode(write) =
        ResponseBody::decode(Opcode::EncodeResp, &frame.payload).expect("decode write response")
    else {
        panic!("expected write response");
    };
    assert!(write.lsn > 0);

    send_gated_recall(&mut client, 7).await;
    tokio::time::timeout(Duration::from_secs(5), dispatcher.read.entered.notified())
        .await
        .expect("read reached the embedder");
    tokio::time::timeout(Duration::from_millis(100), async {
        cancel_target(&mut client, 9, 7).await;
        let frame = cancellation_reply(&mut client, 7, Opcode::Error).await;
        assert_ne!(frame.header.flags_u8() & FLAG_EOS, 0);
        assert_wire_error(&frame, ErrorCodeWire::from(ErrorCode::Cancelled) as u16);
        assert_cancel_ack(&mut client, 9, 7).await;
    })
    .await
    .expect("terminal cancellation and acknowledgement within 100 ms");

    tokio::time::timeout(Duration::from_secs(5), dispatcher.read.stopped.notified())
        .await
        .expect("shard dropped the pending read without releasing the embedder");

    // The cancelled stream can reuse the connection's only request permit.
    send_request(
        &mut client,
        7,
        RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id: write.memory_id,
            act_as: None,
        }),
    )
    .await;
    cancellation_reply(&mut client, 7, Opcode::MemoryInspectResp).await;

    send_gated_recall(&mut client, 13).await;
    tokio::time::timeout(Duration::from_secs(5), dispatcher.read.entered.notified())
        .await
        .expect("second read reached the shard embedder");
    drop(client);
    tokio::time::timeout(Duration::from_secs(5), dispatcher.read.stopped.notified())
        .await
        .expect("disconnect dropped the pending shard read");
    #[cfg(feature = "wal-crash-test-hooks")]
    {
        let mut client = TcpStream::connect(server.addr).await.expect("connect");
        client.set_nodelay(true).expect("set TCP_NODELAY");
        client
            .write_all(&hello_frame("recall-worker-disconnect-test".into()).encode())
            .await
            .expect("send HELLO");
        cancellation_reply(&mut client, 0, Opcode::Welcome).await;
        send_request(
            &mut client,
            0,
            RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(key.secret_bytes.to_vec()),
            }),
        )
        .await;
        cancellation_reply(&mut client, 0, Opcode::AuthOk).await;

        let worker = &events.worker;
        let timeout = Duration::from_secs(5);
        worker.armed.store(true, Ordering::Release);
        send_gated_recall(&mut client, 1).await;
        dispatcher.read.release.add_permits(1);
        let entered = tokio::time::timeout(timeout, worker.entered.notified()).await;
        drop(client);
        let signalled = if entered.is_ok() {
            Some(tokio::time::timeout(timeout, worker.signalled.notified()).await)
        } else {
            None
        };
        worker.release_key_lookup();
        entered.expect("resident RECALL reached its first key lookup");
        signalled
            .expect("worker gate entered")
            .expect("disconnect signalled resident cancellation while its key lookup was parked");
        tokio::time::timeout(timeout, worker.finished.notified())
            .await
            .expect("resident RECALL worker finished");
        assert!(worker.cancelled.load(Ordering::Relaxed));
        assert_eq!(worker.key_entries.load(Ordering::Relaxed), 1);
        assert!(!worker.gate_timed_out.load(Ordering::Relaxed));
    }
    server.stop().await;
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || span.in_scope(|| joiner.join()))
        .await
        .expect("join worker")
        .expect("join shard");
    let expected_cancellations = if cfg!(feature = "wal-crash-test-hooks") {
        3
    } else {
        2
    };
    assert_eq!(
        events.cancelled.load(Ordering::Relaxed),
        expected_cancellations
    );
    assert_eq!(events.warnings.load(Ordering::Relaxed), 0);
}

#[cfg(feature = "telemetry")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_limit_refusal_counts_once() {
    let refusals = Arc::new(RefusalMetrics::new());
    let connection_metrics =
        Arc::new(connection::ConnectionMetrics::default().with_refusal_metrics(refusals.clone()));
    let GatedRequestFixture {
        _data_dir,
        dispatcher,
        joiner,
        server,
        key,
    } = GatedRequestFixture::start(connection_metrics);

    let mut setup_client = connect_gated_client(&server, &key, "stream-limit-setup").await;
    create_gated_space(&mut setup_client).await;
    drop(setup_client);

    let mut client = connect_gated_client(&server, &key, "stream-limit-test").await;
    start_gated_write(&mut client, &dispatcher).await;
    assert_eq!(
        refusals
            .snapshot()
            .count(RefusalReason::StreamLimit, RefusalOp::MemoryInspect),
        0
    );

    for (stream_id, expected_count) in [(3, 1), (5, 2)] {
        send_request(
            &mut client,
            stream_id,
            RequestBody::MemoryInspect(MemoryInspectRequest {
                memory_id: Default::default(),
                act_as: None,
            }),
        )
        .await;
        let frame = cancellation_reply(&mut client, stream_id, Opcode::Error).await;
        assert_wire_error(&frame, ErrorCodeWire::StreamLimitExceeded as u16);

        let snapshot = refusals.snapshot();
        for op in RefusalOp::ALL {
            let expected = if op == RefusalOp::MemoryInspect {
                expected_count
            } else {
                0
            };
            assert_eq!(
                snapshot.count(RefusalReason::StreamLimit, op),
                expected,
                "{op:?}"
            );
        }
    }

    dispatcher.write.release.add_permits(1);
    cancellation_reply(&mut client, 1, Opcode::EncodeResp).await;
    drop(client);
    server.stop().await;
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || span.in_scope(|| joiner.join()))
        .await
        .expect("join worker")
        .expect("join shard");
}

async fn start_gated_write(client: &mut TcpStream, dispatcher: &GatedDispatcher) {
    send_request(
        client,
        1,
        RequestBody::Encode(EncodeRequest {
            text: WRITE_TEXT.into(),
            session_id: 0,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            txn_id: None,
            occurred_at_unix_nanos: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), dispatcher.write.entered.notified())
        .await
        .expect("write reached the embedder");
}

async fn send_gated_recall(client: &mut TcpStream, stream_id: u32) {
    send_request(
        client,
        stream_id,
        RequestBody::Recall(RecallRequest {
            scope: RecallScopeWire::Space,
            trace: false,
            cue_text: READ_CUE.into(),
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
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
        }),
    )
    .await;
}

async fn send_request(client: &mut TcpStream, stream_id: u32, request: RequestBody) {
    let frame = Frame::new(
        request.opcode().as_u16(),
        FLAG_EOS,
        stream_id,
        request.encode(),
    );
    client
        .write_all(&frame.encode())
        .await
        .expect("send request");
}

async fn cancel_target(client: &mut TcpStream, stream_id: u32, target_stream_id: u32) {
    send_request(
        client,
        stream_id,
        RequestBody::CancelStream(CancelStreamRequest {
            target_stream_id,
            reason: CancellationReason::ClientUnneeded,
        }),
    )
    .await;
}

async fn cancellation_reply(client: &mut TcpStream, stream_id: u32, opcode: Opcode) -> Frame {
    let frame = tokio::time::timeout(Duration::from_secs(5), read_one_frame(client))
        .await
        .expect("reply within 5s")
        .expect("read reply");
    assert_eq!(frame.header.stream_id_u32(), stream_id);
    if opcode != Opcode::Error && frame.header.opcode_u16() == Opcode::Error.as_u16() {
        let error =
            ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode unexpected error");
        panic!("expected {opcode:?} on stream {stream_id}, received {error:?}");
    }
    assert_eq!(frame.header.opcode_u16(), opcode.as_u16());
    frame
}

fn assert_wire_error(frame: &Frame, expected: u16) {
    let ResponseBody::Error(error) =
        ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode error")
    else {
        panic!("expected error response");
    };
    assert_eq!(error.code, expected);
}

async fn assert_cancel_ack(client: &mut TcpStream, stream_id: u32, target_stream_id: u32) {
    let frame = cancellation_reply(client, stream_id, Opcode::CancelStreamAck).await;
    let ResponseBody::CancelStreamAck(ack) =
        ResponseBody::decode(Opcode::CancelStreamAck, &frame.payload).expect("decode cancel ACK")
    else {
        panic!("expected cancel ACK");
    };
    assert_eq!(ack.target_stream_id, target_stream_id);
}

fn hello_frame(client_id: String) -> Frame {
    let hello = RequestBody::Hello(HelloPayload {
        client_id,
        supported_versions: vec![brain_protocol::VERSION],
        capabilities: HelloCapabilities {
            streaming: true,
            compression_zstd: false,
            server_push: false,
        },
        client_connection_token: None,
    });
    Frame::new(Opcode::Hello.as_u16(), 0, 0, hello.encode())
}

/// A PING carrying a valid `PingRequest` body — the dispatcher answers it with
/// PONG (an empty-payload PING decodes to an error instead), so a PONG reply
/// confirms the connection was admitted and its serve task is running.
fn ping_frame() -> Frame {
    let ping = brain_protocol::envelope::request::PingRequest {
        client_timestamp_unix_nanos: 1,
    };
    let body = brain_protocol::envelope::request::RequestBody::Ping(ping);
    Frame::new(Opcode::Ping.as_u16(), 0, 0, body.encode())
}

/// True if the connection was dropped at admission: the client gets no reply,
/// only EOF or a reset. A served connection would answer the PING instead.
async fn closed_without_reply(stream: &mut TcpStream) -> bool {
    let mut buf = [0u8; 1];
    match tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await {
        Ok(Ok(0)) => true,  // EOF
        Ok(Err(_)) => true, // reset
        Ok(Ok(_)) => false, // got bytes back → it was served
        Err(_) => false,    // neither closed nor served within the window
    }
}

async fn assert_header_refused(client: &mut TcpStream, header: &[u8], message: &str) {
    assert_eq!(header.len(), HEADER_SIZE);
    tokio::time::timeout(Duration::from_secs(1), async {
        client.write_all(header).await.expect("send header");
        let frame = read_one_frame(client).await.expect("read refusal");
        assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
        let ResponseBody::Error(error) =
            ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode refusal")
        else {
            panic!("expected an error response");
        };
        assert_eq!(error.code, ErrorCodeWire::from(ErrorCode::BadFrame) as u16);
        assert_eq!(error.message, message);
        assert_eq!(client.read(&mut [0; 1]).await.expect("read EOF"), 0);
    })
    .await
    .expect("header refused within 1s");
}

async fn read_one_frame<S>(stream: &mut S) -> Result<Frame, String>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; HEADER_SIZE];
    stream
        .read_exact(&mut header)
        .await
        .map_err(|e| format!("header read: {e}"))?;
    let payload_len = Header::decode(&header)
        .map_err(|e| format!("header decode: {e}"))?
        .payload_len_u32() as usize;

    let mut buf = Vec::with_capacity(HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[HEADER_SIZE..])
            .await
            .map_err(|e| format!("payload read: {e}"))?;
    }
    let (frame, rest) = Frame::decode_with_max(&buf, MAX_PAYLOAD_BYTES as u32)
        .map_err(|e| format!("decode: {e}"))?;
    debug_assert!(rest.is_empty());
    Ok(frame)
}
