//! Data-plane connection edges: what a misbehaving, slow, vanishing or
//! revoked client can and cannot do to the listener, its slots and its data.
//!
//! The guarantees this file proves, one `mod` per concern:
//!
//! - `connection`: a frame split across the idle tick still arrives whole; a
//!   trickled frame is closed at its read deadline; every exit path frees its
//!   admission slot; a stream id with a request in flight is refused and is
//!   free again once answered; a transaction abandoned by a disconnect leaves
//!   no rows; a write whose client vanished lands at most once.
//! - `auth`: pre-AUTH control frames never extend the AUTH deadline; a key
//!   revoked mid-session closes its connection on the first op after the
//!   revocation window, and a revoked key stops receiving subscription events.
//! - `tls`: a client that never finishes the TLS handshake loses its slot; a
//!   provider-key PUT needs TLS unless a loopback peer is trusted, and an
//!   IPv4-mapped loopback peer counts as loopback.
//! - `shutdown`: a peer that stops reading cannot hold shutdown, and an
//!   in-flight request is answered before its connection closes.
//!
//! The oracle is the data wherever there is data: after a disconnect the test
//! reconnects and reads the space back. Connection timeouts are configured
//! short, and the vanished-writer retry has a separate settlement deadline.
//!
//! A test that asserts behaviour the code does not have yet is marked
//! `#[ignore = "bug: …"]` and listed in `.work/findings/367-brain-db-deep-tests-bugs.md`.

#![cfg(target_os = "linux")]

use brain_server::config;

mod support_derived;
mod support_harness;

/// Listener, client and fixture plumbing shared by every concern below.
mod scaffold {
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_metadata::api_keys::bits;
    use brain_protocol::connection::handshake::{
        AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
        ServerCapabilities,
    };
    use brain_protocol::envelope::request::RequestBody;
    use brain_protocol::envelope::response::ResponseBody;
    use brain_protocol::{
        Frame, Header, MemoryListDirWire, MemoryListRequest, MemoryListSortWire, ObservationInput,
        Opcode, ReasonRequest, ResponseEnvelope, HEADER_SIZE, MAX_PAYLOAD_BYTES,
    };
    use brain_server::bootstrap::tls::load_server_tls_config;
    use brain_server::network::auth::{AuthStore, MintedKey};
    use brain_server::network::connection::{
        ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, ShutdownTrigger,
        Topology,
    };
    use brain_server::network::routing::RoutingTable;
    use tempfile::TempDir;
    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio::sync::{Notify, Semaphore};

    use crate::support_derived::Space;
    use crate::support_harness::Server;

    pub const FLAG_EOS: u8 = 1 << 7;

    /// The subject every fixture write is made on behalf of.
    pub const SUBJECT: &str = "edge-owner";

    /// The user id every key here carries; an all-zero user is the reserved
    /// knowledge-base subject, which no first-party key can be.
    const USER: [u8; 16] = [0x11; 16];

    /// The cue whose embedding [`GatedDispatcher`] holds until released.
    pub const GATED_CUE: &str = "Find the gated fixture memory.";

    /// The message every provider-key PUT carries when the transport is not
    /// confidential (brain-ops llm_credential.rs and embed_credential.rs).
    pub const TRANSPORT_REFUSAL: &str = "requires a TLS, mTLS or loopback connection";

    fn now_nanos() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    }

    /// A topology with no shard and its own key store: enough for the
    /// handshake, control frames and admission, never for an op.
    pub fn empty_topology() -> (Topology, TempDir) {
        let dir = TempDir::new().expect("key store directory");
        let auth_store =
            Arc::new(AuthStore::open(dir.path().join("api_keys.redb")).expect("open key store"));
        let topology = Topology {
            boot_nonce: brain_server::shard::BootNonce::from_clock(),
            connection_sequence: Arc::new(AtomicU64::new(1)),
            shards: Arc::new(Vec::new()),
            routing: Arc::new(arc_swap::ArcSwap::from_pointee(
                RoutingTable::new(1, std::collections::HashMap::new()).expect("routing table"),
            )),
            server_caps: Arc::new(ServerCapabilities::streaming_only(
                "brain-server/deep-edges",
                vec![AuthMethod::Token],
            )),
            request_metrics: Arc::new(brain_server::metrics::request::RequestMetrics::new()),
            auth_store,
        };
        (topology, dir)
    }

    /// A topology over a harness server's own shards and key store, for a
    /// second listener that differs from the harness one only in transport.
    pub fn topology_over(server: &Server) -> Topology {
        Topology {
            boot_nonce: brain_server::shard::BootNonce::from_clock(),
            connection_sequence: Arc::new(AtomicU64::new(1)),
            shards: Arc::new(server.handles.clone()),
            routing: Arc::new(arc_swap::ArcSwap::from_pointee(
                RoutingTable::new(
                    server.handles.len() as u16,
                    std::collections::HashMap::new(),
                )
                .expect("routing table"),
            )),
            server_caps: Arc::new(ServerCapabilities::streaming_only(
                "brain-server/deep-edges",
                vec![AuthMethod::Token],
            )),
            request_metrics: Arc::new(brain_server::metrics::request::RequestMetrics::new()),
            auth_store: server.auth_store.clone(),
        }
    }

    /// A FULL key in a namespace of its own, for a shardless topology.
    pub fn mint_plain(store: &AuthStore) -> MintedKey {
        store
            .mint(
                [1; 16],
                USER,
                "edges".to_owned(),
                [3; 16],
                bits::FULL,
                Vec::new(),
                now_nanos(),
            )
            .expect("mint plain key")
    }

    /// A service-principal key that may act for `space`'s namespace, with
    /// its hash so the test can revoke it.
    pub fn mint_service(store: &AuthStore, space: Space) -> MintedKey {
        store
            .mint(
                [0; 16],
                USER,
                "svc".to_owned(),
                *uuid::Uuid::now_v7().as_bytes(),
                bits::ACT_AS | bits::STANDARD_SPACE,
                vec![space.namespace.to_owned()],
                now_nanos(),
            )
            .expect("mint service key")
    }

    /// A key bound to `space` itself carrying every permission.
    pub fn mint_bound(store: &AuthStore, space: Space) -> MintedKey {
        store
            .mint(
                [0; 16],
                USER,
                space.namespace.to_owned(),
                space.id(),
                bits::ALL,
                Vec::new(),
                now_nanos(),
            )
            .expect("mint bound key")
    }

    /// One running data-plane listener and the counters it reports.
    pub struct Listener {
        pub addr: SocketAddr,
        pub trigger: ShutdownTrigger,
        pub handle: tokio::task::JoinHandle<std::io::Result<SocketAddr>>,
        pub metrics: Arc<ConnectionMetrics>,
    }

    impl Listener {
        pub async fn stop(self) {
            self.trigger.signal();
            let _ = tokio::time::timeout(Duration::from_secs(2), self.handle).await;
        }

        pub fn active(&self) -> u64 {
            self.metrics.active.load(Ordering::Relaxed)
        }
    }

    pub fn listen(
        addr: &str,
        tls: Option<Arc<tokio_rustls::rustls::ServerConfig>>,
        limits: ConnectionLimits,
        topology: Topology,
        loopback_confidential: bool,
    ) -> Listener {
        let (trigger, signal) = ShutdownSignal::channel();
        let metrics = Arc::new(ConnectionMetrics::default());
        let bound = ConnectionListener::new(
            addr.parse().expect("listen address"),
            tls,
            topology,
            metrics.clone(),
            limits,
            signal,
        )
        .with_loopback_confidential(loopback_confidential)
        .bind()
        .expect("bind listener");
        let addr = bound.local_addr();
        let handle = tokio::spawn(bound.serve());
        Listener {
            addr,
            trigger,
            handle,
            metrics,
        }
    }

    /// A self-signed `localhost` certificate: the server config and a client
    /// connector that trusts exactly it.
    pub struct Tls {
        pub server: Arc<tokio_rustls::rustls::ServerConfig>,
        pub connector: tokio_rustls::TlsConnector,
        _dir: TempDir,
    }

    pub fn self_signed() -> Tls {
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_owned()])
            .expect("self-signed certificate");
        let dir = TempDir::new().expect("certificate directory");
        let cert_path = dir.path().join("cert.pem");
        let key_path = dir.path().join("key.pem");
        std::fs::write(&cert_path, cert.cert.pem()).expect("write certificate");
        std::fs::write(&key_path, cert.key_pair.serialize_pem()).expect("write key");
        let server = load_server_tls_config(&cert_path, &key_path).expect("server TLS config");
        let mut roots = rustls::RootCertStore::empty();
        roots
            .add(rustls::pki_types::CertificateDer::from(
                cert.cert.der().to_vec(),
            ))
            .expect("trust the certificate");
        let client = rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        Tls {
            server,
            connector: tokio_rustls::TlsConnector::from(Arc::new(client)),
            _dir: dir,
        }
    }

    pub async fn tls_connect(
        tls: &Tls,
        addr: SocketAddr,
    ) -> Result<tokio_rustls::client::TlsStream<TcpStream>, String> {
        let tcp = TcpStream::connect(addr)
            .await
            .map_err(|e| format!("tcp connect: {e}"))?;
        let name = rustls::pki_types::ServerName::try_from("localhost").expect("server name");
        tls.connector
            .connect(name, tcp)
            .await
            .map_err(|e| format!("tls handshake: {e}"))
    }

    pub fn hello_frame() -> Frame {
        let hello = RequestBody::Hello(HelloPayload {
            client_id: "deep-server-edges".into(),
            protocol_version: brain_protocol::PROTOCOL_VERSION,
            capabilities: HelloCapabilities { streaming: true },
        });
        Frame::new(Opcode::Hello.as_u16(), 0, 0, hello.encode())
    }

    /// A PING with a valid body; the server answers it with PONG.
    pub fn ping_frame() -> Frame {
        let body = RequestBody::Ping(brain_protocol::envelope::request::PingRequest {
            client_timestamp_unix_nanos: 1,
        });
        Frame::new(Opcode::Ping.as_u16(), 0, 0, body.encode())
    }

    pub async fn read_frame<S>(stream: &mut S) -> Result<Frame, String>
    where
        S: AsyncRead + Unpin,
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
        buf.resize(HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[HEADER_SIZE..])
            .await
            .map_err(|e| format!("payload read: {e}"))?;
        let (frame, _) = Frame::decode_with_max(&buf, MAX_PAYLOAD_BYTES as u32)
            .map_err(|e| format!("decode: {e}"))?;
        Ok(frame)
    }

    /// The response body of `frame`, with or without a response envelope:
    /// op replies carry one, connection-level refusals may not.
    pub fn body(frame: &Frame) -> ResponseBody {
        let opcode = Opcode::from_u16(frame.header.opcode_u16()).expect("known response opcode");
        if opcode != Opcode::SubscribeEvent && frame.header.stream_id_u32() != 0 {
            if let Ok((_, rest)) = ResponseEnvelope::decode_prefix(&frame.payload) {
                if let Ok(body) = ResponseBody::decode(opcode, rest) {
                    return body;
                }
            }
        }
        ResponseBody::decode(opcode, &frame.payload)
            .unwrap_or_else(|e| panic!("undecodable {opcode:?} frame: {e:?}"))
    }

    /// True when the peer closes (EOF or reset) within `within`, whatever
    /// frames it sends first.
    pub async fn closes_within<S>(stream: &mut S, within: Duration) -> bool
    where
        S: AsyncRead + Unpin,
    {
        tokio::time::timeout(within, async {
            let mut buf = [0u8; 4096];
            loop {
                match stream.read(&mut buf).await {
                    Ok(0) | Err(_) => return,
                    Ok(_) => {}
                }
            }
        })
        .await
        .is_ok()
    }

    /// A connect whose PING is answered within `within`: the listener
    /// admitted it and its connection task runs.
    pub async fn admitted_within(addr: SocketAddr, within: Duration) -> Option<TcpStream> {
        let deadline = tokio::time::Instant::now() + within;
        while tokio::time::Instant::now() < deadline {
            if let Ok(mut stream) = TcpStream::connect(addr).await {
                if stream.write_all(&ping_frame().encode()).await.is_ok() {
                    let reply =
                        tokio::time::timeout(Duration::from_millis(300), read_frame(&mut stream))
                            .await;
                    if let Ok(Ok(frame)) = reply {
                        if frame.header.opcode_u16() == Opcode::Pong.as_u16() {
                            return Some(stream);
                        }
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        None
    }

    /// A wire-protocol client over any transport, numbering its own streams.
    pub struct Wire<S> {
        pub stream: S,
        next_stream: u32,
    }

    impl Wire<TcpStream> {
        pub async fn connect(addr: SocketAddr) -> Self {
            let stream = TcpStream::connect(addr).await.expect("connect");
            stream.set_nodelay(true).expect("TCP_NODELAY");
            Self::over(stream)
        }
    }

    impl<S> Wire<S>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        pub fn over(stream: S) -> Self {
            Self {
                stream,
                next_stream: 1,
            }
        }

        pub async fn handshake(&mut self, token: &[u8]) {
            self.stream
                .write_all(&hello_frame().encode())
                .await
                .expect("send HELLO");
            let welcome = self.next_frame().await;
            assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
            let auth = RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(token.to_vec()),
            });
            self.stream
                .write_all(&Frame::new(Opcode::Auth.as_u16(), 0, 0, auth.encode()).encode())
                .await
                .expect("send AUTH");
            let auth_ok = self.next_frame().await;
            assert_eq!(
                auth_ok.header.opcode_u16(),
                Opcode::AuthOk.as_u16(),
                "AUTH answered {:?}",
                body(&auth_ok)
            );
        }

        /// The next frame within 5 s, skipping SERVER_PING.
        pub async fn next_frame(&mut self) -> Frame {
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let frame = read_frame(&mut self.stream).await.expect("read frame");
                    if frame.header.opcode_u16() != Opcode::ServerPing.as_u16() {
                        return frame;
                    }
                }
            })
            .await
            .expect("a frame within 5s")
        }

        /// Send `request` on a fresh stream; answer the stream id used.
        pub async fn send(&mut self, request: &RequestBody, idempotency: Option<[u8; 16]>) -> u32 {
            let stream_id = self.next_stream;
            self.next_stream += 2;
            self.send_on(stream_id, request, idempotency).await;
            stream_id
        }

        pub async fn send_on(
            &mut self,
            stream_id: u32,
            request: &RequestBody,
            idempotency: Option<[u8; 16]>,
        ) {
            let opcode = request.opcode();
            let payload = if brain_protocol::carries_envelope(opcode) {
                crate::support_harness::operation_payload(request, idempotency)
            } else {
                request.encode()
            };
            self.stream
                .write_all(&Frame::new(opcode.as_u16(), FLAG_EOS, stream_id, payload).encode())
                .await
                .expect("send request");
        }

        /// The first frame on `stream_id`, skipping every other stream.
        pub async fn reply_on(&mut self, stream_id: u32) -> Frame {
            loop {
                let frame = self.next_frame().await;
                if frame.header.stream_id_u32() == stream_id {
                    return frame;
                }
            }
        }

        pub async fn expect_reason_reply(&mut self, stream_id: u32) {
            loop {
                let frame = self.reply_on(stream_id).await;
                assert_eq!(
                    frame.header.opcode_u16(),
                    Opcode::ReasonResp.as_u16(),
                    "{:?}",
                    body(&frame)
                );
                let ResponseBody::Reason(answer) = body(&frame) else {
                    panic!("expected a REASON reply");
                };
                let eos = frame.header.flags_u8() & FLAG_EOS != 0;
                assert_eq!(answer.is_final, eos);
                if eos {
                    break;
                }
            }
        }

        pub async fn call(&mut self, request: RequestBody) -> (u16, ResponseBody) {
            let stream_id = self.send(&request, None).await;
            let frame = self.reply_on(stream_id).await;
            (frame.header.opcode_u16(), body(&frame))
        }
    }

    /// Embeds instantly, except [`GATED_CUE`], which waits for a release.
    pub struct GatedDispatcher {
        pub entered: Notify,
        pub release: Semaphore,
    }

    impl Default for GatedDispatcher {
        fn default() -> Self {
            Self {
                entered: Notify::new(),
                release: Semaphore::new(0),
            }
        }
    }

    impl Dispatcher for GatedDispatcher {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                if text == GATED_CUE {
                    self.entered.notify_one();
                    let _permit = self.release.acquire().await.expect("embedding gate");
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
            [7; 16]
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }
    }

    pub fn gated_reason(space: Space) -> RequestBody {
        RequestBody::Reason(ReasonRequest {
            observation: ObservationInput::ByText(GATED_CUE.into()),
            depth: 1,
            confidence_threshold: 0.5,
            session_filter: None,
            max_inferences: 5,
            budget_wall_time_ms: 10_000,
            txn_id: None,
            trace: false,
            act_as: space.act_as(SUBJECT),
        })
    }

    pub fn encode(space: Space, text: &str, txn_id: Option<[u8; 16]>) -> RequestBody {
        RequestBody::Encode(brain_protocol::EncodeRequest {
            text: text.into(),
            session_id: 0,
            txn_id,
            source_context: None,
            act_as: space.act_as(SUBJECT),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        })
    }

    pub fn status(space: Space) -> RequestBody {
        RequestBody::SpaceStatus(brain_protocol::SpaceStatusRequest {
            act_as: space.act_as(SUBJECT),
        })
    }

    /// The space's active memories, one page.
    pub async fn memories<S>(wire: &mut Wire<S>, space: Space) -> Vec<u128>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let request = RequestBody::MemoryList(MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 100,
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
            act_as: space.act_as(SUBJECT),
        });
        match wire.call(request).await {
            (_, ResponseBody::MemoryList(page)) => {
                assert!(page.next_cursor.is_empty(), "one page lists {space:?}");
                page.items.iter().map(|item| item.memory_id).collect()
            }
            (opcode, other) => panic!("MEMORY_LIST {space:?}: opcode={opcode} {other:?}"),
        }
    }

    pub async fn create_space<S>(wire: &mut Wire<S>, space: Space)
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let request = RequestBody::SpaceCreate(brain_protocol::SpaceCreateRequest {
            metadata: None,
            act_as: space.act_as(SUBJECT),
            extraction: brain_protocol::ExtractionMode::Enabled,
        });
        match wire.call(request).await {
            (_, ResponseBody::SpaceCreate(created)) => assert!(created.created, "{space:?}"),
            (opcode, other) => panic!("SPACE_CREATE {space:?}: opcode={opcode} {other:?}"),
        }
    }

    pub async fn encode_ok<S>(wire: &mut Wire<S>, space: Space, text: &str) -> (u128, u64)
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        match wire.call(encode(space, text, None)).await {
            (_, ResponseBody::Encode(written)) => (written.memory_id, written.lsn),
            (opcode, other) => panic!("ENCODE {space:?}: opcode={opcode} {other:?}"),
        }
    }

    /// A shard-backed harness server, a service connection and `space`
    /// created in it.
    pub async fn served_space(
        data: &std::path::Path,
        dispatcher: Option<Arc<dyn Dispatcher>>,
        space: Space,
    ) -> (Server, Wire<TcpStream>) {
        let server = match dispatcher {
            Some(dispatcher) => {
                crate::support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
                    data, dispatcher,
                )
                .await
            }
            None => crate::support_harness::start_with_real_keystore_drain_disabled(data).await,
        };
        let key = mint_service(&server.auth_store, space);
        let mut wire = Wire::connect(server.data_plane_addr).await;
        wire.handshake(&key.secret_bytes).await;
        create_space(&mut wire, space).await;
        (server, wire)
    }
}

mod connection {
    use std::time::Duration;

    use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
    use brain_protocol::error::ErrorCode;
    use brain_protocol::{Frame, Opcode, TxnBeginRequest, TxnCommitRequest};
    use brain_server::network::connection::ConnectionLimits;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpStream;

    use super::scaffold::*;
    use crate::support_derived::Space;

    /// A frame whose first bytes arrive before the idle tick and whose rest
    /// arrives after it is delivered intact: the SERVER_PING tick must not
    /// drop the bytes the half-read frame already consumed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_frame_straddling_the_idle_ping_is_delivered_intact() {
        let (topology, _keys) = empty_topology();
        let key = mint_plain(&topology.auth_store);
        let limits = ConnectionLimits {
            idle_timeout: Duration::from_millis(150),
            ping_timeout: Duration::from_secs(10),
            read_timeout: Duration::from_secs(10),
            ..ConnectionLimits::default()
        };
        let listener = listen("127.0.0.1:0", None, limits, topology, false);
        let mut wire = Wire::connect(listener.addr).await;
        wire.handshake(&key.secret_bytes).await;

        let ping = ping_frame().encode();
        wire.stream
            .write_all(&ping[..10])
            .await
            .expect("header head");
        // Past idle_timeout: the SERVER_PING tick fires mid-frame.
        tokio::time::sleep(Duration::from_millis(450)).await;
        wire.stream
            .write_all(&ping[10..])
            .await
            .expect("frame rest");

        let reply = wire.next_frame().await;
        assert_eq!(
            reply.header.opcode_u16(),
            Opcode::Pong.as_u16(),
            "the straddling PING is answered, not refused: {:?}",
            body(&reply)
        );
        listener.stop().await;
    }

    /// A client that trickles one byte every 50 ms after a frame's first
    /// byte is closed at the frame's read deadline, not kept alive by each
    /// byte.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_trickled_frame_is_closed_at_the_read_deadline() {
        let (topology, _keys) = empty_topology();
        let limits = ConnectionLimits {
            read_timeout: Duration::from_millis(300),
            ..ConnectionLimits::default()
        };
        let listener = listen("127.0.0.1:0", None, limits, topology, false);
        let stream = TcpStream::connect(listener.addr).await.expect("connect");
        stream.set_nodelay(true).expect("TCP_NODELAY");
        let (mut read, mut write) = stream.into_split();
        // 64 KiB payload: at one byte per 50 ms the frame would take hours.
        let frame = Frame::new(Opcode::Ping.as_u16(), 0, 0, vec![0; 60_000]).encode();
        let started = tokio::time::Instant::now();
        let trickle = tokio::spawn(async move {
            for byte in frame {
                if write.write_all(&[byte]).await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        });
        assert!(
            closes_within(&mut read, Duration::from_secs(2)).await,
            "a trickling client kept its connection past the 300 ms read deadline"
        );
        assert!(
            started.elapsed() < Duration::from_millis(1500),
            "closed after {:?}, not at the read deadline",
            started.elapsed()
        );
        trickle.abort();
        listener.stop().await;
    }

    /// With room for one connection, the slot comes back after every way a
    /// connection can end: EOF, BYE, a reset, an AUTH timeout and a failed
    /// TLS handshake. A leak on any path locks every later client out.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_connection_exit_path_frees_its_admission_slot() {
        let one = |auth_timeout| ConnectionLimits {
            max_connections: 1,
            max_connections_per_ip: 0,
            auth_timeout,
            ..ConnectionLimits::default()
        };
        let window = Duration::from_secs(3);

        let (topology, _keys) = empty_topology();
        let listener = listen(
            "127.0.0.1:0",
            None,
            one(Duration::from_secs(30)),
            topology,
            false,
        );
        // EOF.
        let eof = admitted_within(listener.addr, window).await.expect("first");
        drop(eof);
        // BYE.
        let mut bye = admitted_within(listener.addr, window)
            .await
            .expect("slot back after EOF");
        bye.write_all(&Frame::new(Opcode::Bye.as_u16(), 0, 0, Vec::new()).encode())
            .await
            .expect("send BYE");
        let reply = read_frame(&mut bye).await.expect("BYE reply");
        assert_eq!(reply.header.opcode_u16(), Opcode::Bye.as_u16());
        assert!(closes_within(&mut bye, window).await, "BYE closes");
        // Reset.
        let reset = admitted_within(listener.addr, window)
            .await
            .expect("slot back after BYE");
        socket2::SockRef::from(&reset)
            .set_linger(Some(Duration::ZERO))
            .expect("SO_LINGER 0");
        drop(reset);
        let last = admitted_within(listener.addr, window)
            .await
            .expect("slot back after a reset");
        drop(last);
        listener.stop().await;

        // AUTH timeout.
        let (topology, _keys) = empty_topology();
        let listener = listen(
            "127.0.0.1:0",
            None,
            one(Duration::from_millis(150)),
            topology,
            false,
        );
        let mut silent = admitted_within(listener.addr, window).await.expect("first");
        assert!(
            closes_within(&mut silent, window).await,
            "AUTH timeout closes"
        );
        let after = admitted_within(listener.addr, window).await;
        assert!(after.is_some(), "slot back after an AUTH timeout");
        drop(after);
        listener.stop().await;

        // Failed TLS handshake.
        let tls = self_signed();
        let (topology, _keys) = empty_topology();
        let listener = listen(
            "127.0.0.1:0",
            Some(tls.server.clone()),
            one(Duration::from_secs(30)),
            topology,
            false,
        );
        let mut cleartext = TcpStream::connect(listener.addr).await.expect("connect");
        cleartext
            .write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .expect("send cleartext");
        assert!(
            closes_within(&mut cleartext, window).await,
            "a cleartext client on a TLS port is closed"
        );
        let deadline = tokio::time::Instant::now() + window;
        let served = loop {
            let attempt = async {
                let mut stream = tls_connect(&tls, listener.addr).await?;
                stream
                    .write_all(&ping_frame().encode())
                    .await
                    .map_err(|e| e.to_string())?;
                read_frame(&mut stream).await
            };
            match tokio::time::timeout(Duration::from_millis(500), attempt).await {
                Ok(Ok(frame)) if frame.header.opcode_u16() == Opcode::Pong.as_u16() => break true,
                _ if tokio::time::Instant::now() >= deadline => break false,
                _ => tokio::time::sleep(Duration::from_millis(25)).await,
            }
        };
        assert!(served, "slot back after a failed TLS handshake");
        listener.stop().await;
    }

    const IN_FLIGHT: Space = Space::new("edges", "stream-in-flight");

    /// A second request on a stream id whose first request is still in
    /// flight is refused on that stream; the first still gets its own reply,
    /// and the id is free again once that reply is out.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stream_id_in_flight_is_refused_and_free_again_once_answered() {
        let data = tempfile::tempdir().expect("data directory");
        let gate = std::sync::Arc::new(GatedDispatcher::default());
        let (server, mut wire) = served_space(data.path(), Some(gate.clone()), IN_FLIGHT).await;
        encode_ok(&mut wire, IN_FLIGHT, "The gated fixture memory is here.").await;

        let stream_id = 101;
        wire.send_on(stream_id, &gated_reason(IN_FLIGHT), None)
            .await;
        tokio::time::timeout(Duration::from_secs(5), gate.entered.notified())
            .await
            .expect("the first REASON reached the embedder");

        wire.send_on(stream_id, &status(IN_FLIGHT), None).await;
        let refusal = wire.reply_on(stream_id).await;
        assert_eq!(refusal.header.opcode_u16(), Opcode::Error.as_u16());
        let ResponseBody::Error(error) = body(&refusal) else {
            panic!("expected an error");
        };
        assert_eq!(error.code, ErrorCodeWire::from(ErrorCode::InvalidArgument));
        assert!(error.message.contains("in-flight"), "{error:?}");

        gate.release.add_permits(1);
        wire.expect_reason_reply(stream_id).await;

        // The id is free once its reply is out; allow the task to retire.
        tokio::time::sleep(Duration::from_millis(50)).await;
        wire.send_on(stream_id, &status(IN_FLIGHT), None).await;
        let reused = wire.reply_on(stream_id).await;
        assert!(
            matches!(body(&reused), ResponseBody::SpaceStatus(_)),
            "a finished stream id is reusable: {:?}",
            body(&reused)
        );
        server.stop().await;
    }

    const ABANDONED: Space = Space::new("edges", "abandoned-txn");

    /// TXN_BEGIN, a buffered ENCODE, then a disconnect with no COMMIT or
    /// ABORT: on reconnect the space holds only the memory written outside
    /// the transaction, the buffered memory cannot be inspected, and the
    /// transaction can no longer be committed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_transaction_abandoned_by_disconnect_leaves_no_rows() {
        let data = tempfile::tempdir().expect("data directory");
        let (server, mut wire) = served_space(data.path(), None, ABANDONED).await;
        let (control, _) =
            encode_ok(&mut wire, ABANDONED, "Written outside any transaction.").await;

        let txn_id = *uuid::Uuid::now_v7().as_bytes();
        let (opcode, begun) = wire
            .call(brain_protocol::RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: ABANDONED.act_as(SUBJECT),
            }))
            .await;
        assert_eq!(opcode, Opcode::TxnBeginResp.as_u16(), "{begun:?}");
        let buffered = match wire
            .call(encode(
                ABANDONED,
                "Buffered in a transaction nobody commits.",
                Some(txn_id),
            ))
            .await
        {
            (_, ResponseBody::Encode(written)) => written.memory_id,
            (opcode, other) => panic!("ENCODE in txn: opcode={opcode} {other:?}"),
        };
        drop(wire);
        // The disconnect sweep runs after the connection task unwinds.
        tokio::time::sleep(Duration::from_millis(300)).await;

        let key = mint_service(&server.auth_store, ABANDONED);
        let mut wire = Wire::connect(server.data_plane_addr).await;
        wire.handshake(&key.secret_bytes).await;
        let listed = memories(&mut wire, ABANDONED).await;
        assert_eq!(listed, vec![control], "only the non-transactional memory");

        let (_, inspected) = wire
            .call(brain_protocol::RequestBody::MemoryInspect(
                brain_protocol::MemoryInspectRequest {
                    limit: None,
                    cursors: Default::default(),
                    trace: false,
                    memory_id: buffered,
                    section_limit: None,
                    as_of: None,
                    include: Vec::new(),
                    act_as: ABANDONED.act_as(SUBJECT),
                },
            ))
            .await;
        assert!(
            matches!(inspected, ResponseBody::Error(_)),
            "the abandoned transaction's memory is not readable: {inspected:?}"
        );

        let (opcode, committed) = wire
            .call(brain_protocol::RequestBody::TxnCommit(TxnCommitRequest {
                act_as: None,
                txn_id,
            }))
            .await;
        assert_eq!(
            opcode,
            Opcode::Error.as_u16(),
            "an abandoned transaction cannot be committed: {committed:?}"
        );
        assert_eq!(
            memories(&mut wire, ABANDONED).await,
            vec![control],
            "the refused commit wrote nothing"
        );
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_unread_peer_is_closed_at_the_write_deadline_and_its_transactions_are_swept() {
        use brain_protocol::connection::handshake::{AuthCredentials, AuthMethod, AuthPayload};
        use brain_protocol::RequestBody;
        use std::sync::atomic::Ordering;
        use tokio::net::TcpSocket;

        let data = tempfile::tempdir().expect("data directory");
        let (server, _setup) = served_space(data.path(), None, ABANDONED).await;
        let key = mint_service(&server.auth_store, ABANDONED);
        let write_timeout = Duration::from_secs(2);
        let listener = listen(
            "127.0.0.1:0",
            None,
            ConnectionLimits {
                write_timeout,
                outgoing_capacity: 4,
                ..ConnectionLimits::default()
            },
            topology_over(&server),
            true,
        );
        let socket = TcpSocket::new_v4().expect("socket");
        socket.set_recv_buffer_size(4096).expect("SO_RCVBUF");
        let mut peer = Wire::over(socket.connect(listener.addr).await.expect("connect"));
        peer.stream
            .write_all(&hello_frame().encode())
            .await
            .expect("HELLO");
        let ResponseBody::Welcome(welcome) = body(&peer.next_frame().await) else {
            panic!("expected WELCOME");
        };
        let auth = RequestBody::Auth(AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(key.secret_bytes.to_vec()),
        });
        peer.stream
            .write_all(&Frame::new(Opcode::Auth.as_u16(), 0, 0, auth.encode()).encode())
            .await
            .expect("AUTH");
        assert_eq!(
            peer.next_frame().await.header.opcode_u16(),
            Opcode::AuthOk.as_u16()
        );
        let (opcode, reply) = peer
            .call(RequestBody::TxnBegin(TxnBeginRequest {
                txn_id: *uuid::Uuid::now_v7().as_bytes(),
                timeout_seconds: 60,
                act_as: ABANDONED.act_as(SUBJECT),
            }))
            .await;
        assert_eq!(opcode, Opcode::TxnBeginResp.as_u16(), "{reply:?}");

        let burst = ping_frame().encode().repeat(1024);
        let pump = async {
            loop {
                if let Err(error) = peer.stream.write_all(&burst).await {
                    break error;
                }
            }
        };
        let stalled = async {
            let mut last = listener.metrics.frame_send_total.load(Ordering::Relaxed);
            loop {
                tokio::time::sleep(Duration::from_millis(100)).await;
                let sent = listener.metrics.frame_send_total.load(Ordering::Relaxed);
                if sent == last && sent > 1024 {
                    break;
                }
                last = sent;
            }
        };
        tokio::select! {
            result = pump => panic!("peer disconnected before its writer stalled: {result:?}"),
            result = tokio::time::timeout(Duration::from_secs(15), stalled) => {
                result.expect("writer should stall on the unread socket");
            }
        }

        let healthy = admitted_within(listener.addr, Duration::from_secs(1))
            .await
            .expect("another peer gets a PONG while the first writer is stalled");
        assert_eq!(listener.active(), 2);
        tokio::time::timeout(write_timeout + Duration::from_secs(1), async {
            while listener.active() == 2 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("unread peer should be disconnected even while its socket stays open");
        assert_eq!(listener.active(), 1);
        for shard in &server.handles {
            assert_eq!(
                shard
                    .abort_orphaned_for_connection(welcome.connection_id)
                    .await
                    .expect("orphan probe"),
                0,
                "disconnect must already have swept the transaction"
            );
        }
        drop(healthy);
        drop(peer);
        listener.stop().await;
        server.stop().await;
    }

    const VANISHED: Space = Space::new("edges", "vanished-writer");

    /// A client that sends ENCODE and closes its socket before the ack: the
    /// write lands at most once, and a retry under the same idempotency key
    /// leaves exactly one readable memory.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_write_whose_client_vanished_is_applied_once_or_not_at_all() {
        let data = tempfile::tempdir().expect("data directory");
        let (server, mut wire) = served_space(data.path(), None, VANISHED).await;
        let text = "Written by a client that did not wait for the ack.";
        let key = *uuid::Uuid::now_v7().as_bytes();
        let request = encode(VANISHED, text, None);
        wire.send(&request, Some(key)).await;
        wire.stream.shutdown().await.expect("half-close");
        drop(wire);

        let token = mint_service(&server.auth_store, VANISHED);
        let mut wire = Wire::connect(server.data_plane_addr).await;
        wire.handshake(&token.secret_bytes).await;
        let before = memories(&mut wire, VANISHED).await;
        assert!(before.len() <= 1, "applied at most once: {before:?}");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let retried = tokio::time::timeout_at(deadline, async {
            loop {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "vanished writer must settle within the retry deadline"
                );
                let stream_id = wire.send(&request, Some(key)).await;
                let reply = wire.reply_on(stream_id).await;
                match body(&reply) {
                    ResponseBody::Encode(receipt) => break receipt,
                    ResponseBody::Error(error)
                        if error.code == ErrorCodeWire::from(ErrorCode::IdempotencyConflict)
                            && error.message == "conflict: idempotency key in flight" =>
                    {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                    other => panic!("retry: {other:?}"),
                }
            }
        })
        .await
        .expect("vanished writer must settle within the retry deadline");
        if let [first] = before.as_slice() {
            assert_eq!(
                retried.memory_id, *first,
                "the retry names the landed write"
            );
        }
        let after = memories(&mut wire, VANISHED).await;
        assert_eq!(after, vec![retried.memory_id], "exactly one memory");

        let (_, inspected) = wire
            .call(brain_protocol::RequestBody::MemoryInspect(
                brain_protocol::MemoryInspectRequest {
                    limit: None,
                    cursors: Default::default(),
                    trace: false,
                    memory_id: retried.memory_id,
                    section_limit: None,
                    as_of: None,
                    include: Vec::new(),
                    act_as: VANISHED.act_as(SUBJECT),
                },
            ))
            .await;
        assert!(
            matches!(inspected, ResponseBody::MemoryInspect(_)),
            "the landed memory reads back whole: {inspected:?}"
        );
        server.stop().await;
    }
}

mod auth {
    use std::time::{Duration, Instant};

    use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
    use brain_protocol::error::ErrorCode;
    use brain_protocol::ops::subscribe::SubscriptionJournalEvent;
    use brain_protocol::{Opcode, RequestBody, SubscribeRequest, SubscriptionFilter};
    use brain_server::network::connection::ConnectionLimits;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpStream;

    use super::scaffold::*;
    use crate::support_derived::Space;

    /// The server's fixed revocation re-check window, plus slack.
    const PAST_WINDOW: Duration = Duration::from_millis(5_400);

    /// PINGs every 50 ms before AUTH do not move the AUTH deadline: the
    /// unauthenticated client is closed at auth_timeout.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pre_auth_pings_do_not_extend_the_auth_deadline() {
        let (topology, _keys) = empty_topology();
        let limits = ConnectionLimits {
            auth_timeout: Duration::from_millis(300),
            ..ConnectionLimits::default()
        };
        let listener = listen("127.0.0.1:0", None, limits, topology, false);
        let stream = TcpStream::connect(listener.addr).await.expect("connect");
        let (mut read, mut write) = stream.into_split();
        let started = tokio::time::Instant::now();
        let pinger = tokio::spawn(async move {
            loop {
                if write.write_all(&ping_frame().encode()).await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        });
        assert!(
            closes_within(&mut read, Duration::from_secs(2)).await,
            "pre-AUTH PINGs kept an unauthenticated connection open"
        );
        assert!(
            started.elapsed() < Duration::from_millis(1200),
            "closed after {:?}, not at auth_timeout",
            started.elapsed()
        );
        pinger.abort();
        listener.stop().await;
    }

    const REVOKED_IDLE: Space = Space::new("edges", "revoked-idle");

    /// A revoke inside the window still serves (the documented staleness),
    /// and the first op after the window closes the connection with
    /// Unauthenticated.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_revoke_inside_the_window_still_serves_until_the_window_elapses() {
        let data = tempfile::tempdir().expect("data directory");
        let (server, _owner) = served_space(data.path(), None, REVOKED_IDLE).await;
        let key = mint_service(&server.auth_store, REVOKED_IDLE);
        let mut wire = Wire::connect(server.data_plane_addr).await;
        wire.handshake(&key.secret_bytes).await;
        let authenticated = Instant::now();

        assert!(server.auth_store.revoke(&key.key_hash).expect("revoke"));
        let (_, served) = wire.call(status(REVOKED_IDLE)).await;
        assert!(
            matches!(served, ResponseBody::SpaceStatus(_)),
            "inside the window the op is served: {served:?}"
        );

        tokio::time::sleep(PAST_WINDOW.saturating_sub(authenticated.elapsed())).await;
        let stream_id = wire.send(&status(REVOKED_IDLE), None).await;
        let refusal = wire.reply_on(stream_id).await;
        assert_revoked(&refusal);
        assert!(
            closes_within(&mut wire.stream, Duration::from_secs(2)).await,
            "the connection closes after the revocation refusal"
        );
        server.stop().await;
    }

    const REVOKED_BUSY: Space = Space::new("edges", "revoked-busy");

    /// Ops inside the window do not restart it: with an op every second
    /// after the revoke, the first op after the window still closes the
    /// connection.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_key_revoked_mid_session_closes_its_connection_on_the_first_op_after_the_window() {
        let data = tempfile::tempdir().expect("data directory");
        let (server, _owner) = served_space(data.path(), None, REVOKED_BUSY).await;
        let key = mint_service(&server.auth_store, REVOKED_BUSY);
        let mut wire = Wire::connect(server.data_plane_addr).await;
        wire.handshake(&key.secret_bytes).await;
        let authenticated = Instant::now();
        let (_, served) = wire.call(status(REVOKED_BUSY)).await;
        assert!(matches!(served, ResponseBody::SpaceStatus(_)), "{served:?}");
        assert!(server.auth_store.revoke(&key.key_hash).expect("revoke"));

        while authenticated.elapsed() < Duration::from_millis(4_300) {
            tokio::time::sleep(Duration::from_millis(900)).await;
            let (_, served) = wire.call(status(REVOKED_BUSY)).await;
            assert!(
                matches!(served, ResponseBody::SpaceStatus(_)),
                "op at {:?} is still inside the window: {served:?}",
                authenticated.elapsed()
            );
        }
        tokio::time::sleep(PAST_WINDOW.saturating_sub(authenticated.elapsed())).await;
        let stream_id = wire.send(&status(REVOKED_BUSY), None).await;
        let refusal = wire.reply_on(stream_id).await;
        assert_revoked(&refusal);
        assert!(
            closes_within(&mut wire.stream, Duration::from_secs(2)).await,
            "the connection closes after the revocation refusal"
        );
        // The revoked key cannot open a new connection either.
        let mut fresh = Wire::connect(server.data_plane_addr).await;
        fresh
            .stream
            .write_all(&hello_frame().encode())
            .await
            .expect("HELLO");
        let _welcome = fresh.next_frame().await;
        let auth = RequestBody::Auth(brain_protocol::AuthPayload {
            method: brain_protocol::AuthMethod::Token,
            credentials: brain_protocol::AuthCredentials::Token(key.secret_bytes.to_vec()),
        });
        fresh
            .stream
            .write_all(
                &brain_protocol::Frame::new(Opcode::Auth.as_u16(), 0, 0, auth.encode()).encode(),
            )
            .await
            .expect("AUTH");
        // An error frame or a bare close both refuse; only AUTH_OK admits.
        let answer =
            tokio::time::timeout(Duration::from_secs(2), read_frame(&mut fresh.stream)).await;
        if let Ok(Ok(frame)) = answer {
            assert_ne!(
                frame.header.opcode_u16(),
                Opcode::AuthOk.as_u16(),
                "a revoked key authenticates no new connection"
            );
        }
        server.stop().await;
    }

    fn assert_revoked(frame: &brain_protocol::Frame) {
        assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
        let ResponseBody::Error(error) = body(frame) else {
            panic!("expected an error");
        };
        assert_eq!(
            error.code,
            ErrorCodeWire::from(ErrorCode::Unauthenticated),
            "{error:?}"
        );
    }

    const SUBSCRIBED: Space = Space::new("edges", "revoked-subscriber");

    /// A key revoked while its connection holds an open SUBSCRIBE stops
    /// receiving the space's events once the revocation window has passed,
    /// even though the connection sends no op that would trigger the re-check.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_revoked_key_stops_receiving_subscription_events() {
        let data = tempfile::tempdir().expect("data directory");
        let (server, mut writer) = served_space(data.path(), None, SUBSCRIBED).await;
        let key = mint_service(&server.auth_store, SUBSCRIBED);
        let mut subscriber = Wire::connect(server.data_plane_addr).await;
        subscriber.handshake(&key.secret_bytes).await;
        let authenticated = Instant::now();
        let stream_id = subscriber
            .send(
                &RequestBody::Subscribe(SubscribeRequest {
                    filter: SubscriptionFilter {
                        session_filter: None,
                        kinds: None,
                        similar_to: None,
                        spaces: Some(vec![SUBSCRIBED.id()]),
                        memory_ids: None,
                    },
                    include_history: false,
                    from_cursor: None,
                    max_inflight: 1000,
                    act_as: SUBSCRIBED.act_as("subscriber"),
                }),
                None,
            )
            .await;
        let opener = subscriber.reply_on(stream_id).await;
        assert!(
            crate::support_harness::is_subscription_opener(&opener),
            "{:?}",
            opener.header
        );

        let (first, first_lsn) =
            encode_ok(&mut writer, SUBSCRIBED, "Seen while the key is live.").await;
        let baseline = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let frame = subscriber.reply_on(stream_id).await;
                if concerns(&frame, first, first_lsn) {
                    return;
                }
            }
        })
        .await;
        assert!(baseline.is_ok(), "a live key receives the space's events");

        assert!(server.auth_store.revoke(&key.key_hash).expect("revoke"));
        // Drain whatever the first write still publishes until the window passes.
        let drain_until =
            tokio::time::Instant::now() + PAST_WINDOW.saturating_sub(authenticated.elapsed());
        while let Ok(Ok(_)) =
            tokio::time::timeout_at(drain_until, read_frame(&mut subscriber.stream)).await
        {}

        let (second, second_lsn) = encode_ok(
            &mut writer,
            SUBSCRIBED,
            "Written after the key was revoked.",
        )
        .await;
        let leaked = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                match read_frame(&mut subscriber.stream).await {
                    Ok(frame) if concerns(&frame, second, second_lsn) => return true,
                    Ok(_) => {}
                    Err(_) => return false,
                }
            }
        })
        .await
        .unwrap_or(false);
        assert!(
            !leaked,
            "a revoked key received an event for a write made after its revocation"
        );
        server.stop().await;
    }

    /// Whether `frame` is a subscription event about the write that created
    /// `memory` at `lsn`.
    fn concerns(frame: &brain_protocol::Frame, memory: u128, lsn: u64) -> bool {
        if frame.header.opcode_u16() != Opcode::SubscribeEvent.as_u16()
            || crate::support_harness::is_subscription_opener(frame)
        {
            return false;
        }
        let ResponseBody::SubscribeEvent(event) = body(frame) else {
            return false;
        };
        if event.memory_id == Some(memory) || event.lsn == lsn {
            return true;
        }
        match event.journal.as_deref() {
            Some(SubscriptionJournalEvent::Lifecycle(lifecycle)) => {
                lifecycle.memory_id == Some(memory) || lifecycle.write_lsn == lsn
            }
            _ => false,
        }
    }
}

mod tls {
    use std::net::{IpAddr, SocketAddr};
    use std::time::Duration;

    use brain_protocol::envelope::response::ResponseBody;
    use brain_protocol::ops::embed_credential::EmbedCredentialPutRequest;
    use brain_protocol::{LlmCredentialPutRequest, Opcode, RequestBody};
    use brain_server::network::connection::ConnectionLimits;
    use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
    use tokio::net::TcpStream;

    use super::scaffold::*;
    use crate::support_derived::Space;
    use crate::support_harness::Server;

    /// A TCP client that connects to a TLS listener and never sends a
    /// ClientHello must not hold its admission slot past the handshake
    /// deadline: with one slot per IP, the next TLS client is served.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_client_that_never_finishes_the_tls_handshake_loses_its_slot() {
        let tls = self_signed();
        let (topology, _keys) = empty_topology();
        let limits = ConnectionLimits {
            max_connections_per_ip: 1,
            auth_timeout: Duration::from_millis(200),
            ..ConnectionLimits::default()
        };
        let listener = listen(
            "127.0.0.1:0",
            Some(tls.server.clone()),
            limits,
            topology,
            false,
        );
        let _silent = TcpStream::connect(listener.addr)
            .await
            .expect("silent connect");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        let served = loop {
            let attempt = async {
                let mut stream = tls_connect(&tls, listener.addr).await?;
                stream
                    .write_all(&ping_frame().encode())
                    .await
                    .map_err(|e| e.to_string())?;
                read_frame(&mut stream).await
            };
            match tokio::time::timeout(Duration::from_millis(500), attempt).await {
                Ok(Ok(frame)) if frame.header.opcode_u16() == Opcode::Pong.as_u16() => break true,
                _ if tokio::time::Instant::now() >= deadline => break false,
                _ => tokio::time::sleep(Duration::from_millis(50)).await,
            }
        };
        assert!(
            served,
            "a socket that never sent a ClientHello still holds the only per-IP slot"
        );
        listener.stop().await;
    }

    const CREDENTIALS: Space = Space::new("edges", "credential-transport");

    /// The LLM and embedding credential PUTs over one transport: whether
    /// each was refused for lack of a confidential transport.
    async fn credential_refusals<S>(wire: &mut Wire<S>) -> (bool, bool)
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let (_, llm) = wire
            .call(RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
                kind: "openai".into(),
                provider: "edge-test".into(),
                base_url: "http://127.0.0.1:9/v1".into(),
                model: "edge-model".into(),
                api_key: Some("edge-placeholder-key".into()),
                act_as: None,
            }))
            .await;
        let (_, embed) = wire
            .call(RequestBody::EmbedCredentialPut(EmbedCredentialPutRequest {
                provider: "edge-test".into(),
                api_key: "edge-placeholder-key".into(),
                act_as: None,
            }))
            .await;
        let refused = |body: &ResponseBody| matches!(body, ResponseBody::Error(error) if error.message.contains(TRANSPORT_REFUSAL));
        (refused(&llm), refused(&embed))
    }

    async fn over_cleartext(
        server: &Server,
        listen_on: &str,
        connect: SocketAddr,
        trusted: bool,
    ) -> (bool, bool) {
        let listener = listen(
            listen_on,
            None,
            ConnectionLimits::default(),
            topology_over(server),
            trusted,
        );
        let target = SocketAddr::new(connect.ip(), listener.addr.port());
        let key = mint_bound(&server.auth_store, CREDENTIALS);
        let mut wire = Wire::connect(target).await;
        wire.handshake(&key.secret_bytes).await;
        let refusals = credential_refusals(&mut wire).await;
        drop(wire);
        listener.stop().await;
        refusals
    }

    /// This host's address on its default route, if it has one.
    fn non_loopback_ip() -> Option<IpAddr> {
        let probe = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
        probe.connect("192.0.2.1:9").ok()?;
        let ip = probe.local_addr().ok()?.ip();
        (!ip.is_loopback() && !ip.is_unspecified()).then_some(ip)
    }

    /// Provider-key PUTs need a confidential transport: refused over
    /// loopback cleartext by default, accepted there only when loopback is
    /// trusted, always accepted over TLS, and refused from a non-loopback
    /// cleartext peer even when loopback is trusted.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn credential_put_needs_tls_unless_loopback_is_trusted() {
        let data = tempfile::tempdir().expect("data directory");
        let (server, _owner) = served_space(data.path(), None, CREDENTIALS).await;
        let loopback: SocketAddr = "127.0.0.1:0".parse().unwrap();

        assert_eq!(
            over_cleartext(&server, "127.0.0.1:0", loopback, false).await,
            (true, true),
            "loopback cleartext, loopback untrusted: both PUTs refused"
        );
        assert_eq!(
            over_cleartext(&server, "127.0.0.1:0", loopback, true).await,
            (false, false),
            "loopback cleartext, loopback trusted: neither PUT refused for transport"
        );

        let tls = self_signed();
        let listener = listen(
            "127.0.0.1:0",
            Some(tls.server.clone()),
            ConnectionLimits::default(),
            topology_over(&server),
            false,
        );
        let key = mint_bound(&server.auth_store, CREDENTIALS);
        let stream = tls_connect(&tls, listener.addr).await.expect("TLS connect");
        let mut wire = Wire::over(stream);
        wire.handshake(&key.secret_bytes).await;
        assert_eq!(
            credential_refusals(&mut wire).await,
            (false, false),
            "TLS, loopback untrusted: neither PUT refused for transport"
        );
        drop(wire);
        listener.stop().await;

        match non_loopback_ip() {
            Some(ip) => assert_eq!(
                over_cleartext(&server, "0.0.0.0:0", SocketAddr::new(ip, 0), true).await,
                (true, true),
                "non-loopback cleartext peer {ip}, loopback trusted: both PUTs refused"
            ),
            None => eprintln!("no non-loopback address on this host: that row is not exercised"),
        }
        server.stop().await;
    }

    const MAPPED: Space = Space::new("edges", "mapped-loopback");

    /// On a dual-stack listener a 127.0.0.1 client is seen as
    /// `::ffff:127.0.0.1`; it is still a loopback peer, so a trusted
    /// loopback lets its provider-key PUT through.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_ipv4_mapped_loopback_peer_is_loopback() {
        if std::net::TcpListener::bind("[::]:0").is_err() {
            eprintln!("no IPv6 on this host: nothing to prove");
            return;
        }
        let data = tempfile::tempdir().expect("data directory");
        let (server, _owner) = served_space(data.path(), None, MAPPED).await;
        let listener = listen(
            "[::]:0",
            None,
            ConnectionLimits::default(),
            topology_over(&server),
            true,
        );
        let key = mint_bound(&server.auth_store, MAPPED);
        let mut wire =
            Wire::connect(SocketAddr::new([127, 0, 0, 1].into(), listener.addr.port())).await;
        wire.handshake(&key.secret_bytes).await;
        assert_eq!(
            credential_refusals(&mut wire).await,
            (false, false),
            "an IPv4-mapped loopback peer is trusted like 127.0.0.1"
        );
        drop(wire);
        listener.stop().await;
        server.stop().await;
    }
}

mod shutdown {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;
    use std::time::Duration;

    use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
    use brain_protocol::error::ErrorCode;
    use brain_protocol::{Opcode, RequestBody, SubscribeRequest, SubscriptionFilter};
    use brain_server::network::connection::{CloseReason, ConnectionLimits, ConnectionMetrics};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpSocket, TcpStream};

    use super::scaffold::*;
    use crate::support_derived::Space;

    /// A frame-counter wait ends as stuck once neither counter advanced for this long.
    const FRAME_QUIET: Duration = Duration::from_secs(5);
    /// A frame-counter wait that keeps advancing ends as stuck after this long in all.
    const FRAME_CAP: Duration = Duration::from_secs(120);

    /// The listener's frame counters at one poll.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Frames {
        recv: u64,
        sent: u64,
    }

    impl Frames {
        fn of(metrics: &ConnectionMetrics) -> Self {
            Self {
                recv: metrics.frame_recv_total.load(Ordering::Relaxed),
                sent: metrics.frame_send_total.load(Ordering::Relaxed),
            }
        }
    }

    /// Polls the frame counters every `poll` until `done(previous, current)`
    /// holds. A wait whose counters keep advancing is slow, not stuck: it fails
    /// only once neither counter advanced for `FRAME_QUIET`, or after
    /// `FRAME_CAP` in all, naming the counters it last saw.
    async fn until_frames(
        metrics: &ConnectionMetrics,
        poll: Duration,
        mut done: impl FnMut(Frames, Frames) -> bool,
    ) -> Result<(), String> {
        let start = tokio::time::Instant::now();
        let mut progressed = start;
        let mut prev = Frames::of(metrics);
        loop {
            tokio::time::sleep(poll).await;
            let now = Frames::of(metrics);
            if done(prev, now) {
                return Ok(());
            }
            if now != prev {
                progressed = tokio::time::Instant::now();
            }
            let stuck = if progressed.elapsed() >= FRAME_QUIET {
                Some(format!("no frame progress for {FRAME_QUIET:?}"))
            } else if start.elapsed() >= FRAME_CAP {
                Some(format!("still waiting after {FRAME_CAP:?}"))
            } else {
                None
            };
            if let Some(stuck) = stuck {
                return Err(format!(
                    "{stuck}: recv {}, sent {}, active {}, timeout closes {}",
                    now.recv,
                    now.sent,
                    metrics.active.load(Ordering::Relaxed),
                    metrics.closed_by_reason[CloseReason::Timeout.idx()].load(Ordering::Relaxed),
                ));
            }
            prev = now;
        }
    }

    /// A client that pipelines PINGs and never reads fills the socket and
    /// the outgoing queue; once shutdown is signalled its connection task
    /// still ends within the shutdown budget instead of pinning the shards.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_peer_that_stops_reading_does_not_hold_shutdown_past_its_budget() {
        let (topology, _keys) = empty_topology();
        let limits = ConnectionLimits {
            outgoing_capacity: 4,
            write_timeout: Duration::from_secs(1),
            ..ConnectionLimits::default()
        };
        let listener = listen("127.0.0.1:0", None, limits, topology, false);
        let socket = TcpSocket::new_v4().expect("socket");
        socket.set_recv_buffer_size(4096).expect("SO_RCVBUF");
        let stream = socket.connect(listener.addr).await.expect("connect");
        let (_unread, mut write) = stream.into_split();
        let ping = ping_frame().encode();
        let burst: Vec<u8> = ping
            .iter()
            .copied()
            .cycle()
            .take(ping.len() * 1024)
            .collect();
        let pump = tokio::spawn(async move { while write.write_all(&burst).await.is_ok() {} });

        // Wait until the server's sends stop: its writer is parked on a full window.
        let stalled = until_frames(
            &listener.metrics,
            Duration::from_millis(300),
            |prev, now| now.sent > 0 && now.sent == prev.sent,
        )
        .await;
        if let Err(stuck) = stalled {
            panic!("the server never stalled on the unread socket: {stuck}");
        }
        assert_eq!(listener.active(), 1);

        listener.trigger.signal();
        let metrics = Arc::clone(&listener.metrics);
        tokio::time::timeout(Duration::from_secs(2), listener.handle)
            .await
            .expect("the accept loop returns on shutdown")
            .expect("join")
            .expect("serve");
        let ended = tokio::time::timeout(Duration::from_secs(3), async {
            while metrics.active.load(Ordering::Relaxed) != 0 {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await;
        pump.abort();
        assert!(
            ended.is_ok(),
            "the connection task of a peer that stopped reading outlived shutdown"
        );
    }

    /// How the reply path of a peer that never reads filled up.
    struct FilledReplyPath {
        /// PINGs the peer sent in all; each was read before the next batch went out.
        pings: u64,
        /// When the batch whose replies overflowed the path was sent; the
        /// writer cannot have stalled before it.
        stall_not_before: tokio::time::Instant,
    }

    /// Sends PINGs in batches of `batch` over `peer`, which never reads, until
    /// the server's writer stalls on the full reply path. After every batch
    /// the reader has read all of it before anything else happens: the next
    /// batch goes out only once the writer has also sent every reply, and the
    /// wait ends as stalled once replies are owed but none was sent for
    /// `quiet`. At most one batch is outstanding when the writer stalls, so
    /// the reader is idle awaiting the next request whatever the scheduling.
    async fn fill_reply_path(
        peer: &mut TcpStream,
        metrics: &ConnectionMetrics,
        batch: usize,
        quiet: Duration,
    ) -> Result<FilledReplyPath, String> {
        const MAX_PINGS: u64 = 4 * 1024 * 1024;
        const POLL: Duration = Duration::from_millis(1);
        let burst = ping_frame().encode().repeat(batch);
        let mut pings = 0u64;
        while pings < MAX_PINGS {
            let stall_not_before = tokio::time::Instant::now();
            peer.write_all(&burst)
                .await
                .map_err(|error| format!("send PING batch after {pings} PINGs: {error}"))?;
            pings += batch as u64;
            until_frames(metrics, POLL, |_, now| now.recv >= pings)
                .await
                .map_err(|stuck| format!("reader reads every PING sent ({pings}): {stuck}"))?;
            let mut last = Frames::of(metrics);
            let mut progressed = tokio::time::Instant::now();
            loop {
                if last.sent == last.recv {
                    break;
                }
                if progressed.elapsed() >= quiet {
                    return Ok(FilledReplyPath {
                        pings,
                        stall_not_before,
                    });
                }
                tokio::time::sleep(POLL).await;
                let now = Frames::of(metrics);
                if now.sent != last.sent {
                    progressed = tokio::time::Instant::now();
                }
                last = now;
            }
        }
        Err(format!(
            "the writer never stalled after {MAX_PINGS} unread replies"
        ))
    }

    /// A connection whose reader has read every request and waits for the
    /// next one is ended by its writer's timeout once the peer stops reading
    /// replies, while another peer is still served.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stalled_writer_wakes_a_reader_waiting_for_the_next_request() {
        const BATCH: usize = 64;
        const WRITER_QUIET: Duration = Duration::from_millis(200);
        let (topology, _keys) = empty_topology();
        let write_timeout = Duration::from_secs(3);
        let limits = ConnectionLimits {
            write_timeout,
            outgoing_capacity: 4 * BATCH,
            ..ConnectionLimits::default()
        };
        let listener = listen("127.0.0.1:0", None, limits, topology, false);
        let socket = TcpSocket::new_v4().expect("socket");
        socket.set_recv_buffer_size(4096).expect("SO_RCVBUF");
        let mut peer = socket.connect(listener.addr).await.expect("connect");

        let filled = match fill_reply_path(&mut peer, &listener.metrics, BATCH, WRITER_QUIET).await
        {
            Ok(filled) => filled,
            Err(stuck) => panic!("writer stalls on the unread socket: {stuck}"),
        };
        let frames = Frames::of(&listener.metrics);
        assert_eq!(frames.recv, filled.pings, "the reader read every PING sent");
        assert!(frames.sent < frames.recv, "replies are owed to the peer");
        assert_eq!(listener.active(), 1, "the stalled connection is still open");

        let healthy = admitted_within(listener.addr, Duration::from_secs(1))
            .await
            .expect("another peer gets a PONG while the first writer is stalled");
        assert_eq!(listener.active(), 2);
        let close_by = filled.stall_not_before + write_timeout + Duration::from_secs(1);
        while listener.active() == 2 {
            assert!(
                tokio::time::Instant::now() < close_by,
                "stalled writer ends the idle reader within its write timeout"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            filled.stall_not_before.elapsed() >= write_timeout,
            "the connection closed before its writer had stalled for the write timeout"
        );
        assert_eq!(listener.active(), 1);
        assert_eq!(
            listener.metrics.closed_by_reason[CloseReason::Timeout.idx()].load(Ordering::Relaxed),
            1,
        );
        drop(peer);
        drop(healthy);
        listener.stop().await;
    }

    const IN_FLIGHT: Space = Space::new("edges", "shutdown-in-flight");

    /// On shutdown the listener accepts nothing more, an idle established
    /// connection gets EOF, an in-flight request is still answered before its
    /// connection closes, and the listener's stop returns only once that
    /// connection has ended.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_in_flight_request_is_answered_before_the_connection_closes_on_shutdown() {
        let data = tempfile::tempdir().expect("data directory");
        let gate = Arc::new(GatedDispatcher::default());
        let (server, mut busy) = served_space(data.path(), Some(gate.clone()), IN_FLIGHT).await;
        encode_ok(&mut busy, IN_FLIGHT, "The gated fixture memory is here.").await;
        let key = mint_service(&server.auth_store, IN_FLIGHT);
        let mut idle = Wire::connect(server.data_plane_addr).await;
        idle.handshake(&key.secret_bytes).await;

        let stream_id = busy.send(&gated_reason(IN_FLIGHT), None).await;
        tokio::time::timeout(Duration::from_secs(5), gate.entered.notified())
            .await
            .expect("REASON reached the embedder");

        server.trigger.signal();
        assert!(
            closes_within(&mut idle.stream, Duration::from_secs(2)).await,
            "an idle connection is closed on shutdown"
        );
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            match TcpStream::connect(server.data_plane_addr).await {
                Err(_) => break,
                Ok(mut late) => {
                    assert!(
                        closes_within(&mut late, Duration::from_secs(1)).await,
                        "a connect after shutdown is not served"
                    );
                    assert!(
                        tokio::time::Instant::now() < deadline,
                        "the listener still accepts after shutdown"
                    );
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        }
        assert!(
            !server.listener_handle.is_finished(),
            "the listener's stop returned while a request was still in flight"
        );

        gate.release.add_permits(1);
        busy.expect_reason_reply(stream_id).await;
        assert!(
            closes_within(&mut busy.stream, Duration::from_secs(2)).await,
            "the busy connection closes once its last reply is out"
        );
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while !server.listener_handle.is_finished() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the listener's stop did not return once its last connection ended"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        server.stop().await;
    }

    const LIVE_SUBSCRIPTION: Space = Space::new("edges", "shutdown-subscriber");

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_live_subscription_is_ended_with_its_eos_on_shutdown() {
        let data = tempfile::tempdir().expect("data directory");
        let (server, seed) = served_space(data.path(), None, LIVE_SUBSCRIPTION).await;
        let key = mint_service(&server.auth_store, LIVE_SUBSCRIPTION);
        let mut subscriber = Wire::connect(server.data_plane_addr).await;
        subscriber.handshake(&key.secret_bytes).await;
        let stream_id = subscriber
            .send(
                &RequestBody::Subscribe(SubscribeRequest {
                    filter: SubscriptionFilter {
                        session_filter: None,
                        kinds: None,
                        similar_to: None,
                        spaces: Some(vec![LIVE_SUBSCRIPTION.id()]),
                        memory_ids: None,
                    },
                    include_history: false,
                    from_cursor: None,
                    max_inflight: 1000,
                    act_as: LIVE_SUBSCRIPTION.act_as("subscriber"),
                }),
                None,
            )
            .await;
        let opener = subscriber.reply_on(stream_id).await;
        assert!(crate::support_harness::is_subscription_opener(&opener));

        server.trigger.signal();
        tokio::time::timeout(Duration::from_secs(2), async {
            let frame = subscriber.next_frame().await;
            assert_eq!(frame.header.stream_id_u32(), stream_id);
            assert_eq!(frame.header.flags_u8() & FLAG_EOS, FLAG_EOS);
            let mut byte = [0];
            assert_eq!(
                subscriber.stream.read(&mut byte).await.expect("read EOF"),
                0
            );
        })
        .await
        .expect("subscription EOS and EOF within two seconds");
        drop(seed);
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_still_running_at_the_drain_deadline_is_answered_cancelled() {
        let data = tempfile::tempdir().expect("data directory");
        let gate = Arc::new(GatedDispatcher::default());
        let (server, mut seed) = served_space(data.path(), Some(gate.clone()), IN_FLIGHT).await;
        encode_ok(&mut seed, IN_FLIGHT, "The gated fixture memory is here.").await;
        let drain = Duration::from_millis(300);
        let limits = ConnectionLimits {
            shutdown_drain: drain,
            write_timeout: Duration::from_secs(1),
            ..ConnectionLimits::default()
        };
        let budget = limits.shutdown_budget();
        let listener = listen("127.0.0.1:0", None, limits, topology_over(&server), false);
        let key = mint_service(&server.auth_store, IN_FLIGHT);
        let mut client = Wire::connect(listener.addr).await;
        client.handshake(&key.secret_bytes).await;
        let stream_id = client.send(&gated_reason(IN_FLIGHT), None).await;
        tokio::time::timeout(Duration::from_secs(5), gate.entered.notified())
            .await
            .expect("REASON reached the embedder");

        let started = tokio::time::Instant::now();
        listener.trigger.signal();
        tokio::time::timeout_at(started + budget, async {
            let frame = client.next_frame().await;
            assert!(started.elapsed() >= drain);
            assert_eq!(frame.header.stream_id_u32(), stream_id);
            assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
            assert_eq!(frame.header.flags_u8() & FLAG_EOS, FLAG_EOS);
            assert!(matches!(
                body(&frame),
                ResponseBody::Error(error) if error.code == ErrorCodeWire::from(ErrorCode::Cancelled)
            ));
            let mut byte = [0];
            assert_eq!(client.stream.read(&mut byte).await.expect("read EOF"), 0);
        })
        .await
        .expect("the Cancelled frame and EOF fit within the shutdown budget");
        listener
            .handle
            .await
            .expect("join listener")
            .expect("serve");
        drop(seed);
        server.stop().await;
    }
}
