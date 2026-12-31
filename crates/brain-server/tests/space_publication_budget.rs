#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthOkPayload, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_server::config;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tracing::Instrument;

mod support_harness;

const FLAG_EOS: u8 = 1 << 7;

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

async fn round_trip_once(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    send_frame(
        client,
        Frame::new(
            opcode,
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&req, None),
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

/// Handshake presenting `token` and return the server-derived `AuthOkPayload`
/// so the caller can assert which tenant the connection was bound to.
async fn handshake_authok(client: &mut TcpStream, token: &[u8]) -> AuthOkPayload {
    let hello = HelloPayload {
        client_id: "space-publication-tester".into(),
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
    assert_eq!(
        auth_ok.header.opcode_u16(),
        Opcode::AuthOk.as_u16(),
        "expected AuthOk, got 0x{:04x}",
        auth_ok.header.opcode_u16()
    );
    AuthOkPayload::decode(&auth_ok.payload).expect("decode AuthOk")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn eight_concurrent_creates_in_distinct_namespaces() {
    const CLIENTS: u8 = 8;
    // The machine is pinned whole, cores included: four cores keep fewer
    // blocking lanes than there are creates, and the shard holds one
    // publication cache per lane it keeps. The creates beyond that wait for a
    // released cache instead of being refused or growing the envelope.
    let machine = brain_core::bounds::Probe {
        cores: Some(4),
        ..brain_server::machine::probe(Some(8 * 1024 * 1024 * 1024), Some(65_536), None, 1)
    };
    let bounds = brain_core::bounds::resolve(&machine, &brain_core::bounds::Overrides::default());
    assert!(brain_core::bounds::install(bounds));
    let consumer = brain_core::CacheConsumer::SpacePublicationPageCaches;
    let per_cache = bounds.space_publication_cache_bytes_per_store;
    let shard_bounds = brain_core::bounds::MachineBounds {
        shards: 1,
        ..bounds
    };
    let boot = brain_server::machine::reserve_boot_memory(None, &shard_bounds)
        .expect("the one-shard layout fits");
    let envelope = boot
        .runtime_envelope(0, consumer)
        .expect("publication envelope");
    let caches = envelope.ceiling().bytes().expect("a fixed envelope") / per_cache;
    assert_eq!(caches, bounds.blocking_lanes_min as u64);
    assert!(
        caches < u64::from(CLIENTS),
        "{caches} publication caches must be fewer than {CLIENTS} creates for creates to wait"
    );
    assert!(bounds.blocking_lanes_ceiling > bounds.blocking_lanes_min);
    // The envelope admits no more caches than it holds, however many lanes
    // the pool grows to.
    let held: Vec<_> = (0..caches)
        .map(|_| envelope.reserve(consumer, per_cache).expect("a cache fits"))
        .collect();
    assert!(envelope.reserve(consumer, per_cache).is_err());
    drop(held);
    drop(boot);
    let dir = tempfile::tempdir().expect("data dir");
    let server = support_harness::start_with_real_keystore(dir.path()).await;
    let mut clients = Vec::with_capacity(usize::from(CLIENTS));
    for index in 0..CLIENTS {
        let namespace = format!("publication-{index}");
        let token = server.mint(
            &namespace,
            [index + 1; 16],
            brain_metadata::api_keys::bits::FULL,
        );
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect");
        let auth = handshake_authok(&mut client, &token).await;
        assert_eq!(auth.namespace, namespace);
        clients.push(client);
    }

    let mut creates = tokio::task::JoinSet::new();
    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(usize::from(CLIENTS)));
    for mut client in clients {
        let barrier = barrier.clone();
        creates.spawn(
            async move {
                barrier.wait().await;
                round_trip_once(
                    &mut client,
                    1,
                    RequestBody::SpaceCreate(SpaceCreateRequest {
                        metadata: None,
                        act_as: None,
                        extraction: brain_protocol::ExtractionMode::Enabled,
                    }),
                )
                .await
            }
            .in_current_span(),
        );
    }

    let responses = tokio::time::timeout(std::time::Duration::from_secs(30), creates.join_all())
        .await
        .expect("concurrent creates completed");
    server.stop().await;
    for response in responses {
        assert!(
            matches!(&response, (opcode, ResponseBody::SpaceCreate(created))
                if *opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
            "SPACE_CREATE failed: {response:?}"
        );
    }
}
