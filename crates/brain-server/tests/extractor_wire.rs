//! Extractor introspection wire-op smoke.
//!
//! Drives `EXTRACTOR_LIST` through the full data-plane stack and
//! asserts it returns the built-in extractors registered by the
//! system-schema bootstrap (`brain.entity_mentions`, `brain.gliner`,
//! `brain.llm_predicate`). Extraction is always-on — there is no
//! runtime enable/disable: an ENCODE into a space is extracted, and the
//! mentions it files resolve into that space's entities.

#![cfg(target_os = "linux")]

use std::time::{Duration, Instant};

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EntityListRequest, EntityTypeListRequest, ExtractorListRequest, Frame, StageKind, WaitMode,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use uuid::Uuid;

use brain_server::config;

mod support_harness;

use support_harness::{start, start_with_real_keystore};

const FLAG_EOS: u8 = 1 << 7;
const POLL_DEADLINE: Duration = Duration::from_secs(30);
const POLL_INTERVAL: Duration = Duration::from_millis(100);

// ---------------------------------------------------------------------------
// Wire helpers — copied from schema_wire.rs.
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
    let payload_len = u32::from_be_bytes([0, header[16], header[17], header[18]]) as usize;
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
        client_id: "extractor-tester".into(),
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

async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    let payload = req.encode();
    send_frame(client, Frame::new(opcode, FLAG_EOS, stream_id, payload)).await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        &resp.payload,
    )
    .expect("decode resp");
    (resp_opcode, body)
}

/// Send one request, retrying while the space owner answers "busy, retry
/// after" (it is committing a derivation). Every request here is a read or
/// carries a request id.
async fn call(
    client: &mut TcpStream,
    stream_id: &mut u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let started = Instant::now();
    loop {
        let id = *stream_id;
        *stream_id += 2;
        let (opcode, body) = round_trip(client, id, req.clone()).await;
        match &body {
            ResponseBody::Error(error) if started.elapsed() < POLL_DEADLINE => {
                match error.retry_after_ms {
                    Some(wait_ms) => {
                        tokio::time::sleep(Duration::from_millis(u64::from(wait_ms).min(1000)))
                            .await
                    }
                    None => return (opcode, body),
                }
            }
            _ => return (opcode, body),
        }
    }
}

/// Create the authenticated caller's space; every memory operation needs one.
async fn create_space(client: &mut TcpStream, stream_id: &mut u32) {
    let request = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        request_id: *Uuid::now_v7().as_bytes(),
        act_as: None,
    });
    match call(client, stream_id, request).await {
        (_, ResponseBody::SpaceCreate(created)) => assert!(created.created),
        (opcode, other) => panic!("SPACE_CREATE failed: opcode={opcode} {other:?}"),
    }
}

/// Encode `text` into the caller's space. A space write acknowledges once the
/// memory is durable and promises similarity links, the temporal link and
/// extraction as its pending stages.
async fn encode(client: &mut TcpStream, stream_id: &mut u32, text: &str) {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 1,
        request_id: *Uuid::now_v7().as_bytes(),
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    };
    match call(client, stream_id, RequestBody::Encode(req)).await {
        (_, ResponseBody::Encode(response)) => assert_eq!(
            response.pending_stages,
            [
                StageKind::AutoEdge,
                StageKind::TemporalEdge,
                StageKind::Extractor
            ],
            "a space memory promises its derivation stages"
        ),
        (opcode, other) => panic!("ENCODE failed: opcode={opcode} {other:?}"),
    }
}

/// Every entity name the caller's space lists, across every entity type.
async fn entity_names(client: &mut TcpStream, stream_id: &mut u32) -> Vec<String> {
    let types = match call(
        client,
        stream_id,
        RequestBody::EntityTypeList(EntityTypeListRequest { act_as: None }),
    )
    .await
    {
        (_, ResponseBody::EntityTypeList(frame)) => frame.items,
        (opcode, other) => panic!("ENTITY_TYPE_LIST failed: opcode={opcode} {other:?}"),
    };
    let mut names = Vec::new();
    for entity_type in types {
        let request = RequestBody::EntityList(EntityListRequest {
            entity_type_id: entity_type.entity_type_id,
            name_prefix: String::new(),
            mention_count_min: 0,
            include_tombstoned: false,
            include_merged: false,
            limit: 1000,
            cursor: Vec::new(),
            act_as: None,
        });
        match call(client, stream_id, request).await {
            (_, ResponseBody::EntityList(frame)) => names.extend(
                frame
                    .items
                    .into_iter()
                    .filter_map(|item| item.entity.canonical_name),
            ),
            (opcode, other) => panic!("ENTITY_LIST failed: opcode={opcode} {other:?}"),
        }
    }
    names
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// End-to-end: an ENCODE into a space runs the always-on pattern extractor,
/// which files entity mentions that the space derivation resolves into the
/// space's own entities. Prove the whole encode -> extraction -> resolution
/// chain by reading the resolved entity back through ENTITY_LIST.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn encode_extraction_resolves_mentions_into_space_entities() {
    let data_dir = tempfile::TempDir::new().expect("tmp");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;
    let mut stream_id = 1;
    create_space(&mut client, &mut stream_id).await;
    assert!(
        entity_names(&mut client, &mut stream_id).await.is_empty(),
        "a new space lists no entity"
    );

    // An initials-form proper noun the model-free pattern tier lifts as an
    // entity mention.
    encode(
        &mut client,
        &mut stream_id,
        "A. Johnson works at Acme Corporation",
    )
    .await;

    let started = Instant::now();
    loop {
        let names = entity_names(&mut client, &mut stream_id).await;
        if names.iter().any(|name| name == "A. Johnson") {
            break;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the mention never resolved into a space entity: {names:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn extractor_list_returns_seeded_builtins() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::ExtractorList(ExtractorListRequest { act_as: None }),
    )
    .await;
    assert_eq!(opcode, Opcode::ExtractorListResp.as_u16());
    match body {
        ResponseBody::ExtractorList(r) => {
            assert!(r.is_final);
            // The system-schema bootstrap seeds the three extraction tiers.
            assert_eq!(r.items.len(), 3);
            assert_eq!(r.total, 3);
            let names: Vec<&str> = r.items.iter().map(|i| i.name.as_str()).collect();
            assert!(names.contains(&"entity_mentions"));
            assert!(names.contains(&"gliner"));
            assert!(names.contains(&"llm_predicate"));
            for item in &r.items {
                assert_eq!(item.namespace, "brain");
            }
        }
        other => panic!("expected ExtractorListResp, got {other:?}"),
    }

    server.stop().await;
}
