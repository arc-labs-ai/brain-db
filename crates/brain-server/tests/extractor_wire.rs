//! Extractor introspection wire-op smoke.
//!
//! Drives `EXTRACTOR_LIST` through the full data-plane stack and
//! asserts it returns the two extraction stages the system-schema bootstrap
//! registers (`brain.classifier` detects, `brain.llm_predicate` composes).
//! Extraction is always-on — there is no runtime enable/disable: an ENCODE
//! into a space is extracted, and the referents its facts cite resolve into
//! that space's entities.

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

use brain_server::config;

mod support_compose;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_harness::start;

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
        client_id: "extractor-tester".into(),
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
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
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
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    };
    match call(client, stream_id, RequestBody::Encode(req)).await {
        (_, ResponseBody::Encode(response)) => assert_eq!(
            response.pending_stages,
            [
                StageKind::Embedding,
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
        RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }),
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
            kind: String::new(),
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

/// End-to-end: an ENCODE into a space runs the always-on extraction stages:
/// detection finds a named referent, composition cites it in a fact, and the
/// space derivation resolves it into the space's own entity. Prove the whole
/// encode -> extraction -> resolution chain by reading the resolved entity
/// back through ENTITY_LIST.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn encode_extraction_resolves_mentions_into_space_entities() {
    let data_dir = tempfile::TempDir::new().expect("tmp");
    let provider = support_compose::composer().await;
    let server = support_compose::start(
        data_dir.path(),
        "test",
        &provider,
        support_harness::stub_dispatcher(),
        |spawn| spawn,
    )
    .await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;
    let mut stream_id = 1;
    create_space(&mut client, &mut stream_id).await;
    let (_, declared) = call(
        &mut client,
        &mut stream_id,
        support_compose::declare("test", None),
    )
    .await;
    support_compose::assert_declared(&declared);
    assert!(
        entity_names(&mut client, &mut stream_id).await.is_empty(),
        "a new space lists no entity"
    );

    // An initials-form name the fixture detector finds as a `Person`.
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

    // The system-schema bootstrap seeds the two extraction stages; one per
    // page crosses a page boundary in qualified-name order.
    let mut names = Vec::new();
    let mut cursor = Vec::new();
    for (stream_id, last) in [(1, false), (3, true)] {
        let (opcode, body) = round_trip(
            &mut client,
            stream_id,
            RequestBody::ExtractorList(ExtractorListRequest {
                limit: 1,
                cursor: cursor.clone(),
                act_as: None,
            }),
        )
        .await;
        assert_eq!(opcode, Opcode::ExtractorListResp.as_u16(), "{body:?}");
        let ResponseBody::ExtractorList(r) = body else {
            panic!("expected ExtractorListResp, got {body:?}");
        };
        assert_eq!(r.items.len(), 1);
        assert_eq!(r.items[0].namespace, "brain");
        names.push(r.items[0].name.clone());
        assert_eq!(r.next_cursor.is_empty(), last, "stream {stream_id}");
        cursor = r.next_cursor;
    }
    assert_eq!(names, ["classifier", "llm_predicate"]);

    server.stop().await;
}
