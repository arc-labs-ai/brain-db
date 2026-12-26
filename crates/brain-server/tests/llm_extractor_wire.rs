//! LLM extractor declarations over the wire.
//!
//! A caller with a space declares schema at `scope = space`, and a space
//! schema holds no extractor: an `llm` extractor block uploaded there is
//! refused as a validation error naming it, nothing is activated, and
//! EXTRACTOR_LIST names only the system's built-in extractors.
//! The same block at `scope = namespace` is refused for a space caller.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{ErrorCodeWire, ExtractorListRequest, Frame, SchemaUploadRequest};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;
use tempfile::TempDir;

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers (copied from sibling extractor/schema wire suites).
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
        client_id: "llm-wire-tester".into(),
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

fn upload_request(source: &str, scope: brain_protocol::SchemaScope) -> RequestBody {
    RequestBody::SchemaUpload(SchemaUploadRequest {
        schema_document: source.into(),
        dry_run: false,
        act_as: None,
        scope,
    })
}

// A schema of the caller's own namespace ("test") declaring an LLM extractor.
const USER_LLM_SCHEMA: &str = "namespace test\n\
                               define extractor llm_prefs {\n\
                               kind: llm\n\
                               target: statement Preference\n\
                               trigger: on encode\n\
                               model: \"claude-haiku-4-5\"\n\
                               prompt: \"Extract preferences.\"\n\
                               confidence_threshold: 0.7\n\
                               }\n";

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn a_space_schema_refuses_an_llm_extractor() {
    let data_dir = TempDir::new().expect("tmp");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;
    let create = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    let (opcode, body) = round_trip(&mut client, 1, create).await;
    assert_eq!(opcode, Opcode::SpaceCreateResp.as_u16(), "{body:?}");

    let (opcode, body) = round_trip(
        &mut client,
        3,
        upload_request(USER_LLM_SCHEMA, brain_protocol::SchemaScope::Space),
    )
    .await;
    assert_eq!(opcode, Opcode::SchemaUploadResp.as_u16(), "{body:?}");
    let ResponseBody::SchemaUpload(upload) = body else {
        panic!("expected a schema upload answer, got {body:?}");
    };
    assert_eq!(upload.schema_version, 0, "nothing is activated: {upload:?}");
    assert!(
        upload.validation_errors.iter().any(|error| {
            error.message.contains("test:llm_prefs")
                && error.message.contains("outside the exact-space vocabulary")
        }),
        "the space schema refuses the extractor by name: {upload:?}"
    );

    let (opcode, body) = round_trip(
        &mut client,
        5,
        upload_request(USER_LLM_SCHEMA, brain_protocol::SchemaScope::Namespace),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16(), "Namespace: {body:?}");
    match body {
        ResponseBody::Error(error) => {
            assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        }
        other => panic!("expected an error frame, got {other:?}"),
    }

    let (opcode, body) = round_trip(
        &mut client,
        7,
        RequestBody::ExtractorList(ExtractorListRequest {
            limit: brain_protocol::EXTRACTOR_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::ExtractorListResp.as_u16());
    let list = match body {
        ResponseBody::ExtractorList(r) => r,
        other => panic!("expected ExtractorListResp, got {other:?}"),
    };
    assert!(
        list.items.iter().all(|item| item.namespace != "test"),
        "the caller's namespace registers no extractor: {:?}",
        list.items
    );

    server.stop().await;
}
