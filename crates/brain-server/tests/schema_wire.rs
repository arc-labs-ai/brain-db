//! Schema wire-op smoke.
//!
//! Drives `SCHEMA_UPLOAD` / `SCHEMA_GET` / `SCHEMA_LIST` /
//! `SCHEMA_VALIDATE` through the full data-plane stack (TCP →
//! frame codec → connection layer → shard executor → brain-ops
//! dispatch → brain-metadata schema_store + brain-protocol schema
//! parser/validator) and asserts:
//!
//! - Each request opcode produces the matching response opcode.
//! - UPLOAD at `scope = space` bumps the space's version counter, and GET and
//!   LIST answer the space's active version only.
//! - Parse / validation errors ride in the response body's
//!   `validation_errors` field with `schema_version == 0` (not as
//!   ERROR frames).
//! - Wire-layer errors (empty document, missing namespace) DO
//!   produce ERROR frames.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_protocol::{
    SchemaGetRequest, SchemaListRequest, SchemaScope, SchemaUploadRequest, SchemaValidateRequest,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start, start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Frame helpers.
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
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
        client_id: "schema-tester".into(),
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

/// SCHEMA_UPLOAD of `source` at the caller's own space.
fn space_upload_request(source: &str, dry_run: bool) -> RequestBody {
    RequestBody::SchemaUpload(SchemaUploadRequest {
        schema_document: source.into(),
        dry_run,
        act_as: None,
        scope: SchemaScope::Space,
    })
}

/// A connection of namespace `acme` bound to a space it has created, on a
/// server whose real keystore lets SPACE_CREATE publish.
async fn acme_space_client(server: &Server) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    let acme = server.mint(
        "acme",
        *uuid::Uuid::now_v7().as_bytes(),
        brain_metadata::api_keys::bits::FULL,
    );
    complete_handshake(&mut client, &acme).await;
    let create = RequestBody::SpaceCreate(brain_protocol::envelope::request::SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    match round_trip(&mut client, 101, create).await {
        (_, ResponseBody::SpaceCreate(response)) => assert!(response.created),
        (opcode, other) => panic!("SPACE_CREATE failed: 0x{opcode:04x} {other:?}"),
    }
    client
}

const ACME_SCHEMA: &str = "namespace acme\n\
                       define entity_type Foo { attributes {} }\n";

const ACME_WITH_ADDED_PREDICATE: &str = "namespace acme\n\
                       define entity_type Foo { attributes {} }\n\
                       define predicate prefers { kind: Preference object: Value<text> }\n";

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn upload_get_list_smoke() {
    let data_dir = tempfile::tempdir().expect("data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = acme_space_client(&server).await;

    // Upload the initial schema.
    let (opcode, body) = round_trip(&mut client, 1, space_upload_request(ACME_SCHEMA, false)).await;
    assert_eq!(opcode, Opcode::SchemaUploadResp.as_u16());
    match body {
        ResponseBody::SchemaUpload(r) => {
            assert_eq!(r.namespace, "acme");
            assert_eq!(r.schema_version, 1);
            assert!(r.validation_errors.is_empty());
        }
        other => panic!("expected SchemaUploadResp, got {other:?}"),
    }

    // GET active (version=0).
    let (opcode, body) = round_trip(
        &mut client,
        3,
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "acme".into(),
            version: 0,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SchemaGetResp.as_u16());
    match body {
        ResponseBody::SchemaGet(r) => {
            assert_eq!(r.namespace, "acme");
            assert_eq!(r.schema_version, 1);
            assert!(r.schema_document.contains("define entity_type Foo"));
        }
        other => panic!("expected SchemaGetResp, got {other:?}"),
    }

    // LIST.
    let (opcode, body) = round_trip(
        &mut client,
        5,
        RequestBody::SchemaList(SchemaListRequest {
            namespace: "acme".into(),
            limit: 0,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SchemaListResp.as_u16());
    match body {
        ResponseBody::SchemaList(r) => {
            assert_eq!(r.namespace, "acme");
            assert_eq!(r.total, 1);
            assert_eq!(r.items.len(), 1);
            assert_eq!(r.items[0].schema_version, 1);
            assert!(r.is_final);
        }
        other => panic!("expected SchemaListResp, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn upload_bumps_version_and_list_holds_the_active_version() {
    let data_dir = tempfile::tempdir().expect("data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = acme_space_client(&server).await;

    let (_, _) = round_trip(&mut client, 1, space_upload_request(ACME_SCHEMA, false)).await;
    let (_, body) = round_trip(
        &mut client,
        3,
        space_upload_request(ACME_WITH_ADDED_PREDICATE, false),
    )
    .await;
    match body {
        ResponseBody::SchemaUpload(r) => {
            assert_eq!(r.schema_version, 2);
        }
        other => panic!("expected SchemaUploadResp, got {other:?}"),
    }

    let (_, body) = round_trip(
        &mut client,
        5,
        RequestBody::SchemaList(SchemaListRequest {
            namespace: "acme".into(),
            limit: 0,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::SchemaList(r) => {
            assert_eq!(r.items.len(), 1, "a space keeps only its active version");
            assert_eq!(r.items[0].schema_version, 2);
        }
        other => panic!("expected SchemaListResp, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn get_by_explicit_version_answers_only_the_active_version() {
    let data_dir = tempfile::tempdir().expect("data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = acme_space_client(&server).await;

    // Upload two revisions. The second adds a predicate and becomes active.
    let (_, _) = round_trip(&mut client, 1, space_upload_request(ACME_SCHEMA, false)).await;
    let (_, _) = round_trip(
        &mut client,
        3,
        space_upload_request(ACME_WITH_ADDED_PREDICATE, false),
    )
    .await;

    // GET active returns the revision carrying the added predicate.
    let (_, body) = round_trip(
        &mut client,
        5,
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "acme".into(),
            version: 0,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::SchemaGet(r) => {
            assert_eq!(r.schema_version, 2);
            assert!(r.schema_document.contains("define predicate"));
        }
        other => panic!("expected SchemaGetResp, got {other:?}"),
    }

    // GET explicit version=1 → NotFound: a space keeps only its active
    // version.
    let (opcode, body) = round_trip(
        &mut client,
        7,
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "acme".into(),
            version: 1,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn validate_dry_run_returns_would_be_version() {
    let data_dir = tempfile::tempdir().expect("data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = acme_space_client(&server).await;

    // Validate on a space with no schema → would_be = 1.
    let (_, body) = round_trip(
        &mut client,
        1,
        RequestBody::SchemaValidate(SchemaValidateRequest {
            schema_document: ACME_SCHEMA.into(),
            act_as: None,
            scope: Some(SchemaScope::Space),
        }),
    )
    .await;
    match body {
        ResponseBody::SchemaValidate(r) => {
            assert_eq!(r.namespace, "acme");
            assert_eq!(r.would_be_version, 1);
            assert!(r.validation_errors.is_empty());
        }
        other => panic!("expected SchemaValidateResp, got {other:?}"),
    }

    // Persist the first revision. A dry-run upload predicts revision 2.
    let (_, _) = round_trip(&mut client, 3, space_upload_request(ACME_SCHEMA, false)).await;
    let (_, body) = round_trip(&mut client, 5, space_upload_request(ACME_SCHEMA, true)).await;
    match body {
        ResponseBody::SchemaUpload(r) => {
            assert_eq!(r.schema_version, 2);
        }
        other => panic!("expected SchemaUploadResp, got {other:?}"),
    }
    let (_, body) = round_trip(
        &mut client,
        9,
        RequestBody::SchemaValidate(SchemaValidateRequest {
            schema_document: ACME_SCHEMA.into(),
            act_as: None,
            scope: Some(SchemaScope::Space),
        }),
    )
    .await;
    match body {
        ResponseBody::SchemaValidate(r) => assert_eq!(r.would_be_version, 2),
        other => panic!("expected SchemaValidateResp, got {other:?}"),
    }

    // LIST still names version 1 — validate and dry runs persist nothing.
    let (_, body) = round_trip(
        &mut client,
        7,
        RequestBody::SchemaList(SchemaListRequest {
            namespace: "acme".into(),
            limit: 0,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::SchemaList(r) => {
            assert_eq!(r.items.len(), 1);
            assert_eq!(r.items[0].schema_version, 1);
        }
        other => panic!("expected SchemaListResp, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn parse_error_rides_in_validation_errors_not_error_frame() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        space_upload_request("namespace -x\n", false),
    )
    .await;
    assert_eq!(
        opcode,
        Opcode::SchemaUploadResp.as_u16(),
        "parse failure is a structured response, not an ERROR frame"
    );
    match body {
        ResponseBody::SchemaUpload(r) => {
            assert_eq!(r.schema_version, 0);
            assert!(!r.validation_errors.is_empty());
            assert_eq!(r.validation_errors[0].severity, 2);
        }
        other => panic!("expected SchemaUploadResp, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn reserved_brain_namespace_validation_error() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let (_, body) = round_trip(
        &mut client,
        1,
        space_upload_request(
            "namespace brain\ndefine entity_type Foo { attributes {} }\n",
            false,
        ),
    )
    .await;
    match body {
        ResponseBody::SchemaUpload(r) => {
            assert_eq!(r.schema_version, 0);
            assert!(r
                .validation_errors
                .iter()
                .any(|e| e.code == "NamespaceInvalidIdentifier"));
        }
        other => panic!("expected SchemaUploadResp, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn empty_document_returns_error_frame() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let (opcode, body) = round_trip(&mut client, 1, space_upload_request("", false)).await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    match body {
        ResponseBody::Error(_) => {}
        other => panic!("expected Error frame, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn schema_get_missing_returns_error_frame() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "never_uploaded".into(),
            version: 0,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    match body {
        ResponseBody::Error(_) => {}
        other => panic!("expected Error frame, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn system_schema_visible_via_schema_get() {
    let data_dir = tempfile::tempdir().expect("data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = acme_space_client(&server).await;

    let (_, body) = round_trip(
        &mut client,
        1,
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "brain".into(),
            version: 0,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::SchemaGet(r) => {
            assert_eq!(r.namespace, "brain");
            assert_eq!(r.schema_version, 1);
            for declared in [
                "define label_group referents",
                "define label_group temporal",
                "define label_group measurements",
                "define relation_type related_to",
                "define extractor classifier",
                "define extractor llm_predicate",
            ] {
                assert!(
                    r.schema_document.contains(declared),
                    "system schema renders `{declared}`: {}",
                    r.schema_document
                );
            }
            assert!(
                !r.schema_document.contains("define entity_type"),
                "the system schema declares no entity type: {}",
                r.schema_document
            );
        }
        other => panic!("expected SchemaGetResp, got {other:?}"),
    }

    server.stop().await;
}
