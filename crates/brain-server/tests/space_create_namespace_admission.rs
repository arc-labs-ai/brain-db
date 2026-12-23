//! A namespace comes into existence when its first space is created.
//!
//! SPACE_CREATE is the one operation that admits a caller's namespace on a
//! server that has never seen it: it interns the name, records the shard's
//! address for it and creates its directories, then creates the space. Every
//! other operation refuses a namespace that has not been admitted with
//! "space not found" and leaves the registry untouched.
//!
//! The caller here is a service principal driving tenants through `act_as`,
//! which is how the hosted control plane provisions a tenant.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, RecallRequest, RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{ActAs, Frame};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;
const PROVISIONED: &str = "tenant_provisioned";
const NEVER_CREATED: &str = "tenant_never_created";
const SPACE: &str = "workspace-main";

async fn read_one_frame(stream: &mut TcpStream) -> Frame {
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
    let (frame, _) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    round_trip_keyed(client, stream_id, req, None).await
}

async fn round_trip_keyed(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
    key: Option<[u8; 16]>,
) -> (u16, ResponseBody) {
    let (opcode, body, _) = round_trip_receipted(client, stream_id, req, key).await;
    (opcode, body)
}

async fn round_trip_receipted(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
    key: Option<[u8; 16]>,
) -> (u16, ResponseBody, brain_protocol::receipt::Receipt) {
    let opcode = req.opcode().as_u16();
    send_frame(
        client,
        Frame::new(
            opcode,
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&req, key),
        ),
    )
    .await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let (envelope, payload) =
        brain_protocol::envelope::ResponseEnvelope::decode_prefix(&resp.payload)
            .expect("response envelope");
    assert_eq!(
        envelope.server_request_id != envelope.receipt.server_request_id,
        envelope.receipt.replayed
    );
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        payload,
    )
    .expect("decode resp");
    (resp_opcode, body, envelope.receipt)
}

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "namespace-admission-tester".into(),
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

fn act_as(namespace: &str) -> ActAs {
    ActAs {
        namespace: namespace.to_owned(),
        space: SPACE.to_owned(),
        subject: String::new(),
        grant: bits::STANDARD_SPACE,
    }
}

fn space_create(namespace: &str) -> RequestBody {
    RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: Some(act_as(namespace)),
        extraction: brain_protocol::ExtractionMode::Enabled,
    })
}

fn encode(namespace: &str, text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: Some(ActAs {
            subject: "fixture-user".to_owned(),
            ..act_as(namespace)
        }),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn recall(namespace: &str, cue: &str) -> RequestBody {
    RequestBody::Recall(RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 50,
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
        act_as: Some(act_as(namespace)),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    })
}

fn expect_space_not_found(opcode: u16, body: &ResponseBody, what: &str) {
    assert_eq!(opcode, Opcode::Error.as_u16(), "{what}: {body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("{what}: expected an error body, got {body:?}");
    };
    assert_eq!(
        error.message, "space not found: no active space for this authenticated scope",
        "{what}: {error:?}"
    );
}

fn registry_lookup(data_dir: &std::path::Path, name: &str) -> Option<brain_core::NamespaceId> {
    let db = brain_metadata::MetadataDb::open(data_dir.join("0").join("metadata.redb"))
        .expect("open the shard registry after shutdown");
    let rtxn = db.read_txn().expect("registry read");
    brain_metadata::namespace::namespace_lookup_by_name(&rtxn, name).expect("registry lookup")
}

fn catalog_entry(
    data_dir: &std::path::Path,
    name: &str,
) -> Option<brain_storage::NamespaceCatalogEntry> {
    brain_storage::load_catalog(&data_dir.join("0"))
        .expect("read the shard namespace catalog")
        .into_iter()
        .find(|entry| entry.name == name)
}

async fn service_connection(server: &support_harness::Server) -> TcpStream {
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        vec![PROVISIONED.to_owned(), NEVER_CREATED.to_owned()],
    );
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect service principal");
    handshake_as(&mut client, &token).await;
    client
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn space_create_admits_a_namespace_the_server_has_never_seen() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = service_connection(&server).await;

    let request_id = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, body, original) =
        round_trip_receipted(&mut client, 1, space_create(PROVISIONED), Some(request_id)).await;
    assert!(!original.replayed);
    match body {
        ResponseBody::SpaceCreate(response) if opcode == Opcode::SpaceCreateResp.as_u16() => {
            assert!(response.created, "the first SPACE_CREATE creates the space");
        }
        other => panic!("SPACE_CREATE on a fresh server failed: opcode={opcode} body={other:?}"),
    }

    let (opcode, body, replay) =
        round_trip_receipted(&mut client, 3, space_create(PROVISIONED), Some(request_id)).await;
    assert_eq!(replay, original.into_replayed());
    assert_eq!(opcode, Opcode::Error.as_u16());
    assert!(matches!(body, ResponseBody::Error(error)
        if error.code == brain_protocol::shared::enums::ErrorCodeWire::IdempotencyConflict));
    let (opcode, body) = round_trip_keyed(
        &mut client,
        5,
        space_create(PROVISIONED),
        Some(*uuid::Uuid::now_v7().as_bytes()),
    )
    .await;
    match body {
        ResponseBody::SpaceCreate(response) if opcode == Opcode::SpaceCreateResp.as_u16() => {
            assert!(!response.created, "a second SPACE_CREATE finds the space");
        }
        other => panic!("second SPACE_CREATE failed: opcode={opcode} body={other:?}"),
    }

    let (opcode, body) = round_trip(
        &mut client,
        7,
        encode(PROVISIONED, "the tenant prefers green tea"),
    )
    .await;
    let memory_id = match body {
        ResponseBody::Encode(response) if opcode == Opcode::EncodeResp.as_u16() => {
            response.memory_id
        }
        other => panic!("ENCODE in the admitted namespace failed: opcode={opcode} body={other:?}"),
    };
    let (opcode, body) = round_trip(&mut client, 9, recall(PROVISIONED, "green tea")).await;
    match body {
        ResponseBody::Recall(response) if opcode == Opcode::RecallResp.as_u16() => {
            let ids: Vec<u128> = response.memories.iter().map(|hit| hit.memory_id).collect();
            assert_eq!(ids, [memory_id], "RECALL returns the encoded memory");
        }
        other => panic!("RECALL in the admitted namespace failed: opcode={opcode} body={other:?}"),
    }

    drop(client);
    server.stop().await;
    let namespace =
        registry_lookup(data_dir.path(), PROVISIONED).expect("SPACE_CREATE interned the namespace");
    assert!(!namespace.is_system());
    let entry = catalog_entry(data_dir.path(), PROVISIONED)
        .expect("SPACE_CREATE recorded the namespace's address");
    assert_eq!(entry.id, namespace.raw());
    assert!(
        brain_storage::NamespacePaths::at(data_dir.path().join("0"), entry.uuid)
            .root()
            .is_dir(),
        "SPACE_CREATE created the namespace's directory"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn operations_other_than_space_create_never_admit_a_namespace() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = service_connection(&server).await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        encode(NEVER_CREATED, "written before provisioning"),
    )
    .await;
    expect_space_not_found(opcode, &body, "ENCODE in a never-created namespace");
    let (opcode, body) = round_trip(&mut client, 3, recall(NEVER_CREATED, "provisioning")).await;
    expect_space_not_found(opcode, &body, "RECALL in a never-created namespace");

    drop(client);
    server.stop().await;
    assert_eq!(
        registry_lookup(data_dir.path(), NEVER_CREATED),
        None,
        "a refused operation must not intern the namespace"
    );
    assert!(
        catalog_entry(data_dir.path(), NEVER_CREATED).is_none(),
        "a refused operation must not record a namespace address"
    );
}
