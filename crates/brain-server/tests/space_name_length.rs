//! A space's name never decides the shape of its storage.
//!
//! The wire admits a space string of up to the identifier cap (256 bytes,
//! spec 04 §16.9.1). Every such name creates a space that can be written,
//! read and reopened after a restart, and every on-disk path component the
//! space owns is named by its fixed-width id. A longer name is refused at the
//! wire as `InvalidArgument` naming `act_as.space`.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_ops::handlers::limits::SPACE_STRING_MAX_BYTES;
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
const NAMESPACE: &str = "tenant_long_space";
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

fn act_as(space: &str) -> ActAs {
    ActAs {
        namespace: NAMESPACE.to_owned(),
        space: space.to_owned(),
        subject: String::new(),
        grant: bits::STANDARD_SPACE,
    }
}

fn space_create(space: &str) -> RequestBody {
    RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: Some(act_as(space)),
        extraction: brain_protocol::ExtractionMode::Enabled,
    })
}

fn encode(space: &str, text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        source_context: None,
        text: text.into(),
        session_id: 0,
        txn_id: None,
        act_as: Some(ActAs {
            subject: "fixture-user".to_owned(),
            ..act_as(space)
        }),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn recall(space: &str, cue: &str) -> RequestBody {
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
        act_as: Some(act_as(space)),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    })
}

async fn service_connection(server: &support_harness::Server) -> TcpStream {
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        vec![NAMESPACE.to_owned()],
    );
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect service principal");
    handshake_as(&mut client, &token).await;
    client
}

async fn recalled_ids(client: &mut TcpStream, stream_id: u32, space: &str, cue: &str) -> Vec<u128> {
    let (opcode, body) = round_trip(client, stream_id, recall(space, cue)).await;
    match body {
        ResponseBody::Recall(response) if opcode == Opcode::RecallResp.as_u16() => {
            response.memories.iter().map(|hit| hit.memory_id).collect()
        }
        other => panic!("RECALL failed: opcode={opcode} body={other:?}"),
    }
}

/// Every name the wire admits at its byte cap: ASCII, and four-byte UTF-8
/// whose character count is a quarter of its byte length.
fn names_at_the_cap() -> [String; 2] {
    [
        "s".repeat(SPACE_STRING_MAX_BYTES),
        "\u{1F600}".repeat(SPACE_STRING_MAX_BYTES / 4),
    ]
}

/// Every path under the shard's `spaces/` directories, relative to them.
fn space_path_components(shard: &std::path::Path) -> Vec<String> {
    let mut components = Vec::new();
    let ns_root = shard.join("ns");
    for namespace in std::fs::read_dir(&ns_root).expect("read ns/").flatten() {
        let spaces = namespace.path().join("spaces");
        let Ok(entries) = std::fs::read_dir(&spaces) else {
            continue;
        };
        let mut stack: Vec<std::path::PathBuf> = entries.flatten().map(|e| e.path()).collect();
        while let Some(path) = stack.pop() {
            let name = path
                .file_name()
                .expect("a file name")
                .to_string_lossy()
                .into_owned();
            components.push(name);
            if path.is_dir() {
                stack.extend(
                    std::fs::read_dir(&path)
                        .expect("read dir")
                        .flatten()
                        .map(|e| e.path()),
                );
            }
        }
    }
    components
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_named_at_the_wire_cap_is_created_written_read_and_reopened() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let names = names_at_the_cap();
    let mut written = Vec::new();

    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = service_connection(&server).await;
    let mut stream_id = 1;
    for name in &names {
        assert_eq!(name.len(), SPACE_STRING_MAX_BYTES);
        let (opcode, body) = round_trip(&mut client, stream_id, space_create(name)).await;
        stream_id += 2;
        match body {
            ResponseBody::SpaceCreate(response) if opcode == Opcode::SpaceCreateResp.as_u16() => {
                assert!(response.created, "SPACE_CREATE creates the space");
                assert_eq!(
                    &response.space, name,
                    "the response echoes the space string"
                );
            }
            other => panic!(
                "SPACE_CREATE with a {}-byte name failed: opcode={opcode} body={other:?}",
                name.len()
            ),
        }
        let (opcode, body) = round_trip(
            &mut client,
            stream_id,
            encode(name, "the tenant prefers green tea"),
        )
        .await;
        stream_id += 2;
        let memory_id = match body {
            ResponseBody::Encode(response) if opcode == Opcode::EncodeResp.as_u16() => {
                response.memory_id
            }
            other => panic!("ENCODE failed: opcode={opcode} body={other:?}"),
        };
        assert_eq!(
            recalled_ids(&mut client, stream_id, name, "green tea").await,
            [memory_id],
            "RECALL returns the encoded memory"
        );
        stream_id += 2;
        written.push(memory_id);
    }
    drop(client);
    server.stop().await;

    let shard = data_dir.path().join("0");
    let components = space_path_components(&shard);
    for name in &names {
        let id = brain_core::SpaceId::derive_from_string(NAMESPACE, name);
        assert!(
            components.contains(&id.0.to_string()),
            "the space's directory is named by its id"
        );
    }
    for component in &components {
        assert!(
            component.len() <= 64,
            "a space path component is fixed width, never the name: {component} ({} bytes)",
            component.len()
        );
        assert!(
            names.iter().all(|name| !component.contains(name.as_str())),
            "a space path component never carries the name: {component}"
        );
    }

    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = service_connection(&server).await;
    for (index, name) in names.iter().enumerate() {
        assert_eq!(
            recalled_ids(&mut client, 1 + 2 * index as u32, name, "green tea").await,
            [written[index]],
            "the space reopens after restart with its memory"
        );
    }
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_name_past_the_wire_cap_is_an_invalid_argument() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = service_connection(&server).await;
    let name = "s".repeat(SPACE_STRING_MAX_BYTES + 1);
    let (opcode, body) = round_trip(&mut client, 1, space_create(&name)).await;
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("expected an error body, got {body:?}");
    };
    assert_eq!(error.code as u16, 0x0040, "InvalidArgument: {error:?}");
    assert!(
        format!("{error:?}").contains("act_as.space"),
        "the refusal names the field: {error:?}"
    );
    drop(client);
    server.stop().await;
}
