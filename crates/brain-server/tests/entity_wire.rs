//! Entity wire-op smoke.
//!
//! Drives `ENTITY_CREATE` / `ENTITY_GET` / `ENTITY_UPDATE` / `ENTITY_RENAME`
//! through the full data-plane stack (TCP → frame codec → connection
//! layer → shard executor → the caller's exact space generation) and asserts:
//!
//! - Each request opcode produces the matching response opcode.
//! - An entity is created in, and read back from, a created space.
//! - ENTITY_UPDATE and ENTITY_RENAME are refused on a space and change
//!   nothing: a space's graph is written by extraction, ENTITY_CREATE and
//!   RELATION_CREATE alone.
//! - Negative paths return ERROR with the expected category.
//!
//! Mirrors the e2e.rs wire-smoke pattern (Linux-only via zigbuild).

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
use brain_protocol::Frame;
use brain_protocol::{
    EntityCreateRequest, EntityGetRequest, EntityRenameRequest, EntityUpdateRequest, EntityView,
    SpaceCreateRequest,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;
/// `Person` entity-type id seeded by `MetadataDb::open`.
const PERSON_TYPE_ID: u32 = 1;

// ---------------------------------------------------------------------------
// Frame helpers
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
        client_id: "wire-tester".into(),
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

/// Send one request frame, read one response. Returns the decoded
/// response body alongside the wire opcode for sanity checks.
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

fn rid() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

/// Register the default caller's namespace on the shard before it boots.
fn prepare_namespace(data_dir: &std::path::Path) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("shard directories");
    let db =
        brain_metadata::MetadataDb::open(shard_root.join("metadata.redb")).expect("shard registry");
    let txn = db.write_txn().expect("write namespace");
    brain_metadata::namespace::namespace_intern_or_get(&txn, "test", 1)
        .expect("register test namespace");
    txn.commit().expect("commit namespace");
}

/// Boot one shard on real key material and create the default caller's
/// space, which every entity of these tests lives in.
async fn start_in_space() -> (Server, TcpStream) {
    let data_dir = tempfile::tempdir().expect("tmp");
    prepare_namespace(data_dir.path());
    let mut server = start_with_real_keystore(data_dir.path()).await;
    server._data_dir = Some(data_dir);
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;
    let (opcode, body) = round_trip(
        &mut client,
        99,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            request_id: rid(),
            act_as: None,
        }),
    )
    .await;
    assert!(
        matches!(&body, ResponseBody::SpaceCreate(created)
            if opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
        "SPACE_CREATE failed: {body:?}"
    );
    (server, client)
}

fn create_request(name: &str, attributes_blob: &[u8]) -> RequestBody {
    RequestBody::EntityCreate(EntityCreateRequest {
        entity_type_id: PERSON_TYPE_ID,
        canonical_name: name.into(),
        aliases: vec![],
        attributes_blob: attributes_blob.to_vec(),
        session_id: 0,
        request_id: rid(),
        act_as: None,
    })
}

async fn create_entity(
    client: &mut TcpStream,
    stream_id: u32,
    name: &str,
    attributes_blob: &[u8],
) -> [u8; 16] {
    let (opcode, body) = round_trip(client, stream_id, create_request(name, attributes_blob)).await;
    assert_eq!(
        opcode,
        Opcode::EntityCreateResp.as_u16(),
        "create resp opcode: {body:?}"
    );
    match body {
        ResponseBody::EntityCreate(r) => {
            assert_ne!(r.entity_id, [0u8; 16], "non-zero EntityId");
            r.entity_id
        }
        other => panic!("expected EntityCreateResp, got {other:?}"),
    }
}

async fn get_entity(client: &mut TcpStream, stream_id: u32, entity_id: [u8; 16]) -> EntityView {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityGetResp.as_u16(), "{body:?}");
    match body {
        ResponseBody::EntityGet(r) => {
            assert_eq!(r.entity.entity_id, entity_id);
            r.entity
        }
        other => panic!("expected EntityGetResp, got {other:?}"),
    }
}

fn update(entity_id: [u8; 16], canonical_name: &str, attributes_blob: &[u8]) -> RequestBody {
    RequestBody::EntityUpdate(EntityUpdateRequest {
        entity_id,
        canonical_name: canonical_name.into(),
        aliases: vec![],
        attributes_blob: attributes_blob.to_vec(),
        request_id: rid(),
        act_as: None,
    })
}

fn rename(entity_id: [u8; 16], new_canonical_name: &str) -> RequestBody {
    RequestBody::EntityRename(EntityRenameRequest {
        entity_id,
        new_canonical_name: new_canonical_name.into(),
        move_to_alias: true,
        request_id: rid(),
        act_as: None,
    })
}

/// A graph edit an exact space does not record: InvalidArgument naming the
/// operation.
fn assert_refused_on_space((opcode, body): (u16, ResponseBody), operation: &str) {
    assert_eq!(opcode, Opcode::Error.as_u16(), "{operation}: {body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("{operation}: expected Error, got {body:?}");
    };
    assert_eq!(
        error.code,
        ErrorCodeWire::InvalidArgument as u16,
        "{operation}: {error:?}"
    );
    assert!(
        error
            .message
            .contains(&format!("{operation} is not supported on an exact space")),
        "the refusal names {operation}: {error:?}"
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// An entity is created and read back from its space; ENTITY_UPDATE and
/// ENTITY_RENAME are refused there and the entity reads the same after each.
#[tokio::test(flavor = "current_thread")]
async fn entity_create_get_round_trips_and_update_rename_are_refused() {
    let (server, mut client) = start_in_space().await;

    let entity_id = create_entity(&mut client, 1, "Alice", &[]).await;
    let created = get_entity(&mut client, 3, entity_id).await;
    assert_eq!(created.canonical_name.as_deref(), Some("Alice"));
    assert_eq!(created.normalized_name.as_deref(), Some("alice"));
    assert_eq!(created.entity_type_id, PERSON_TYPE_ID);
    assert!(created.aliases.is_empty());
    assert_eq!(created.embedding_version, 0);
    assert!(created.created_at_unix_nanos.is_some_and(|at| at > 0));
    // A direct entity write cites no memory.
    assert_eq!(created.mention_count, 0);

    // A create records its alias list beside the canonical spelling.
    let mut with_aliases = create_request("Alicia", &[]);
    if let RequestBody::EntityCreate(request) = &mut with_aliases {
        request.aliases = vec!["A.".into(), "Ali".into()];
    }
    let (opcode, body) = round_trip(&mut client, 5, with_aliases).await;
    assert_eq!(
        opcode,
        Opcode::EntityCreateResp.as_u16(),
        "an alias list is accepted: {body:?}"
    );
    let ResponseBody::EntityCreate(aliased) = body else {
        panic!("expected EntityCreateResp, got {body:?}");
    };
    assert_ne!(aliased.entity_id, entity_id);
    let aliased = get_entity(&mut client, 21, aliased.entity_id).await;
    assert_eq!(aliased.canonical_name.as_deref(), Some("Alicia"));
    let mut aliases = aliased.aliases.clone();
    aliases.sort();
    assert_eq!(aliases, ["A.", "Ali"]);

    for (stream_id, request, operation) in [
        (7, update(entity_id, "A.", &[]), "ENTITY_UPDATE"),
        (
            11,
            update(entity_id, "ALICE", b"bio=astronaut"),
            "ENTITY_UPDATE",
        ),
        (15, rename(entity_id, "Alice Cooper"), "ENTITY_RENAME"),
    ] {
        assert_refused_on_space(round_trip(&mut client, stream_id, request).await, operation);
        assert_eq!(
            get_entity(&mut client, stream_id + 2, entity_id).await,
            created,
            "a refused {operation} writes nothing"
        );
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn entity_get_missing_returns_error() {
    let (server, mut client) = start_in_space().await;

    let bogus_id = rid();
    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: bogus_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(
        opcode,
        Opcode::Error.as_u16(),
        "missing entity surfaces ERROR"
    );
    match body {
        ResponseBody::Error(e) => {
            assert!(
                e.message.to_lowercase().contains("entity")
                    || e.message.to_lowercase().contains("not found"),
                "error message references entity: {:?}",
                e.message
            );
        }
        other => panic!("expected Error, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn entity_create_unknown_type_returns_error() {
    let (server, mut client) = start_in_space().await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: 999, // unregistered
            canonical_name: "Should fail".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: rid(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(
        opcode,
        Opcode::Error.as_u16(),
        "unknown type surfaces ERROR"
    );
    match body {
        ResponseBody::Error(e) => {
            assert!(
                e.message.to_lowercase().contains("entity_type")
                    || e.message.to_lowercase().contains("type"),
                "error mentions entity type: {:?}",
                e.message
            );
        }
        other => panic!("expected Error, got {other:?}"),
    }

    server.stop().await;
}

/// The attributes an entity is created with are what it reads back, and
/// neither a clearing ENTITY_UPDATE, an ENTITY_RENAME nor a replacing
/// ENTITY_UPDATE changes them: each is refused on a space.
#[tokio::test(flavor = "current_thread")]
async fn entity_attributes_are_set_at_create_and_update_rename_cannot_change_them() {
    let (server, mut client) = start_in_space().await;

    let initial = br#"{"role":"engineer"}"#;
    let replacement = br#"{"role":"manager"}"#;
    let entity_id = create_entity(&mut client, 1, "Alice", initial).await;
    let before = get_entity(&mut client, 3, entity_id).await;
    assert_eq!(before.attributes_blob.as_slice(), initial);

    let changes = [
        (update(entity_id, "Alice", &[]), "ENTITY_UPDATE"),
        (rename(entity_id, "Alice Cooper"), "ENTITY_RENAME"),
        (
            update(entity_id, "Alice Cooper", replacement),
            "ENTITY_UPDATE",
        ),
    ];
    for ((request, operation), stream_id) in changes.into_iter().zip([5, 9, 13]) {
        assert_refused_on_space(round_trip(&mut client, stream_id, request).await, operation);
        let read = get_entity(&mut client, stream_id + 2, entity_id).await;
        assert_eq!(
            read.attributes_blob.as_slice(),
            initial,
            "attributes after a refused {operation} on stream {stream_id}"
        );
        assert_eq!(read, before);
    }

    server.stop().await;
}

/// ENTITY_UPDATE is refused for every subject of the space, the entity's
/// creator and another end user alike, and leaves the entity unchanged.
#[tokio::test(flavor = "current_thread")]
async fn entity_update_is_refused_for_every_subject_and_writes_nothing() {
    let (server, mut client) = start_in_space().await;

    let entity_id = create_entity(&mut client, 1, "Alice", &[]).await;
    let before = get_entity(&mut client, 3, entity_id).await;

    assert_refused_on_space(
        round_trip(&mut client, 5, update(entity_id, "Alias 1", &[])).await,
        "ENTITY_UPDATE",
    );

    let second_key = server
        .auth_store
        .mint(
            [0; 16],
            [0x22; 16],
            "test".into(),
            server.default_space,
            brain_metadata::api_keys::bits::FULL,
            Vec::new(),
            0,
        )
        .expect("mint a key for another subject");
    let mut second_client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut second_client, &second_key.secret_bytes).await;
    assert_refused_on_space(
        round_trip(
            &mut second_client,
            1,
            update(entity_id, "Alias 1", b"refused attributes"),
        )
        .await,
        "ENTITY_UPDATE",
    );

    assert_eq!(get_entity(&mut client, 7, entity_id).await, before);

    drop(second_client);
    server.stop().await;
}
