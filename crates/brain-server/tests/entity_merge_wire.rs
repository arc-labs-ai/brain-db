//! Entity merge / unmerge / resolve / list / tombstone wire integration
//! tests.
//!
//! Every entity lives in a created space. A space's graph is written by
//! extraction, ENTITY_CREATE and RELATION_CREATE alone, so ENTITY_MERGE,
//! ENTITY_UNMERGE, ENTITY_TOMBSTONE and the alias-recording ENTITY_UPDATE are
//! refused there and leave the graph unchanged; ENTITY_RESOLVE without
//! `allow_create` and ENTITY_LIST are reads of the space.
//!
//! Mirrors `entity_wire.rs`'s pattern (Linux-only via zigbuild).

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
use brain_protocol::Frame;
use brain_protocol::{
    EntityCreateRequest, EntityGetRequest, EntityListRequest, EntityMergeRequest,
    EntityResolveRequest, EntityTombstoneRequest, EntityUnmergeRequest, EntityUpdateRequest,
    EntityView, ResolutionOutcomeWire, SpaceCreateRequest,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;
const PERSON_TYPE_ID: u32 = 1;

// ---------------------------------------------------------------------------
// Wire helpers (shared shape with entity_wire.rs).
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
        client_id: "merge-tester".into(),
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

async fn create_typed(
    client: &mut TcpStream,
    stream_id: u32,
    entity_type_id: u32,
    name: &str,
) -> [u8; 16] {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id,
            canonical_name: name.into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: rid(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityCreate(r) if opcode == Opcode::EntityCreateResp.as_u16() => r.entity_id,
        other => panic!("expected EntityCreate for {name:?}, got {other:?}"),
    }
}

async fn create_person(client: &mut TcpStream, stream_id: u32, name: &str) -> [u8; 16] {
    create_typed(client, stream_id, PERSON_TYPE_ID, name).await
}

/// A space records no merge, so every ENTITY_GET is a direct hit.
async fn get_entity(client: &mut TcpStream, stream_id: u32, entity_id: [u8; 16]) -> EntityView {
    let (_, body) = round_trip(
        client,
        stream_id,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: None,
        }),
    )
    .await;
    let ResponseBody::EntityGet(response) = body else {
        panic!("expected EntityGet, got {body:?}");
    };
    assert_eq!(response.entity.entity_id, entity_id);
    assert!(
        response.resolved_from.is_empty(),
        "no redirect was walked: {:?}",
        response.resolved_from
    );
    response.entity
}

async fn resolve(
    client: &mut TcpStream,
    stream_id: u32,
    candidate_name: &str,
    entity_type_hint: u32,
) -> brain_protocol::EntityResolveResponse {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: candidate_name.into(),
            resolution_context: String::new(),
            entity_type_hint,
            allow_create: false,
            request_id: rid(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityResolve(r) if opcode == Opcode::EntityResolveResp.as_u16() => r,
        other => panic!("expected EntityResolve for {candidate_name:?}, got {other:?}"),
    }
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

fn merge(survivor: [u8; 16], merged: [u8; 16], confidence: f32) -> RequestBody {
    RequestBody::EntityMerge(EntityMergeRequest {
        survivor,
        merged,
        confidence,
        reason: "duplicate found".into(),
        request_id: rid(),
        act_as: None,
    })
}

fn tombstone(entity_id: [u8; 16]) -> RequestBody {
    RequestBody::EntityTombstone(EntityTombstoneRequest {
        entity_id,
        reason: "obsolete".into(),
        request_id: rid(),
        act_as: None,
    })
}

/// The ENTITY_UPDATE that would record `alias` as a further spelling.
fn record_alias(entity_id: [u8; 16], alias: &str) -> RequestBody {
    RequestBody::EntityUpdate(EntityUpdateRequest {
        entity_id,
        canonical_name: alias.into(),
        aliases: vec![],
        attributes_blob: Vec::new(),
        request_id: rid(),
        act_as: None,
    })
}

fn list_request(name_prefix: &str, cursor: Vec<u8>) -> RequestBody {
    RequestBody::EntityList(EntityListRequest {
        entity_type_id: PERSON_TYPE_ID,
        name_prefix: name_prefix.into(),
        mention_count_min: 0,
        include_tombstoned: false,
        include_merged: false,
        limit: 100,
        cursor,
        act_as: None,
    })
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// A merge is refused, so each name still resolves to its own entity and
/// each entity still reads as itself.
#[tokio::test(flavor = "current_thread")]
async fn merge_is_refused_and_each_name_still_resolves_to_its_own_entity() {
    let (server, mut client) = start_in_space().await;

    let source = create_person(&mut client, 1, "Acme Corp").await;
    let survivor = create_person(&mut client, 3, "Acme").await;
    assert_refused_on_space(
        round_trip(&mut client, 5, merge(survivor, source, 0.92)).await,
        "ENTITY_MERGE",
    );

    for (stream_id, entity_type_hint, candidate_name, expected) in [
        (7, PERSON_TYPE_ID, "Acme Corp", source),
        (9, 0, "Acme Corp", source),
        (11, PERSON_TYPE_ID, "Acme", survivor),
        (13, 0, "Acme", survivor),
    ] {
        let response = resolve(&mut client, stream_id, candidate_name, entity_type_hint).await;
        assert_eq!(response.outcome, ResolutionOutcomeWire::Resolved);
        assert_eq!(response.tier, 1);
        assert_eq!(
            response.resolved_entity, expected,
            "{candidate_name:?} with type hint {entity_type_hint}"
        );
    }

    for (stream_id, entity_id, name) in [(15, source, "Acme Corp"), (17, survivor, "Acme")] {
        let entity = get_entity(&mut client, stream_id, entity_id).await;
        assert_eq!(entity.canonical_name.as_deref(), Some(name));
        assert_eq!(entity.merged_into, [0; 16]);
    }

    server.stop().await;
}

/// ENTITY_MERGE and ENTITY_UNMERGE are both refused and change neither
/// entity.
#[tokio::test(flavor = "current_thread")]
async fn merge_and_unmerge_are_refused_and_change_nothing() {
    let (server, mut client) = start_in_space().await;

    let alice = create_person(&mut client, 1, "Alice").await;
    let alyss = create_person(&mut client, 3, "Alyss").await;
    let alice_before = get_entity(&mut client, 5, alice).await;
    let alyss_before = get_entity(&mut client, 7, alyss).await;

    assert_refused_on_space(
        round_trip(&mut client, 9, merge(alice, alyss, 0.92)).await,
        "ENTITY_MERGE",
    );
    assert_refused_on_space(
        round_trip(
            &mut client,
            11,
            RequestBody::EntityUnmerge(EntityUnmergeRequest {
                merged_entity: alyss,
                request_id: rid(),
                act_as: None,
            }),
        )
        .await,
        "ENTITY_UNMERGE",
    );

    let alyss_after = get_entity(&mut client, 13, alyss).await;
    assert_eq!(alyss_after, alyss_before, "a refused merge writes nothing");
    assert_eq!(alyss_after.merged_into, [0u8; 16]);
    assert_eq!(alyss_after.flags & 2, 0, "no MERGED flag");
    let alice_after = get_entity(&mut client, 15, alice).await;
    assert_eq!(alice_after, alice_before);
    assert!(
        !alice_after.aliases.iter().any(|a| a == "Alyss"),
        "the survivor gained no alias: {:?}",
        alice_after.aliases
    );

    server.stop().await;
}

/// A self-merge is refused like every merge on a space.
#[tokio::test(flavor = "current_thread")]
async fn merge_self_returns_error() {
    let (server, mut client) = start_in_space().await;

    let alice = create_person(&mut client, 1, "Alice").await;
    assert_refused_on_space(
        round_trip(&mut client, 3, merge(alice, alice, 0.9)).await,
        "ENTITY_MERGE",
    );

    server.stop().await;
}

/// A low-confidence merge is refused like every merge on a space.
#[tokio::test(flavor = "current_thread")]
async fn merge_low_confidence_returns_error() {
    let (server, mut client) = start_in_space().await;

    let alice = create_person(&mut client, 1, "Alice").await;
    let bob = create_person(&mut client, 3, "Bob").await;
    assert_refused_on_space(
        round_trip(&mut client, 5, merge(alice, bob, 0.5)).await,
        "ENTITY_MERGE",
    );

    server.stop().await;
}

/// ENTITY_TOMBSTONE is refused: the entity stays live, listed and
/// resolvable.
#[tokio::test(flavor = "current_thread")]
async fn tombstone_is_refused_and_the_entity_stays_live() {
    let (server, mut client) = start_in_space().await;

    let alice = create_person(&mut client, 1, "Alice").await;
    assert_refused_on_space(
        round_trip(&mut client, 3, tombstone(alice)).await,
        "ENTITY_TOMBSTONE",
    );

    let entity = get_entity(&mut client, 5, alice).await;
    assert_eq!(entity.flags & 1, 0, "no TOMBSTONED flag");
    let response = resolve(&mut client, 7, "Alice", PERSON_TYPE_ID).await;
    assert_eq!(response.outcome, ResolutionOutcomeWire::Resolved);
    assert_eq!(response.resolved_entity, alice);
    let (_, body) = round_trip(&mut client, 9, list_request("", Vec::new())).await;
    let ResponseBody::EntityList(frame) = body else {
        panic!("expected EntityList, got {body:?}");
    };
    assert_eq!(frame.items.len(), 1);
    assert_eq!(frame.items[0].entity.entity_id, alice);

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn resolve_exact_match_via_canonical_name() {
    let (server, mut client) = start_in_space().await;

    let alice = create_person(&mut client, 1, "Alice").await;

    let r = resolve(&mut client, 3, "Alice", PERSON_TYPE_ID).await;
    assert_eq!(r.outcome, ResolutionOutcomeWire::Resolved);
    assert_eq!(r.tier, 1);
    assert_eq!(r.resolved_entity, alice);
    assert!(r.confidence >= 0.99);

    server.stop().await;
}

/// Recording an alias through ENTITY_UPDATE is refused, so the spelling
/// never becomes an alias: the canonical name resolves with no type hint and
/// the would-be alias does not.
#[tokio::test(flavor = "current_thread")]
async fn alias_recording_is_refused_and_only_the_canonical_name_resolves() {
    let (server, mut client) = start_in_space().await;

    let fola = create_person(&mut client, 1, "Folake Adebayo").await;
    assert_refused_on_space(
        round_trip(&mut client, 3, record_alias(fola, "Fola")).await,
        "ENTITY_UPDATE",
    );
    assert!(get_entity(&mut client, 5, fola).await.aliases.is_empty());

    let r = resolve(&mut client, 7, "Folake Adebayo", 0).await;
    assert_eq!(r.outcome, ResolutionOutcomeWire::Resolved);
    assert_eq!(r.tier, 1);
    assert_eq!(r.resolved_entity, fola);
    let r = resolve(&mut client, 9, "Fola", 0).await;
    assert_eq!(
        r.outcome,
        ResolutionOutcomeWire::NotFound,
        "a refused alias resolves nothing: {r:?}"
    );

    server.stop().await;
}

/// An exact canonical name outranks a longer name that merely starts with
/// it, with no type hint.
#[tokio::test(flavor = "current_thread")]
async fn canonical_name_beats_a_longer_similar_name() {
    let (server, mut client) = start_in_space().await;

    let canonical = create_person(&mut client, 1, "Fola").await;
    let _longer = create_person(&mut client, 3, "Folake Adebayo").await;

    let r = resolve(&mut client, 5, "Fola", 0).await;
    assert_eq!(r.outcome, ResolutionOutcomeWire::Resolved);
    assert_eq!(
        r.resolved_entity, canonical,
        "the exact canonical holder wins"
    );

    server.stop().await;
}

/// One name held by entities of two types is ambiguous without a type hint,
/// not a silent pick, and a type hint selects one.
#[tokio::test(flavor = "current_thread")]
async fn a_shared_name_across_types_without_a_type_hint_is_ambiguous() {
    const ORGANIZATION_TYPE_ID: u32 = 2;
    let (server, mut client) = start_in_space().await;

    let person = create_person(&mut client, 1, "Jordan").await;
    let organization = create_typed(&mut client, 3, ORGANIZATION_TYPE_ID, "Jordan").await;
    assert_ne!(person, organization);

    let r = resolve(&mut client, 5, "Jordan", 0).await;
    assert_eq!(r.outcome, ResolutionOutcomeWire::Ambiguous, "{r:?}");
    assert_eq!(r.candidate_ids.len(), 2);
    assert!(r.candidate_ids.contains(&person) && r.candidate_ids.contains(&organization));

    let r = resolve(&mut client, 7, "Jordan", PERSON_TYPE_ID).await;
    assert_eq!(r.outcome, ResolutionOutcomeWire::Resolved);
    assert_eq!(r.resolved_entity, person);

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn resolve_unknown_returns_not_found() {
    let (server, mut client) = start_in_space().await;

    create_person(&mut client, 1, "Alice").await;

    let r = resolve(&mut client, 3, "Zelda", PERSON_TYPE_ID).await;
    assert_eq!(r.outcome, ResolutionOutcomeWire::NotFound);

    server.stop().await;
}

/// ENTITY_RESOLVE with `allow_create` would mint an entity, which a space
/// read never does: it is refused and creates nothing.
#[tokio::test(flavor = "current_thread")]
async fn resolve_with_allow_create_is_refused() {
    let (server, mut client) = start_in_space().await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Zelda".into(),
            resolution_context: String::new(),
            entity_type_hint: PERSON_TYPE_ID,
            allow_create: true,
            request_id: rid(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("expected Error, got {body:?}");
    };
    assert_eq!(
        error.code,
        ErrorCodeWire::InvalidArgument as u16,
        "{error:?}"
    );

    let (_, body) = round_trip(&mut client, 3, list_request("", Vec::new())).await;
    let ResponseBody::EntityList(frame) = body else {
        panic!("expected EntityList, got {body:?}");
    };
    assert!(frame.items.is_empty(), "nothing was created: {frame:?}");

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn list_returns_created_entities() {
    let (server, mut client) = start_in_space().await;

    let alice = create_person(&mut client, 1, "Alice").await;
    let bob = create_person(&mut client, 3, "Bob").await;
    let carol = create_person(&mut client, 5, "Carol").await;

    let (opcode, body) = round_trip(&mut client, 7, list_request("", Vec::new())).await;
    assert_eq!(opcode, Opcode::EntityListResp.as_u16());
    match body {
        ResponseBody::EntityList(frame) => {
            assert!(frame.is_final, "single-frame snapshot in 16.7");
            assert!(frame.next_cursor.is_empty());
            assert_eq!(frame.items.len(), 3);
            assert_eq!(frame.cumulative_count, 3);
            let ids: std::collections::HashSet<[u8; 16]> =
                frame.items.iter().map(|i| i.entity.entity_id).collect();
            assert!(ids.contains(&alice));
            assert!(ids.contains(&bob));
            assert!(ids.contains(&carol));
        }
        other => panic!("expected EntityList, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn list_with_name_prefix_filters() {
    let (server, mut client) = start_in_space().await;

    let alice = create_person(&mut client, 1, "Alice").await;
    let _bob = create_person(&mut client, 3, "Bob").await;

    // normalized prefix
    let (_, body) = round_trip(&mut client, 5, list_request("ali", Vec::new())).await;
    match body {
        ResponseBody::EntityList(frame) => {
            assert_eq!(frame.items.len(), 1, "only Alice matches");
            assert_eq!(frame.items[0].entity.entity_id, alice);
        }
        other => panic!("expected EntityList, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn list_cursor_rejected_in_v1() {
    let (server, mut client) = start_in_space().await;

    create_person(&mut client, 1, "Alice").await;

    let (opcode, _) = round_trip(&mut client, 3, list_request("", vec![0xAB, 0xCD])).await;
    assert_eq!(
        opcode,
        Opcode::Error.as_u16(),
        "cursor pagination is not supported"
    );

    server.stop().await;
}
