//! Entity merge / unmerge / resolve / list / tombstone wire integration
//! tests.
//!
//! Drives the five new opcodes (and re-tests the existing four with
//! event emission) through the full data-plane stack.
//!
//! Mirrors `entity_wire.rs`'s pattern (Linux-only via zigbuild).

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_protocol::{
    EntityCreateRequest, EntityGetRequest, EntityListRequest, EntityMergeRequest,
    EntityResolveRequest, EntityTombstoneRequest, EntityUnmergeRequest, ResolutionOutcomeWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start;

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

/// Create a person named `name`, then give it each of `aliases`.
///
/// **One spelling per write.** Every spelling of an entity's name is a
/// mention of its own, sealed under the writing subject's data key, so a
/// create carries exactly one and a list of alternates alongside it is
/// refused rather than dropped. Each alias is therefore its own
/// `ENTITY_UPDATE`: a spelling that normalises away from the identity tag
/// becomes an alias tag, and because a read renders the earliest surviving
/// mention, `name` stays the canonical one.
///
/// `stream_id` is the first of up to `1 + aliases.len()` consecutive odd
/// stream ids this uses, so callers space their ids accordingly.
async fn create_person(
    client: &mut TcpStream,
    stream_id: u32,
    name: &str,
    aliases: Vec<String>,
) -> [u8; 16] {
    let (_, body) = round_trip(
        client,
        stream_id,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: name.into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    let entity_id = match body {
        ResponseBody::EntityCreate(r) => r.entity_id,
        other => panic!("expected EntityCreate, got {other:?}"),
    };
    for (i, alias) in aliases.into_iter().enumerate() {
        let (op, body) = round_trip(
            client,
            stream_id + 1000 + i as u32,
            RequestBody::EntityUpdate(brain_protocol::EntityUpdateRequest {
                entity_id,
                canonical_name: alias.clone(),
                aliases: vec![],
                attributes_blob: Vec::new(),
                request_id: *uuid::Uuid::now_v7().as_bytes(),
                act_as: None,
            }),
        )
        .await;
        assert_eq!(
            op,
            Opcode::EntityUpdateResp.as_u16(),
            "recording the alias {alias:?} as its own mention: {body:?}"
        );
    }
    entity_id
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn resolve_merged_name_returns_survivor_with_consistent_canonical_name() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let source = create_person(&mut client, 1, "Acme Corp", vec!["Acme Group".into()]).await;
    let survivor = create_person(&mut client, 3, "Acme", vec!["Acme Group".into()]).await;
    let (opcode, _) = round_trip(
        &mut client,
        5,
        RequestBody::EntityMerge(EntityMergeRequest {
            survivor,
            merged: source,
            confidence: 0.92,
            reason: "duplicate found".into(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityMergeResp.as_u16());

    for (stream_id, entity_type_hint, candidate_name) in [
        (7, PERSON_TYPE_ID, "Acme Corp"),
        (9, 0, "Acme Corp"),
        (11, PERSON_TYPE_ID, "Acme Group"),
        (13, 0, "Acme Group"),
    ] {
        let (_, body) = round_trip(
            &mut client,
            stream_id,
            RequestBody::EntityResolve(EntityResolveRequest {
                candidate_name: candidate_name.into(),
                resolution_context: String::new(),
                entity_type_hint,
                allow_create: false,
                request_id: *uuid::Uuid::now_v7().as_bytes(),
                act_as: None,
            }),
        )
        .await;
        let ResponseBody::EntityResolve(response) = body else {
            panic!("expected EntityResolve, got {body:?}");
        };
        assert_eq!(response.outcome, ResolutionOutcomeWire::Resolved);
        assert_eq!(response.tier, 1);
        assert_eq!(response.resolved_entity, survivor);
    }

    for (stream_id, entity_id) in [(15, source), (17, survivor)] {
        let (_, body) = round_trip(
            &mut client,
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
        assert_eq!(response.entity.entity_id, survivor);
        assert_eq!(response.entity.canonical_name.as_deref(), Some("Acme"));
    }

    let (opcode, _) = round_trip(
        &mut client,
        19,
        RequestBody::EntityTombstone(EntityTombstoneRequest {
            entity_id: survivor,
            reason: "obsolete".into(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityTombstoneResp.as_u16());
    let (_, body) = round_trip(
        &mut client,
        21,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Acme Corp".into(),
            resolution_context: String::new(),
            entity_type_hint: PERSON_TYPE_ID,
            allow_create: false,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    let ResponseBody::EntityResolve(response) = body else {
        panic!("expected EntityResolve, got {body:?}");
    };
    assert_eq!(response.outcome, ResolutionOutcomeWire::NotFound);
    assert_eq!(response.resolved_entity, [0; 16]);
}

#[tokio::test(flavor = "current_thread")]
async fn merge_and_unmerge_round_trip() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let alice = create_person(&mut client, 1, "Alice", vec![]).await;
    let alyss = create_person(&mut client, 3, "Alyss", vec!["AL".into()]).await;

    // MERGE Alyss → Alice.
    let (opcode, body) = round_trip(
        &mut client,
        5,
        RequestBody::EntityMerge(EntityMergeRequest {
            survivor: alice,
            merged: alyss,
            confidence: 0.92,
            reason: "duplicate found".into(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityMergeResp.as_u16());
    let merge_audit_id = match body {
        ResponseBody::EntityMerge(r) => {
            assert_ne!(r.audit_id, [0u8; 16]);
            assert_eq!(r.grace_period_seconds, 7 * 24 * 60 * 60);
            r.audit_id
        }
        other => panic!("expected EntityMerge resp, got {other:?}"),
    };
    let _ = merge_audit_id; // not asserted further

    // GET Alyss: now merged.
    let (_, body) = round_trip(
        &mut client,
        7,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: alyss,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityGet(r) => {
            // entity_get follows the merged_into redirect (spec §Multi-hop
            // merge): a GET on the merged entity returns the SURVIVOR's row,
            // not the raw merged row. So we observe Alice — whose own
            // merged_into is empty and which now carries the folded alias.
            assert_eq!(
                r.entity.canonical_name.as_deref(),
                Some("Alice"),
                "entity_get(merged) redirects to the survivor"
            );
            assert_eq!(
                r.entity.merged_into, [0u8; 16],
                "survivor's own merged_into is empty"
            );
            assert!(
                r.entity.aliases.contains(&"Alyss".into()),
                "redirected survivor carries the folded alias: {:?}",
                r.entity.aliases
            );
            // Merge audit trail (spec §Multi-hop merge): the GET on the merged
            // id reports the redirect chain it walked — here just [Alyss].
            assert_eq!(
                r.resolved_from,
                vec![alyss],
                "resolved_from carries the merged id the GET redirected from"
            );
        }
        other => panic!("expected EntityGet, got {other:?}"),
    }

    // GET Alice directly: the survivor's row gained nothing.
    //
    // A merge is a redirect, not a rewrite: names live on mentions sealed
    // under the writing subject's data key, so the merge copies none of them
    // and the merged row keeps its own where they are. The merged spellings
    // are therefore reachable **through the merged id**, which is what the
    // block above asserted, and a direct read of the survivor renders its own
    // mentions alone — which is this block.
    //
    // That is narrower than `entity::merge`'s module doc, which says a read
    // of the survivor unions the merged entity's mentions in. Only the
    // redirect path does. Pinned here as the behaviour rather than the claim,
    // because a caller holding the survivor's id is the common case and it
    // does not see the merged names.
    let (_, body) = round_trip(
        &mut client,
        9,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: alice,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityGet(r) => {
            assert_eq!(r.entity.canonical_name.as_deref(), Some("Alice"));
            assert!(
                !r.entity.aliases.contains(&"Alyss".into()),
                "a direct read of the survivor renders its own mentions alone: {:?}",
                r.entity.aliases
            );
            // Alice is live — a direct hit, no redirect walked.
            assert!(
                r.resolved_from.is_empty(),
                "direct GET on the survivor has an empty audit trail: {:?}",
                r.resolved_from
            );
        }
        other => panic!("expected EntityGet, got {other:?}"),
    }

    // UNMERGE Alyss back out.
    let (opcode, body) = round_trip(
        &mut client,
        11,
        RequestBody::EntityUnmerge(EntityUnmergeRequest {
            merged_entity: alyss,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityUnmergeResp.as_u16());
    match body {
        ResponseBody::EntityUnmerge(r) => assert_eq!(r.restored_entity_id, alyss),
        other => panic!("expected EntityUnmerge, got {other:?}"),
    }

    // GET Alyss: independent again.
    let (_, body) = round_trip(
        &mut client,
        13,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: alyss,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityGet(r) => {
            assert_eq!(r.entity.merged_into, [0u8; 16], "merged_into cleared");
            assert_eq!(r.entity.flags & 2, 0, "MERGED flag cleared");
            assert!(
                r.resolved_from.is_empty(),
                "unmerged entity is live again — empty audit trail: {:?}",
                r.resolved_from
            );
        }
        other => panic!("expected EntityGet, got {other:?}"),
    }

    // GET Alice: aliases stripped of Alyss/AL.
    let (_, body) = round_trip(
        &mut client,
        15,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: alice,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityGet(r) => {
            assert!(
                !r.entity.aliases.iter().any(|a| a == "Alyss"),
                "Alyss removed from Alice's aliases on unmerge: {:?}",
                r.entity.aliases
            );
            assert!(
                !r.entity.aliases.iter().any(|a| a == "AL"),
                "AL removed: {:?}",
                r.entity.aliases
            );
        }
        other => panic!("expected EntityGet, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn merge_self_returns_error() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let alice = create_person(&mut client, 1, "Alice", vec![]).await;
    let (opcode, body) = round_trip(
        &mut client,
        3,
        RequestBody::EntityMerge(EntityMergeRequest {
            survivor: alice,
            merged: alice,
            confidence: 0.9,
            reason: "self-merge".into(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    match body {
        ResponseBody::Error(_) => {}
        other => panic!("expected Error, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn merge_low_confidence_returns_error() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let alice = create_person(&mut client, 1, "Alice", vec![]).await;
    let bob = create_person(&mut client, 3, "Bob", vec![]).await;
    let (opcode, _) = round_trip(
        &mut client,
        5,
        RequestBody::EntityMerge(EntityMergeRequest {
            survivor: alice,
            merged: bob,
            confidence: 0.5, // below threshold
            reason: "low-confidence test".into(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn tombstone_then_get_shows_flag() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let alice = create_person(&mut client, 1, "Alice", vec![]).await;

    let (opcode, body) = round_trip(
        &mut client,
        3,
        RequestBody::EntityTombstone(EntityTombstoneRequest {
            entity_id: alice,
            reason: "obsolete".into(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityTombstoneResp.as_u16());
    match body {
        ResponseBody::EntityTombstone(r) => assert!(r.tombstoned_at_unix_nanos > 0),
        other => panic!("expected EntityTombstone, got {other:?}"),
    }

    let (_, body) = round_trip(
        &mut client,
        5,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: alice,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityGet(r) => {
            assert_ne!(r.entity.flags & 1, 0, "TOMBSTONED flag set");
        }
        other => panic!("expected EntityGet, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn resolve_exact_match_via_canonical_name() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let alice = create_person(&mut client, 1, "Alice", vec![]).await;

    let (opcode, body) = round_trip(
        &mut client,
        3,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Alice".into(),
            resolution_context: String::new(),
            entity_type_hint: PERSON_TYPE_ID,
            allow_create: false,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityResolveResp.as_u16());
    match body {
        ResponseBody::EntityResolve(r) => {
            assert_eq!(r.outcome, ResolutionOutcomeWire::Resolved);
            assert_eq!(r.tier, 1);
            assert_eq!(r.resolved_entity, alice);
            assert!(r.confidence >= 0.99);
        }
        other => panic!("expected EntityResolve, got {other:?}"),
    }

    server.stop().await;
}

/// An alias resolves with NO type hint.
///
/// The no-hint path is the grounded-read default — a caller asking about
/// "Fola" should not have to know her entity type — so it must consult
/// aliases, not canonical names alone. Consulting canonical names only makes
/// an alias write-only: written, returned by a read, and invisible to the one
/// operation whose job is to turn a name into an entity, unless the caller
/// happens to supply a type.
#[tokio::test(flavor = "current_thread")]
async fn resolve_alias_without_a_type_hint() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let fola = create_person(&mut client, 1, "Folake Adebayo", vec!["Fola".into()]).await;

    let (_, body) = round_trip(
        &mut client,
        3,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Fola".into(),
            resolution_context: String::new(),
            entity_type_hint: 0,
            allow_create: false,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityResolve(r) => {
            assert_eq!(r.outcome, ResolutionOutcomeWire::Resolved);
            assert_eq!(
                r.tier, 1,
                "an alias is an exact match, same tier as canonical"
            );
            assert_eq!(r.resolved_entity, fola);
        }
        other => panic!("expected EntityResolve, got {other:?}"),
    }

    server.stop().await;
}

/// A canonical name outranks another entity's alias for the same string.
///
/// The precedence matters: if "Fola" is one person's canonical name and
/// another's alias, the first is what the cue names. Canonical is tried
/// first and returns outright, so adding the alias tier cannot shadow it.
#[tokio::test(flavor = "current_thread")]
async fn canonical_name_beats_another_entitys_alias() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let canonical = create_person(&mut client, 1, "Fola", vec![]).await;
    let _aliased = create_person(&mut client, 3, "Folake Adebayo", vec!["Fola".into()]).await;

    let (_, body) = round_trip(
        &mut client,
        5,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Fola".into(),
            resolution_context: String::new(),
            entity_type_hint: 0,
            allow_create: false,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityResolve(r) => {
            assert_eq!(r.outcome, ResolutionOutcomeWire::Resolved);
            assert_eq!(
                r.resolved_entity, canonical,
                "the canonical holder wins; the alias does not shadow it"
            );
        }
        other => panic!("expected EntityResolve, got {other:?}"),
    }

    server.stop().await;
}

/// Two entities carrying the same alias is ambiguous, not a silent pick.
///
/// The no-hint path has no fuzzy tier to break the tie — it is exact-only by
/// design — so reporting both candidates is the honest answer, matching what
/// it already does for two entities sharing a canonical name.
#[tokio::test(flavor = "current_thread")]
async fn a_shared_alias_without_a_type_hint_is_ambiguous() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let a = create_person(&mut client, 1, "Alexandra Stone", vec!["Alex".into()]).await;
    let b = create_person(&mut client, 3, "Alexander Pike", vec!["Alex".into()]).await;

    let (_, body) = round_trip(
        &mut client,
        5,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Alex".into(),
            resolution_context: String::new(),
            entity_type_hint: 0,
            allow_create: false,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityResolve(r) => {
            assert_eq!(r.outcome, ResolutionOutcomeWire::Ambiguous);
            assert_eq!(r.candidate_ids.len(), 2);
            assert!(r.candidate_ids.contains(&a) && r.candidate_ids.contains(&b));
        }
        other => panic!("expected EntityResolve, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn resolve_unknown_returns_not_found() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    create_person(&mut client, 1, "Alice", vec![]).await;

    let (_, body) = round_trip(
        &mut client,
        3,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Zelda".into(),
            resolution_context: String::new(),
            entity_type_hint: PERSON_TYPE_ID,
            allow_create: false,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityResolve(r) => {
            assert_eq!(r.outcome, ResolutionOutcomeWire::NotFound);
        }
        other => panic!("expected EntityResolve, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn list_returns_created_entities() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let alice = create_person(&mut client, 1, "Alice", vec![]).await;
    let bob = create_person(&mut client, 3, "Bob", vec![]).await;
    let carol = create_person(&mut client, 5, "Carol", vec![]).await;

    let (opcode, body) = round_trip(
        &mut client,
        7,
        RequestBody::EntityList(EntityListRequest {
            entity_type_id: PERSON_TYPE_ID,
            name_prefix: String::new(),
            mention_count_min: 0,
            include_tombstoned: false,
            include_merged: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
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
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let alice = create_person(&mut client, 1, "Alice", vec![]).await;
    let _bob = create_person(&mut client, 3, "Bob", vec![]).await;

    let (_, body) = round_trip(
        &mut client,
        5,
        RequestBody::EntityList(EntityListRequest {
            entity_type_id: PERSON_TYPE_ID,
            name_prefix: "ali".into(), // normalized prefix
            mention_count_min: 0,
            include_tombstoned: false,
            include_merged: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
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
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    create_person(&mut client, 1, "Alice", vec![]).await;

    let (opcode, _) = round_trip(
        &mut client,
        3,
        RequestBody::EntityList(EntityListRequest {
            entity_type_id: PERSON_TYPE_ID,
            name_prefix: String::new(),
            mention_count_min: 0,
            include_tombstoned: false,
            include_merged: false,
            limit: 100,
            cursor: vec![0xAB, 0xCD],
            act_as: None,
        }),
    )
    .await;
    assert_eq!(
        opcode,
        Opcode::Error.as_u16(),
        "cursor pagination is not supported"
    );

    server.stop().await;
}
