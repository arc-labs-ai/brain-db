//! Entity wire-op smoke.
//!
//! Drives `ENTITY_CREATE` / `ENTITY_GET` / `ENTITY_UPDATE` / `ENTITY_RENAME`
//! through the full data-plane stack (TCP → frame codec → connection
//! layer → shard executor → brain-ops dispatch → brain-metadata
//! entity_ops) and asserts:
//!
//! - Each request opcode produces the matching response opcode.
//! - Lifecycle persists: create → get → update → get → rename → get.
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
    EntityCreateRequest, EntityGetRequest, EntityRenameRequest, EntityUpdateRequest,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start;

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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn entity_create_get_update_rename_lifecycle() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    // CREATE
    let (create_opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: "Alice".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(
        create_opcode,
        Opcode::EntityCreateResp.as_u16(),
        "create resp opcode"
    );
    let entity_id = match body {
        ResponseBody::EntityCreate(r) => {
            assert_ne!(r.entity_id, [0u8; 16], "non-zero EntityId");
            r.entity_id
        }
        other => panic!("expected EntityCreateResp, got {other:?}"),
    };

    // GET
    let (get_opcode, body) = round_trip(
        &mut client,
        3,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(get_opcode, Opcode::EntityGetResp.as_u16());
    let created_at = match body {
        ResponseBody::EntityGet(r) => {
            assert_eq!(r.entity.entity_id, entity_id);
            assert_eq!(r.entity.canonical_name.as_deref(), Some("Alice"));
            assert_eq!(r.entity.normalized_name.as_deref(), Some("alice"));
            assert_eq!(r.entity.entity_type_id, PERSON_TYPE_ID);
            assert!(r.entity.aliases.is_empty());
            assert_eq!(r.entity.embedding_version, 0);
            r.entity.created_at_unix_nanos.expect("created time")
        }
        other => panic!("expected EntityGetResp, got {other:?}"),
    };

    // UPDATE records ONE more mention, spelled as the request spells it.
    // An alias list alongside it is refused rather than dropped: a spelling
    // is a mention and a mention has one spelling, so a caller that knows a
    // thing by two names says so twice.
    let (op, body) = round_trip(
        &mut client,
        5,
        RequestBody::EntityUpdate(EntityUpdateRequest {
            entity_id,
            canonical_name: "Alice".into(),
            aliases: vec!["A.".into()],
            attributes_blob: b"bio=astronaut".to_vec(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(op, Opcode::Error.as_u16(), "an alias list is refused");
    match &body {
        ResponseBody::Error(e) => assert!(
            e.message.contains("aliases must be empty"),
            "and says why: {}",
            e.message
        ),
        other => panic!("expected an Error body, got {other:?}"),
    }

    // The alias is its own write: an update spelling the name differently
    // records a mention that normalises away from the identity tag, which is
    // what an alias IS. The rendered canonical name does not move — a read
    // renders the EARLIEST surviving mention — so "Alice" stays canonical and
    // "A." joins the alias set.
    let (update_opcode, body) = round_trip(
        &mut client,
        7,
        RequestBody::EntityUpdate(EntityUpdateRequest {
            entity_id,
            canonical_name: "A.".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(update_opcode, Opcode::EntityUpdateResp.as_u16());
    let alias_at = match body {
        ResponseBody::EntityUpdate(r) => {
            assert_eq!(
                r.entity.canonical_name.as_deref(),
                Some("Alice"),
                "the earliest mention still names the entity"
            );
            assert_eq!(r.entity.aliases, vec!["A.".to_string()]);
            // The canonical name did not move, so nothing to re-embed.
            assert_eq!(r.entity.embedding_version, 0);
            r.entity.updated_at_unix_nanos.expect("alias time")
        }
        other => panic!("expected EntityUpdateResp, got {other:?}"),
    };

    let (opcode, body) = round_trip(
        &mut client,
        9,
        RequestBody::EntityUpdate(EntityUpdateRequest {
            entity_id,
            canonical_name: "ALICE".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityUpdateResp.as_u16(), "{body:?}");
    let (_, body) = round_trip(
        &mut client,
        11,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: None,
        }),
    )
    .await;
    let ResponseBody::EntityGet(read) = body else {
        panic!("expected EntityGetResp after a repeated spelling, got {body:?}");
    };
    assert_eq!(read.entity.canonical_name.as_deref(), Some("Alice"));
    assert_eq!(read.entity.aliases, ["A."]);
    assert_eq!(read.entity.created_at_unix_nanos, Some(created_at));
    assert!(read.entity.updated_at_unix_nanos.expect("updated time") > alias_at);
    assert_eq!(read.entity.mention_count, 2);

    // RENAME (move_to_alias=true)
    let (rename_opcode, body) = round_trip(
        &mut client,
        13,
        RequestBody::EntityRename(EntityRenameRequest {
            entity_id,
            new_canonical_name: "Alice Cooper".into(),
            move_to_alias: true,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(rename_opcode, Opcode::EntityRenameResp.as_u16());
    match body {
        ResponseBody::EntityRename(r) => {
            // **A rename moves the identity, not the displayed name.** It
            // re-keys the entity's name tag — so a later write naming "Alice
            // Cooper" folds onto this row instead of creating a second one —
            // and it records the new spelling as one more mention. A read
            // renders the EARLIEST surviving mention, so the displayed name
            // stays the spelling the entity was created with, and the new one
            // joins the alias set.
            //
            // That is §6b's rule applied consistently: the displayed name is
            // the first subject's spelling and changes when that subject is
            // erased. It also means `new_canonical_name` does not become the
            // canonical name a read reports, which is a gap between the verb's
            // name and its effect rather than a defect in either half.
            assert_eq!(
                r.entity.canonical_name.as_deref(),
                Some("Alice"),
                "the earliest mention still names the entity"
            );
            assert!(
                r.entity.aliases.iter().any(|a| a == "Alice Cooper"),
                "the new spelling is reachable as an alias: {:?}",
                r.entity.aliases
            );
            assert!(r.entity.embedding_version >= 1, "version bumped on rename");
        }
        other => panic!("expected EntityRenameResp, got {other:?}"),
    }

    // GET again to confirm post-rename persistence.
    let (_, body) = round_trip(
        &mut client,
        15,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityGet(r) => {
            assert_eq!(r.entity.canonical_name.as_deref(), Some("Alice"));
            assert!(r.entity.aliases.iter().any(|a| a == "Alice Cooper"));
        }
        other => panic!("expected EntityGetResp after rename, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn entity_get_missing_returns_error() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let bogus_id = *uuid::Uuid::now_v7().as_bytes();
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
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: 999, // unregistered
            canonical_name: "Should fail".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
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

#[tokio::test(flavor = "current_thread")]
async fn entity_update_clears_attributes_and_rename_preserves_the_clear() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let initial = br#"{"role":"engineer"}"#;
    let replacement = br#"{"role":"manager"}"#;
    let (_, created) = round_trip(
        &mut client,
        1,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: "Alice".into(),
            aliases: vec![],
            attributes_blob: initial.to_vec(),
            session_id: 0,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    let ResponseBody::EntityCreate(created) = created else {
        panic!("expected EntityCreateResp, got {created:?}");
    };
    let entity_id = created.entity_id;
    let update = |canonical_name: &str, attributes_blob: &[u8]| {
        RequestBody::EntityUpdate(EntityUpdateRequest {
            entity_id,
            canonical_name: canonical_name.into(),
            aliases: vec![],
            attributes_blob: attributes_blob.to_vec(),
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        })
    };
    let get = || {
        RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: None,
        })
    };
    let (_, body) = round_trip(&mut client, 3, get()).await;
    let ResponseBody::EntityGet(before) = body else {
        panic!("expected EntityGetResp, got {body:?}");
    };
    assert_eq!(before.entity.attributes_blob.as_slice(), initial);

    let rename = RequestBody::EntityRename(EntityRenameRequest {
        entity_id,
        new_canonical_name: "Alice Cooper".into(),
        move_to_alias: true,
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        act_as: None,
    });
    let changes = [
        (update("Alice", &[]), Opcode::EntityUpdateResp, &[][..]),
        (rename, Opcode::EntityRenameResp, &[][..]),
        (
            update("Alice Cooper", replacement),
            Opcode::EntityUpdateResp,
            replacement.as_slice(),
        ),
    ];
    for ((request, response_opcode, expected), stream_id) in changes.into_iter().zip([5, 9, 13]) {
        let (opcode, body) = round_trip(&mut client, stream_id, request).await;
        assert_eq!(
            opcode,
            response_opcode.as_u16(),
            "mutation response: {body:?}"
        );

        let (_, body) = round_trip(&mut client, stream_id + 2, get()).await;
        let ResponseBody::EntityGet(read) = body else {
            panic!("expected EntityGetResp after {response_opcode:?}, got {body:?}");
        };
        assert_eq!(
            read.entity.attributes_blob.as_slice(),
            expected,
            "attributes after {response_opcode:?} on stream {stream_id}"
        );
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn entity_update_replaces_only_the_callers_mention_at_capacity() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let (_, created) = round_trip(
        &mut client,
        1,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: "Alice".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    let ResponseBody::EntityCreate(created) = created else {
        panic!("expected EntityCreateResp, got {created:?}");
    };
    let entity_id = created.entity_id;
    let update = |spelling: String, attributes_blob| {
        RequestBody::EntityUpdate(EntityUpdateRequest {
            entity_id,
            canonical_name: spelling,
            aliases: vec![],
            attributes_blob,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        })
    };

    for i in 1..=255 {
        let (_, body) = round_trip(
            &mut client,
            2 * i + 1,
            update(format!("Alias {i}"), Vec::new()),
        )
        .await;
        let ResponseBody::EntityUpdate(response) = body else {
            panic!("expected EntityUpdateResp for alias {i}, got {body:?}");
        };
        assert_eq!(response.entity.mention_count, i + 1);
    }

    for i in 0..300 {
        let (_, body) = round_trip(
            &mut client,
            513 + 2 * i,
            update("Alias 1".into(), Vec::new()),
        )
        .await;
        let ResponseBody::EntityUpdate(response) = body else {
            panic!("expected EntityUpdateResp for replacement {i}, got {body:?}");
        };
        assert_eq!(response.entity.mention_count, 256);
    }

    let get = || {
        RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: None,
        })
    };
    let (_, before) = round_trip(&mut client, 1113, get()).await;
    let ResponseBody::EntityGet(before) = before else {
        panic!("expected EntityGetResp, got {before:?}");
    };

    let (opcode, body) = round_trip(
        &mut client,
        1115,
        update("New spelling".into(), b"refused attributes".to_vec()),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    let ResponseBody::Error(early) = body else {
        panic!("expected cap error, got {body:?}");
    };
    assert_eq!(early.code, ErrorCodeWire::InvalidArgument as u16);
    assert_eq!(
        early.message,
        "invalid request: entity has the maximum number of mentions (256)"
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

    let (opcode, body) = round_trip(
        &mut second_client,
        1,
        update("Alias 1".into(), b"refused attributes".to_vec()),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    let ResponseBody::Error(applied) = body else {
        panic!("expected writer cap error, got {body:?}");
    };
    assert_eq!(applied.code, early.code);
    assert_eq!(
        applied.message,
        format!("writer rejected: {}", early.message)
    );

    let (_, after) = round_trip(&mut client, 1117, get()).await;
    let ResponseBody::EntityGet(after) = after else {
        panic!("expected EntityGetResp, got {after:?}");
    };
    assert_eq!(before.entity, after.entity);

    server.stop().await;
}

async fn assert_equal_time_mentions_over_tcp(alias_memory: u128, resight: bool) {
    use brain_core::{EntityId, EntityType, MemoryId, SessionId};
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::{entity_mention_record, entity_put, MentionWrite, MetadataDb, RowScope};
    use brain_storage::{NamespaceCatalog, ShardPaths};

    const TENANT: &str = "mention-ties";
    const FIRST_SEEN: u64 = 1_700_000_000_000_000_000;
    let dir = tempfile::tempdir().unwrap();
    let shard_root = dir.path().join("0");
    brain_storage::ensure_dirs(&shard_root).unwrap();
    let ns = {
        let db = MetadataDb::open(ShardPaths::at(&shard_root).metadata_db()).unwrap();
        let txn = db.write_txn().unwrap();
        let ns =
            brain_metadata::namespace::namespace_intern_or_get(&txn, TENANT, FIRST_SEEN).unwrap();
        txn.commit().unwrap();
        ns
    };
    let paths = NamespaceCatalog::reconcile(&shard_root, &[(ns.raw(), TENANT.to_owned())])
        .unwrap()
        .resolve(ns)
        .unwrap();
    brain_storage::ensure_namespace_dirs_at(&paths).unwrap();
    let space = *uuid::Uuid::now_v7().as_bytes();
    let id = EntityId::new();
    {
        // The wire writes assign their own timestamps. Seed both spellings
        // at the same instant through the metadata write entry points.
        let db = MetadataDb::open(paths.metadata_db()).unwrap();
        let keys = fixture_entity_keys();
        let txn = db.write_txn().unwrap();
        let mention = |memory, at, spelling: &str| {
            MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::DEFAULT,
                MemoryId::from_raw(memory),
                at,
                spelling,
            )
        };
        entity_put(
            &txn,
            &keys,
            RowScope::from_bytes(ns.raw(), space),
            id,
            EntityType::PERSON_ID,
            &mention(1, FIRST_SEEN, "Alice"),
        )
        .unwrap();
        entity_mention_record(&txn, &keys, id, &mention(alias_memory, FIRST_SEEN, "A.")).unwrap();
        if resight {
            entity_mention_record(&txn, &keys, id, &mention(3, FIRST_SEEN + 1, "ALICE")).unwrap();
        }
        txn.commit().unwrap();
    }

    let server = support_harness::start_in(dir.path(), 1).await;
    let token = server.mint(TENANT, space, brain_metadata::api_keys::bits::FULL);
    let mut client = TcpStream::connect(server.data_plane_addr).await.unwrap();
    complete_handshake(&mut client, &token).await;
    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: id.to_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EntityGetResp.as_u16(), "{body:?}");
    let ResponseBody::EntityGet(response) = body else {
        panic!("expected EntityGetResp, got {body:?}");
    };
    assert_eq!(response.entity.canonical_name.as_deref(), Some("Alice"));
    assert_eq!(response.entity.aliases, ["A."]);
    assert_eq!(response.entity.created_at_unix_nanos, Some(FIRST_SEEN));
    assert_eq!(response.entity.mention_count, 2);
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn equal_first_seen_time_repeat_keeps_canonical_over_tcp() {
    assert_equal_time_mentions_over_tcp(2, true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn one_memory_two_spellings_same_instant_keeps_both_over_tcp() {
    assert_equal_time_mentions_over_tcp(1, false).await;
}
