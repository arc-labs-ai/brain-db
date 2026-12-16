//! Relation wire-op smoke.
//!
//! Drives `RELATION_CREATE / _GET / _LIST_FROM / _LIST_TO / _TRAVERSE`
//! through the full data-plane stack into the caller's created space. A
//! space's relation cites memories active in that space as its evidence and
//! carries no properties; RELATION_SUPERSEDE and RELATION_TOMBSTONE commit
//! there as edits of the space.
//!
//! Linux-only via `target_os = "linux"`.

#![cfg(target_os = "linux")]

use brain_core::nodes::{Modality, Polarity, Recurrence};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
use brain_protocol::ops::relation::TypedRelationView;
use brain_protocol::shared::enums::ErrorCategoryWire;
use brain_protocol::EvidenceRefWire;
use brain_protocol::Frame;
use brain_protocol::{
    EncodeRequest, EntityCreateRequest, RelationCreateRequest, RelationGetRequest,
    RelationListFromRequest, RelationListToRequest, RelationSupersedeRequest,
    RelationTombstoneRequest, RelationTraverseRequest, RelationView, SpaceCreateRequest,
    StepDirectionWire, ValidityFilterWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;
const PERSON_TYPE_ID: u32 = 1;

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
        client_id: "relation-tester".into(),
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
    let _ = read_one_frame(client).await;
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
    let _ = read_one_frame(client).await;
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

/// A created space for the default caller and one active memory in it, which
/// the relations of a test cite as their evidence.
struct Space {
    server: Server,
    client: TcpStream,
    memory: u128,
}

/// Boot one shard on real key material, create the default caller's space
/// and write one memory into it.
async fn start_in_space() -> Space {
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
        97,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        }),
    )
    .await;
    assert!(
        matches!(&body, ResponseBody::SpaceCreate(created)
            if opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
        "SPACE_CREATE failed: {body:?}"
    );
    let (_, upload) = round_trip(
        &mut client,
        95,
        RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
            schema_document: r#"namespace test
define entity_type Person {}
define relation_type managed_by {
    from: Person
    to: Person
    cardinality: many-to-one
}
define relation_type collaborated_with {
    from: Person
    to: Person
    cardinality: many-to-many
    symmetric: true
}
"#
            .into(),
            dry_run: false,
            act_as: None,
            scope: brain_protocol::SchemaScope::Space,
        }),
    )
    .await;
    assert!(
        matches!(&upload, ResponseBody::SchemaUpload(result) if result.validation_errors.is_empty()),
        "{upload:?}"
    );
    let (opcode, body) = round_trip(
        &mut client,
        99,
        RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: "the quarterly planning notes were filed".into(),
            session_id: 0,
            txn_id: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }),
    )
    .await;
    let memory = match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("ENCODE failed: {other:?}"),
    };
    Space {
        server,
        client,
        memory,
    }
}

async fn make_entity(client: &mut TcpStream, stream_id: u32, name: &str) -> [u8; 16] {
    let (_, body) = round_trip(
        client,
        stream_id,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: name.into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::EntityCreate(r) => r.entity_id,
        other => panic!("expected EntityCreateResp, got {other:?}"),
    }
}

fn rid() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

fn evidence(memories: &[u128]) -> EvidenceRefWire {
    EvidenceRefWire::Inline(
        memories
            .iter()
            .map(|id| brain_core::MemoryId::from_raw(*id).to_be_bytes())
            .collect(),
    )
}

fn create_request(
    relation_type: &str,
    from: [u8; 16],
    to: [u8; 16],
    memory: u128,
) -> RelationCreateRequest {
    RelationCreateRequest {
        relation_type: relation_type.into(),
        definition: None,
        from_entity: from,
        to_entity: to,
        properties_blob: Vec::new(),
        evidence: evidence(&[memory]),
        extractor_id: 0,
        confidence: 0.9,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        session_id: 0,
        act_as: None,
    }
}

async fn create_relation(
    client: &mut TcpStream,
    stream_id: u32,
    request: RelationCreateRequest,
) -> [u8; 16] {
    let (op, body) = round_trip(client, stream_id, RequestBody::RelationCreate(request)).await;
    match body {
        ResponseBody::RelationCreate(r) if op == Opcode::RelationCreateResp.as_u16() => {
            r.relation_id
        }
        other => panic!("expected RelationCreateResp, got {other:?}"),
    }
}

fn typed_relation(row: RelationView) -> TypedRelationView {
    match row {
        RelationView::Typed(typed) => typed,
        other => panic!("expected typed relation, got {other:?}"),
    }
}

async fn get_relation(
    client: &mut TcpStream,
    stream_id: u32,
    relation_id: [u8; 16],
) -> TypedRelationView {
    let (_, body) = round_trip(
        client,
        stream_id,
        RequestBody::RelationGet(RelationGetRequest {
            relation_id,
            follow_supersession: false,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::RelationGet(r) => typed_relation(r.relation),
        other => panic!("expected RelationGetResp, got {other:?}"),
    }
}

fn list_from(from_entity: [u8; 16], include_history: bool) -> RequestBody {
    RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: include_history,
        include_tombstoned: include_history,
        limit: 100,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn traverse(start_entity: [u8; 16], relation_types: Vec<String>, max_depth: u32) -> RequestBody {
    RequestBody::RelationTraverse(RelationTraverseRequest {
        start_entity,
        relation_types,
        direction: 0, // Outgoing
        max_depth,
        max_nodes: 100,
        labels: Vec::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        act_as: None,
    })
}

fn tombstone(relation_id: [u8; 16]) -> RequestBody {
    RequestBody::RelationTombstone(RelationTombstoneRequest {
        relation_id,
        reason: 2,
        reason_message: "test tombstone".into(),
        act_as: None,
    })
}

/// An error with `code` whose message contains `needle`.
fn assert_error(op: u16, body: ResponseBody, code: ErrorCodeWire, needle: &str) {
    assert_eq!(op, Opcode::Error.as_u16(), "{body:?}");
    match body {
        ResponseBody::Error(e) => {
            assert_eq!(e.code, code, "{e:?}");
            assert!(e.message.contains(needle), "expected {needle:?} in {e:?}");
        }
        other => panic!("{other:?}"),
    }
}

/// An InvalidArgument refusal of one named request field.
fn assert_field_error(op: u16, body: ResponseBody, needle: &str, field: &str) {
    assert_eq!(op, Opcode::Error.as_u16(), "{body:?}");
    match body {
        ResponseBody::Error(e) => {
            assert_eq!(e.code, ErrorCodeWire::InvalidArgument, "{e:?}");
            assert!(e.message.contains(needle), "expected {needle:?} in {e:?}");
            assert_eq!(
                e.details.as_ref().and_then(|d| d.field.as_deref()),
                Some(field),
                "{e:?}"
            );
        }
        other => panic!("{other:?}"),
    }
}

/// The answer to a RELATION_TOMBSTONE.
fn assert_tombstoned(op: u16, body: ResponseBody) {
    match body {
        ResponseBody::RelationTombstone(r) if op == Opcode::RelationTombstoneResp.as_u16() => {
            assert_ne!(r.tombstoned_at_unix_nanos, 0);
        }
        other => panic!("expected RelationTombstoneResp, got {op:#06x} {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// An asymmetric relation (`test:managed_by`) round-trips with its evidence;
/// relation properties are refused on a space and write nothing.
#[tokio::test(flavor = "current_thread")]
async fn create_asymmetric_round_trips_and_properties_are_refused() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;

    let a = make_entity(&mut client, 1, "A-asym").await;
    let b = make_entity(&mut client, 3, "B-asym").await;

    let mut with_properties = create_request("test:managed_by", a, b, memory);
    with_properties.properties_blob = b"since=2024-03-01".to_vec();
    let (op, body) = round_trip(&mut client, 5, RequestBody::RelationCreate(with_properties)).await;
    assert_error(
        op,
        body,
        ErrorCodeWire::ExactSpaceUnsupported,
        "RELATION_CREATE properties are not supported on an exact space",
    );
    let (_, body) = round_trip(&mut client, 7, list_from(a, true)).await;
    match body {
        ResponseBody::RelationListFrom(r) => assert!(r.items.is_empty(), "{r:?}"),
        other => panic!("{other:?}"),
    }

    let mut declared = create_request("test:managed_by", a, b, memory);
    declared.definition = Some("works under the supervision of".into());
    let rel_id = create_relation(&mut client, 9, declared).await;
    let relation = get_relation(&mut client, 11, rel_id).await;
    assert_eq!(relation.identity.relation_id, rel_id);
    assert_eq!(relation.identity.relation_type, "test:managed_by");
    assert!(relation.identity.open_label.is_none());
    assert_eq!(relation.from_entity, a);
    assert_eq!(relation.to_entity, b);
    assert_eq!(relation.polarity, Polarity::Positive);
    assert_eq!(relation.modality, Modality::Actual);
    assert_eq!(relation.recurrence, Recurrence::Single);
    assert_eq!(relation.version, 1);
    assert!(relation.properties_blob.is_empty());
    assert!(!relation.tombstoned);

    server.stop().await;
}

/// A relation cites at least one active memory of its space: an empty
/// evidence list is refused, a cited memory that was never written is refused
/// on the `evidence` field, and neither writes anything.
#[tokio::test(flavor = "current_thread")]
async fn create_with_no_or_unknown_evidence_is_refused() {
    let Space {
        server,
        mut client,
        memory: _,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "A-noev").await;
    let b = make_entity(&mut client, 3, "B-noev").await;

    let mut empty = create_request("brain:related_to", a, b, 0);
    empty.evidence = EvidenceRefWire::Inline(vec![]);
    let (op, body) = round_trip(&mut client, 5, RequestBody::RelationCreate(empty)).await;
    assert_field_error(op, body, "evidence count", "evidence");

    let never_written: u128 = 0xdead_beef;
    let unknown = create_request("brain:related_to", a, b, never_written);
    let (op, body) = round_trip(&mut client, 7, RequestBody::RelationCreate(unknown)).await;
    assert_eq!(op, Opcode::Error.as_u16(), "{body:?}");
    match body {
        ResponseBody::Error(e) => {
            assert_eq!(e.code, ErrorCodeWire::InvalidArgument, "{e:?}");
            assert_eq!(
                e.details.and_then(|details| details.field).as_deref(),
                Some("evidence")
            );
        }
        other => panic!("{other:?}"),
    }

    let (_, body) = round_trip(&mut client, 9, list_from(a, true)).await;
    match body {
        ResponseBody::RelationListFrom(r) => assert!(r.items.is_empty(), "{r:?}"),
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn create_validates_interval_before_writing() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "A-interval").await;
    let b = make_entity(&mut client, 3, "B-interval").await;

    let mut inverted = create_request("brain:related_to", a, b, memory);
    inverted.valid_from_unix_nanos = 200;
    inverted.valid_to_unix_nanos = 100;
    let (op, body) = round_trip(&mut client, 5, RequestBody::RelationCreate(inverted)).await;
    assert_invalid_interval(op, body);

    let (_, body) = round_trip(&mut client, 7, list_from(a, true)).await;
    match body {
        ResponseBody::RelationListFrom(r) => assert!(r.items.is_empty()),
        other => panic!("{other:?}"),
    }

    // A space's relation holds over a non-empty interval: one that starts
    // where it ends is refused and writes nothing.
    let mut empty = create_request("brain:related_to", a, b, memory);
    empty.valid_from_unix_nanos = 100;
    empty.valid_to_unix_nanos = 100;
    let (op, body) = round_trip(&mut client, 9, RequestBody::RelationCreate(empty)).await;
    assert_field_error(
        op,
        body,
        "validity interval is empty",
        "valid_to_unix_nanos",
    );
    let (_, body) = round_trip(&mut client, 11, list_from(a, true)).await;
    match body {
        ResponseBody::RelationListFrom(r) => assert!(r.items.is_empty()),
        other => panic!("{other:?}"),
    }

    let c = make_entity(&mut client, 13, "C-interval").await;
    let mut request = create_request("brain:related_to", a, c, memory);
    request.valid_from_unix_nanos = 100;
    request.valid_to_unix_nanos = 200;
    let relation_id = create_relation(&mut client, 15, request).await;
    let relation = get_relation(&mut client, 17, relation_id).await;
    assert_eq!(relation.valid_from_unix_nanos, 100);
    assert_eq!(relation.valid_to_unix_nanos, 200);

    server.stop().await;
}

fn assert_invalid_interval(op: u16, body: ResponseBody) {
    assert_eq!(op, Opcode::Error.as_u16());
    match body {
        ResponseBody::Error(e) => {
            assert_eq!(e.code, ErrorCodeWire::InvalidArgument);
            assert_eq!(
                e.details.and_then(|details| details.field).as_deref(),
                Some("valid_to_unix_nanos")
            );
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn undeclared_relation_uses_generic_type_with_its_open_label() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "Open A").await;
    let b = make_entity(&mut client, 3, "Open B").await;

    let (op, body) = round_trip(
        &mut client,
        5,
        RequestBody::RelationCreate(create_request("test:unlisted", a, b, memory)),
    )
    .await;
    assert_field_error(op, body, "relation type", "relation_type");

    let mut authored = create_request("made room for", a, b, memory);
    authored.definition = Some("reserved space for another person".into());
    let id = create_relation(&mut client, 7, authored.clone()).await;
    let row = get_relation(&mut client, 9, id).await;
    assert_eq!(row.identity.relation_type, "brain:related_to");
    let label = row.identity.open_label.unwrap();
    assert_eq!(label.text, "made room for");
    assert_eq!(label.definition, "reserved space for another person");
    assert_eq!((row.from_entity, row.to_entity), (a, b));
    assert_eq!(create_relation(&mut client, 11, authored.clone()).await, id);
    authored.definition = Some("cleared a path for another person".into());
    assert_ne!(create_relation(&mut client, 13, authored.clone()).await, id);

    authored.definition = Some("x".repeat(257));
    let (op, body) = round_trip(&mut client, 15, RequestBody::RelationCreate(authored)).await;
    assert_error(
        op,
        body,
        ErrorCodeWire::InvalidArgument,
        "relation definition",
    );

    let mut replacement = create_request("brain:related_to", a, b, memory);
    replacement.definition = Some("an updated definition".into());
    let (op, refusal) = round_trip(
        &mut client,
        17,
        RequestBody::RelationSupersede(RelationSupersedeRequest {
            old_relation_id: id,
            new_relation: replacement.clone(),
            act_as: None,
        }),
    )
    .await;
    assert_error(op, refusal, ErrorCodeWire::InvalidArgument, "inherits");
    replacement.definition = None;
    let (_, superseded) = round_trip(
        &mut client,
        19,
        RequestBody::RelationSupersede(RelationSupersedeRequest {
            old_relation_id: id,
            new_relation: replacement,
            act_as: None,
        }),
    )
    .await;
    let ResponseBody::RelationSupersede(superseded) = superseded else {
        panic!("supersede failed: {superseded:?}");
    };
    let replaced = get_relation(&mut client, 21, superseded.new_relation_id).await;
    assert_eq!(replaced.identity.open_label, Some(label));
    assert_eq!((replaced.from_entity, replaced.to_entity), (a, b));

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn create_unknown_endpoint_returns_error() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;

    let (op, body) = round_trip(
        &mut client,
        1,
        RequestBody::RelationCreate(create_request("brain:related_to", rid(), rid(), memory)),
    )
    .await;
    assert_eq!(op, Opcode::Error.as_u16());
    match body {
        ResponseBody::Error(e) => assert!(e.message.to_lowercase().contains("entity"), "{e:?}"),
        other => panic!("{other:?}"),
    }
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn create_symmetric_canonicalises() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "A-sym").await;
    let b = make_entity(&mut client, 3, "B-sym").await;

    // Pick whichever is larger for "from" so canonicalisation kicks in.
    let (caller_from, caller_to) = if a > b { (a, b) } else { (b, a) };
    let (canonical_from, canonical_to) = if a < b { (a, b) } else { (b, a) };

    let rel_id = create_relation(
        &mut client,
        5,
        create_request("test:collaborated_with", caller_from, caller_to, memory),
    )
    .await;
    let relation = get_relation(&mut client, 7, rel_id).await;
    assert_eq!(relation.from_entity, canonical_from);
    assert_eq!(relation.to_entity, canonical_to);
    assert_eq!(relation.flags & 1, 1, "is_symmetric flag set");
    assert!(relation.properties_blob.is_empty());
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn create_many_to_one_auto_supersedes() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let priya = make_entity(&mut client, 1, "priya").await;
    let alice = make_entity(&mut client, 3, "alice").await;
    let bob = make_entity(&mut client, 5, "bob").await;

    // First relation: priya managed_by alice.
    create_relation(
        &mut client,
        7,
        create_request("test:managed_by", priya, alice, memory),
    )
    .await;

    // Second relation: priya managed_by bob — auto-supersedes the
    // first (ManyToOne on `from` side).
    create_relation(
        &mut client,
        9,
        create_request("test:managed_by", priya, bob, memory),
    )
    .await;

    // List from priya with current_only — exactly one current.
    let (_, body) = round_trip(
        &mut client,
        11,
        RequestBody::RelationListFrom(RelationListFromRequest {
            from_entity: priya,
            relation_type_filter: "test:managed_by".into(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::RelationListFrom(r) => {
            assert_eq!(r.items.len(), 1, "current_only sees one: {r:?}");
            let item = typed_relation(r.items.into_iter().next().unwrap());
            assert_eq!(item.to_entity, bob);
            assert_eq!(item.version, 2, "version bumped via auto-supersede");
        }
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

/// A missing relation is an untagged not-found, carried by the generic
/// `MemoryNotFound` in the NotFound category (spec/04_wire_protocol/08_typed_graph_frames.md
/// RELATION_GET errors).
#[tokio::test(flavor = "current_thread")]
async fn get_missing_returns_error() {
    let Space {
        server,
        mut client,
        memory: _,
    } = start_in_space().await;

    let (op, body) = round_trip(
        &mut client,
        1,
        RequestBody::RelationGet(RelationGetRequest {
            relation_id: rid(),
            follow_supersession: false,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(op, Opcode::Error.as_u16());
    match body {
        ResponseBody::Error(e) => {
            assert_eq!(e.code, ErrorCodeWire::MemoryNotFound, "{e:?}");
            assert_eq!(e.category, ErrorCategoryWire::NotFound, "{e:?}");
            assert!(e.message.to_lowercase().contains("relation"), "{e:?}");
        }
        other => panic!("{other:?}"),
    }
    server.stop().await;
}

/// RELATION_SUPERSEDE with an inverted interval is refused and writes
/// nothing; a valid one replaces the relation at version 2.
#[tokio::test(flavor = "current_thread")]
async fn supersede_replaces_the_relation_and_extends_its_chain() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "a-sup").await;
    let b = make_entity(&mut client, 3, "b-sup").await;

    let superseded_id = create_relation(
        &mut client,
        5,
        create_request("brain:related_to", a, b, memory),
    )
    .await;
    let before = get_relation(&mut client, 7, superseded_id).await;
    assert_eq!(before.version, 1);

    let supersede = |new_relation| {
        RequestBody::RelationSupersede(RelationSupersedeRequest {
            old_relation_id: superseded_id,
            new_relation,
            act_as: None,
        })
    };
    let mut inverted = create_request("brain:related_to", a, b, memory);
    inverted.valid_from_unix_nanos = 200;
    inverted.valid_to_unix_nanos = 100;
    let (op, body) = round_trip(&mut client, 9, supersede(inverted)).await;
    assert_error(op, body, ErrorCodeWire::InvalidArgument, "validity");
    assert_eq!(get_relation(&mut client, 11, superseded_id).await, before);

    let (op, body) = round_trip(
        &mut client,
        13,
        supersede(create_request("brain:related_to", a, b, memory)),
    )
    .await;
    let replacement_id = match body {
        ResponseBody::RelationSupersede(r) if op == Opcode::RelationSupersedeResp.as_u16() => {
            assert_eq!(r.version, 2);
            r.new_relation_id
        }
        other => panic!("expected RelationSupersedeResp, got {other:?}"),
    };
    assert_eq!(
        get_relation(&mut client, 15, superseded_id)
            .await
            .superseded_by,
        replacement_id
    );

    let (_, body) = round_trip(&mut client, 17, list_from(a, true)).await;
    match body {
        ResponseBody::RelationListFrom(r) => {
            let mut ids: Vec<_> = r
                .items
                .iter()
                .map(|item| match item {
                    RelationView::Typed(typed) => typed.identity.relation_id,
                    other => panic!("expected typed relation, got {other:?}"),
                })
                .collect();
            ids.sort();
            let mut expected = vec![superseded_id, replacement_id];
            expected.sort();
            assert_eq!(ids, expected, "{r:?}");
        }
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

/// RELATION_TOMBSTONE retires the relation: it reads as tombstoned and no
/// longer lists as current.
#[tokio::test(flavor = "current_thread")]
async fn tombstone_retires_the_relation() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "a-tomb").await;
    let b = make_entity(&mut client, 3, "b-tomb").await;

    let rel_id = create_relation(
        &mut client,
        5,
        create_request("brain:related_to", a, b, memory),
    )
    .await;

    let (op, body) = round_trip(&mut client, 9, tombstone(rel_id)).await;
    assert_tombstoned(op, body);
    assert!(get_relation(&mut client, 11, rel_id).await.tombstoned);

    let (_, body) = round_trip(&mut client, 13, list_from(a, false)).await;
    match body {
        ResponseBody::RelationListFrom(r) => assert!(r.items.is_empty(), "{r:?}"),
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn list_to_filters_by_type() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "a-lt").await;
    let b = make_entity(&mut client, 3, "b-lt").await;
    let c = make_entity(&mut client, 5, "c-lt").await;

    create_relation(
        &mut client,
        7,
        create_request("brain:related_to", a, b, memory),
    )
    .await;
    create_relation(
        &mut client,
        9,
        create_request("test:managed_by", c, b, memory),
    )
    .await;

    let (_, body) = round_trip(
        &mut client,
        11,
        RequestBody::RelationListTo(RelationListToRequest {
            to_entity: b,
            relation_type_filter: "test:managed_by".into(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::RelationListTo(r) => {
            assert_eq!(r.items.len(), 1, "{r:?}");
            let item = typed_relation(r.items.into_iter().next().unwrap());
            assert_eq!(item.from_entity, c);
            assert!(item.properties_blob.is_empty());
        }
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn traverse_one_hop() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "a-tr1").await;
    let b = make_entity(&mut client, 3, "b-tr1").await;

    create_relation(
        &mut client,
        5,
        create_request("test:managed_by", a, b, memory),
    )
    .await;

    let (op, body) = round_trip(&mut client, 7, traverse(a, vec![], 3)).await;
    assert_eq!(op, Opcode::RelationTraverseResp.as_u16());
    match body {
        ResponseBody::RelationTraverse(r) => {
            assert_eq!(r.total_paths, 1);
            assert_eq!(r.paths[0].steps.len(), 1);
            let step = &r.paths[0].steps[0];
            assert_eq!(step.to, b);
            assert_eq!(step.polarity, Polarity::Positive);
            assert_eq!(step.modality, Modality::Actual);
            assert_eq!(step.recurrence, Recurrence::Single);
        }
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

/// A two-hop chain is walked to depth 2; once its root edge is tombstoned
/// nothing is walked from its start.
#[tokio::test(flavor = "current_thread")]
async fn traverse_two_hop() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;

    let a = make_entity(&mut client, 1, "a-tr2").await;
    let b = make_entity(&mut client, 3, "b-tr2").await;
    let c = make_entity(&mut client, 5, "c-tr2").await;

    // A → B and B → C via test:managed_by (asymmetric chain).
    let ab = create_relation(
        &mut client,
        7,
        create_request("test:managed_by", a, b, memory),
    )
    .await;
    create_relation(
        &mut client,
        9,
        create_request("test:managed_by", b, c, memory),
    )
    .await;

    // Traverse from A with depth 2 → 2 paths (A→B at depth 1, A→B→C at depth 2).
    let assert_two_paths = |op: u16, body: ResponseBody| {
        assert_eq!(op, Opcode::RelationTraverseResp.as_u16());
        match body {
            ResponseBody::RelationTraverse(r) => {
                assert_eq!(r.total_paths, 2, "expected 2 paths from A with depth 2");
                let depths: Vec<u32> = r
                    .paths
                    .iter()
                    .map(|p| p.steps.last().unwrap().depth)
                    .collect();
                assert!(depths.contains(&1));
                assert!(depths.contains(&2));
            }
            other => panic!("{other:?}"),
        }
    };
    let (op, body) = round_trip(
        &mut client,
        11,
        traverse(a, vec!["test:managed_by".into()], 2),
    )
    .await;
    assert_two_paths(op, body);

    let (op, body) = round_trip(&mut client, 13, tombstone(ab)).await;
    assert_tombstoned(op, body);

    let (op, body) = round_trip(
        &mut client,
        15,
        traverse(a, vec!["test:managed_by".into()], 2),
    )
    .await;
    assert_eq!(op, Opcode::RelationTraverseResp.as_u16());
    match body {
        ResponseBody::RelationTraverse(r) => assert_eq!(r.total_paths, 0, "{r:?}"),
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn traverse_invalid_depth_returns_error() {
    let Space {
        server,
        mut client,
        memory: _,
    } = start_in_space().await;
    let a = make_entity(&mut client, 1, "a-d").await;

    let (op, _) = round_trip(&mut client, 3, traverse(a, vec![], 0)).await;
    assert_eq!(op, Opcode::Error.as_u16());
    server.stop().await;
}

/// An open edge from `from` to `to` worded `label`, valid over `[from_t, to_t)`
/// (`0` for an open bound).
fn open_edge(
    label: &str,
    from: [u8; 16],
    to: [u8; 16],
    memory: u128,
    (from_t, to_t): (u64, u64),
) -> RelationCreateRequest {
    let mut request = create_request(label, from, to, memory);
    request.definition = Some(format!("the sense of {label}"));
    request.valid_from_unix_nanos = from_t;
    request.valid_to_unix_nanos = to_t;
    request
}

fn filtered_list(from_entity: [u8; 16], label: &str, validity: ValidityFilterWire) -> RequestBody {
    RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity,
        relation_type_filter: String::new(),
        label_filter: label.into(),
        validity,
        include_superseded: false,
        include_tombstoned: false,
        limit: 100,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn sorted_targets(body: ResponseBody) -> Vec<[u8; 16]> {
    let ResponseBody::RelationListFrom(page) = body else {
        panic!("expected RelationListFrom, got {body:?}");
    };
    let mut targets: Vec<_> = page
        .items
        .into_iter()
        .map(|row| typed_relation(row).to_entity)
        .collect();
    targets.sort_unstable();
    targets
}

/// A relation list keeps only edges whose open label has the asked wording
/// and whose validity window passes the filter; an empty window is refused.
/// Edges from a chat (moved to), a lab log (split from) and a shipping note
/// (ships to).
#[tokio::test(flavor = "current_thread")]
async fn relation_lists_filter_by_open_label_and_validity() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let lena = make_entity(&mut client, 1, "Lena").await;
    let porto = make_entity(&mut client, 3, "Porto").await;
    let sample = make_entity(&mut client, 5, "Sample S5").await;
    let dock = make_entity(&mut client, 7, "Dock 4").await;
    create_relation(
        &mut client,
        9,
        open_edge("moved to", lena, porto, memory, (100, 200)),
    )
    .await;
    create_relation(
        &mut client,
        11,
        open_edge("split from", lena, sample, memory, (0, 0)),
    )
    .await;
    create_relation(
        &mut client,
        13,
        open_edge("ships to", lena, dock, memory, (300, 0)),
    )
    .await;
    let sorted = |mut ids: Vec<[u8; 16]>| {
        ids.sort_unstable();
        ids
    };

    let (_, body) = round_trip(
        &mut client,
        15,
        filtered_list(lena, "Moved To", ValidityFilterWire::Any),
    )
    .await;
    assert_eq!(sorted_targets(body), vec![porto]);
    let as_of = |at| ValidityFilterWire::AsOf { at_unix_nanos: at };
    let (_, body) = round_trip(&mut client, 17, filtered_list(lena, "", as_of(150))).await;
    assert_eq!(sorted_targets(body), sorted(vec![porto, sample]));
    let (_, body) = round_trip(&mut client, 19, filtered_list(lena, "", as_of(350))).await;
    assert_eq!(sorted_targets(body), sorted(vec![sample, dock]));
    let window = ValidityFilterWire::Window {
        from_unix_nanos: Some(250),
        to_unix_nanos: Some(260),
    };
    let (_, body) = round_trip(&mut client, 21, filtered_list(lena, "", window)).await;
    assert_eq!(sorted_targets(body), vec![sample]);

    let empty = ValidityFilterWire::Window {
        from_unix_nanos: Some(260),
        to_unix_nanos: Some(250),
    };
    let (op, body) = round_trip(&mut client, 23, filtered_list(lena, "", empty)).await;
    assert_error(op, body, ErrorCodeWire::InvalidArgument, "validity");

    server.stop().await;
}

/// A traversal reports each step in walk order with the direction it walked,
/// names and kinds every entity it touched, and says when `max_nodes` cut it.
#[tokio::test(flavor = "current_thread")]
async fn traversal_reports_walk_direction_nodes_and_truncation() {
    let Space {
        server,
        mut client,
        memory,
    } = start_in_space().await;
    let lead = make_entity(&mut client, 1, "Ward Lead").await;
    let nurse = make_entity(&mut client, 3, "Night Nurse").await;
    let porter = make_entity(&mut client, 5, "Porter").await;
    create_relation(
        &mut client,
        7,
        create_request("test:managed_by", nurse, lead, memory),
    )
    .await;
    create_relation(
        &mut client,
        9,
        create_request("test:managed_by", porter, lead, memory),
    )
    .await;

    let walk = |direction, max_nodes| {
        RequestBody::RelationTraverse(RelationTraverseRequest {
            start_entity: lead,
            relation_types: Vec::new(),
            labels: Vec::new(),
            direction,
            max_depth: 2,
            max_nodes,
            validity: ValidityFilterWire::Any,
            include_superseded: false,
            act_as: None,
        })
    };
    // Incoming from the lead: each step leaves the lead against the stored edge.
    let (_, body) = round_trip(&mut client, 11, walk(1, 10)).await;
    let ResponseBody::RelationTraverse(full) = body else {
        panic!("expected traversal, got {body:?}");
    };
    assert_eq!((full.total_paths, full.truncated), (2, false));
    for path in &full.paths {
        let step = &path.steps[0];
        assert_eq!(step.from, lead);
        assert!(step.to == nurse || step.to == porter);
        assert_eq!(step.direction, StepDirectionWire::Reverse);
    }
    let mut named: Vec<_> = full
        .nodes
        .iter()
        .map(|node| (node.entity_id, node.name.clone()))
        .collect();
    named.sort();
    let mut expected = vec![
        (lead, Some("Ward Lead".to_owned())),
        (nurse, Some("Night Nurse".to_owned())),
        (porter, Some("Porter".to_owned())),
    ];
    expected.sort();
    assert_eq!(named, expected);

    // One node of budget with two reachable: cut, and says so.
    let (_, body) = round_trip(&mut client, 13, walk(1, 1)).await;
    let ResponseBody::RelationTraverse(cut) = body else {
        panic!("expected traversal, got {body:?}");
    };
    assert_eq!(
        (cut.paths.len(), cut.total_paths, cut.truncated),
        (1, 1, true)
    );

    // Outgoing from the lead reaches nothing: no edge leaves it.
    let (_, body) = round_trip(&mut client, 15, walk(0, 10)).await;
    let ResponseBody::RelationTraverse(none) = body else {
        panic!("expected traversal, got {body:?}");
    };
    assert_eq!((none.total_paths, none.truncated), (0, false));

    server.stop().await;
}
