//! Statement wire-op smoke on an exact space.
//!
//! Drives `STATEMENT_CREATE / _GET / _SUPERSEDE / _TOMBSTONE /
//! _RETRACT / _HISTORY / _LIST` through the full data-plane stack
//! (TCP → frame codec → connection layer → shard executor → the
//! caller's exact generation) and asserts per-opcode behaviour and
//! error paths. Every claim names an active memory of the space as
//! evidence, and every claim edit commits in the caller's space.
//!
//! Linux-only via `target_os = "linux"` (glommio's shard executor).
//! Cross-compile verified on macOS via `cargo zigbuild --tests`.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::error::ErrorResponse;
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::{ClaimStateWire, ErrorCodeWire};
use brain_protocol::Frame;
use brain_protocol::{
    EntityCreateRequest, EvidenceRefWire, StatementCreateRequest, StatementGetRequest,
    StatementHistoryRequest, StatementKindWire, StatementListRequest, StatementObjectWire,
    StatementRetractRequest, StatementSupersedeRequest, StatementTombstoneRequest,
    StatementValueWire, StatementView,
};
use brain_protocol::{EntityTypeListRequest, SchemaScope, SchemaUploadRequest};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers.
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
        client_id: "statement-tester".into(),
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

async fn make_entity(
    client: &mut TcpStream,
    entity_type_id: u32,
    stream_id: u32,
    name: &str,
) -> [u8; 16] {
    let (op, body) = round_trip(
        client,
        stream_id,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id,
            canonical_name: name.into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(op, Opcode::EntityCreateResp.as_u16(), "entity create resp");
    match body {
        ResponseBody::EntityCreate(r) => r.entity_id,
        other => panic!("expected EntityCreateResp, got {other:?}"),
    }
}

fn rid() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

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

/// Create the caller's space, declare the fixture vocabulary and the claim
/// predicates in it, and answer the id the space resolves for `Person`.
async fn create_space(client: &mut TcpStream) -> u32 {
    let response = round_trip(
        client,
        99,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        }),
    )
    .await;
    assert!(
        matches!(&response, (opcode, ResponseBody::SpaceCreate(created))
            if *opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
        "SPACE_CREATE failed: {response:?}"
    );
    let (_, body) = round_trip(
        client,
        97,
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: format!(
                "{}{PREDICATES}",
                support_harness::fixture_vocabulary("test")
            ),
            dry_run: false,
            act_as: None,
            scope: SchemaScope::Space,
        }),
    )
    .await;
    support_harness::assert_vocabulary_declared(&body);
    let (_, body) = round_trip(
        client,
        95,
        RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    let ResponseBody::EntityTypeList(listed) = body else {
        panic!("ENTITY_TYPE_LIST failed: {body:?}");
    };
    listed
        .items
        .iter()
        .find(|item| item.type_qname == "test:Person")
        .unwrap_or_else(|| panic!("test:Person is not declared: {listed:?}"))
        .entity_type_id
}

/// The predicates these claims use, declared in the caller's namespace. A
/// claim of an undeclared predicate is refused.
const PREDICATES: &str = r#"
define predicate related_to {
    kind: Fact
    object: Entity<Person>
}
define predicate home_city {
    kind: Attribute
    object: Value<text>
    volatile: true
}
"#;

/// Boot one shard on real key material and create the default caller's space.
/// Answers the server, the caller's connection and the space's `Person`
/// entity-type id.
async fn start_active_space(data_dir: &std::path::Path) -> (Server, TcpStream, u32) {
    prepare_namespace(data_dir);
    let server = start_with_real_keystore(data_dir).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;
    let person = create_space(&mut client).await;
    (server, client, person)
}

/// Encode one memory in the caller's space and return its id as claim evidence.
async fn encode_evidence(client: &mut TcpStream, stream_id: u32, text: &str) -> [u8; 16] {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }),
    )
    .await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => {
            brain_core::MemoryId::from_raw(r.memory_id).to_be_bytes()
        }
        other => panic!("ENCODE failed: opcode={opcode} body={other:?}"),
    }
}

fn error_of((opcode, body): (u16, ResponseBody)) -> ErrorResponse {
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("expected ERROR, got {body:?}");
    };
    error
}

/// Build a Fact create request against the declared `test:related_to`
/// predicate (Fact / Entity object).
fn fact_request(subject: [u8; 16], object: [u8; 16], evidence: [u8; 16]) -> StatementCreateRequest {
    StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: "test:related_to".into(),
        object: StatementObjectWire::EntityRef(object),
        confidence: 0.9,
        evidence: EvidenceRefWire::Inline(vec![evidence]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: None,
    }
}

/// One second in nanoseconds: the step between two Attribute claims' world
/// times, so the later one replaces the earlier rather than contesting it.
const WORLD_STEP_NANOS: u64 = 1_000_000_000;

/// Now, on the world axis. A replacement claim carries this instant and the
/// claim it replaces carries an earlier one; a claim whose `valid_from` is in
/// the future is a plan and coexists with the current value instead of
/// replacing it.
fn world_now_nanos() -> u64 {
    u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is after the unix epoch")
            .as_nanos(),
    )
    .expect("unix nanos fit in u64")
}

/// Build an Attribute create request against the declared `test:home_city`
/// predicate.
/// Attribute is the single-valued kind: a replacement value supersedes the current
/// current one, which is what the supersession / history / current-only tests
/// exercise (Preference accumulates as a set and never supersedes).
///
/// `valid_from_unix_nanos` is required and must be non-zero: a zero is carried
/// as no world time at all, and two claims with no world time cannot be
/// ordered, so the later one contests the earlier instead of superseding it.
fn attr_request(
    subject: [u8; 16],
    value: &str,
    valid_from_unix_nanos: u64,
    evidence: [u8; 16],
) -> StatementCreateRequest {
    StatementCreateRequest {
        kind: StatementKindWire::Attribute,
        subject,
        predicate: "test:home_city".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text(value.into())),
        confidence: 0.85,
        evidence: EvidenceRefWire::Inline(vec![evidence]),
        extractor_id: 0,
        valid_from_unix_nanos,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: None,
    }
}

fn event_request(subject: [u8; 16], when: u64, evidence: [u8; 16]) -> StatementCreateRequest {
    StatementCreateRequest {
        kind: StatementKindWire::Event,
        subject,
        predicate: "test:scheduled".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text("session".into())),
        confidence: 0.95,
        evidence: EvidenceRefWire::Inline(vec![evidence]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: when,
        schema_version: 0,
        session_id: 0,
        act_as: None,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn create_fact_round_trips() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya reports to Manager-A").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    let mgr = make_entity(&mut client, person, 5, "Manager-A").await;

    let (op, body) = round_trip(
        &mut client,
        7,
        RequestBody::StatementCreate(fact_request(priya, mgr, evidence)),
    )
    .await;
    assert_eq!(op, Opcode::StatementCreateResp.as_u16(), "{body:?}");
    let sid = match body {
        ResponseBody::StatementCreate(r) => {
            assert_eq!(r.auto_superseded, [0u8; 16], "no auto-supersede for Fact");
            assert_ne!(r.statement_id, [0u8; 16]);
            assert_eq!(
                r.chain_root, r.statement_id,
                "chain_root = id for first version"
            );
            r.statement_id
        }
        other => panic!("expected StatementCreateResp, got {other:?}"),
    };

    let (_, body) = round_trip(
        &mut client,
        9,
        RequestBody::StatementGet(StatementGetRequest {
            statement_id: sid,
            follow_supersession: false,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::StatementGet(r) => {
            assert_eq!(r.statement.statement_id, sid);
            assert_eq!(r.statement.predicate, "test:related_to");
            assert_eq!(r.statement.confidence, 0.9);
            assert_eq!(r.statement.version, 1);
            assert!(!r.statement.tombstoned);
            assert!(!r.returned_via_supersession);
        }
        other => panic!("expected StatementGetResp, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn create_without_evidence_is_refused() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;

    let priya = make_entity(&mut client, person, 1, "Priya").await;
    let mgr = make_entity(&mut client, person, 3, "Manager-A").await;
    let mut req = fact_request(priya, mgr, [0u8; 16]);
    req.evidence = EvidenceRefWire::Inline(vec![]);

    let error = error_of(round_trip(&mut client, 5, RequestBody::StatementCreate(req)).await);
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
    assert!(error.message.contains("evidence"), "{error:?}");
    assert_eq!(
        error.details.as_ref().and_then(|d| d.field.as_deref()),
        Some("evidence"),
        "{error:?}"
    );

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn create_attribute_auto_supersedes() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya moved from Lisbon to Berlin").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    let t = world_now_nanos();

    let (_, body) = round_trip(
        &mut client,
        5,
        RequestBody::StatementCreate(attr_request(
            priya,
            "Lisbon",
            t - WORLD_STEP_NANOS,
            evidence,
        )),
    )
    .await;
    let p1 = match body {
        ResponseBody::StatementCreate(r) => r.statement_id,
        other => panic!("{other:?}"),
    };

    let (_, body) = round_trip(
        &mut client,
        7,
        RequestBody::StatementCreate(attr_request(priya, "Berlin", t, evidence)),
    )
    .await;
    match body {
        ResponseBody::StatementCreate(r) => {
            assert_eq!(
                r.auto_superseded, p1,
                "second attribute value auto-supersedes first"
            );
            assert_eq!(
                r.chain_root, p1,
                "chain_root follows the superseded statement"
            );
            assert_ne!(r.statement_id, p1);
        }
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn create_event_is_refused_on_a_space() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya has a session").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    for (stream_id, event_at) in [(5, 0), (7, world_now_nanos())] {
        let req = event_request(priya, event_at, evidence);
        let error =
            error_of(round_trip(&mut client, stream_id, RequestBody::StatementCreate(req)).await);
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        assert!(error.message.contains("Event"), "{error:?}");
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn create_unknown_predicate_returns_error() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya reports to M").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    let mgr = make_entity(&mut client, person, 5, "M").await;
    let mut req = fact_request(priya, mgr, evidence);
    // A claim names a declared predicate; one no schema declares is refused.
    req.predicate = "brain:not_registered".into();

    let error = error_of(round_trip(&mut client, 7, RequestBody::StatementCreate(req)).await);
    assert!(
        error.message.to_lowercase().contains("predicate"),
        "error mentions predicate: {error:?}"
    );
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
    assert_eq!(
        error.details.as_ref().and_then(|d| d.field.as_deref()),
        Some("predicate"),
        "{error:?}"
    );

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn get_missing_statement_returns_error() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, _) = start_active_space(data.path()).await;

    let error = error_of(
        round_trip(
            &mut client,
            1,
            RequestBody::StatementGet(StatementGetRequest {
                statement_id: rid(),
                follow_supersession: false,
                act_as: None,
            }),
        )
        .await,
    );
    assert!(
        error.message.to_lowercase().contains("statement"),
        "{error:?}"
    );

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn supersede_replaces_the_claim_in_the_space() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya reports to A, then B").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    let mgr_a = make_entity(&mut client, person, 5, "A").await;
    let mgr_b = make_entity(&mut client, person, 7, "B").await;

    let (_, body) = round_trip(
        &mut client,
        9,
        RequestBody::StatementCreate(fact_request(priya, mgr_a, evidence)),
    )
    .await;
    let f1 = match body {
        ResponseBody::StatementCreate(r) => r.statement_id,
        other => panic!("{other:?}"),
    };

    let response = round_trip(
        &mut client,
        11,
        RequestBody::StatementSupersede(StatementSupersedeRequest {
            old_statement_id: f1,
            new_statement: fact_request(priya, mgr_b, evidence),
            act_as: None,
        }),
    )
    .await;
    let replacement = match response {
        (opcode, ResponseBody::StatementSupersede(r))
            if opcode == Opcode::StatementSupersedeResp.as_u16() =>
        {
            assert_eq!(r.version, 2, "{r:?}");
            assert_eq!(r.chain_root, f1, "{r:?}");
            r.new_statement_id
        }
        other => panic!("expected StatementSupersedeResp, got {other:?}"),
    };

    let superseded = get_claim(&mut client, 13, f1).await;
    assert_eq!(superseded.state, ClaimStateWire::Superseded);
    assert_eq!(superseded.superseded_by, replacement);
    let new = get_claim(&mut client, 15, replacement).await;
    assert_eq!(new.state, ClaimStateWire::Current);
    assert_eq!(new.version, 2);
    assert_eq!(new.supersedes, f1);
    assert_eq!(new.object, StatementObjectWire::EntityRef(mgr_b));

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn tombstone_hides_the_claim_in_the_space() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya reports to M").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    let mgr = make_entity(&mut client, person, 5, "M").await;
    let (_, body) = round_trip(
        &mut client,
        7,
        RequestBody::StatementCreate(fact_request(priya, mgr, evidence)),
    )
    .await;
    let sid = match body {
        ResponseBody::StatementCreate(r) => r.statement_id,
        other => panic!("{other:?}"),
    };

    let response = round_trip(
        &mut client,
        9,
        RequestBody::StatementTombstone(StatementTombstoneRequest {
            statement_id: sid,
            reason: 2, // UserRequest
            reason_message: "test tombstone".into(),
            act_as: None,
        }),
    )
    .await;
    let tombstoned_at = match response {
        (opcode, ResponseBody::StatementTombstone(r))
            if opcode == Opcode::StatementTombstoneResp.as_u16() =>
        {
            r.tombstoned_at_unix_nanos
        }
        other => panic!("expected StatementTombstoneResp, got {other:?}"),
    };
    assert_ne!(tombstoned_at, 0);

    let claim = get_claim(&mut client, 11, sid).await;
    assert!(claim.tombstoned, "{claim:?}");
    assert_eq!(claim.tombstone_reason, 2, "{claim:?}");
    assert_eq!(claim.tombstoned_at_unix_nanos, tombstoned_at);
    assert_eq!(claim.version, 1, "a tombstone adds no version");

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn retract_withdraws_the_claim_in_the_space() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya reports to M").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    let mgr = make_entity(&mut client, person, 5, "M").await;
    let (_, body) = round_trip(
        &mut client,
        7,
        RequestBody::StatementCreate(fact_request(priya, mgr, evidence)),
    )
    .await;
    let sid = match body {
        ResponseBody::StatementCreate(r) => r.statement_id,
        other => panic!("{other:?}"),
    };

    let response = round_trip(
        &mut client,
        9,
        RequestBody::StatementRetract(StatementRetractRequest {
            statement_id: sid,
            reason: 4, // ExtractorRetraction
            reason_message: "wrong extraction".into(),
            act_as: None,
        }),
    )
    .await;
    match response {
        (opcode, ResponseBody::StatementRetract(r))
            if opcode == Opcode::StatementRetractResp.as_u16() =>
        {
            assert!(
                r.will_zero_at_unix_nanos > r.retracted_at_unix_nanos,
                "{r:?}"
            );
        }
        other => panic!("expected StatementRetractResp, got {other:?}"),
    }

    let claim = get_claim(&mut client, 11, sid).await;
    assert_eq!(claim.state, ClaimStateWire::Retracted, "{claim:?}");
    assert_eq!(claim.version, 1, "a retraction adds no version");

    server.stop().await;
}

/// The claim as the space reads it back.
async fn get_claim(client: &mut TcpStream, stream_id: u32, sid: [u8; 16]) -> StatementView {
    let (_, body) = round_trip(
        client,
        stream_id,
        RequestBody::StatementGet(StatementGetRequest {
            statement_id: sid,
            follow_supersession: false,
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::StatementGet(r) => {
            assert_eq!(r.statement.statement_id, sid);
            r.statement
        }
        other => panic!("expected StatementGetResp, got {other:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn history_returns_chain_in_version_order() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya lived in Pune, Jaipur, then Kochi").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    let t = world_now_nanos();

    let mut ids = Vec::new();
    for (stream_id, value, at) in [
        (5, "Pune", t - 2 * WORLD_STEP_NANOS),
        (7, "Jaipur", t - WORLD_STEP_NANOS),
        (9, "Kochi", t),
    ] {
        let (_, body) = round_trip(
            &mut client,
            stream_id,
            RequestBody::StatementCreate(attr_request(priya, value, at, evidence)),
        )
        .await;
        match body {
            ResponseBody::StatementCreate(r) => ids.push(r.statement_id),
            other => panic!("{other:?}"),
        }
    }
    let (p1, p2, p3) = (ids[0], ids[1], ids[2]);

    let (op, body) = round_trip(
        &mut client,
        11,
        RequestBody::StatementHistory(StatementHistoryRequest {
            anchor_id: p1,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(op, Opcode::StatementHistoryResp.as_u16(), "{body:?}");
    match body {
        ResponseBody::StatementHistory(r) => {
            assert_eq!(r.items.len(), 3);
            assert_eq!(r.items[0].statement_id, p1);
            assert_eq!(r.items[1].statement_id, p2);
            assert_eq!(r.items[2].statement_id, p3);
            assert_eq!(r.chain_root, p1);
            assert_eq!(r.total_versions, 3);
            assert!(
                r.next_cursor.is_empty(),
                "limit 100 exhausts the 3-version chain"
            );
            assert!(r.is_final);
        }
        other => panic!("{other:?}"),
    }

    // Paginate the same chain at limit 2: page 1 = [p1, p2] + a cursor,
    // page 2 = [p3] + empty cursor. Exhaustive tiling over the wire.
    let (_, body) = round_trip(
        &mut client,
        13,
        RequestBody::StatementHistory(StatementHistoryRequest {
            anchor_id: p1,
            include_tombstoned: false,
            limit: 2,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    let page1_cursor = match body {
        ResponseBody::StatementHistory(r) => {
            assert_eq!(r.items.len(), 2);
            assert_eq!(r.items[0].statement_id, p1);
            assert_eq!(r.items[1].statement_id, p2);
            assert_eq!(
                r.total_versions, 3,
                "total is the full chain length, not the page"
            );
            assert!(!r.next_cursor.is_empty(), "more remains after page 1");
            r.next_cursor
        }
        other => panic!("{other:?}"),
    };

    let (_, body) = round_trip(
        &mut client,
        15,
        RequestBody::StatementHistory(StatementHistoryRequest {
            anchor_id: p1,
            include_tombstoned: false,
            limit: 2,
            cursor: page1_cursor.clone(),
            act_as: None,
        }),
    )
    .await;
    match body {
        ResponseBody::StatementHistory(r) => {
            assert_eq!(r.items.len(), 1);
            assert_eq!(r.items[0].statement_id, p3);
            assert!(r.next_cursor.is_empty(), "chain exhausted after page 2");
        }
        other => panic!("{other:?}"),
    }

    let (op, body) = round_trip(
        &mut client,
        17,
        RequestBody::StatementHistory(StatementHistoryRequest {
            anchor_id: p1,
            include_tombstoned: false,
            limit: 2,
            cursor: page1_cursor[..page1_cursor.len() - 1].to_vec(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(op, Opcode::Error.as_u16(), "{body:?}");
    assert!(matches!(
        body,
        ResponseBody::Error(error)
            if error.code == ErrorCodeWire::InvalidArgument
                && error.message.contains("malformed cursor")
    ));

    // Echoing page 1's cursor with a flipped include_tombstoned is rejected
    // (stale_cursor) rather than silently gapping the filtered tiling.
    let (op, _) = round_trip(
        &mut client,
        19,
        RequestBody::StatementHistory(StatementHistoryRequest {
            anchor_id: p1,
            include_tombstoned: true,
            limit: 2,
            cursor: page1_cursor,
            act_as: None,
        }),
    )
    .await;
    assert_ne!(
        op,
        Opcode::StatementHistoryResp.as_u16(),
        "toggled cursor must be an error, not a successful page"
    );

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn list_subject_predicate_filter() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, person) = start_active_space(data.path()).await;
    let evidence = encode_evidence(&mut client, 1, "Priya lived in Pune, then Jaipur").await;

    let priya = make_entity(&mut client, person, 3, "Priya").await;
    let t = world_now_nanos();
    for (stream_id, value, at) in [(5, "Pune", t - WORLD_STEP_NANOS), (7, "Jaipur", t)] {
        let (op, body) = round_trip(
            &mut client,
            stream_id,
            RequestBody::StatementCreate(attr_request(priya, value, at, evidence)),
        )
        .await;
        assert_eq!(op, Opcode::StatementCreateResp.as_u16(), "{body:?}");
    }

    let (op, body) = round_trip(
        &mut client,
        9,
        RequestBody::StatementList(StatementListRequest {
            subject: priya,
            predicate: "test:home_city".into(),
            kind: 4, // Attribute (brain_core byte 3 + 1)
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: true,
            include_tombstoned: false,
            limit: 100,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(op, Opcode::StatementListResp.as_u16(), "{body:?}");
    match body {
        ResponseBody::StatementList(r) => {
            assert_eq!(r.items.len(), 1, "current_only: just the latest: {r:?}");
            assert!(r.is_final);
        }
        other => panic!("{other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn list_limit_zero_returns_error() {
    let data = tempfile::tempdir().expect("data dir");
    let (server, mut client, _) = start_active_space(data.path()).await;

    let error = error_of(
        round_trip(
            &mut client,
            1,
            RequestBody::StatementList(StatementListRequest {
                subject: [0u8; 16],
                predicate: String::new(),
                kind: 0,
                min_confidence: 0.0,
                time_range_start_unix_nanos: 0,
                time_range_end_unix_nanos: 0,
                only_current: false,
                include_tombstoned: false,
                limit: 0,
                cursor: Vec::new(),
                act_as: None,
            }),
        )
        .await,
    );
    assert!(error.message.to_lowercase().contains("limit"), "{error:?}");

    server.stop().await;
}
