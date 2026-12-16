//! STATEMENT_SUPERSEDE, TOMBSTONE, RETRACT, VOID, RESOLVE_CONFLICT and
//! RETIER, ENTITY_UPDATE, RENAME, MERGE, UNMERGE and TOMBSTONE, and
//! RELATION_SUPERSEDE and TOMBSTONE on an exact space: each commits one
//! SpaceEdit record to the caller's generation, and replay of that record
//! lands the edit once.

#![cfg(target_os = "linux")]

use brain_core::nodes::{Modality, Polarity, Recurrence};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::error::ErrorResponse;
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::ClaimStateWire;
use brain_protocol::SchemaScope;
use brain_protocol::{
    EntityGetRequest, EntityMergeRequest, EntityRenameRequest, EntityTombstoneRequest,
    EntityUnmergeRequest, EntityUpdateRequest, EntityView, EvidenceRefWire, Frame,
    RelationCreateRequest, RelationGetRequest, RelationSupersedeRequest, RelationTombstoneRequest,
    RelationView, StatementCreateRequest, StatementGetRequest, StatementKindWire,
    StatementObjectWire, StatementResolveConflictRequest, StatementRetierRequest,
    StatementRetractRequest, StatementSupersedeRequest, StatementTombstoneRequest,
    StatementValueWire, StatementView, StatementVoidRequest,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;
/// The claim predicates the fixture space declares, as the claims name them.
const FACTS: &str = r#"
namespace test
define predicate drinks { kind: Fact object: Value<text> }
define predicate reads { kind: Fact object: Value<text> }
define predicate plays { kind: Fact object: Value<text> }
define predicate visited { kind: Fact object: Value<text> }
define predicate owns { kind: Fact object: Value<text> }
define predicate city { kind: Attribute object: Value<text> }
"#;
/// A tombstone reason a caller may name.
const USER_REQUEST: u8 = 2;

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

async fn call(client: &mut TcpStream, request: RequestBody) -> (u16, ResponseBody) {
    call_keyed(client, request, None).await
}

async fn call_keyed(
    client: &mut TcpStream,
    request: RequestBody,
    key: Option<[u8; 16]>,
) -> (u16, ResponseBody) {
    let opcode = request.opcode().as_u16();
    send_frame(
        client,
        Frame::new(
            opcode,
            FLAG_EOS,
            1,
            support_harness::operation_payload(&request, key),
        ),
    )
    .await;
    let response = read_one_frame(client).await;
    let opcode = response.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(opcode).expect("known opcode"),
        support_harness::operation_response(&response.payload),
    )
    .expect("decode response");
    (opcode, body)
}

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "space-edit-tester".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    };
    let hello = RequestBody::Hello(hello);
    send_frame(
        client,
        Frame::new(Opcode::Hello.as_u16(), FLAG_EOS, 0, hello.encode()),
    )
    .await;
    assert_eq!(
        read_one_frame(client).await.header.opcode_u16(),
        Opcode::Welcome.as_u16()
    );
    let auth = RequestBody::Auth(AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token.to_vec()),
    });
    send_frame(
        client,
        Frame::new(Opcode::Auth.as_u16(), FLAG_EOS, 0, auth.encode()),
    )
    .await;
    assert_eq!(
        read_one_frame(client).await.header.opcode_u16(),
        Opcode::AuthOk.as_u16()
    );
}

fn rid() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

/// Every key here may move a claim's currency.
const BITS: u32 = brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::RESOLVE;

/// A key of the space.
async fn connect(server: &support_harness::Server, space: [u8; 16]) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(&mut client, &server.mint("test", space, BITS)).await;
    client
}

/// A key of the space held by another user: another writer at the same tier.
async fn connect_other(server: &support_harness::Server, space: [u8; 16]) -> TcpStream {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos() as u64;
    let key = server
        .auth_store
        .mint(
            [0; 16],
            [0x22; 16],
            "test".into(),
            space,
            BITS,
            Vec::new(),
            now,
        )
        .expect("mint a second credential")
        .secret_bytes
        .to_vec();
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(&mut client, &key).await;
    client
}

fn seed_test_namespace(data_dir: &std::path::Path) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("create isolated shard directories");
    let db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
        .expect("open isolated namespace registry");
    let namespace = {
        let wtxn = db.write_txn().expect("begin namespace seed");
        let namespace = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "test", 0)
            .expect("intern test namespace");
        wtxn.commit().expect("commit namespace seed");
        namespace
    };
    brain_storage::NamespaceCatalog::reconcile(
        &shard_root,
        &[(namespace.raw(), "test".to_owned())],
    )
    .expect("publish namespace storage address");
}

fn generation_records(data_dir: &std::path::Path, space: [u8; 16]) -> std::path::PathBuf {
    let shard_root = data_dir.join("0");
    let namespace = {
        let shard_db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
            .expect("reopen shard namespace registry");
        let rtxn = shard_db.read_txn().expect("read namespace registry");
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, "test")
            .expect("lookup test namespace")
            .expect("test namespace exists")
    };
    let entry = brain_storage::load_catalog(&shard_root)
        .expect("load namespace catalog")
        .into_iter()
        .find(|entry| entry.id == namespace.raw())
        .expect("test namespace has a durable address");
    let namespace_paths = brain_storage::NamespacePaths::at(&shard_root, entry.uuid);
    let control = brain_metadata::MetadataDb::open(namespace_paths.metadata_db())
        .expect("open namespace placement store");
    let placements = brain_metadata::SpacePlacements::new(
        control.db(),
        namespace_paths.uuid(),
        std::num::NonZeroU64::MIN,
    )
    .expect("open space placements");
    let identity = placements
        .lookup(brain_core::SpaceId::from(space))
        .expect("read exact placement")
        .expect("SPACE_CREATE published placement")
        .intent()
        .identity();
    brain_storage::SpaceGenerationPaths::new(&shard_root, &namespace_paths, identity)
        .expect("derive exact generation paths")
        .records()
}

/// The request ids of every SpaceEdit record in the shard's WAL.
fn edit_records(data_dir: &std::path::Path) -> Vec<brain_core::RequestId> {
    edit_payloads(data_dir)
        .iter()
        .map(|payload| {
            brain_storage::wal::payload::SpaceEditPayload::decode(payload)
                .expect("decode edit payload")
                .request_id()
        })
        .collect()
}

/// The encoded payload of every SpaceEdit record in the shard's WAL.
fn edit_payloads(data_dir: &std::path::Path) -> Vec<Vec<u8>> {
    let shard = data_dir.join("0");
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open WAL")
        .map(|record| record.expect("decode WAL record"))
        .filter(|record| record.kind == brain_storage::wal::WalRecordKind::SpaceEdit)
        .map(|record| record.payload.to_vec())
        .collect()
}

async fn create_space(client: &mut TcpStream) {
    let request = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,

        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    match call(client, request).await {
        (_, ResponseBody::SpaceCreate(created)) => assert!(created.created),
        other => panic!("SPACE_CREATE failed: {other:?}"),
    }
    let (_, declared) = call(
        client,
        support_harness::fixture_vocabulary_upload("test", SchemaScope::Space, None),
    )
    .await;
    support_harness::assert_vocabulary_declared(&declared);
    let (_, declared) = call(
        client,
        RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
            schema_document: FACTS.into(),
            dry_run: false,
            act_as: None,
            scope: SchemaScope::Space,
        }),
    )
    .await;
    support_harness::assert_vocabulary_declared(&declared);
}

/// The id of the `Person` type the caller's space declares.
async fn person_type(client: &mut TcpStream) -> u32 {
    let request =
        RequestBody::EntityTypeList(brain_protocol::EntityTypeListRequest { act_as: None });
    match call(client, request).await {
        (_, ResponseBody::EntityTypeList(listed)) => listed
            .items
            .iter()
            .find(|item| item.type_qname.ends_with(":Person"))
            .map(|item| item.entity_type_id)
            .unwrap_or_else(|| panic!("the space declares Person: {listed:?}")),
        other => panic!("ENTITY_TYPE_LIST failed: {other:?}"),
    }
}

async fn encode(client: &mut TcpStream, text: &str) -> u128 {
    let request = RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    });
    match call(client, request).await {
        (_, ResponseBody::Encode(encoded)) => encoded.memory_id,
        other => panic!("ENCODE failed: {other:?}"),
    }
}

async fn create_subject(client: &mut TcpStream) -> [u8; 16] {
    let request = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
        entity_type_id: person_type(client).await,
        canonical_name: "priya".into(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,

        act_as: None,
    });
    match call(client, request).await {
        (_, ResponseBody::EntityCreate(created)) => created.entity_id,
        other => panic!("ENTITY_CREATE failed: {other:?}"),
    }
}

fn claim(
    kind: StatementKindWire,
    subject: [u8; 16],
    predicate: &str,
    object: &str,
    memory: u128,
) -> StatementCreateRequest {
    StatementCreateRequest {
        kind,
        subject,
        predicate: predicate.into(),
        object: StatementObjectWire::Value(StatementValueWire::Text(object.into())),
        confidence: 0.8,
        evidence: EvidenceRefWire::Inline(vec![
            brain_core::MemoryId::from_raw(memory).to_be_bytes()
        ]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,

        act_as: None,
    }
}

async fn create_claim(client: &mut TcpStream, request: StatementCreateRequest) -> [u8; 16] {
    match call(client, RequestBody::StatementCreate(request)).await {
        (_, ResponseBody::StatementCreate(created)) => created.statement_id,
        other => panic!("STATEMENT_CREATE failed: {other:?}"),
    }
}

async fn get(client: &mut TcpStream, id: [u8; 16]) -> StatementView {
    let request = RequestBody::StatementGet(StatementGetRequest {
        statement_id: id,
        follow_supersession: false,
        act_as: None,
    });
    match call(client, request).await {
        (_, ResponseBody::StatementGet(got)) => got.statement,
        other => panic!("STATEMENT_GET failed: {other:?}"),
    }
}

fn error_of(response: (u16, ResponseBody)) -> ErrorResponse {
    match response {
        (opcode, ResponseBody::Error(error)) if opcode == Opcode::Error.as_u16() => error,
        other => panic!("expected an error, got {other:?}"),
    }
}

/// The claims a test corrects, one per operation.
struct Claims {
    subject: [u8; 16],
    memory: u128,
    superseded: [u8; 16],
    tombstoned: [u8; 16],
    retracted: [u8; 16],
    voided: [u8; 16],
    retiered: [u8; 16],
    contested: [u8; 16],
    survivor: [u8; 16],
}

/// Seeds one claim per operation; `other` writes the claim that contests
/// `client`'s.
async fn seed_claims(client: &mut TcpStream, other: &mut TcpStream) -> Claims {
    let memory = encode(client, "priya drinks tea and lives in berlin").await;
    let subject = create_subject(client).await;
    let fact = |predicate: &str, object: &str| {
        claim(StatementKindWire::Fact, subject, predicate, object, memory)
    };
    let superseded = create_claim(client, fact("test:drinks", "tea")).await;
    let tombstoned = create_claim(client, fact("test:reads", "novels")).await;
    let retracted = create_claim(client, fact("test:plays", "chess")).await;
    let voided = create_claim(client, fact("test:visited", "rome")).await;
    let retiered = create_claim(client, fact("test:owns", "a bicycle")).await;
    let attribute = |object: &str| {
        claim(
            StatementKindWire::Attribute,
            subject,
            "test:city",
            object,
            memory,
        )
    };
    let contested = create_claim(client, attribute("berlin")).await;
    let survivor = create_claim(other, attribute("paris")).await;
    Claims {
        subject,
        memory,
        superseded,
        tombstoned,
        retracted,
        voided,
        retiered,
        contested,
        survivor,
    }
}

/// One request per operation, each under its own request id.
fn edit_requests(claims: &Claims) -> Vec<(&'static str, [u8; 16], RequestBody)> {
    vec![
        (
            "supersede",
            rid(),
            RequestBody::StatementSupersede(StatementSupersedeRequest {
                old_statement_id: claims.superseded,
                new_statement: claim(
                    StatementKindWire::Fact,
                    claims.subject,
                    "test:drinks",
                    "green tea",
                    claims.memory,
                ),

                act_as: None,
            }),
        ),
        (
            "tombstone",
            rid(),
            RequestBody::StatementTombstone(StatementTombstoneRequest {
                statement_id: claims.tombstoned,
                reason: USER_REQUEST,
                reason_message: "no longer true".into(),

                act_as: None,
            }),
        ),
        (
            "retract",
            rid(),
            RequestBody::StatementRetract(StatementRetractRequest {
                statement_id: claims.retracted,
                reason: USER_REQUEST,
                reason_message: "said in error".into(),

                act_as: None,
            }),
        ),
        (
            "void",
            rid(),
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: claims.voided,
                reason_message: "never true".into(),

                act_as: None,
            }),
        ),
        (
            "retier",
            rid(),
            RequestBody::StatementRetier(StatementRetierRequest {
                statement_id: claims.retiered,
                new_tier: 1,
                reason_message: "only observed".into(),

                act_as: None,
            }),
        ),
        (
            "resolve",
            rid(),
            RequestBody::StatementResolveConflict(StatementResolveConflictRequest {
                survivor_statement_id: claims.survivor,
                reason_message: "she moved".into(),

                act_as: None,
            }),
        ),
    ]
}

/// Sends every edit and checks each answer. Returns the supersede's new
/// claim.
async fn apply_edits(
    client: &mut TcpStream,
    edits: &[(&'static str, [u8; 16], RequestBody)],
) -> [u8; 16] {
    let mut replacement = None;
    for (operation, key, request) in edits {
        match (
            *operation,
            call_keyed(client, request.clone(), Some(*key)).await,
        ) {
            ("supersede", (_, ResponseBody::StatementSupersede(answer))) => {
                assert_ne!(answer.new_statement_id, [0; 16]);
                assert_eq!(answer.version, 2, "{answer:?}");
                replacement = Some(answer.new_statement_id);
            }
            ("tombstone", (_, ResponseBody::StatementTombstone(answer))) => {
                assert_ne!(answer.tombstoned_at_unix_nanos, 0);
            }
            ("retract", (_, ResponseBody::StatementRetract(answer))) => {
                assert!(answer.will_zero_at_unix_nanos > answer.retracted_at_unix_nanos);
            }
            ("void", (_, ResponseBody::StatementVoid(answer))) => {
                assert_eq!(answer.reverted_valid_to_count, 0);
            }
            ("retier", (_, ResponseBody::StatementRetier(answer))) => {
                assert_eq!(answer.previous_tier, 2, "the claim was Asserted");
            }
            ("resolve", (_, ResponseBody::StatementResolveConflict(answer))) => {
                assert_eq!(answer.superseded_count, 1);
            }
            (operation, other) => panic!("{operation} answered {other:?}"),
        }
    }
    replacement.expect("the supersede answered")
}

/// Reads every corrected claim back over the wire.
async fn assert_edited(client: &mut TcpStream, claims: &Claims, replacement: [u8; 16]) {
    let superseded = get(client, claims.superseded).await;
    assert_eq!(superseded.state, ClaimStateWire::Superseded);
    assert_eq!(superseded.superseded_by, replacement);
    let new = get(client, replacement).await;
    assert_eq!(new.state, ClaimStateWire::Current);
    assert_eq!(new.supersedes, claims.superseded);
    assert_eq!(
        new.object,
        StatementObjectWire::Value(StatementValueWire::Text("green tea".into()))
    );

    let tombstoned = get(client, claims.tombstoned).await;
    assert!(tombstoned.tombstoned);
    assert_eq!(tombstoned.tombstone_reason, USER_REQUEST);

    let retracted = get(client, claims.retracted).await;
    assert_eq!(retracted.state, ClaimStateWire::Retracted);

    assert_eq!(
        get(client, claims.voided).await.state,
        ClaimStateWire::Voided
    );
    assert_eq!(
        get(client, claims.retiered).await.state,
        ClaimStateWire::Current
    );

    assert_eq!(
        get(client, claims.survivor).await.state,
        ClaimStateWire::Current
    );
    let loser = get(client, claims.contested).await;
    assert_eq!(loser.state, ClaimStateWire::Superseded);
    assert_eq!(loser.superseded_by, claims.survivor);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_correction_commits_one_edit_of_the_space() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await;
    let space = [0xE1u8; 16];
    let mut client = connect(&server, space).await;
    create_space(&mut client).await;
    let claims = seed_claims(&mut client, &mut connect_other(&server, space).await).await;
    assert_eq!(
        get(&mut client, claims.survivor).await.state,
        ClaimStateWire::Contested,
        "two attributes of one cell contest"
    );

    let edits = edit_requests(&claims);
    let replacement = apply_edits(&mut client, &edits).await;
    assert_edited(&mut client, &claims, replacement).await;

    // A repeat answers from the receipt and appends nothing, even though
    // the claim it names has since been withdrawn.
    let (_, tombstone_key, tombstone) = &edits[1];
    assert!(matches!(
        call_keyed(&mut client, tombstone.clone(), Some(*tombstone_key)).await,
        (_, ResponseBody::StatementTombstone(_))
    ));
    let (_, supersede_key, supersede) = &edits[0];
    assert!(matches!(
        call_keyed(&mut client, supersede.clone(), Some(*supersede_key)).await,
        (_, ResponseBody::StatementSupersede(_))
    ));

    // The same request id with other content is a conflict.
    let RequestBody::StatementTombstone(mut other) = tombstone.clone() else {
        unreachable!()
    };
    other.reason_message = "another reason".into();
    let conflict = error_of(
        call_keyed(
            &mut client,
            RequestBody::StatementTombstone(other),
            Some(*tombstone_key),
        )
        .await,
    );
    assert!(
        conflict.message.contains("different params"),
        "{conflict:?}"
    );

    drop(client);
    server.stop().await;
    assert_eq!(
        edit_records(data_dir.path()),
        edits
            .iter()
            .map(|(_, key, _)| brain_core::RequestId::from(*key))
            .collect::<Vec<_>>(),
        "one record per edit; repeats and the conflict append nothing"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn refused_corrections_append_nothing() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await;
    let space = [0xE2u8; 16];
    let mut client = connect(&server, space).await;
    create_space(&mut client).await;
    let claims = seed_claims(&mut client, &mut connect_other(&server, space).await).await;

    // A re-tier above the acting identity's own tier.
    let over = error_of(
        call(
            &mut client,
            RequestBody::StatementRetier(StatementRetierRequest {
                statement_id: claims.retiered,
                new_tier: 3,
                reason_message: String::new(),

                act_as: None,
            }),
        )
        .await,
    );
    assert!(over.message.contains("STATEMENT_RETIER"), "{over:?}");

    // A supersede of a contested claim names the resolution instead.
    let contested = error_of(
        call(
            &mut client,
            RequestBody::StatementSupersede(StatementSupersedeRequest {
                old_statement_id: claims.contested,
                new_statement: claim(
                    StatementKindWire::Attribute,
                    claims.subject,
                    "test:city",
                    "lisbon",
                    claims.memory,
                ),

                act_as: None,
            }),
        )
        .await,
    );
    assert!(
        contested.message.contains("STATEMENT_RESOLVE_CONFLICT"),
        "{contested:?}"
    );

    // A claim no generation row holds.
    let missing = error_of(
        call(
            &mut client,
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: rid(),
                reason_message: String::new(),

                act_as: None,
            }),
        )
        .await,
    );
    assert_ne!(missing.code as u16, 0);

    // A resolve over a cell with no open contest.
    let no_contest = error_of(
        call(
            &mut client,
            RequestBody::StatementResolveConflict(StatementResolveConflictRequest {
                survivor_statement_id: claims.retiered,
                reason_message: String::new(),

                act_as: None,
            }),
        )
        .await,
    );
    assert!(no_contest.message.contains("contest"), "{no_contest:?}");

    assert_eq!(
        get(&mut client, claims.retiered).await.state,
        ClaimStateWire::Current
    );
    assert_eq!(
        get(&mut client, claims.contested).await.state,
        ClaimStateWire::Contested
    );
    drop(client);
    server.stop().await;
    assert!(
        edit_records(data_dir.path()).is_empty(),
        "a refused edit appends no record"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn edits_replay_into_a_generation_that_lost_them() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let space = [0xE3u8; 16];
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = connect(&server, space).await;
    create_space(&mut client).await;
    let claims = seed_claims(&mut client, &mut connect_other(&server, space).await).await;
    drop(client);
    server.stop().await;

    let records = generation_records(data_dir.path(), space);
    let before_edits = data_dir.path().join("records-before-edits.redb");
    std::fs::copy(&records, &before_edits).expect("snapshot the generation before the edits");

    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = connect(&server, space).await;
    let edits = edit_requests(&claims);
    let replacement = apply_edits(&mut client, &edits).await;
    drop(client);
    server.stop().await;

    // The generation loses every committed edit; only the WAL holds them.
    std::fs::copy(&before_edits, &records).expect("restore the pre-edit generation");
    for _ in 0..2 {
        let server = start_with_real_keystore(data_dir.path()).await;
        let mut client = connect(&server, space).await;
        assert_edited(&mut client, &claims, replacement).await;
        // A repeat after replay answers from the replayed receipt.
        let (_, retier_key, retier) = &edits[4];
        assert!(matches!(
            call_keyed(&mut client, retier.clone(), Some(*retier_key)).await,
            (_, ResponseBody::StatementRetier(answer)) if answer.previous_tier == 2
        ));
        drop(client);
        server.stop().await;
    }
    assert_eq!(
        edit_records(data_dir.path()).len(),
        edits.len(),
        "replay and repeats append nothing"
    );
}

// ---------------------------------------------------------------------------
// Entity and relation edits.
// ---------------------------------------------------------------------------

/// The built-in relation type every graph edit test links with.
const RELATED_TO: &str = "brain:related_to";
/// The entity row flag of a tombstoned entity.
const TOMBSTONED: u32 = 1;

async fn create_entity(client: &mut TcpStream, name: &str) -> [u8; 16] {
    let request = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
        entity_type_id: person_type(client).await,
        canonical_name: name.into(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,

        act_as: None,
    });
    match call(client, request).await {
        (_, ResponseBody::EntityCreate(created)) => created.entity_id,
        other => panic!("ENTITY_CREATE failed: {other:?}"),
    }
}

fn relation_body(from: [u8; 16], to: [u8; 16], memory: u128) -> RelationCreateRequest {
    RelationCreateRequest {
        relation_type: RELATED_TO.into(),
        definition: None,
        from_entity: from,
        to_entity: to,
        properties_blob: Vec::new(),
        evidence: EvidenceRefWire::Inline(vec![
            brain_core::MemoryId::from_raw(memory).to_be_bytes()
        ]),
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
    from: [u8; 16],
    to: [u8; 16],
    memory: u128,
) -> [u8; 16] {
    let request = RequestBody::RelationCreate(relation_body(from, to, memory));
    match call(client, request).await {
        (_, ResponseBody::RelationCreate(created)) => created.relation_id,
        other => panic!("RELATION_CREATE failed: {other:?}"),
    }
}

async fn entity(client: &mut TcpStream, id: [u8; 16]) -> (u16, ResponseBody) {
    call(
        client,
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: id,
            act_as: None,
        }),
    )
    .await
}

async fn entity_view(client: &mut TcpStream, id: [u8; 16]) -> EntityView {
    match entity(client, id).await {
        (_, ResponseBody::EntityGet(got)) => got.entity,
        other => panic!("ENTITY_GET failed: {other:?}"),
    }
}

async fn relation(
    client: &mut TcpStream,
    id: [u8; 16],
) -> brain_protocol::ops::relation::TypedRelationView {
    let request = RequestBody::RelationGet(RelationGetRequest {
        relation_id: id,
        follow_supersession: false,
        act_as: None,
    });
    match call(client, request).await {
        (_, ResponseBody::RelationGet(got)) => {
            let RelationView::Typed(row) = got.relation else {
                panic!("expected typed relation, got {:?}", got.relation);
            };
            assert_eq!(
                (row.polarity, row.modality, row.recurrence),
                (Polarity::Positive, Modality::Actual, Recurrence::Single)
            );
            row
        }
        other => panic!("RELATION_GET failed: {other:?}"),
    }
}

/// The entities and relations a test corrects.
struct Graph {
    memory: u128,
    ada: [u8; 16],
    lovelace: [u8; 16],
    bob: [u8; 16],
    carol: [u8; 16],
    knows: [u8; 16],
    met: [u8; 16],
}

async fn seed_graph(client: &mut TcpStream) -> Graph {
    let (_, upload) = call(
        client,
        RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
            schema_document: "namespace test\ndefine entity_type Person {}\ndefine relation_type managed_by { from: Person to: Person cardinality: many-to-one }".into(),
            dry_run: false,
            act_as: None,
            scope: brain_protocol::SchemaScope::Space,
        }),
    ).await;
    assert!(
        matches!(&upload, ResponseBody::SchemaUpload(result) if result.validation_errors.is_empty()),
        "{upload:?}"
    );
    let memory = encode(client, "ada knows bob and met carol").await;
    let ada = create_entity(client, "ada").await;
    let lovelace = create_entity(client, "lovelace").await;
    let bob = create_entity(client, "bob").await;
    let carol = create_entity(client, "carol").await;
    let knows = create_relation(client, ada, bob, memory).await;
    let met = create_relation(client, ada, carol, memory).await;
    Graph {
        memory,
        ada,
        lovelace,
        bob,
        carol,
        knows,
        met,
    }
}

/// One request per entity and relation operation, each under its own
/// request id, in an order every one of them applies in.
fn graph_requests(graph: &Graph) -> Vec<(&'static str, [u8; 16], RequestBody)> {
    let mut replacement = relation_body(graph.ada, graph.bob, graph.memory);
    replacement.confidence = 0.5;
    vec![
        (
            "update",
            rid(),
            RequestBody::EntityUpdate(EntityUpdateRequest {
                entity_id: graph.ada,
                canonical_name: "ada".into(),
                aliases: vec!["countess".into()],
                attributes_blob: Vec::new(),

                act_as: None,
            }),
        ),
        (
            "rename",
            rid(),
            RequestBody::EntityRename(EntityRenameRequest {
                entity_id: graph.ada,
                new_canonical_name: "ada lovelace".into(),

                act_as: None,
            }),
        ),
        (
            "merge",
            rid(),
            RequestBody::EntityMerge(EntityMergeRequest {
                survivor: graph.ada,
                merged: graph.lovelace,
                confidence: 0.9,
                reason: "the same person".into(),

                act_as: None,
            }),
        ),
        (
            "unmerge",
            rid(),
            RequestBody::EntityUnmerge(EntityUnmergeRequest {
                merged_entity: graph.lovelace,

                act_as: None,
            }),
        ),
        (
            "relation supersede",
            rid(),
            RequestBody::RelationSupersede(RelationSupersedeRequest {
                old_relation_id: graph.knows,
                new_relation: replacement,

                act_as: None,
            }),
        ),
        (
            "relation tombstone",
            rid(),
            RequestBody::RelationTombstone(RelationTombstoneRequest {
                relation_id: graph.met,
                reason: USER_REQUEST,
                reason_message: "never met".into(),

                act_as: None,
            }),
        ),
        (
            "entity tombstone",
            rid(),
            RequestBody::EntityTombstone(EntityTombstoneRequest {
                entity_id: graph.carol,
                reason: "no longer relevant".into(),

                act_as: None,
            }),
        ),
    ]
}

/// Sends every graph edit and checks each answer. Returns the supersede's
/// new relation.
async fn apply_graph_edits(
    client: &mut TcpStream,
    graph: &Graph,
    edits: &[(&'static str, [u8; 16], RequestBody)],
) -> [u8; 16] {
    let mut replacement = None;
    for (operation, key, request) in edits {
        match (
            *operation,
            call_keyed(client, request.clone(), Some(*key)).await,
        ) {
            ("update", (_, ResponseBody::EntityUpdate(answer))) => {
                assert_eq!(answer.entity.entity_id, graph.ada);
                assert!(
                    answer
                        .entity
                        .aliases
                        .iter()
                        .any(|alias| alias == "countess"),
                    "{answer:?}"
                );
            }
            ("rename", (_, ResponseBody::EntityRename(answer))) => {
                assert!(
                    answer
                        .entity
                        .aliases
                        .iter()
                        .any(|alias| alias == "ada lovelace"),
                    "{answer:?}"
                );
            }
            ("merge", (_, ResponseBody::EntityMerge(answer))) => {
                assert_ne!(answer.audit_id, [0; 16]);
                assert_eq!(answer.grace_period_seconds, 7 * 24 * 60 * 60);
            }
            ("unmerge", (_, ResponseBody::EntityUnmerge(answer))) => {
                assert_eq!(answer.restored_entity_id, graph.lovelace);
            }
            ("relation supersede", (_, ResponseBody::RelationSupersede(answer))) => {
                assert_eq!(answer.version, 2, "{answer:?}");
                replacement = Some(answer.new_relation_id);
            }
            ("relation tombstone", (_, ResponseBody::RelationTombstone(answer))) => {
                assert_ne!(answer.tombstoned_at_unix_nanos, 0);
            }
            ("entity tombstone", (_, ResponseBody::EntityTombstone(answer))) => {
                assert_ne!(answer.tombstoned_at_unix_nanos, 0);
            }
            (operation, other) => panic!("{operation} answered {other:?}"),
        }
    }
    replacement.expect("the relation supersede answered")
}

/// Reads every corrected entity and relation back over the wire.
async fn assert_graph_edited(client: &mut TcpStream, graph: &Graph, replacement: [u8; 16]) {
    let ada = entity_view(client, graph.ada).await;
    for alias in ["countess", "ada lovelace"] {
        assert!(ada.aliases.iter().any(|known| known == alias), "{ada:?}");
    }
    let lovelace = entity_view(client, graph.lovelace).await;
    assert_eq!(
        lovelace.entity_id, graph.lovelace,
        "the unmerge restored it"
    );
    assert_eq!(lovelace.merged_into, [0; 16]);
    assert_eq!(entity_view(client, graph.bob).await.flags & TOMBSTONED, 0);
    match entity(client, graph.carol).await {
        (_, ResponseBody::EntityGet(got)) => {
            assert_ne!(got.entity.flags & TOMBSTONED, 0, "{got:?}")
        }
        (_, ResponseBody::Error(error)) => assert!(error.message.contains("entity"), "{error:?}"),
        other => panic!("ENTITY_GET of a tombstoned entity answered {other:?}"),
    }

    let superseded = relation(client, graph.knows).await;
    assert_eq!(superseded.superseded_by, replacement);
    let new = relation(client, replacement).await;
    assert_eq!(new.version, 2);
    assert_eq!(new.supersedes, graph.knows);
    let mut endpoints = [new.from_entity, new.to_entity];
    endpoints.sort();
    let mut named = [graph.ada, graph.bob];
    named.sort();
    assert_eq!(endpoints, named, "a symmetric relation keeps its endpoints");
    assert!(!new.tombstoned);
    assert!(relation(client, graph.met).await.tombstoned);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_graph_correction_commits_one_edit_of_the_space() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await;
    let space = [0xE4u8; 16];
    let mut client = connect(&server, space).await;
    create_space(&mut client).await;
    let graph = seed_graph(&mut client).await;

    let edits = graph_requests(&graph);
    let replacement = apply_graph_edits(&mut client, &graph, &edits).await;
    assert_graph_edited(&mut client, &graph, replacement).await;

    // A repeat answers from the receipt and appends nothing; an update or
    // rename answers the entity as it reads now.
    let (_, merge_key, merge) = &edits[2];
    let (_, first) = call_keyed(&mut client, merge.clone(), Some(*merge_key)).await;
    assert!(matches!(first, ResponseBody::EntityMerge(_)), "{first:?}");
    let (_, update_key, update) = &edits[0];
    assert!(matches!(
        call_keyed(&mut client, update.clone(), Some(*update_key)).await,
        (_, ResponseBody::EntityUpdate(answer)) if answer.entity.entity_id == graph.ada
    ));

    // The same request id with other content is a conflict.
    let (_, tombstone_key, tombstone) = &edits[6];
    let RequestBody::EntityTombstone(mut other) = tombstone.clone() else {
        unreachable!()
    };
    other.reason = "another reason".into();
    let conflict = error_of(
        call_keyed(
            &mut client,
            RequestBody::EntityTombstone(other),
            Some(*tombstone_key),
        )
        .await,
    );
    assert!(
        conflict.message.contains("different params"),
        "{conflict:?}"
    );

    // Refused edits append nothing: an entity of no row, a merge into
    // itself, a supersede naming another relation type.
    let missing = error_of(
        call(
            &mut client,
            RequestBody::EntityTombstone(EntityTombstoneRequest {
                entity_id: rid(),
                reason: String::new(),

                act_as: None,
            }),
        )
        .await,
    );
    assert!(missing.message.contains("entity"), "{missing:?}");
    let RequestBody::EntityMerge(mut itself) = merge.clone() else {
        unreachable!()
    };
    itself.merged = itself.survivor;
    let itself = error_of(call(&mut client, RequestBody::EntityMerge(itself)).await);
    assert!(itself.message.contains("itself"), "{itself:?}");
    let mut retyped = relation_body(graph.ada, graph.bob, graph.memory);
    retyped.relation_type = "test:managed_by".into();
    let retyped = error_of(
        call(
            &mut client,
            RequestBody::RelationSupersede(RelationSupersedeRequest {
                old_relation_id: replacement,
                new_relation: retyped,

                act_as: None,
            }),
        )
        .await,
    );
    assert!(retyped.message.contains("relation_type"), "{retyped:?}");

    drop(client);
    server.stop().await;
    assert_eq!(
        edit_records(data_dir.path()),
        edits
            .iter()
            .map(|(_, key, _)| brain_core::RequestId::from(*key))
            .collect::<Vec<_>>(),
        "one record per edit; repeats, the conflict and refusals append nothing"
    );
    for spelling in [&b"countess"[..], &b"ada lovelace"[..]] {
        assert!(
            !edit_payloads(data_dir.path()).iter().any(|payload| payload
                .windows(spelling.len())
                .any(|window| window == spelling)),
            "the WAL holds no spelling in the clear"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn graph_edits_replay_into_a_generation_that_lost_them() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let space = [0xE5u8; 16];
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = connect(&server, space).await;
    create_space(&mut client).await;
    let graph = seed_graph(&mut client).await;
    drop(client);
    server.stop().await;

    let records = generation_records(data_dir.path(), space);
    let before_edits = data_dir.path().join("records-before-edits.redb");
    std::fs::copy(&records, &before_edits).expect("snapshot the generation before the edits");

    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = connect(&server, space).await;
    let edits = graph_requests(&graph);
    let replacement = apply_graph_edits(&mut client, &graph, &edits).await;
    drop(client);
    server.stop().await;

    // The generation loses every committed edit; only the WAL holds them,
    // the spellings sealed.
    std::fs::copy(&before_edits, &records).expect("restore the pre-edit generation");
    for _ in 0..2 {
        let server = start_with_real_keystore(data_dir.path()).await;
        let mut client = connect(&server, space).await;
        assert_graph_edited(&mut client, &graph, replacement).await;
        // A repeat after replay answers from the replayed receipt.
        let (_, supersede_key, supersede) = &edits[4];
        assert!(matches!(
            call_keyed(&mut client, supersede.clone(), Some(*supersede_key)).await,
            (_, ResponseBody::RelationSupersede(answer)) if answer.new_relation_id == replacement
        ));
        drop(client);
        server.stop().await;
    }
    assert_eq!(
        edit_records(data_dir.path()).len(),
        edits.len(),
        "replay and repeats append nothing"
    );
}

/// A SUBSCRIBE stream of `space` under a key of the space.
async fn subscribe(server: &support_harness::Server, space: [u8; 16]) -> TcpStream {
    let mut stream = connect(server, space).await;
    let request = brain_protocol::envelope::request::SubscribeRequest {
        filter: brain_protocol::envelope::request::SubscriptionFilter {
            session_filter: None,
            kinds: None,
            similar_to: None,
            spaces: Some(vec![space]),
            memory_ids: None,
        },
        include_history: false,
        from_cursor: None,
        max_inflight: 1000,
        act_as: None,
    };
    send_frame(
        &mut stream,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            1,
            crate::support_harness::operation_payload(&RequestBody::Subscribe(request), None),
        ),
    )
    .await;
    let opening = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        read_one_frame(&mut stream),
    )
    .await
    .expect("subscription opener");
    assert!(
        crate::support_harness::is_subscription_opener(&opening),
        "{opening:?}"
    );
    stream
}

/// The graph events `stream` delivers until none arrives for a second.
async fn graph_events(stream: &mut TcpStream) -> Vec<brain_protocol::GraphEventPayload> {
    let mut events = Vec::new();
    loop {
        let Ok(frame) =
            tokio::time::timeout(std::time::Duration::from_secs(1), read_one_frame(stream)).await
        else {
            return events;
        };
        let opcode = frame.header.opcode_u16();
        assert_ne!(
            opcode,
            Opcode::Error.as_u16(),
            "the subscription answered an error"
        );
        if opcode != Opcode::SubscribeEvent.as_u16() {
            continue;
        }
        let Ok(ResponseBody::SubscribeEvent(event)) =
            ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload)
        else {
            panic!("undecodable subscription event");
        };
        if let Some(payload) = event.graph_payload {
            assert_eq!(event.lsn, 0, "an edit's event carries no WAL position");
            events.push(payload);
        }
    }
}

/// Every applied claim, entity and relation edit publishes the namespace
/// path's event on its space's subscriptions, in commit order; a repeat
/// publishes nothing, and a sibling space's subscriber sees only its own
/// space's edits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn applied_edits_publish_their_events_on_their_space_only() {
    use brain_protocol::{
        EntityMergedEvent, EntityRenamedEvent, EntityTombstonedEvent, EntityUnmergedEvent,
        GraphEventPayload as Event, RelationSupersededEvent, RelationTombstonedEvent,
        StatementSupersededEvent, StatementTombstonedEvent,
    };
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let server = start_with_real_keystore(data_dir.path()).await;
    let space = [0xE5u8; 16];
    let sibling = [0xE6u8; 16];
    let mut client = connect(&server, space).await;
    create_space(&mut client).await;
    let mut other = connect_other(&server, space).await;
    let mut neighbour = connect(&server, sibling).await;
    create_space(&mut neighbour).await;
    let graph = seed_graph(&mut client).await;
    let claims = seed_claims(&mut client, &mut other).await;
    let stranger_entity = create_entity(&mut neighbour, "dora").await;
    let mut watcher = subscribe(&server, space).await;
    let mut stranger = subscribe(&server, sibling).await;

    let person = person_type(&mut client).await;
    let edits = graph_requests(&graph);
    let replacement = apply_graph_edits(&mut client, &graph, &edits).await;
    let claim_edits = edit_requests(&claims);
    let superseding = apply_edits(&mut client, &claim_edits).await;
    let (_, merge_key, merge) = &edits[2];
    assert!(matches!(
        call_keyed(&mut client, merge.clone(), Some(*merge_key)).await,
        (_, ResponseBody::EntityMerge(_))
    ));
    let (_, tombstoned) = call(
        &mut neighbour,
        RequestBody::EntityTombstone(EntityTombstoneRequest {
            entity_id: stranger_entity,
            reason: "moved away".into(),

            act_as: None,
        }),
    )
    .await;
    assert!(
        matches!(tombstoned, ResponseBody::EntityTombstone(_)),
        "{tombstoned:?}"
    );

    let events = graph_events(&mut watcher).await;
    assert_eq!(events.len(), 11, "{events:#?}");
    match &events[0] {
        Event::EntityUpdated(event) => {
            assert_eq!(event.entity_id, graph.ada);
            assert_eq!(event.entity_type_id, person);
            assert_eq!(event.canonical_name.as_deref(), Some("ada"));
        }
        other => panic!("the update published {other:?}"),
    }
    assert_eq!(
        events[1],
        Event::EntityRenamed(EntityRenamedEvent {
            entity_id: graph.ada,
            old_canonical_name: Some("ada".into()),
            new_canonical_name: Some("ada".into()),
            old_moved_to_alias: true,
        }),
        "both names are the names a read renders"
    );
    let Event::EntityMerged(merged) = &events[2] else {
        panic!("the merge published {:?}", events[2]);
    };
    assert_ne!(merged.audit_id, [0; 16]);
    assert_eq!(
        events[2],
        Event::EntityMerged(EntityMergedEvent {
            survivor: graph.ada,
            merged: graph.lovelace,
            confidence: 0.9,
            ..*merged
        })
    );
    assert_eq!(
        events[3],
        Event::EntityUnmerged(EntityUnmergedEvent {
            restored_entity_id: graph.lovelace,
            from_survivor: graph.ada,
            audit_id: [0; 16],
        })
    );
    assert_eq!(
        events[4],
        Event::RelationSuperseded(RelationSupersededEvent {
            old_relation_id: graph.knows,
            new_relation_id: replacement,
        })
    );
    assert_eq!(
        events[5],
        Event::RelationTombstoned(RelationTombstonedEvent {
            relation_id: graph.met,
            reason: "never met".into(),
        })
    );
    assert_eq!(
        events[6],
        Event::EntityTombstoned(EntityTombstonedEvent {
            entity_id: graph.carol,
            reason: "no longer relevant".into(),
        })
    );
    let Event::StatementSuperseded(StatementSupersededEvent {
        old_statement_id,
        new_statement_id,
        ..
    }) = &events[7]
    else {
        panic!("the claim supersede published {:?}", events[7]);
    };
    assert_eq!(
        (*old_statement_id, *new_statement_id),
        (claims.superseded, superseding)
    );
    let tombstones: Vec<_> = events[8..]
        .iter()
        .map(|event| match event {
            Event::StatementTombstoned(StatementTombstonedEvent {
                statement_id,
                reason,
            }) => (*statement_id, reason.split(':').next().unwrap_or_default()),
            other => panic!("a claim withdrawal published {other:?}"),
        })
        .collect();
    assert_eq!(
        tombstones,
        vec![
            (claims.tombstoned, "no longer true"),
            (claims.retracted, "retract"),
            (claims.voided, "void"),
        ],
        "a tombstone, a retract and a void; a re-tier and a conflict resolution publish nothing"
    );

    assert_eq!(
        graph_events(&mut stranger).await,
        vec![Event::EntityTombstoned(EntityTombstonedEvent {
            entity_id: stranger_entity,
            reason: "moved away".into(),
        })],
        "the sibling space's subscriber sees only its own space's edit"
    );

    drop((client, other, neighbour, watcher, stranger));
    server.stop().await;
}
