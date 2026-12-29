//! STATEMENT_CREATE on an exact space writes a generation claim through the WAL.

#![cfg(target_os = "linux")]

use brain_metadata::tables::statement::OpenStatementRows;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::error::ErrorResponse;
use brain_protocol::envelope::request::{
    EncodeRequest, RequestBody, SpaceCreateRequest, TxnAbortRequest, TxnBeginRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::ErrorCodeWire;
use brain_protocol::{
    EvidenceRefWire, Frame, StatementCreateRequest, StatementKindWire, StatementObjectWire,
    StatementValueWire,
};
use redb::{ReadableTable, ReadableTableMetadata};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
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
    let (frame, rest) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    debug_assert!(rest.is_empty());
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
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

/// Handshake presenting `token` (a key minted for a specific space), so each
/// test connection is a distinct, controllable space. Identity is the key.
async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "isolation-tester".into(),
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

/// Create the exact generation bound to this authenticated key.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    let request = SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::SpaceCreate(request)).await;
    match body {
        ResponseBody::SpaceCreate(response) if opcode == Opcode::SpaceCreateResp.as_u16() => {
            assert!(
                response.created,
                "fresh SPACE_CREATE must publish its generation"
            );
        }
        other => panic!("SPACE_CREATE failed: opcode={opcode} body={other:?}"),
    }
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

fn generation_records(
    data_dir: &std::path::Path,
    space: [u8; 16],
) -> (brain_storage::SpaceIdentity, std::path::PathBuf) {
    let namespace_paths = test_namespace_paths(data_dir);
    let control = brain_metadata::MetadataDb::open(namespace_paths.metadata_db())
        .expect("open namespace placement store");
    let placements = brain_metadata::SpacePlacements::new(
        control.db(),
        namespace_paths.uuid(),
        std::num::NonZeroU64::MIN,
    )
    .expect("open space placements");
    let placement = placements
        .lookup(brain_core::SpaceId::from(space))
        .expect("read exact placement")
        .expect("SPACE_CREATE published placement");
    assert!(matches!(
        placement.state(),
        brain_metadata::PlacementState::Active(_)
    ));
    let identity = placement.intent().identity();
    let paths =
        brain_storage::SpaceGenerationPaths::new(&data_dir.join("0"), &namespace_paths, identity)
            .expect("derive exact generation paths");
    let records = paths.records();
    assert!(records.is_file(), "exact records file exists: {records:?}");
    (identity, records)
}

fn test_namespace_paths(data_dir: &std::path::Path) -> brain_storage::NamespacePaths {
    let shard_root = data_dir.join("0");
    let shard_db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
        .expect("reopen shard namespace registry");
    let namespace = {
        let rtxn = shard_db.read_txn().expect("read namespace registry");
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, "test")
            .expect("lookup test namespace")
            .expect("test namespace exists")
    };
    drop(shard_db);

    let namespace_entry = brain_storage::load_catalog(&shard_root)
        .expect("load namespace catalog")
        .into_iter()
        .find(|entry| entry.id == namespace.raw())
        .expect("test namespace has a durable address");
    brain_storage::NamespacePaths::at(&shard_root, namespace_entry.uuid)
}

async fn encode(client: &mut TcpStream, stream_id: u32, text: &str) -> u128 {
    let request = RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    });
    let (opcode, body) = round_trip(client, stream_id, request).await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("encode failed: opcode={opcode} body={other:?}"),
    }
}
/// The first entity type declared in the fixture space.
const PERSON: u32 = 1;

/// Creates the claim subject in the connection's space and returns its id.
async fn create_subject(client: &mut TcpStream, stream_id: u32) -> [u8; 16] {
    create_named_subject(client, stream_id, "priya").await
}

/// Creates a Person named `name` in the connection's space and returns its id.
async fn create_named_subject(client: &mut TcpStream, stream_id: u32, name: &str) -> [u8; 16] {
    let request = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
        entity_type_id: PERSON,
        canonical_name: name.into(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        act_as: None,
    });
    match round_trip(client, stream_id, request).await {
        (opcode, ResponseBody::EntityCreate(created))
            if opcode == Opcode::EntityCreateResp.as_u16() =>
        {
            created.entity_id
        }
        (opcode, body) => panic!("ENTITY_CREATE failed: opcode={opcode} body={body:?}"),
    }
}

fn claim_request(
    subject: [u8; 16],
    evidence: u128,
    key: [u8; 16],
) -> ([u8; 16], StatementCreateRequest) {
    (
        key,
        StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject,
            predicate: "test:likes".into(),
            object: StatementObjectWire::Value(StatementValueWire::Text("tea".into())),
            confidence: 0.8,
            evidence: EvidenceRefWire::Inline(vec![
                brain_core::MemoryId::from_raw(evidence).to_be_bytes()
            ]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: None,
        },
    )
}

async fn create_claim(
    client: &mut TcpStream,
    stream_id: u32,
    (key, request): ([u8; 16], StatementCreateRequest),
) -> (u16, ResponseBody) {
    round_trip_keyed(
        client,
        stream_id,
        RequestBody::StatementCreate(request),
        Some(key),
    )
    .await
}

fn error_of(response: (u16, ResponseBody)) -> ErrorResponse {
    let (opcode, body) = response;
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("expected an error, got {body:?}");
    };
    error
}

fn claim_records(shard: &std::path::Path) -> Vec<brain_storage::wal::payload::SpaceClaimPayload> {
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open WAL")
        .map(|record| record.expect("decode WAL record"))
        .filter(|record| record.kind == brain_storage::wal::WalRecordKind::SpaceClaim)
        .map(|record| {
            brain_storage::wal::payload::SpaceClaimPayload::decode(&record.payload)
                .expect("decode claim payload")
        })
        .collect()
}

fn claim_rows(records_path: &std::path::Path) -> Vec<[u8; 16]> {
    let db = brain_metadata::MetadataDb::open(records_path).expect("open exact records store");
    let txn = db.read_txn().expect("begin exact records read");
    let table = txn.open_statement_rows().expect("open statements table");
    assert_eq!(
        txn.open_table(brain_metadata::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE)
            .expect("open evidence index")
            .len()
            .expect("count evidence index"),
        table.len().expect("count statements"),
        "one evidence entry per single-evidence claim"
    );
    table
        .iter()
        .expect("iterate statements")
        .map(|row| row.expect("read statement row").0.value())
        .collect()
}

struct Fixture {
    data_dir: tempfile::TempDir,
    server: support_harness::Server,
}

impl Fixture {
    async fn start() -> Self {
        let data_dir = tempfile::tempdir().expect("isolated data directory");
        seed_test_namespace(data_dir.path());
        let server = start_with_real_keystore(data_dir.path()).await;
        Self { data_dir, server }
    }

    async fn client(&self, space: [u8; 16], create: bool) -> TcpStream {
        let mut client = TcpStream::connect(self.server.data_plane_addr)
            .await
            .expect("connect");
        handshake_as(
            &mut client,
            &self
                .server
                .mint("test", space, brain_metadata::api_keys::bits::FULL),
        )
        .await;
        if create {
            create_space(&mut client, 1).await;
            let (_, upload) = round_trip(
                &mut client,
                99,
                RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
                    schema_document: "namespace test\ndefine entity_type Person {}\ndefine predicate likes { kind: Fact object: Value<text> }".into(),
                    dry_run: false,
                    act_as: None,
                    scope: brain_protocol::SchemaScope::Space,
                }),
            ).await;
            assert!(
                matches!(&upload, ResponseBody::SchemaUpload(result) if result.validation_errors.is_empty()),
                "{upload:?}"
            );
        }
        client
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_write_over_native_statement_create() {
    let fixture = Fixture::start().await;
    let space = [0xAAu8; 16];
    let mut client = fixture.client(space, true).await;
    let memory = encode(&mut client, 3, "the user drinks tea every morning").await;
    let subject = create_subject(&mut client, 101).await;
    let request_id = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, body) =
        create_claim(&mut client, 5, claim_request(subject, memory, request_id)).await;
    let ResponseBody::StatementCreate(created) = body else {
        panic!("claim write failed: opcode={opcode} body={body:?}");
    };
    assert_eq!(opcode, Opcode::StatementCreateResp.as_u16());
    assert_ne!(created.statement_id, [0; 16]);
    assert_eq!(created.chain_root, created.statement_id);
    assert_eq!(created.auto_superseded, [0; 16]);

    let repeat =
        error_of(create_claim(&mut client, 7, claim_request(subject, memory, request_id)).await);
    assert_eq!(repeat.code, ErrorCodeWire::IdempotencyConflict);

    let mut different = claim_request(subject, memory, request_id);
    different.1.confidence = 0.5;
    let conflict = error_of(create_claim(&mut client, 9, different).await);
    assert_eq!(
        conflict.category,
        brain_protocol::shared::enums::ErrorCategoryWire::Conflict,
        "{conflict:?}"
    );

    drop(client);
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;
    let (_, records) = generation_records(data_dir.path(), space);
    assert_eq!(claim_rows(&records), vec![created.statement_id]);
    let wal = claim_records(&data_dir.path().join("0"));
    assert_eq!(wal.len(), 1, "the repeat and the conflict wrote no record");
    assert_eq!(
        wal[0].claim().statement_id().to_bytes(),
        created.statement_id
    );
}

/// A claim on a tombstoned subject is refused as a missing entity and one on
/// a merged subject as a merge conflict; neither writes a record, and the
/// survivor still takes claims.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_write_refuses_tombstoned_and_merged_subjects() {
    let fixture = Fixture::start().await;
    let space = [0xAAu8; 16];
    let mut client = fixture.client(space, true).await;
    let memory = encode(&mut client, 3, "the user drinks tea every morning").await;
    let survivor = create_named_subject(&mut client, 5, "priya").await;
    let merged = create_named_subject(&mut client, 7, "priya sharma").await;
    let retired = create_named_subject(&mut client, 9, "omar").await;
    let merge = RequestBody::EntityMerge(brain_protocol::EntityMergeRequest {
        survivor,
        merged,
        confidence: 0.9,
        reason: "the same person".into(),
        act_as: None,
    });
    match round_trip(&mut client, 11, merge).await {
        (_, ResponseBody::EntityMerge(_)) => {}
        other => panic!("ENTITY_MERGE failed: {other:?}"),
    }
    let tombstone = RequestBody::EntityTombstone(brain_protocol::EntityTombstoneRequest {
        entity_id: retired,
        reason: "no longer relevant".into(),
        act_as: None,
    });
    match round_trip(&mut client, 13, tombstone).await {
        (_, ResponseBody::EntityTombstone(_)) => {}
        other => panic!("ENTITY_TOMBSTONE failed: {other:?}"),
    }

    let request = |subject| claim_request(subject, memory, *uuid::Uuid::now_v7().as_bytes());
    let gone = error_of(create_claim(&mut client, 15, request(retired)).await);
    assert_eq!(gone.code, ErrorCodeWire::EntityNotFound, "{gone:?}");
    let moved = error_of(create_claim(&mut client, 17, request(merged)).await);
    assert_eq!(moved.code, ErrorCodeWire::EntityMergeConflict, "{moved:?}");
    let stored = created(create_claim(&mut client, 19, request(survivor)).await);

    drop(client);
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;
    let wal = claim_records(&data_dir.path().join("0"));
    assert_eq!(wal.len(), 1, "only the survivor's claim wrote a record");
    assert_eq!(wal[0].claim().statement_id().to_bytes(), stored);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_write_ignores_open_transaction() {
    let fixture = Fixture::start().await;
    let space = [0xACu8; 16];
    let mut client = fixture.client(space, true).await;
    let memory = encode(&mut client, 3, "the user drinks tea every morning").await;
    let subject = create_subject(&mut client, 101).await;
    let txn_id = [0xD1; 16];
    let (opcode, body) = round_trip(
        &mut client,
        5,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16(), "{body:?}");
    let request = claim_request(subject, memory, *uuid::Uuid::now_v7().as_bytes());
    let (opcode, body) = create_claim(&mut client, 7, request).await;
    let ResponseBody::StatementCreate(created) = body else {
        panic!("claim write failed: opcode={opcode} body={body:?}");
    };
    let (opcode, body) = round_trip(
        &mut client,
        9,
        RequestBody::TxnAbort(TxnAbortRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnAbortResp.as_u16(), "{body:?}");

    drop(client);
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;
    let (_, records) = generation_records(data_dir.path(), space);
    assert_eq!(
        claim_rows(&records),
        vec![created.statement_id],
        "a claim is never a member of the open transaction"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_write_refuses_foreign_evidence() {
    let fixture = Fixture::start().await;
    let (space_a, space_b) = ([0xAAu8; 16], [0xBBu8; 16]);
    let mut a = fixture.client(space_a, true).await;
    let mut b = fixture.client(space_b, true).await;
    let foreign = encode(&mut b, 3, "space B private memory").await;
    let subject = create_subject(&mut a, 101).await;
    let refused = error_of(
        create_claim(
            &mut a,
            3,
            claim_request(subject, foreign, *uuid::Uuid::now_v7().as_bytes()),
        )
        .await,
    );
    assert_eq!(refused.code, ErrorCodeWire::InvalidArgument, "{refused:?}");
    assert_eq!(
        refused.category,
        brain_protocol::shared::enums::ErrorCategoryWire::Validation,
        "{refused:?}"
    );
    let details = refused
        .details
        .as_ref()
        .expect("the refusal names its field");
    assert_eq!(details.field.as_deref(), Some("evidence"), "{refused:?}");
    assert_eq!(
        details.actual.as_deref(),
        Some(foreign.to_string().as_str())
    );
    assert_eq!(
        refused.message,
        format!(
            "invalid request: evidence memory not found: memory {foreign} is not active in this space"
        )
    );

    drop((a, b));
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;
    let (_, records) = generation_records(data_dir.path(), space_a);
    assert!(claim_rows(&records).is_empty());
    assert!(
        claim_records(&data_dir.path().join("0")).is_empty(),
        "a refused claim never reaches the WAL"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_write_refuses_missing_space() {
    let fixture = Fixture::start().await;
    let mut client = fixture.client([0xCCu8; 16], false).await;
    let claim = error_of(
        create_claim(
            &mut client,
            3,
            claim_request([0x31; 16], 1, *uuid::Uuid::now_v7().as_bytes()),
        )
        .await,
    );
    let encode = error_of(
        round_trip(
            &mut client,
            5,
            RequestBody::Encode(EncodeRequest {
                text: "no space".into(),
                session_id: 0,
                txn_id: None,
                source_context: None,
                act_as: None,
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            }),
        )
        .await,
    );
    assert_eq!(claim.code, encode.code, "{claim:?} vs {encode:?}");

    drop(client);
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;
    assert!(claim_records(&data_dir.path().join("0")).is_empty());
}

/// The user id every harness key carries.
const HARNESS_USER: [u8; 16] = [0x11; 16];

fn stored_claim(records_path: &std::path::Path, id: [u8; 16]) -> brain_core::Statement {
    let db = brain_metadata::MetadataDb::open(records_path).expect("open exact records store");
    let txn = db.read_txn().expect("begin exact records read");
    brain_metadata::statement::statement_get(&txn, brain_core::StatementId::from(id))
        .expect("read claim row")
        .expect("claim row exists")
}

fn created(response: (u16, ResponseBody)) -> [u8; 16] {
    match response {
        (opcode, ResponseBody::StatementCreate(created))
            if opcode == Opcode::StatementCreateResp.as_u16() =>
        {
            created.statement_id
        }
        (opcode, body) => panic!("claim write failed: opcode={opcode} body={body:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_write_refuses_a_value_over_the_statement_cap() {
    let fixture = Fixture::start().await;
    let space = [0xADu8; 16];
    let mut client = fixture.client(space, true).await;
    let memory = encode(&mut client, 3, "the user drinks tea every morning").await;
    let subject = create_subject(&mut client, 101).await;
    let cap = brain_ops::handlers::limits::STATEMENT_VALUE_MAX_BYTES;
    let with_value = |value: StatementValueWire| {
        let mut request = claim_request(subject, memory, *uuid::Uuid::now_v7().as_bytes());
        request.1.object = StatementObjectWire::Value(value);
        request
    };
    let mut stream = 5;
    for (field, over) in [
        (
            "statement text value",
            StatementValueWire::Text("x".repeat(cap + 1)),
        ),
        (
            "statement blob value",
            StatementValueWire::Blob(vec![7; cap + 1]),
        ),
    ] {
        let refused = error_of(create_claim(&mut client, stream, with_value(over)).await);
        stream += 2;
        assert_eq!(
            refused.category,
            brain_protocol::shared::enums::ErrorCategoryWire::Validation,
            "{refused:?}"
        );
        assert!(
            refused.message.contains(field)
                || refused
                    .details
                    .as_ref()
                    .and_then(|details| details.field.as_deref())
                    == Some(field),
            "the refusal names {field}: {refused:?}"
        );
    }
    let mut stored = Vec::new();
    for at_cap in [
        StatementValueWire::Text("x".repeat(cap)),
        StatementValueWire::Blob(vec![7; cap]),
    ] {
        stored.push(created(
            create_claim(&mut client, stream, with_value(at_cap)).await,
        ));
        stream += 2;
    }

    drop(client);
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;
    let (_, records) = generation_records(data_dir.path(), space);
    let mut rows = claim_rows(&records);
    rows.sort_unstable();
    stored.sort_unstable();
    assert_eq!(rows, stored, "only the values at the cap are stored");
    assert_eq!(
        claim_records(&data_dir.path().join("0")).len(),
        2,
        "a refused value never reaches the WAL"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_write_keeps_the_requested_schema_version() {
    let fixture = Fixture::start().await;
    let space = [0xAEu8; 16];
    let mut client = fixture.client(space, true).await;
    let memory = encode(&mut client, 3, "the user drinks tea every morning").await;
    let subject = create_subject(&mut client, 101).await;
    let mut request = claim_request(subject, memory, *uuid::Uuid::now_v7().as_bytes());
    request.1.schema_version = 5;
    let versioned = created(create_claim(&mut client, 5, request).await);
    let mut request = claim_request(subject, memory, *uuid::Uuid::now_v7().as_bytes());
    request.1.object = StatementObjectWire::Value(StatementValueWire::Text("coffee".into()));
    let defaulted = created(create_claim(&mut client, 7, request).await);
    drop(client);
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;
    let (_, records) = generation_records(data_dir.path(), space);
    assert_eq!(stored_claim(&records, versioned).schema_version, 5);
    assert_eq!(stored_claim(&records, defaulted).schema_version, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_write_stores_the_authenticated_writer() {
    let fixture = Fixture::start().await;
    let space = [0xAFu8; 16];
    let mut first = fixture.client(space, true).await;
    let memory = encode(&mut first, 3, "the user drinks tea every morning").await;
    let subject = create_subject(&mut first, 101).await;
    let request_id = *uuid::Uuid::now_v7().as_bytes();
    let id = created(create_claim(&mut first, 5, claim_request(subject, memory, request_id)).await);

    let other_user = [0x22; 16];
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos() as u64;
    let other_key = fixture
        .server
        .auth_store
        .mint(
            [0; 16],
            other_user,
            "test".into(),
            space,
            brain_metadata::api_keys::bits::FULL,
            Vec::new(),
            now,
        )
        .expect("mint a second credential")
        .secret_bytes
        .to_vec();
    let mut second = TcpStream::connect(fixture.server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(&mut second, &other_key).await;
    let conflict =
        error_of(create_claim(&mut second, 3, claim_request(subject, memory, request_id)).await);
    assert_eq!(
        conflict.category,
        brain_protocol::shared::enums::ErrorCategoryWire::Conflict,
        "a request id reused by another credential is a conflict: {conflict:?}"
    );
    let mut request = claim_request(subject, memory, *uuid::Uuid::now_v7().as_bytes());
    request.1.object = StatementObjectWire::Value(StatementValueWire::Text("coffee".into()));
    let other_id = created(create_claim(&mut second, 5, request).await);

    drop((first, second));
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;
    let (_, records) = generation_records(data_dir.path(), space);
    let caller = |user: [u8; 16]| {
        brain_ops::RequestCaller::from_scope(
            brain_core::SpaceId::from(space),
            [0; 16],
            user,
            "test".into(),
            brain_metadata::api_keys::bits::FULL,
        )
    };
    for (row, user) in [(id, HARNESS_USER), (other_id, other_user)] {
        let stored = stored_claim(&records, row);
        let writer = caller(user).writer_channel();
        assert_eq!(stored.tier, brain_core::TrustTier::Asserted);
        assert_eq!(stored.writer, writer);
        assert_eq!(
            stored.asserted_by,
            Some(brain_core::SubjectId::from_bytes(user))
        );
        let brain_core::EvidenceRef::Inline(entries) = &stored.evidence else {
            panic!("a single-evidence claim keeps its evidence inline");
        };
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].source_group, writer.source_group());
    }
    assert_ne!(
        stored_claim(&records, id).writer,
        stored_claim(&records, other_id).writer,
        "two credentials are two writers"
    );
    assert_eq!(
        claim_records(&data_dir.path().join("0")).len(),
        2,
        "the conflicting repeat wrote no record"
    );
}

fn get_claim(id: [u8; 16]) -> RequestBody {
    RequestBody::StatementGet(brain_protocol::StatementGetRequest {
        statement_id: id,
        follow_supersession: false,
        act_as: None,
    })
}

fn claim_history(anchor: [u8; 16]) -> RequestBody {
    RequestBody::StatementHistory(brain_protocol::StatementHistoryRequest {
        anchor_id: anchor,
        include_tombstoned: false,
        limit: 10,
        cursor: Vec::new(),
        act_as: None,
    })
}

fn list_claims(subject: [u8; 16], predicate: &str) -> RequestBody {
    RequestBody::StatementList(brain_protocol::StatementListRequest {
        subject,
        predicate: predicate.into(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: false,
        include_tombstoned: false,
        limit: 10,
        cursor: Vec::new(),
        act_as: None,
    })
}

async fn listed(client: &mut TcpStream, stream_id: u32, request: RequestBody) -> Vec<[u8; 16]> {
    match round_trip(client, stream_id, request).await {
        (opcode, ResponseBody::StatementList(page))
            if opcode == Opcode::StatementListResp.as_u16() =>
        {
            page.items.iter().map(|item| item.statement_id).collect()
        }
        (opcode, body) => panic!("STATEMENT_LIST failed: opcode={opcode} body={body:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_reads_serve_the_exact_generation() {
    let fixture = Fixture::start().await;
    let (space, sibling) = ([0xB1u8; 16], [0xB2u8; 16]);
    let mut client = fixture.client(space, true).await;
    let memory = encode(&mut client, 3, "the user drinks tea every morning").await;
    let subject = create_subject(&mut client, 101).await;
    let mut request = claim_request(subject, memory, *uuid::Uuid::now_v7().as_bytes());
    request.1.schema_version = 5;
    request.1.session_id = 9;
    let id = created(create_claim(&mut client, 5, request).await);

    let (opcode, body) = round_trip(&mut client, 7, get_claim(id)).await;
    let ResponseBody::StatementGet(got) = body else {
        panic!("STATEMENT_GET failed: opcode={opcode} body={body:?}");
    };
    assert_eq!(opcode, Opcode::StatementGetResp.as_u16());
    assert!(!got.returned_via_supersession);
    let view = got.statement;
    assert_eq!(view.statement_id, id);
    assert_eq!(view.schema_version, 5, "schema_version round-trips");
    assert_eq!(view.subject, subject);
    assert_eq!(view.predicate, "test:likes");
    assert_eq!(
        view.object,
        StatementObjectWire::Value(StatementValueWire::Text("tea".into()))
    );
    assert_eq!(view.chain_root, id);

    assert_eq!(
        listed(&mut client, 9, list_claims(subject, "")).await,
        vec![id]
    );
    assert_eq!(
        listed(&mut client, 11, list_claims([0; 16], "test:likes")).await,
        vec![id]
    );
    assert_eq!(
        listed(&mut client, 13, list_claims(subject, "test:likes")).await,
        vec![id],
        "the (subject, predicate) cell lists the claim"
    );
    assert!(listed(&mut client, 15, list_claims([0x32; 16], ""))
        .await
        .is_empty());

    let (opcode, body) = round_trip(&mut client, 17, claim_history(id)).await;
    let ResponseBody::StatementHistory(history) = body else {
        panic!("STATEMENT_HISTORY failed: opcode={opcode} body={body:?}");
    };
    assert_eq!(history.chain_root, id);
    assert_eq!(history.total_versions, 1);
    assert_eq!(
        history
            .items
            .iter()
            .map(|item| item.statement_id)
            .collect::<Vec<_>>(),
        vec![id]
    );

    let mut other = fixture.client(sibling, true).await;
    let missing = error_of(round_trip(&mut other, 3, get_claim(id)).await);
    assert_eq!(
        missing.category,
        brain_protocol::shared::enums::ErrorCategoryWire::NotFound,
        "{missing:?}"
    );
    let missing = error_of(round_trip(&mut other, 5, claim_history(id)).await);
    assert_eq!(
        missing.category,
        brain_protocol::shared::enums::ErrorCategoryWire::NotFound,
        "{missing:?}"
    );
    assert!(listed(&mut other, 7, list_claims(subject, ""))
        .await
        .is_empty());
    assert!(listed(&mut other, 9, list_claims([0; 16], "test:likes"))
        .await
        .is_empty());
    assert!(listed(&mut other, 11, list_claims(subject, "test:likes"))
        .await
        .is_empty());

    drop((client, other));
    fixture.server.stop().await;
}
