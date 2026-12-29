//! A WAL holding a SpaceClaim record replays into its generation exactly once.

#![cfg(target_os = "linux")]

use brain_metadata::tables::statement::OpenStatementRows;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EvidenceRefWire, Frame, SchemaScope, StatementCreateRequest, StatementKindWire,
    StatementObjectWire, StatementValueWire,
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
    let (_, declared) = round_trip(
        client,
        stream_id,
        support_harness::fixture_vocabulary_upload("test", SchemaScope::Space, None),
    )
    .await;
    support_harness::assert_vocabulary_declared(&declared);
    let (_, declared) =
        round_trip(
            client,
            stream_id,
            RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
                schema_document:
                    "namespace test\ndefine predicate likes { kind: Fact object: Value<text> }\n"
                        .into(),
                dry_run: false,
                act_as: None,
                scope: SchemaScope::Space,
            }),
        )
        .await;
    support_harness::assert_vocabulary_declared(&declared);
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
/// `Person`'s entity-type id: the first type of the fixture vocabulary the
/// test's only space declares on a fresh store.
const PERSON: u32 = 1;

/// Creates the claim subject in the connection's space and returns its id.
async fn create_subject(client: &mut TcpStream, stream_id: u32) -> [u8; 16] {
    let request = RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
        entity_type_id: PERSON,
        canonical_name: "priya".into(),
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

fn claim_request(subject: [u8; 16], evidence: u128) -> StatementCreateRequest {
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
    }
}

async fn create_claim(
    client: &mut TcpStream,
    stream_id: u32,
    request: StatementCreateRequest,
    key: [u8; 16],
) -> (u16, ResponseBody) {
    round_trip_keyed(
        client,
        stream_id,
        RequestBody::StatementCreate(request),
        Some(key),
    )
    .await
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
        }
        client
    }
}

/// Restart over the same data directory with a fresh authenticator.
async fn restart(data_dir: &std::path::Path) -> support_harness::Server {
    start_with_real_keystore(data_dir).await
}

fn receipt_of(
    records_path: &std::path::Path,
    identity: brain_storage::SpaceIdentity,
    namespace: brain_core::NamespaceId,
    request_id: [u8; 16],
) -> Option<brain_metadata::SpaceClaimReceipt> {
    let db = brain_metadata::MetadataDb::open(records_path).expect("open exact records store");
    let txn = db.read_txn().expect("begin exact records read");
    brain_metadata::read_space_claim_receipt(
        &txn,
        identity,
        namespace,
        brain_core::RequestId::from(request_id),
    )
    .expect("read claim receipt")
}

/// Writes one claim, stops the server, and returns the pre-claim records
/// snapshot, the claim's response, request id and evidence memory.
struct Written {
    data_dir: tempfile::TempDir,
    space: [u8; 16],
    statement_id: [u8; 16],
    request_id: [u8; 16],
    memory: u128,
    before_claim: std::path::PathBuf,
}

async fn write_one_claim(space: [u8; 16]) -> Written {
    let fixture = Fixture::start().await;
    let mut client = fixture.client(space, true).await;
    let memory = encode(&mut client, 3, "the user drinks tea every morning").await;
    let subject = create_subject(&mut client, 5).await;
    drop(client);
    let data_dir = fixture.data_dir;
    fixture.server.stop().await;

    let (_, records) = generation_records(data_dir.path(), space);
    let before_claim = data_dir.path().join("records-before-claim.redb");
    std::fs::copy(&records, &before_claim).expect("snapshot the generation before the claim");

    let server = restart(data_dir.path()).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(
        &mut client,
        &server.mint("test", space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    let request_id = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, body) =
        create_claim(&mut client, 5, claim_request(subject, memory), request_id).await;
    let ResponseBody::StatementCreate(created) = body else {
        panic!("claim write failed: opcode={opcode} body={body:?}");
    };
    drop(client);
    server.stop().await;
    assert_eq!(claim_rows(&records), vec![created.statement_id]);
    Written {
        data_dir,
        space,
        statement_id: created.statement_id,
        request_id,
        memory,
        before_claim,
    }
}

/// Puts the generation back to its state before the claim, so replay of the
/// WAL record must insert the claim again.
fn rewind_generation(written: &Written) -> (brain_storage::SpaceIdentity, std::path::PathBuf) {
    let (identity, records) = generation_records(written.data_dir.path(), written.space);
    std::fs::copy(&written.before_claim, &records).expect("restore the pre-claim generation");
    assert!(claim_rows(&records).is_empty());
    (identity, records)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claims_survive_restart() {
    let written = write_one_claim([0xB1u8; 16]).await;
    let (identity, records) = rewind_generation(&written);
    let namespace = brain_core::MemoryId::from_raw(written.memory).namespace();

    restart(written.data_dir.path()).await.stop().await;

    assert_eq!(claim_rows(&records), vec![written.statement_id]);
    let receipt = receipt_of(&records, identity, namespace, written.request_id)
        .expect("replay committed the claim receipt");
    assert_eq!(receipt.statement_id().to_bytes(), written.statement_id);
    assert_eq!(
        claim_records(&written.data_dir.path().join("0")).len(),
        1,
        "replay appends nothing to the WAL"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_replay_is_idempotent() {
    let written = write_one_claim([0xB2u8; 16]).await;
    let (identity, records) = rewind_generation(&written);
    let namespace = brain_core::MemoryId::from_raw(written.memory).namespace();

    restart(written.data_dir.path()).await.stop().await;
    let first = receipt_of(&records, identity, namespace, written.request_id)
        .expect("first replay wrote the receipt");

    restart(written.data_dir.path()).await.stop().await;
    restart(written.data_dir.path()).await.stop().await;

    assert_eq!(claim_rows(&records), vec![written.statement_id]);
    assert_eq!(
        receipt_of(&records, identity, namespace, written.request_id),
        Some(first),
        "a repeated replay keeps the same receipt"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_replay_refuses_corrupt_record() {
    use brain_storage::recovery::WalTail;
    use brain_storage::wal::payload::{SpaceClaim as WalClaim, SpaceClaimPayload};
    use brain_storage::wal::{Wal, WalConfig, WAL_SEGMENT_HEADER_LEN};

    let written = write_one_claim([0xB3u8; 16]).await;
    let shard = written.data_dir.path().join("0");
    let (identity, records) = generation_records(written.data_dir.path(), written.space);
    let genuine = claim_records(&shard).remove(0);

    // A record whose evidence names a memory the generation never held.
    let real = brain_core::MemoryId::from_raw(written.memory);
    let missing =
        brain_core::MemoryId::pack(real.namespace().raw(), real.slot() + 1000, real.version());
    let source = genuine.claim();
    let forged_claim = WalClaim::new(
        brain_core::StatementId::new(),
        source.kind(),
        source.subject(),
        source.predicate().to_owned(),
        source.object().clone(),
        source.confidence(),
        source.extractor_id(),
        source.schema_version(),
        source.session_id(),
        source.valid_from_unix_nanos(),
        source.valid_to_unix_nanos(),
        source.event_at_unix_nanos(),
        vec![missing],
        source.writer(),
    )
    .expect("forged claim is well formed");
    let forged = SpaceClaimPayload::new(
        identity,
        brain_core::RequestId::from(*uuid::Uuid::now_v7().as_bytes()),
        [0x5A; 32],
        genuine.created_at_unix_nanos(),
        forged_claim,
    )
    .expect("forged payload is well formed");

    let shard_uuid: [u8; 16] = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    let wal_dir = shard.join("wal");
    let mut reader = brain_storage::wal::WalReader::open(&wal_dir, shard_uuid).expect("open WAL");
    for record in &mut reader {
        record.expect("decode WAL record");
    }
    let next = reader.next_expected_lsn();
    let tail = WalTail {
        segment_seq: reader
            .last_record_segment_seq()
            .unwrap_or_else(|| reader.active_segment_seq().unwrap()),
        offset: reader
            .last_record_end_offset()
            .unwrap_or(WAL_SEGMENT_HEADER_LEN) as u64,
    };
    drop(reader);
    let record = forged.wal_record();
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            let wal = Wal::open_existing(wal_dir, shard_uuid, next, tail, WalConfig::default())
                .await
                .expect("reopen WAL");
            assert_eq!(
                wal.append(record).await.expect("append"),
                brain_storage::wal::Lsn(next)
            );
            wal.shutdown().await.expect("shutdown WAL");
        })
        .expect("spawn executor")
        .join()
        .expect("append forged claim");

    let data_dir = written.data_dir.path().to_owned();
    let refused = match tokio::spawn(async move { restart(&data_dir).await }).await {
        Err(refused) => refused,
        Ok(server) => {
            server.stop().await;
            panic!("replay of a claim with missing evidence must refuse startup");
        }
    };
    let message = match refused.into_panic().downcast::<String>() {
        Ok(text) => *text,
        Err(other) => other
            .downcast::<&str>()
            .map(|text| (*text).to_owned())
            .unwrap_or_default(),
    };
    assert!(
        message.contains(&identity.generation().to_string()),
        "refusal names the generation: {message}"
    );
    assert_eq!(
        claim_rows(&records),
        vec![written.statement_id],
        "the refused record wrote no row"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn claim_replay_never_applies_byte_corrupt_record() {
    const MARKER: &[u8] = b"space-native-claim\0";

    let written = write_one_claim([0xB4u8; 16]).await;

    // A later acknowledged record keeps the corrupt claim away from the WAL tail,
    // where a bad checksum is a torn write rather than corruption.
    let server = restart(written.data_dir.path()).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(
        &mut client,
        &server.mint("test", written.space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    encode(&mut client, 7, "a later memory after the claim").await;
    drop(client);
    server.stop().await;

    let (identity, records) = rewind_generation(&written);
    let namespace = brain_core::MemoryId::from_raw(written.memory).namespace();
    let wal_dir = written.data_dir.path().join("0").join("wal");

    // Flip one byte inside the claim record's payload, as stored on disk.
    let mut flipped = 0;
    for entry in std::fs::read_dir(&wal_dir).expect("list WAL segments") {
        let path = entry.expect("read WAL entry").path();
        let mut bytes = std::fs::read(&path).expect("read WAL segment");
        let Some(at) = bytes.windows(MARKER.len()).position(|w| w == MARKER) else {
            continue;
        };
        bytes[at + MARKER.len() + 2] ^= 0xFF;
        std::fs::write(&path, bytes).expect("write corrupted WAL segment");
        flipped += 1;
    }
    assert_eq!(flipped, 1, "exactly one segment holds the claim record");

    restart(written.data_dir.path()).await.stop().await;

    assert!(
        claim_rows(&records).is_empty(),
        "a record failing its frame checksum is never applied"
    );
    assert!(
        receipt_of(&records, identity, namespace, written.request_id).is_none(),
        "no receipt is committed for the corrupt record"
    );
}
