//! MEMORY_FEEDBACK on an exact space counts the caller's verdicts in its own
//! generation through one `SpaceUsage` WAL record.
//!
//! A memory the space holds as active is counted; any other memory, one held
//! by another space of the same namespace included, is answered as unknown. A
//! repeat of a request id with the same content answers the recorded answer
//! and counts nothing; with other content it is a conflict. A `Wrong` verdict
//! names the current claims the memory evidences and changes none of them.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::error::ErrorResponse;
use brain_protocol::envelope::request::{
    EncodeRequest, FeedbackVerdictWire, MemoryFeedbackItem, MemoryFeedbackRequest, RequestBody,
    SpaceCreateRequest,
};
use brain_protocol::envelope::response::{MemoryFeedbackResponse, ResponseBody};
use brain_protocol::shared::enums::{ErrorCategoryWire, ErrorCodeWire};
use brain_protocol::{
    EntityCreateRequest, EvidenceRefWire, Frame, SchemaScope, StatementCreateRequest,
    StatementKindWire, StatementObjectWire, StatementValueWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "test";
/// The claim predicate the fixture spaces declare.
const FACTS: &str = "namespace test\ndefine predicate likes { kind: Fact object: Value<text> }\n";
/// Most times one request is sent while the space owner answers Overloaded.
const OWNER_BUSY_MAX_ATTEMPTS: usize = 40;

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

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "space-feedback-tester".into(),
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

fn rid() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

/// One authenticated connection to one created space; each request gets a
/// fresh client stream id.
struct Client {
    stream: TcpStream,
    next_stream_id: u32,
}

impl Client {
    /// Sends `req` and returns its answer. While the space owner answers
    /// Overloaded (busy with background extraction), the same request is
    /// resent after the answer's `retry_after_ms`.
    async fn call(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        self.call_keyed(req, None).await
    }

    async fn call_keyed(&mut self, req: RequestBody, key: Option<[u8; 16]>) -> (u16, ResponseBody) {
        for _ in 0..OWNER_BUSY_MAX_ATTEMPTS {
            let stream_id = self.next_stream_id;
            self.next_stream_id += 2;
            match round_trip_keyed(&mut self.stream, stream_id, req.clone(), key).await {
                (opcode, ResponseBody::Error(error))
                    if opcode == Opcode::Error.as_u16()
                        && error.code == ErrorCodeWire::Overloaded =>
                {
                    let wait = error
                        .retry_after_ms
                        .expect("Overloaded carries retry_after_ms");
                    tokio::time::sleep(std::time::Duration::from_millis(u64::from(wait))).await;
                }
                answer => return answer,
            }
        }
        panic!("the space owner stayed busy through {OWNER_BUSY_MAX_ATTEMPTS} attempts");
    }

    async fn encode(&mut self, text: &str) -> u128 {
        let request = RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: text.into(),
            session_id: 0,
            txn_id: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        });
        match self.call(request).await {
            (opcode, ResponseBody::Encode(r)) if opcode == Opcode::EncodeResp.as_u16() => {
                r.memory_id
            }
            other => panic!("ENCODE failed: {other:?}"),
        }
    }

    /// Declares the fixture vocabulary and [`FACTS`] in the connection's space.
    async fn declare_schema(&mut self) {
        let (_, declared) = self
            .call(support_harness::fixture_vocabulary_upload(
                NAMESPACE,
                SchemaScope::Space,
                None,
            ))
            .await;
        support_harness::assert_vocabulary_declared(&declared);
        let (_, declared) = self
            .call(RequestBody::SchemaUpload(
                brain_protocol::SchemaUploadRequest {
                    schema_document: FACTS.into(),
                    dry_run: false,
                    act_as: None,
                    scope: SchemaScope::Space,
                },
            ))
            .await;
        support_harness::assert_vocabulary_declared(&declared);
    }

    /// The id of the `Person` type the connection's space declares.
    async fn person_type(&mut self) -> u32 {
        let request = RequestBody::EntityTypeList(brain_protocol::EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        });
        match self.call(request).await {
            (_, ResponseBody::EntityTypeList(listed)) => listed
                .items
                .iter()
                .find(|item| item.type_qname.ends_with(":Person"))
                .map(|item| item.entity_type_id)
                .unwrap_or_else(|| panic!("the space declares Person: {listed:?}")),
            other => panic!("ENTITY_TYPE_LIST failed: {other:?}"),
        }
    }

    /// Creates a subject and a claim citing `evidence`, and returns the claim.
    async fn claim(&mut self, name: &str, evidence: u128) -> [u8; 16] {
        let person = self.person_type().await;
        let subject = match self
            .call(RequestBody::EntityCreate(EntityCreateRequest {
                entity_type_id: person,
                canonical_name: name.into(),
                aliases: Vec::new(),
                attributes_blob: Vec::new(),
                session_id: 0,
                act_as: None,
            }))
            .await
        {
            (_, ResponseBody::EntityCreate(created)) => created.entity_id,
            other => panic!("ENTITY_CREATE failed: {other:?}"),
        };
        let request = StatementCreateRequest {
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
        };
        match self.call(RequestBody::StatementCreate(request)).await {
            (_, ResponseBody::StatementCreate(created)) => created.statement_id,
            other => panic!("STATEMENT_CREATE failed: {other:?}"),
        }
    }

    async fn feedback_raw(
        &mut self,
        request_id: [u8; 16],
        items: &[(u128, FeedbackVerdictWire)],
    ) -> (u16, ResponseBody) {
        let items = items
            .iter()
            .map(|(memory_id, verdict)| MemoryFeedbackItem {
                memory_id: *memory_id,
                verdict: *verdict,
                statement_id: None,
            })
            .collect();
        let request = MemoryFeedbackRequest::new(None, items, None).expect("well-formed feedback");
        self.call_keyed(RequestBody::MemoryFeedback(request), Some(request_id))
            .await
    }

    async fn feedback(
        &mut self,
        request_id: [u8; 16],
        items: &[(u128, FeedbackVerdictWire)],
    ) -> MemoryFeedbackResponse {
        match self.feedback_raw(request_id, items).await {
            (opcode, ResponseBody::MemoryFeedback(response))
                if opcode == Opcode::MemoryFeedbackResp.as_u16() =>
            {
                response
            }
            other => panic!("MEMORY_FEEDBACK failed: {other:?}"),
        }
    }
}

fn error_of(response: (u16, ResponseBody)) -> ErrorResponse {
    let (opcode, body) = response;
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("expected an error, got {body:?}");
    };
    error
}

fn seed_test_namespace(data_dir: &std::path::Path) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("create isolated shard directories");
    let db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
        .expect("open isolated namespace registry");
    let namespace = {
        let wtxn = db.write_txn().expect("begin namespace seed");
        let namespace = brain_metadata::namespace::namespace_intern_or_get(&wtxn, NAMESPACE, 0)
            .expect("intern test namespace");
        wtxn.commit().expect("commit namespace seed");
        namespace
    };
    brain_storage::NamespaceCatalog::reconcile(
        &shard_root,
        &[(namespace.raw(), NAMESPACE.to_owned())],
    )
    .expect("publish namespace storage address");
}

fn test_namespace_paths(data_dir: &std::path::Path) -> brain_storage::NamespacePaths {
    let shard_root = data_dir.join("0");
    let shard_db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
        .expect("reopen shard namespace registry");
    let namespace = {
        let rtxn = shard_db.read_txn().expect("read namespace registry");
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, NAMESPACE)
            .expect("lookup test namespace")
            .expect("test namespace exists")
    };
    drop(shard_db);
    let entry = brain_storage::load_catalog(&shard_root)
        .expect("load namespace catalog")
        .into_iter()
        .find(|entry| entry.id == namespace.raw())
        .expect("test namespace has a durable address");
    brain_storage::NamespacePaths::at(&shard_root, entry.uuid)
}

/// The records file of `space`'s active generation.
fn generation_records(data_dir: &std::path::Path, space: [u8; 16]) -> std::path::PathBuf {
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
    let paths = brain_storage::SpaceGenerationPaths::new(
        &data_dir.join("0"),
        &namespace_paths,
        placement.intent().identity(),
    )
    .expect("derive exact generation paths");
    paths.records()
}

/// The `used` count `space`'s generation holds for `memory`, `None` when
/// nothing was counted for it.
fn used(data_dir: &std::path::Path, space: [u8; 16], memory: u128) -> Option<u32> {
    let db = brain_metadata::MetadataDb::open(generation_records(data_dir, space))
        .expect("open exact records store");
    let txn = db.read_txn().expect("begin exact records read");
    let memory = brain_core::MemoryId::from_raw(memory);
    let scope = brain_metadata::RowScope::new(memory.namespace(), brain_core::SpaceId::from(space));
    brain_metadata::space_usage::usage_of(&txn, scope, memory)
        .expect("read usage row")
        .map(|row| row.used)
}

/// Every `SpaceUsage` record in the shard's WAL.
fn usage_records(
    data_dir: &std::path::Path,
) -> Vec<brain_storage::wal::payload::SpaceUsagePayload> {
    let shard = data_dir.join("0");
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open WAL")
        .map(|record| record.expect("decode WAL record"))
        .filter(|record| record.kind == brain_storage::wal::WalRecordKind::SpaceUsage)
        .map(|record| {
            brain_storage::wal::payload::SpaceUsagePayload::from_wal_record(&record)
                .expect("decode usage payload")
        })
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

    /// A connection to `space`, created on first use.
    async fn client(&self, space: [u8; 16]) -> Client {
        let mut stream = TcpStream::connect(self.server.data_plane_addr)
            .await
            .expect("connect");
        handshake_as(&mut stream, &self.server.mint(NAMESPACE, space, bits::FULL)).await;
        let mut client = Client {
            stream,
            next_stream_id: 1,
        };
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        });
        match client.call(request).await {
            (_, ResponseBody::SpaceCreate(created)) => assert!(created.created),
            other => panic!("SPACE_CREATE failed: {other:?}"),
        }
        client.declare_schema().await;
        client
    }

    async fn stop(self) -> tempfile::TempDir {
        self.server.stop().await;
        self.data_dir
    }
}

/// A memory id of `memory`'s namespace that no space holds.
fn never_written(memory: u128) -> u128 {
    let namespace = brain_core::MemoryId::from_raw(memory).namespace();
    brain_core::MemoryId::pack(namespace.raw(), 0xFFFF_FFFF, 1).raw()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn feedback_counts_held_memories_once_and_refuses_a_conflicting_repeat() {
    use FeedbackVerdictWire::{NotUsed, Used, Wrong};
    let fixture = Fixture::start().await;
    let space = [0xA1; 16];
    let mut client = fixture.client(space).await;
    let first = client.encode("the user drinks tea every morning").await;
    let second = client.encode("the user walks to work on mondays").await;
    let unknown = never_written(first);

    let request_id = rid();
    let answer = client
        .feedback(
            request_id,
            &[(first, Used), (second, NotUsed), (unknown, Used)],
        )
        .await;
    assert_eq!(answer.recorded(), 2);
    assert_eq!(answer.unknown(), &[unknown]);
    assert!(answer.wrong_claims().is_empty());
    assert_ne!(answer.recorded_at_unix_nanos(), 0);

    let repeat = client
        .feedback(
            request_id,
            &[(unknown, Used), (second, NotUsed), (first, Used)],
        )
        .await;
    assert_eq!(
        repeat, answer,
        "an exact repeat answers the recorded answer"
    );

    let conflict = error_of(
        client
            .feedback_raw(
                request_id,
                &[(first, Wrong), (second, NotUsed), (unknown, Used)],
            )
            .await,
    );
    assert_eq!(
        conflict.category,
        ErrorCategoryWire::Conflict,
        "{conflict:?}"
    );

    drop(client);
    let data_dir = fixture.stop().await;
    assert_eq!(used(data_dir.path(), space, first), Some(1), "counted once");
    assert_eq!(used(data_dir.path(), space, second), Some(0));
    assert_eq!(used(data_dir.path(), space, unknown), None);
    let records = usage_records(data_dir.path());
    assert_eq!(
        records.len(),
        1,
        "the repeat and the conflict appended no record"
    );
    assert_eq!(
        records[0].request_id(),
        brain_core::RequestId::from(request_id)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn feedback_answers_another_spaces_memory_as_unknown() {
    use FeedbackVerdictWire::Used;
    let fixture = Fixture::start().await;
    let (owner_space, caller_space) = ([0xB1; 16], [0xB2; 16]);
    let mut owner = fixture.client(owner_space).await;
    let theirs = owner.encode("the owner keeps a garden").await;
    let mut caller = fixture.client(caller_space).await;
    let ours = caller.encode("the caller plays chess").await;

    let answer = caller
        .feedback(rid(), &[(theirs, Used), (ours, Used)])
        .await;
    assert_eq!(answer.recorded(), 1);
    assert_eq!(answer.unknown(), &[theirs]);

    drop((owner, caller));
    let data_dir = fixture.stop().await;
    assert_eq!(used(data_dir.path(), caller_space, ours), Some(1));
    assert_eq!(used(data_dir.path(), caller_space, theirs), None);
    assert_eq!(
        used(data_dir.path(), owner_space, theirs),
        None,
        "another space's feedback never counts in the owner's generation"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn feedback_names_the_current_claims_of_a_wrong_memory() {
    use FeedbackVerdictWire::{Used, Wrong};
    let fixture = Fixture::start().await;
    let space = [0xC1; 16];
    let mut client = fixture.client(space).await;
    let wrong = client.encode("the user hates tea").await;
    let right = client.encode("the user likes coffee").await;
    let wrong_claim = client.claim("priya", wrong).await;
    let right_claim = client.claim("arjun", right).await;

    let answer = client
        .feedback(rid(), &[(wrong, Wrong), (right, Used)])
        .await;
    assert_eq!(answer.recorded(), 2);
    assert_eq!(answer.wrong_claims(), &[wrong_claim]);
    assert!(!answer.wrong_claims().contains(&right_claim));

    drop(client);
    fixture.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn feedback_counts_persist_across_a_clean_restart() {
    use FeedbackVerdictWire::{NotUsed, Used};
    let fixture = Fixture::start().await;
    let space = [0xD1; 16];
    let mut client = fixture.client(space).await;
    let first = client.encode("the user swims on fridays").await;
    let second = client.encode("the user reads before bed").await;
    let request_id = rid();
    let answer = client
        .feedback(request_id, &[(first, Used), (second, NotUsed)])
        .await;
    assert_eq!(answer.recorded(), 2);
    drop(client);
    let data_dir = fixture.stop().await;

    for _ in 0..2 {
        start_with_real_keystore(data_dir.path()).await.stop().await;
        assert_eq!(
            used(data_dir.path(), space, first),
            Some(1),
            "a restart counts the feedback once"
        );
        assert_eq!(used(data_dir.path(), space, second), Some(0));
    }

    let server = start_with_real_keystore(data_dir.path()).await;
    let mut stream = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(&mut stream, &server.mint(NAMESPACE, space, bits::FULL)).await;
    let mut client = Client {
        stream,
        next_stream_id: 1,
    };
    let repeat = client
        .feedback(request_id, &[(first, Used), (second, NotUsed)])
        .await;
    assert_eq!(
        repeat, answer,
        "a repeat after a restart answers the recorded answer"
    );
    drop(client);
    server.stop().await;
    assert_eq!(used(data_dir.path(), space, first), Some(1));
    assert_eq!(
        usage_records(data_dir.path()).len(),
        1,
        "the repeat after a restart appended no record"
    );
}
