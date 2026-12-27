//! Extraction into a created space fills that space's own graph.
//!
//! An ENCODE into a created space queues its memory in the space's exact
//! generation. The extractor drains that queue through the space owner: each
//! memory's extracted entities, mentions and statements are committed to the
//! generation as one WAL-logged derivation record, and the space's entity,
//! graph and statement reads answer from it. A sibling space sees none of it.
//!
//! The caller is a service principal driving each space through `act_as` on
//! behalf of a named end user, which is how the hosted gateway writes. Each
//! created space declares the extraction fixture schema: the detector finds
//! initials-form names (`A. Johnson`) as `Person` referents and the composer
//! files one dated fact citing them.

#![cfg(target_os = "linux")]

use brain_protocol::Known;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    ActAs, EncodeResponse, EntityCreateRequest, EntityListRequest, EntityTypeListRequest,
    ErrorCodeWire, EvidenceRefWire, Frame, GraphFetchRequest, MemoryListDirWire, MemoryListItem,
    MemoryListRequest, MemoryListSortWire, StageKind, StatementListRequest, StatementView,
};
use brain_storage::wal::payload::{SpaceDerivationOrigin, SpaceDerivationPayload};
use redb::ReadableTableMetadata;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_compose;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
pub mod support_harness;

use support_extraction_provider::Provider;
use support_harness::Server;

const FLAG_EOS: u8 = 1 << 7;
pub const NAMESPACE: &str = "tenant_space_extraction";
const SUBJECT: &str = "end-user-1";
pub const TARGET: &str = "space-target";
pub const SIBLING: &str = "space-sibling";
const TEXT: &str = "A. Johnson met B. Smith at Acme Corporation on 2024-03-01T09:00:00Z.";
const POLL_DEADLINE: Duration = Duration::from_secs(30);
const POLL_INTERVAL: Duration = Duration::from_millis(100);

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

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "space-extraction-tester".into(),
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

fn act_as(space: &str) -> Option<ActAs> {
    Some(ActAs {
        namespace: NAMESPACE.to_owned(),
        space: space.to_owned(),
        subject: SUBJECT.to_owned(),
        grant: bits::STANDARD_SPACE,
    })
}

fn space_id(space: &str) -> [u8; 16] {
    *brain_core::SpaceId::derive_from_string(NAMESPACE, space)
        .0
        .as_bytes()
}

fn memory_bytes(memory: u128) -> [u8; 16] {
    brain_core::MemoryId::from_raw(memory).to_be_bytes()
}

/// One entity as ENTITY_LIST reports it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ListedEntity {
    name: String,
    id: [u8; 16],
    type_id: u32,
}

/// A service-principal connection that numbers its own streams.
pub struct Client {
    stream: TcpStream,
    next_stream: u32,
}

impl Client {
    pub async fn connect(server: &support_harness::Server) -> Self {
        let token = server.mint_with_may_act(
            "svc",
            *uuid::Uuid::now_v7().as_bytes(),
            bits::ACT_AS | support_compose::GRANT,
            vec![NAMESPACE.to_owned()],
        );
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect service principal");
        handshake_as(&mut stream, &token).await;
        Self {
            stream,
            next_stream: 1,
        }
    }

    /// Send one request and read its answer. Derivation never holds a
    /// request back and this suite stays inside the write lane's bounds, so
    /// no answer is Overloaded.
    async fn call(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        self.call_keyed(req, None).await
    }

    async fn call_keyed(&mut self, req: RequestBody, key: Option<[u8; 16]>) -> (u16, ResponseBody) {
        let opcode = req.opcode().as_u16();
        let stream_id = self.next_stream;
        self.next_stream += 2;
        send_frame(
            &mut self.stream,
            Frame::new(
                opcode,
                FLAG_EOS,
                stream_id,
                support_harness::operation_payload(&req, key),
            ),
        )
        .await;
        let resp = read_one_frame(&mut self.stream).await;
        let resp_opcode = resp.header.opcode_u16();
        let body = ResponseBody::decode(
            Opcode::from_u16(resp_opcode).expect("known opcode"),
            support_harness::operation_response(&resp.payload),
        )
        .expect("decode resp");
        if let ResponseBody::Error(error) = &body {
            assert_ne!(
                error.code,
                ErrorCodeWire::Overloaded,
                "opcode {opcode} answered Overloaded: {error:?}"
            );
        }
        (resp_opcode, body)
    }

    pub async fn create_space(&mut self, space: &str) {
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: act_as(space),
            extraction: brain_protocol::ExtractionMode::Enabled,
        });
        match self.call(request).await {
            (_, ResponseBody::SpaceCreate(response)) => {
                assert!(response.created, "SPACE_CREATE publishes {space}");
            }
            (opcode, other) => panic!("SPACE_CREATE {space} failed: opcode={opcode} {other:?}"),
        }
        let (_, declared) = self
            .call(support_compose::declare(NAMESPACE, act_as(space)))
            .await;
        support_compose::assert_declared(&declared);
    }

    /// The id of the `Person` type the space's schema declares.
    async fn person_type(&mut self, space: &str) -> u32 {
        match self
            .call(RequestBody::EntityTypeList(EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: act_as(space),
            }))
            .await
        {
            (_, ResponseBody::EntityTypeList(frame)) => {
                frame
                    .items
                    .iter()
                    .find(|item| item.type_qname == format!("{NAMESPACE}:Person"))
                    .unwrap_or_else(|| panic!("{space} declares Person: {:?}", frame.items))
                    .entity_type_id
            }
            (opcode, body) => panic!("ENTITY_TYPE_LIST failed: opcode={opcode} {body:?}"),
        }
    }

    pub async fn encode(&mut self, space: &str, text: &str) -> EncodeResponse {
        let request = RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: act_as(space),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        });
        match self.call(request).await {
            (_, ResponseBody::Encode(response)) => response,
            (opcode, body) => panic!("ENCODE into {space} failed: opcode={opcode} {body:?}"),
        }
    }

    /// Every entity of the space, across every type the space can hold.
    async fn entities(&mut self, space: &str) -> Vec<ListedEntity> {
        let types = match self
            .call(RequestBody::EntityTypeList(EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: act_as(space),
            }))
            .await
        {
            (_, ResponseBody::EntityTypeList(frame)) => frame.items,
            (opcode, body) => panic!("ENTITY_TYPE_LIST failed: opcode={opcode} {body:?}"),
        };
        let mut listed = Vec::new();
        for entity_type in types {
            let request = RequestBody::EntityList(EntityListRequest {
                entity_type_id: entity_type.entity_type_id,
                name_prefix: String::new(),
                kind: String::new(),
                mention_count_min: 0,
                include_tombstoned: false,
                include_merged: false,
                limit: 1000,
                cursor: Vec::new(),
                act_as: act_as(space),
            });
            match self.call(request).await {
                (_, ResponseBody::EntityList(frame)) => {
                    assert!(frame.is_final);
                    listed.extend(frame.items.into_iter().map(|item| ListedEntity {
                        name: item.entity.canonical_name.unwrap_or_default(),
                        id: item.entity.entity_id,
                        type_id: item.entity.entity_type_id,
                    }));
                }
                (opcode, body) => panic!("ENTITY_LIST failed: opcode={opcode} {body:?}"),
            }
        }
        listed.sort();
        listed
    }

    async fn statements(&mut self, space: &str) -> Vec<StatementView> {
        let request = RequestBody::StatementList(StatementListRequest {
            subject: [0; 16],
            predicate: String::new(),
            kind: 0,
            min_confidence: 0.0,
            time_range_start_unix_nanos: 0,
            time_range_end_unix_nanos: 0,
            only_current: false,
            include_tombstoned: false,
            limit: 1000,
            cursor: Vec::new(),
            act_as: act_as(space),
        });
        match self.call(request).await {
            (_, ResponseBody::StatementList(frame)) => frame.items,
            (opcode, body) => panic!("STATEMENT_LIST failed: opcode={opcode} {body:?}"),
        }
    }

    /// The ids of the space's entity nodes in GRAPH_FETCH.
    async fn graph_entities(&mut self, space: &str) -> Vec<[u8; 16]> {
        let request = RequestBody::GraphFetch(GraphFetchRequest {
            limit: 500,
            cursor: Vec::new(),
            include_statements: true,
            include_memories: false,
            include_memory_edges: false,
            include_tombstoned: false,
            validity: brain_protocol::ValidityFilterWire::Any,
            act_as: act_as(space),
        });
        match self.call(request).await {
            (_, ResponseBody::GraphFetch(frame)) => {
                let mut ids: Vec<[u8; 16]> = frame
                    .nodes
                    .iter()
                    .filter(|node| node.kind == 0)
                    .map(|node| node.id)
                    .collect();
                ids.sort();
                ids
            }
            (opcode, body) => panic!("GRAPH_FETCH failed: opcode={opcode} {body:?}"),
        }
    }

    async fn memories(&mut self, space: &str) -> Vec<MemoryListItem> {
        let request = RequestBody::MemoryList(MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Desc,
            limit: 50,
            cursor: Vec::new(),
            kinds: Vec::new(),
            q: None,
            state: Default::default(),
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
            act_as: act_as(space),
        });
        match self.call(request).await {
            (_, ResponseBody::MemoryList(page)) => page.items,
            (opcode, body) => panic!("MEMORY_LIST failed: opcode={opcode} {body:?}"),
        }
    }

    /// Poll until the space lists at least one entity.
    pub async fn wait_for_entities(&mut self, space: &str) -> Vec<ListedEntity> {
        let started = Instant::now();
        loop {
            let listed = self.entities(space).await;
            if !listed.is_empty() {
                return listed;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "{space} never listed an extracted entity"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }
}

fn evidence_of(statement: &StatementView) -> Vec<[u8; 16]> {
    let EvidenceRefWire::Inline(evidence) = &statement.evidence;
    evidence.clone()
}

fn namespace_paths(data_dir: &Path) -> brain_storage::NamespacePaths {
    let shard_root = data_dir.join("0");
    let shard_db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
        .expect("reopen shard namespace registry");
    let namespace = {
        let rtxn = shard_db.read_txn().expect("read namespace registry");
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, NAMESPACE)
            .expect("lookup namespace")
            .expect("namespace exists")
    };
    drop(shard_db);
    let entry = brain_storage::load_catalog(&shard_root)
        .expect("load namespace catalog")
        .into_iter()
        .find(|entry| entry.id == namespace.raw())
        .expect("namespace has a durable address");
    brain_storage::NamespacePaths::at(&shard_root, entry.uuid)
}

/// The records file of the space's active generation.
pub fn generation_records(data_dir: &Path, space: &str) -> PathBuf {
    let paths = namespace_paths(data_dir);
    let control =
        brain_metadata::MetadataDb::open(paths.metadata_db()).expect("open placement store");
    let placements =
        brain_metadata::SpacePlacements::new(control.db(), paths.uuid(), std::num::NonZeroU64::MIN)
            .expect("open space placements");
    let placement = placements
        .lookup(brain_core::SpaceId::from(space_id(space)))
        .expect("read placement")
        .expect("SPACE_CREATE published a placement");
    assert!(matches!(
        placement.state(),
        brain_metadata::PlacementState::Active(_)
    ));
    let generation = brain_storage::SpaceGenerationPaths::new(
        &data_dir.join("0"),
        &paths,
        placement.intent().identity(),
    )
    .expect("derive generation paths");
    let records = generation.records();
    assert!(
        records.is_file(),
        "the generation's records exist: {records:?}"
    );
    records
}

/// Rows still queued for extraction in a generation.
pub fn queued(records: &Path) -> u64 {
    let db = brain_metadata::MetadataDb::open(records).expect("open generation records");
    let txn = db.read_txn().expect("read generation records");
    match txn.open_table(brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE) {
        Ok(table) => table.len().expect("count queue rows"),
        Err(redb::TableError::TableDoesNotExist(_)) => 0,
        Err(error) => panic!("open extraction queue: {error}"),
    }
}

/// Extraction-origin derivation records in the shard's WAL, by memory.
pub fn wal_extractions(data_dir: &Path) -> BTreeMap<u128, usize> {
    let shard = data_dir.join("0");
    let shard_uuid = std::fs::read(shard.join("shard.uuid"))
        .expect("read shard identity")
        .try_into()
        .expect("shard identity is sixteen bytes");
    let mut counts = BTreeMap::new();
    for record in brain_storage::wal::WalReader::open(shard.join("wal"), shard_uuid)
        .expect("open WAL")
        .map(|record| record.expect("decode WAL record"))
        .filter(|record| record.kind == brain_storage::wal::WalRecordKind::SpaceDerivation)
    {
        let payload =
            SpaceDerivationPayload::decode(&record.payload).expect("decode derivation payload");
        for entry in payload.entries() {
            if let SpaceDerivationOrigin::Extraction { memory_id } = entry.origin() {
                *counts.entry(memory_id.raw()).or_insert(0) += 1;
            }
        }
    }
    counts
}

/// What the target space's graph reads answer once its memory is extracted.
#[derive(Debug, PartialEq)]
struct ExtractedView {
    entities: Vec<ListedEntity>,
    graph_entities: Vec<[u8; 16]>,
    statements: Vec<[u8; 16]>,
}

async fn extracted_view(svc: &mut Client, space: &str) -> ExtractedView {
    let entities = svc.entities(space).await;
    let graph_entities = svc.graph_entities(space).await;
    let mut statements: Vec<[u8; 16]> = svc
        .statements(space)
        .await
        .iter()
        .map(|statement| statement.statement_id)
        .collect();
    statements.sort();
    ExtractedView {
        entities,
        graph_entities,
        statements,
    }
}

/// Create both spaces, encode the text into the target, and wait for its
/// extraction to land.
async fn extract_once(svc: &mut Client) -> (EncodeResponse, ExtractedView) {
    svc.create_space(TARGET).await;
    svc.create_space(SIBLING).await;
    let response = svc.encode(TARGET, TEXT).await;
    assert_eq!(
        response.pending_stages,
        [
            StageKind::Embedding,
            StageKind::AutoEdge,
            StageKind::TemporalEdge,
            StageKind::Extractor
        ],
        "a space memory promises auto edges, temporal edges and extraction"
    );
    let memory = response.memory_id;
    svc.wait_for_entities(TARGET).await;
    let started = Instant::now();
    loop {
        let statements = svc.statements(TARGET).await;
        if statements
            .iter()
            .any(|statement| evidence_of(statement).contains(&memory_bytes(memory)))
        {
            break;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the memory's Event never listed: {statements:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    (response, extracted_view(svc, TARGET).await)
}

/// Boot one shard that extracts with the fixture detector and composer. The
/// provider answers for as long as the returned handle lives.
async fn boot(data_dir: &Path, drain: bool) -> (Server, Provider) {
    let provider = support_compose::composer().await;
    let server = support_compose::start(
        data_dir,
        NAMESPACE,
        &provider,
        support_harness::stub_dispatcher(),
        move |spawn| {
            if drain {
                spawn
            } else {
                spawn.with_fixture_extractor_drain_disabled()
            }
        },
    )
    .await;
    (server, provider)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extraction_fills_the_space_graph() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    let (encoded, view) = extract_once(&mut svc).await;
    let memory = encoded.memory_id;

    let names: Vec<&str> = view.entities.iter().map(|e| e.name.as_str()).collect();
    assert!(
        names.contains(&"A. Johnson") && names.contains(&"B. Smith"),
        "the detected names are the space's entities: {names:?}"
    );
    let mut listed_ids: Vec<[u8; 16]> = view.entities.iter().map(|e| e.id).collect();
    listed_ids.sort();
    assert_eq!(
        view.graph_entities, listed_ids,
        "GRAPH_FETCH returns the listed entity nodes"
    );

    let statements = svc.statements(TARGET).await;
    let event = statements
        .iter()
        .find(|statement| evidence_of(statement) == vec![memory_bytes(memory)])
        .expect("the composed dated fact cites the memory");
    assert!(
        !event.assertion_times.is_empty(),
        "the event carries its source time"
    );

    assert!(
        svc.entities(SIBLING).await.is_empty(),
        "the sibling lists no entity"
    );
    assert!(
        svc.graph_entities(SIBLING).await.is_empty(),
        "the sibling's graph holds no entity"
    );
    assert!(
        svc.statements(SIBLING).await.is_empty(),
        "the sibling lists no statement"
    );

    let memories = svc.memories(TARGET).await;
    let listed = memories
        .iter()
        .find(|item| item.memory_id == memory)
        .expect("the memory lists");
    assert!(listed.created_at.is_none(), "the memory has no source time");
    assert_eq!(listed.ingested_at, encoded.ingested_at);
    let Known::Exact { value: counts } = listed.counts else {
        panic!("expected exact graph counts, got {:?}", listed.counts);
    };
    assert_eq!(
        usize::try_from(counts.entities).expect("mention count fits usize"),
        view.graph_entities.len(),
        "the contributed memory mentions every entity that its extraction added to the graph"
    );

    drop(svc);
    server.stop().await;

    let records = generation_records(data_dir.path(), TARGET);
    assert_eq!(
        queued(&records),
        0,
        "the queue row settled with the derivation"
    );
    assert_eq!(
        wal_extractions(data_dir.path()),
        BTreeMap::from([(memory, 1)]),
        "one derivation record per memory"
    );
}

/// A committed derivation record times every part of its ordered commit —
/// the lane wait, each step of staging, the WAL and each step of applying
/// the record — and counts its memories.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_committed_derivation_times_every_part_of_its_commit() {
    use brain_core::derivation_timing::{commit_histogram, commit_members, CommitStage};

    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    extract_once(&mut svc).await;
    let started = Instant::now();
    let untimed = loop {
        let untimed: Vec<_> = CommitStage::ALL
            .into_iter()
            .filter(|stage| {
                let (bins, sum) = commit_histogram(*stage);
                bins.iter().sum::<u64>() == 0 || sum <= 0.0
            })
            .map(CommitStage::label)
            .collect();
        if untimed.is_empty() || started.elapsed() >= POLL_DEADLINE {
            break untimed;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    };
    assert!(
        untimed.is_empty(),
        "every commit stage records a non-zero time; untimed: {untimed:?}"
    );
    assert!(commit_members() >= 1, "the record's memory is counted");
    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entity_create_agrees_with_entity_list() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;
    svc.create_space(SIBLING).await;

    let person = svc.person_type(TARGET).await;
    let key = Some(*uuid::Uuid::now_v7().as_bytes());
    let request = RequestBody::EntityCreate(EntityCreateRequest {
        entity_type_id: person,
        canonical_name: "Dana Whitfield".into(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        act_as: act_as(TARGET),
    });
    let (opcode, body) = svc.call_keyed(request.clone(), key).await;
    assert_eq!(opcode, Opcode::EntityCreateResp.as_u16(), "{body:?}");
    let ResponseBody::EntityCreate(created) = body else {
        panic!("expected the entity: {body:?}");
    };
    assert_ne!(created.entity_id, [0; 16]);
    let listed = svc.entities(TARGET).await;
    let dana = listed
        .iter()
        .find(|entity| entity.name == "Dana Whitfield")
        .expect("ENTITY_LIST includes the created entity");
    assert_eq!(
        dana.id, created.entity_id,
        "ENTITY_LIST reports the created id"
    );
    assert_eq!(dana.type_id, person);

    let (opcode, repeated) = svc.call_keyed(request, key).await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    assert!(matches!(repeated, ResponseBody::Error(error)
        if error.code == ErrorCodeWire::IdempotencyConflict));
    assert_eq!(
        svc.entities(TARGET)
            .await
            .iter()
            .filter(|entity| entity.name == "Dana Whitfield")
            .count(),
        1
    );

    assert!(
        svc.entities(SIBLING).await.is_empty(),
        "the sibling cannot see the target's entity"
    );

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extracted_graph_survives_restart() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let before = {
        let (server, _provider) = boot(data_dir.path(), true).await;
        let mut svc = Client::connect(&server).await;
        let (_, view) = extract_once(&mut svc).await;
        drop(svc);
        server.stop().await;
        view
    };

    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    let after = extracted_view(&mut svc, TARGET).await;
    assert_eq!(
        after, before,
        "the generation's graph reads the same after a restart"
    );
    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn derivation_replays_from_wal() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let memory = {
        let (server, _provider) = boot(data_dir.path(), false).await;
        let mut svc = Client::connect(&server).await;
        svc.create_space(TARGET).await;
        let memory = svc.encode(TARGET, TEXT).await.memory_id;
        drop(svc);
        server.stop().await;
        memory
    };
    let records = generation_records(data_dir.path(), TARGET);
    assert_eq!(
        queued(&records),
        1,
        "the drain-less boot leaves the memory queued"
    );
    let before_drain = data_dir.path().join("records-before-drain.redb");
    std::fs::copy(&records, &before_drain).expect("snapshot the queued generation");

    let drained = {
        let (server, _provider) = boot(data_dir.path(), true).await;
        let mut svc = Client::connect(&server).await;
        let listed = svc.wait_for_entities(TARGET).await;
        drop(svc);
        server.stop().await;
        listed
    };
    assert_eq!(queued(&records), 0);
    assert_eq!(
        wal_extractions(data_dir.path()),
        BTreeMap::from([(memory, 1)])
    );

    std::fs::copy(&before_drain, &records).expect("rewind the generation to before the drain");
    assert_eq!(
        queued(&records),
        1,
        "the rewound generation holds the queue row"
    );

    let (server, _provider) = boot(data_dir.path(), false).await;
    let mut svc = Client::connect(&server).await;
    let replayed = svc.entities(TARGET).await;
    assert!(!replayed.is_empty(), "replay applied the derivation record");
    let names = |listed: &[ListedEntity]| -> Vec<(String, u32)> {
        listed.iter().map(|e| (e.name.clone(), e.type_id)).collect()
    };
    assert_eq!(names(&replayed), names(&drained));
    drop(svc);
    server.stop().await;

    assert_eq!(queued(&records), 0, "replay removed the queue row");
    assert_eq!(
        wal_extractions(data_dir.path()),
        BTreeMap::from([(memory, 1)]),
        "replay appends no derivation record"
    );
}
