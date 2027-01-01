//! Edge cases of extraction into a created space, over the wire.
//!
//! A service principal drives each space through `act_as` with a non-empty
//! subject, as the hosted gateway does. Each created space declares the
//! extraction fixture schema: the detector finds initials-form names
//! (`A. Johnson`) as `Person` referents and the composer files one dated fact
//! citing them per sentence.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, RequestBody, SpaceCreateRequest, TxnAbortRequest,
    TxnBeginRequest, TxnCommitRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    ActAs, EncodeResponse, EntityListRequest, EntityTypeListRequest, ErrorCodeWire,
    EvidenceRefWire, Frame, GraphFetchRequest, StageKind, StatementListRequest, StatementView,
};
use brain_storage::wal::payload::{SpaceDerivationOrigin, SpaceDerivationPayload};
use redb::{ReadableTable, ReadableTableMetadata};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_compose;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_extraction_provider::Provider;
use support_harness::Server;

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "tenant_extraction_edges";
const SUBJECT: &str = "end-user-1";
const TARGET: &str = "space-target";
const SIBLING: &str = "space-sibling";
const POLL_DEADLINE: Duration = Duration::from_secs(30);
const POLL_INTERVAL: Duration = Duration::from_millis(100);
/// The longest a derivation step may run per MiB of the memory text it
/// reads: loading a memory scans its whole text against the space's known
/// entities, properties and relations, and composing grounds every quote in
/// it, before any stage count moves.
const DERIVATION_STEP_PER_MIB: Duration = Duration::from_secs(60);

/// How long settlement may show no progress while texts of up to
/// `largest_text_bytes` are queued: the fixed poll deadline plus the longest
/// derivation step over the largest text.
fn stall_window(largest_text_bytes: usize) -> Duration {
    const MIB: u32 = 1 << 20;
    let mib = u32::try_from(largest_text_bytes.div_ceil(MIB as usize)).unwrap_or(u32::MAX);
    POLL_DEADLINE + DERIVATION_STEP_PER_MIB * mib
}

/// What a space reports outstanding: its settled watermark and the work
/// pending in each derivation stage. Settlement progresses when the
/// watermark advances or any stage's pending count falls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SettlementProgress {
    settled_through_lsn: u64,
    pending: [u64; 12],
}

impl SettlementProgress {
    fn of(status: &brain_protocol::SpaceStatusResponse) -> Self {
        Self {
            settled_through_lsn: status.settled_through_lsn,
            pending: [
                status.embedding_pending,
                status.extraction_pending,
                status.entity_resolution_pending,
                status.statement_indexing_pending,
                status.lexical_publication_pending,
                status.statement_vectors_queued,
                status.statement_vectors_in_flight,
                status.links_pending,
                status.auto_edges_pending,
                status.temporal_edges_pending,
                status.consolidation_pending,
                status.schema_rederivation.pending(),
            ],
        }
    }

    fn advanced_from(&self, earlier: &Self) -> bool {
        self.settled_through_lsn > earlier.settled_through_lsn
            || self
                .pending
                .iter()
                .zip(&earlier.pending)
                .any(|(now, then)| now < then)
    }
}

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
        client_id: "space-extraction-edges-tester".into(),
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

fn act_as_subject(space: &str, subject: &str) -> Option<ActAs> {
    Some(ActAs {
        namespace: NAMESPACE.to_owned(),
        space: space.to_owned(),
        subject: subject.to_owned(),
        grant: bits::STANDARD_SPACE,
    })
}

fn act_as(space: &str) -> Option<ActAs> {
    act_as_subject(space, SUBJECT)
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
struct ListedEntity {
    name: String,
    id: [u8; 16],
    type_id: u32,
    mentions: u32,
}

/// A service-principal connection that numbers its own streams.
struct Client {
    stream: TcpStream,
    next_stream: u32,
}

impl Client {
    async fn connect(server: &support_harness::Server) -> Self {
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

    /// A connection whose key is bound to one space of the namespace; its
    /// writes carry no `act_as` and are filed under the key's own user.
    async fn connect_space_key(server: &support_harness::Server, space: &str) -> Self {
        let token = server.mint(NAMESPACE, space_id(space), bits::FULL);
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect space key");
        handshake_as(&mut stream, &token).await;
        Self {
            stream,
            next_stream: 1,
        }
    }

    /// One request and its answer. Derivation never holds a request back and
    /// this suite stays inside the write lane's bounds, so no answer is
    /// Overloaded.
    async fn call(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        let stream_id = self.next_stream;
        self.next_stream += 2;
        let opcode = req.opcode().as_u16();
        send_frame(
            &mut self.stream,
            Frame::new(
                opcode,
                FLAG_EOS,
                stream_id,
                support_harness::operation_payload(&req, None),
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

    async fn create_space(&mut self, space: &str) {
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

    async fn encode_as(
        &mut self,
        space: &str,
        actor: Option<ActAs>,
        text: &str,
        txn_id: Option<[u8; 16]>,
    ) -> EncodeResponse {
        let request = RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 0,
            txn_id,
            source_context: None,
            act_as: actor,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        });
        match self.call(request).await {
            (_, ResponseBody::Encode(response)) => response,
            (opcode, body) => panic!("ENCODE into {space} failed: opcode={opcode} {body:?}"),
        }
    }

    async fn encode(&mut self, space: &str, text: &str) -> u128 {
        self.encode_as(space, act_as(space), text, None)
            .await
            .memory_id
    }

    async fn forget(&mut self, space: &str, memory: u128) {
        let (opcode, body) = self
            .call(RequestBody::Forget(ForgetRequest {
                memory_id: memory,
                mode: ForgetMode::Soft,
                txn_id: None,
                act_as: act_as(space),
            }))
            .await;
        assert!(
            matches!(body, ResponseBody::Forget(_)),
            "FORGET failed: opcode={opcode} {body:?}"
        );
    }

    /// The entity type ids ENTITY_TYPE_LIST reports for the space.
    async fn type_ids(&mut self, space: &str) -> BTreeSet<u32> {
        match self
            .call(RequestBody::EntityTypeList(EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: act_as(space),
            }))
            .await
        {
            (_, ResponseBody::EntityTypeList(frame)) => {
                frame.items.iter().map(|item| item.entity_type_id).collect()
            }
            (opcode, body) => panic!("ENTITY_TYPE_LIST failed: opcode={opcode} {body:?}"),
        }
    }

    /// Every entity of the space, across the types visible in its schema.
    async fn entities(&mut self, space: &str) -> Vec<ListedEntity> {
        let mut listed = Vec::new();
        for entity_type_id in self.type_ids(space).await {
            let request = RequestBody::EntityList(EntityListRequest {
                entity_type_id,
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
                        mentions: item.entity.mention_count,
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

    async fn graph_node_ids(&mut self, space: &str) -> BTreeSet<[u8; 16]> {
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
            (_, ResponseBody::GraphFetch(frame)) => frame.nodes.iter().map(|n| n.id).collect(),
            (opcode, body) => panic!("GRAPH_FETCH failed: opcode={opcode} {body:?}"),
        }
    }

    /// Poll until every name in `expected` is an entity of the space.
    async fn wait_for_names(&mut self, space: &str, expected: &[&str]) -> Vec<ListedEntity> {
        let started = Instant::now();
        loop {
            let listed = self.entities(space).await;
            let names: BTreeSet<&str> = listed.iter().map(|e| e.name.as_str()).collect();
            if expected.iter().all(|name| names.contains(name)) {
                return listed;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "{space} never extracted {expected:?}; listed {listed:?}"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Poll until the space's entities match `expected` name → mention count.
    async fn wait_for_counts(
        &mut self,
        space: &str,
        expected: &BTreeMap<&str, u32>,
    ) -> Vec<ListedEntity> {
        let started = Instant::now();
        loop {
            let listed = self.entities(space).await;
            if mention_counts(&listed) == *expected {
                return listed;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "{space} never reached {expected:?}; listed {listed:?}"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }
}

/// Name → mention count. Two entities with one name count as a failure to
/// converge.
fn mention_counts(listed: &[ListedEntity]) -> BTreeMap<&str, u32> {
    let mut counts = BTreeMap::new();
    for entity in listed {
        let previous = counts.insert(entity.name.as_str(), entity.mentions);
        assert!(
            previous.is_none(),
            "one name is held by two entities: {listed:?}"
        );
    }
    counts
}

fn names(listed: &[ListedEntity]) -> BTreeSet<&str> {
    listed.iter().map(|e| e.name.as_str()).collect()
}

fn ids(listed: &[ListedEntity]) -> BTreeSet<[u8; 16]> {
    listed.iter().map(|e| e.id).collect()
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

/// The space's active generation and its records file.
fn active_records(
    data_dir: &Path,
    space: &str,
) -> (brain_storage::SpaceIdentity, std::path::PathBuf) {
    let paths = namespace_paths(data_dir);
    let control =
        brain_metadata::MetadataDb::open(paths.metadata_db()).expect("open placement store");
    let placements =
        brain_metadata::SpacePlacements::new(control.db(), paths.uuid(), std::num::NonZeroU64::MIN)
            .expect("open space placements");
    let placement = placements
        .lookup(brain_core::SpaceId::from(space_id(space)))
        .expect("read placement")
        .expect("the space has a placement");
    assert!(matches!(
        placement.state(),
        brain_metadata::PlacementState::Active(_)
    ));
    let identity = placement.intent().identity();
    let generation =
        brain_storage::SpaceGenerationPaths::new(&data_dir.join("0"), &paths, identity)
            .expect("derive generation paths");
    let records = generation.records();
    assert!(records.is_file(), "generation records exist: {records:?}");
    (identity, records)
}

/// Rows still queued for extraction in a generation.
fn queued(records: &Path) -> u64 {
    let db = brain_metadata::MetadataDb::open(records).expect("open generation records");
    let txn = db.read_txn().expect("read generation records");
    match txn.open_table(brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE) {
        Ok(table) => table.len().expect("count queue rows"),
        Err(redb::TableError::TableDoesNotExist(_)) => 0,
        Err(error) => panic!("open extraction queue: {error}"),
    }
}

/// The settlement receipt of one memory's extraction, if any.
fn receipt(
    records: &Path,
    identity: brain_storage::SpaceIdentity,
    memory: u128,
) -> Option<brain_metadata::SpaceDerivationReceipt> {
    let db = brain_metadata::MetadataDb::open(records).expect("open generation records");
    let txn = db.read_txn().expect("read generation records");
    brain_metadata::read_space_derivation_receipt(
        &txn,
        identity,
        brain_metadata::DerivationOrigin::Extraction {
            memory_id: brain_core::MemoryId::from_raw(memory),
        },
    )
    .expect("read derivation receipt")
}

/// Extraction-origin derivation records in the shard's WAL, by memory.
fn wal_extractions(data_dir: &Path) -> BTreeMap<u128, usize> {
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

fn counts_of<'a>(pairs: &[(&'a str, u32)]) -> BTreeMap<&'a str, u32> {
    pairs.iter().copied().collect()
}

/// Boot one shard that extracts with the fixture detector and composer, its
/// queues drained or left undrained. The provider answers for as long as the
/// returned handle lives.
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
async fn forgotten_before_drain_settles_stale() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (forgotten, kept) = {
        let (server, _provider) = boot(data_dir.path(), false).await;
        let mut svc = Client::connect(&server).await;
        svc.create_space(TARGET).await;
        let forgotten = svc
            .encode(TARGET, "D. Forgotten met E. Erased on 2024-03-01.")
            .await;
        let kept = svc
            .encode(TARGET, "F. Kept met G. Stays on 2024-03-02.")
            .await;
        svc.forget(TARGET, forgotten).await;
        drop(svc);
        server.stop().await;
        (forgotten, kept)
    };
    let (identity, records) = active_records(data_dir.path(), TARGET);
    assert_eq!(
        queued(&records),
        2,
        "the backlog survives the drain-less boot"
    );

    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    let listed = svc.wait_for_names(TARGET, &["F. Kept", "G. Stays"]).await;
    assert_eq!(
        names(&listed),
        BTreeSet::from(["F. Kept", "G. Stays"]),
        "a memory forgotten before its drain contributes no entity"
    );
    let statements = svc.statements(TARGET).await;
    assert!(
        statements
            .iter()
            .all(|s| !evidence_of(s).contains(&memory_bytes(forgotten))),
        "no statement cites the forgotten memory: {statements:?}"
    );
    drop(svc);
    server.stop().await;

    assert_eq!(queued(&records), 0, "both queue rows are settled");
    let stale = receipt(&records, identity, forgotten).expect("the forgotten memory is settled");
    assert!(stale.is_stale(), "the forgotten memory settles Stale");
    assert_eq!(stale.counts(), brain_metadata::DerivedCounts::default());
    let applied = receipt(&records, identity, kept).expect("the kept memory is settled");
    assert!(!applied.is_stale());
    assert!(applied.counts().entities >= 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_names_converge_across_memories() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;
    let memories = [
        svc.encode(TARGET, "A. Johnson met B. Smith on 2024-03-01.")
            .await,
        svc.encode(TARGET, "A. Johnson visited C. Brown on 2024-03-02.")
            .await,
        svc.encode(TARGET, "B. Smith called A. Johnson on 2024-03-03.")
            .await,
    ];
    let expected = counts_of(&[("A. Johnson", 3), ("B. Smith", 2), ("C. Brown", 1)]);
    let listed = svc.wait_for_counts(TARGET, &expected).await;
    assert_eq!(ids(&listed).len(), 3, "one entity per name");
    let types = svc.type_ids(TARGET).await;
    assert!(
        listed.iter().all(|entity| types.contains(&entity.type_id)),
        "ENTITY_TYPE_LIST reports every type an entity holds: {types:?} {listed:?}"
    );

    let statements = svc.statements(TARGET).await;
    let cited: BTreeSet<[u8; 16]> = statements.iter().flat_map(evidence_of).collect();
    for memory in memories {
        assert!(
            cited.contains(&memory_bytes(memory)),
            "every memory's dated fact is filed: {statements:?}"
        );
    }
    drop(svc);
    server.stop().await;

    let (identity, records) = active_records(data_dir.path(), TARGET);
    assert_eq!(queued(&records), 0);
    for memory in memories {
        assert!(receipt(&records, identity, memory).is_some());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_pending_spaces_drain_in_isolation() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (target_memory, sibling_memory) = {
        let (server, _provider) = boot(data_dir.path(), false).await;
        let mut svc = Client::connect(&server).await;
        svc.create_space(TARGET).await;
        svc.create_space(SIBLING).await;
        let target_memory = svc
            .encode(TARGET, "H. Alpha met L. Shared on 2024-04-01.")
            .await;
        let sibling_memory = svc
            .encode(SIBLING, "J. Gamma met L. Shared on 2024-05-01.")
            .await;
        drop(svc);
        server.stop().await;
        (target_memory, sibling_memory)
    };
    assert_eq!(queued(&active_records(data_dir.path(), TARGET).1), 1);
    assert_eq!(queued(&active_records(data_dir.path(), SIBLING).1), 1);

    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    let target = svc.wait_for_names(TARGET, &["H. Alpha", "L. Shared"]).await;
    let sibling = svc
        .wait_for_names(SIBLING, &["J. Gamma", "L. Shared"])
        .await;
    assert_eq!(names(&target), BTreeSet::from(["H. Alpha", "L. Shared"]));
    assert_eq!(names(&sibling), BTreeSet::from(["J. Gamma", "L. Shared"]));
    assert!(
        ids(&target).is_disjoint(&ids(&sibling)),
        "a name shared by two spaces is two entities"
    );

    let target_statements = svc.statements(TARGET).await;
    let sibling_statements = svc.statements(SIBLING).await;
    assert!(!target_statements.is_empty() && !sibling_statements.is_empty());
    assert!(target_statements
        .iter()
        .all(|s| evidence_of(s) == [memory_bytes(target_memory)]));
    assert!(sibling_statements
        .iter()
        .all(|s| evidence_of(s) == [memory_bytes(sibling_memory)]));

    let target_nodes = svc.graph_node_ids(TARGET).await;
    let sibling_nodes = svc.graph_node_ids(SIBLING).await;
    assert!(ids(&target).is_subset(&target_nodes));
    assert!(ids(&sibling).is_subset(&sibling_nodes));
    assert!(
        target_nodes.is_disjoint(&sibling_nodes),
        "neither graph holds the other's nodes"
    );
    drop(svc);
    server.stop().await;

    assert_eq!(queued(&active_records(data_dir.path(), TARGET).1), 0);
    assert_eq!(queued(&active_records(data_dir.path(), SIBLING).1), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn transaction_members_extract_after_commit_only() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;
    // A transaction is settled under the identity of the connection that ends
    // it, so it runs on a key bound to the space.
    let mut owner = Client::connect_space_key(&server, TARGET).await;

    let aborted_txn = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, body) = owner
        .call(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: aborted_txn,
            timeout_seconds: 60,
            act_as: None,
        }))
        .await;
    assert!(
        matches!(body, ResponseBody::TxnBegin(_)),
        "{opcode} {body:?}"
    );
    let aborted = owner
        .encode_as(
            TARGET,
            None,
            "M. Aborted met Q. Unseen on 2024-06-01.",
            Some(aborted_txn),
        )
        .await
        .memory_id;
    let (opcode, body) = owner
        .call(RequestBody::TxnAbort(TxnAbortRequest {
            act_as: None,
            txn_id: aborted_txn,
        }))
        .await;
    assert!(
        matches!(body, ResponseBody::TxnAbort(_)),
        "{opcode} {body:?}"
    );

    let committed_txn = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, body) = owner
        .call(RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: committed_txn,
            timeout_seconds: 60,
            act_as: None,
        }))
        .await;
    assert!(
        matches!(body, ResponseBody::TxnBegin(_)),
        "{opcode} {body:?}"
    );
    let first = owner
        .encode_as(
            TARGET,
            None,
            "N. Committed met O. Member on 2024-06-02.",
            Some(committed_txn),
        )
        .await
        .memory_id;
    let second = owner
        .encode_as(
            TARGET,
            None,
            "N. Committed called P. Second on 2024-06-03.",
            Some(committed_txn),
        )
        .await
        .memory_id;
    let (opcode, body) = owner
        .call(RequestBody::TxnCommit(TxnCommitRequest {
            act_as: None,
            txn_id: committed_txn,
        }))
        .await;
    assert!(
        matches!(body, ResponseBody::TxnCommit(_)),
        "{opcode} {body:?}"
    );

    let expected = counts_of(&[("N. Committed", 2), ("O. Member", 1), ("P. Second", 1)]);
    svc.wait_for_counts(TARGET, &expected).await;
    let statements = svc.statements(TARGET).await;
    assert!(statements
        .iter()
        .all(|s| !evidence_of(s).contains(&memory_bytes(aborted))));
    drop((svc, owner));
    server.stop().await;

    let (identity, records) = active_records(data_dir.path(), TARGET);
    assert_eq!(queued(&records), 0);
    assert!(receipt(&records, identity, first).is_some());
    assert!(receipt(&records, identity, second).is_some());
    assert!(
        receipt(&records, identity, aborted).is_none(),
        "an aborted member is never extracted"
    );
    let wal = wal_extractions(data_dir.path());
    assert_eq!(wal.get(&first), Some(&1));
    assert_eq!(wal.get(&second), Some(&1));
    assert_eq!(wal.get(&aborted), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subjectless_delegated_encode_is_refused_and_named_sentinel_drains() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let sentinel = {
        let (server, _provider) = boot(data_dir.path(), false).await;
        let mut svc = Client::connect(&server).await;
        svc.create_space(TARGET).await;
        let (_, response) = svc
            .call(RequestBody::Encode(EncodeRequest {
                text: "U. Nobody met V. Anyone on 2024-07-01.".into(),
                session_id: 0,
                txn_id: None,
                source_context: None,
                act_as: act_as_subject(TARGET, ""),
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            }))
            .await;
        let ResponseBody::Error(error) = response else {
            panic!("expected delegated ENCODE refusal, got {response:?}");
        };
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
        let details = error
            .details
            .expect("ENCODE refusal has structured details");
        assert_eq!(details.field.as_deref(), Some("act_as.subject"));

        let sentinel = svc
            .encode(TARGET, "W. Sentinel arrived on 2024-07-02.")
            .await;
        drop(svc);
        server.stop().await;
        sentinel
    };

    let (identity, records) = active_records(data_dir.path(), TARGET);
    {
        let db = brain_metadata::MetadataDb::open(&records).expect("open generation records");
        let txn = db.read_txn().expect("read generation records");
        let memories = txn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .expect("open memories");
        assert_eq!(
            memories.len().expect("count memory rows"),
            1,
            "the named sentinel is the only stored memory"
        );
        assert!(memories
            .get(memory_bytes(sentinel))
            .expect("read sentinel row")
            .is_some());
    }
    assert_eq!(queued(&records), 1, "only the named sentinel is queued");

    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    let listed = svc.wait_for_names(TARGET, &["W. Sentinel"]).await;
    assert_eq!(
        names(&listed),
        BTreeSet::from(["W. Sentinel"]),
        "only the named sentinel contributes an entity"
    );
    drop(svc);
    server.stop().await;

    assert_eq!(queued(&records), 0, "the sentinel drains");
    let settled = receipt(&records, identity, sentinel).expect("the sentinel settles");
    assert!(!settled.is_stale(), "the sentinel extraction is applied");
    assert_eq!(
        wal_extractions(data_dir.path()),
        BTreeMap::from([(sentinel, 1)]),
        "only the named sentinel reaches extraction settlement"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restart_mid_backlog_drains_each_memory_once() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let texts = [
        "A. Johnson met B. Smith on 2024-03-01.",
        "A. Johnson visited C. Brown on 2024-03-02.",
        "B. Smith called A. Johnson on 2024-03-03.",
        "C. Brown wrote to D. White on 2024-03-04.",
    ];
    let memories = {
        let (server, _provider) = boot(data_dir.path(), false).await;
        let mut svc = Client::connect(&server).await;
        svc.create_space(TARGET).await;
        let mut memories = Vec::new();
        for text in texts {
            memories.push(svc.encode(TARGET, text).await);
        }
        assert!(
            svc.entities(TARGET).await.is_empty(),
            "nothing drains while the drain is disabled"
        );
        drop(svc);
        server.stop().await;
        memories
    };
    let (identity, records) = active_records(data_dir.path(), TARGET);
    assert_eq!(queued(&records), texts.len() as u64);
    assert!(wal_extractions(data_dir.path()).is_empty());

    let expected = counts_of(&[
        ("A. Johnson", 3),
        ("B. Smith", 2),
        ("C. Brown", 2),
        ("D. White", 1),
    ]);
    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    let drained = svc.wait_for_counts(TARGET, &expected).await;
    let drained_statements = svc.statements(TARGET).await.len();
    drop(svc);
    server.stop().await;

    assert_eq!(queued(&records), 0);
    for memory in &memories {
        assert!(receipt(&records, identity, *memory).is_some());
    }
    let wal = wal_extractions(data_dir.path());
    let once: BTreeMap<u128, usize> = memories.iter().map(|memory| (*memory, 1)).collect();
    assert_eq!(wal, once, "one derivation record per memory");

    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    assert_eq!(
        svc.entities(TARGET).await,
        drained,
        "a further restart replays nothing twice"
    );
    assert_eq!(svc.statements(TARGET).await.len(), drained_statements);
    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn space_encode_promises_embedding_edge_and_extraction_stages() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;
    let response = svc
        .encode_as(
            TARGET,
            act_as(TARGET),
            "Alice Johnson met Bob Smith at Acme Corporation on 2024-03-01.",
            None,
        )
        .await;
    assert_eq!(
        response.pending_stages,
        [
            StageKind::Embedding,
            StageKind::AutoEdge,
            StageKind::TemporalEdge,
            StageKind::Extractor
        ]
    );
    assert_eq!(response.space_id, space_id(TARGET));
    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boundary_texts_settle_without_wedging_the_queue() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (server, _provider) = boot(data_dir.path(), true).await;
    let mut svc = Client::connect(&server).await;
    svc.create_space(TARGET).await;

    let head = "Q. Longform met R. Boundary on 2024-09-01. ";
    let filler = "the meeting notes continue without naming anyone. ";
    let mut long = String::from(head);
    while long.len() + filler.len() <= brain_planner::MAX_TEXT_BYTES - 256 {
        long.push_str(filler);
    }
    let long_memory = svc.encode(TARGET, &long).await;
    let unicode_memory = svc
        .encode(
            TARGET,
            "🎉 Zoë Ångström and T. Unicode met at Café Zürich 🚀 on 2024-09-02 — 東京で会った。",
        )
        .await;
    let sentinel = svc
        .encode_as(
            TARGET,
            act_as(TARGET),
            "S. Sentinel closed the day on 2024-09-03.",
            None,
        )
        .await;
    // A wedged queue stops settlement progressing; a slow one keeps it moving.
    let window = stall_window(long.len());
    let mut last: Option<SettlementProgress> = None;
    let mut progressed = Instant::now();
    loop {
        let (_, response) = svc
            .call(RequestBody::SpaceStatus(
                brain_protocol::SpaceStatusRequest {
                    act_as: act_as(TARGET),
                },
            ))
            .await;
        let ResponseBody::SpaceStatus(status) = response else {
            panic!("SPACE_STATUS failed: {response:?}");
        };
        if status.settled_through_lsn >= sentinel.lsn {
            break;
        }
        let progress = SettlementProgress::of(&status);
        if last.is_some_and(|last| progress.advanced_from(&last)) {
            progressed = Instant::now();
        }
        last = Some(progress);
        assert!(
            progressed.elapsed() < window,
            "the boundary writes stopped settling for {window:?}: {status:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    let listed = svc
        .wait_for_names(TARGET, &["T. Unicode", "S. Sentinel"])
        .await;
    assert!(
        names(&listed).is_subset(&BTreeSet::from([
            "Q. Longform",
            "R. Boundary",
            "T. Unicode",
            "S. Sentinel"
        ])),
        "{listed:?}"
    );
    drop(svc);
    server.stop().await;

    let (identity, records) = active_records(data_dir.path(), TARGET);
    assert_eq!(queued(&records), 0, "no boundary text wedges the queue");
    let long_receipt = receipt(&records, identity, long_memory).expect("the long memory settles");
    assert!(!long_receipt.is_stale());
    let unicode_receipt =
        receipt(&records, identity, unicode_memory).expect("the unicode memory settles");
    assert!(unicode_receipt.counts().entities >= 1);
}
