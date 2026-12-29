//! Extractor lifecycle exit integration test.
//!
//! Exercises the extractor lifecycle end-to-end on a created space:
//! - System schema seeds the `brain.classifier` and `brain.llm_predicate`
//!   stages; the space declares the extraction fixture schema.
//! - ENCODE memories naming an initials-form person (`A. Cooper`), which the
//!   fixture detector finds and the fixture composer cites in a fact.
//! - Extraction is async: the per-shard worker drains the space's queue
//!   through the space owner, so the test polls the space's own reads until
//!   both memories are derived, and only then shuts down.
//! - Verify each memory's derivation attributes at least one entity to it and
//!   the detected names are the space's entities.
//! - After shutdown, verify the WAL carries exactly one extraction derivation
//!   record per memory: the space derivation is the durable record that an
//!   extraction committed.

#![cfg(target_os = "linux")]

use brain_protocol::Known;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EntityListRequest, EntityTypeListRequest, Frame, MemoryListDirWire, MemoryListItem,
    MemoryListRequest, MemoryListSortWire, StageKind,
};
use brain_storage::wal::payload::{SpaceDerivationOrigin, SpaceDerivationPayload};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_compose;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use tempfile::TempDir;

const FLAG_EOS: u8 = 1 << 7;
const POLL_DEADLINE: Duration = Duration::from_secs(60);
const POLL_INTERVAL: Duration = Duration::from_millis(200);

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
        .expect("decode header")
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
        client_id: "extraction-durability-test".into(),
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

fn encode_request(text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

/// A connection that numbers its own streams and retries a request the space
/// owner answers with "busy, retry after" (it is committing a derivation).
/// Every request here is a read or carries a request id.
struct Client {
    stream: TcpStream,
    next_stream: u32,
}

impl Client {
    async fn call(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        let started = Instant::now();
        loop {
            let stream_id = self.next_stream;
            self.next_stream += 2;
            let (opcode, body) = round_trip(&mut self.stream, stream_id, req.clone()).await;
            let retry_after = match &body {
                ResponseBody::Error(error) => error.retry_after_ms,
                _ => None,
            };
            match retry_after {
                Some(wait_ms) if started.elapsed() < POLL_DEADLINE => {
                    tokio::time::sleep(Duration::from_millis(u64::from(wait_ms).min(1000))).await;
                }
                _ => return (opcode, body),
            }
        }
    }

    async fn create_space(&mut self) {
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        });
        match self.call(request).await {
            (_, ResponseBody::SpaceCreate(created)) => assert!(created.created),
            (opcode, other) => panic!("SPACE_CREATE failed: opcode={opcode} {other:?}"),
        }
        let (_, declared) = self.call(support_compose::declare("test", None)).await;
        support_compose::assert_declared(&declared);
    }

    async fn encode(&mut self, text: &str) -> u128 {
        match self.call(encode_request(text)).await {
            (opcode, ResponseBody::Encode(response)) => {
                assert_eq!(opcode, Opcode::EncodeResp.as_u16());
                assert!(!response.was_deduplicated);
                assert_eq!(
                    response.pending_stages,
                    [
                        StageKind::Embedding,
                        StageKind::AutoEdge,
                        StageKind::TemporalEdge,
                        StageKind::Extractor
                    ],
                    "a space memory promises its derivation stages"
                );
                response.memory_id
            }
            (opcode, other) => panic!("ENCODE failed: opcode={opcode} {other:?}"),
        }
    }

    async fn memories(&mut self) -> Vec<MemoryListItem> {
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
            act_as: None,
        });
        match self.call(request).await {
            (_, ResponseBody::MemoryList(page)) => page.items,
            (opcode, other) => panic!("MEMORY_LIST failed: opcode={opcode} {other:?}"),
        }
    }

    /// Every entity name the space lists, across every entity type.
    async fn entity_names(&mut self) -> Vec<String> {
        let types = match self
            .call(RequestBody::EntityTypeList(EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: None,
            }))
            .await
        {
            (_, ResponseBody::EntityTypeList(frame)) => frame.items,
            (opcode, other) => panic!("ENTITY_TYPE_LIST failed: opcode={opcode} {other:?}"),
        };
        let mut names = Vec::new();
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
                act_as: None,
            });
            match self.call(request).await {
                (_, ResponseBody::EntityList(frame)) => names.extend(
                    frame
                        .items
                        .into_iter()
                        .filter_map(|item| item.entity.canonical_name),
                ),
                (opcode, other) => panic!("ENTITY_LIST failed: opcode={opcode} {other:?}"),
            }
        }
        names
    }

    /// Block until every memory's derivation attributes at least one entity to
    /// it, or the deadline passes. Returns the entity count per memory.
    async fn wait_for_derivations(&mut self, memories: &[u128]) -> BTreeMap<u128, u64> {
        let started = Instant::now();
        loop {
            let counts: BTreeMap<u128, u64> = self
                .memories()
                .await
                .into_iter()
                .filter(|item| memories.contains(&item.memory_id))
                .filter_map(|item| {
                    assert_eq!(item.created_at, None, "undated memory {}", item.memory_id);
                    assert!(
                        item.ingested_at > 0,
                        "ingestion stamp for {}",
                        item.memory_id
                    );
                    match item.counts {
                        Known::Exact { value } => Some((item.memory_id, value.entities)),
                        Known::Unknown { .. } => None,
                    }
                })
                .collect();
            if counts.len() == memories.len() && counts.values().all(|count| *count > 0) {
                return counts;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "the extractor never derived every memory: {counts:?}"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }
}

/// Extraction-origin derivation records in the shard's WAL, by memory.
///
/// MUST be called after `Server::stop()`, once the shard released its WAL.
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

// ---------------------------------------------------------------------------
// Phase exit lifecycle test.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn encode_dispatches_builtin_extractors_and_derives_the_space_graph() {
    let data_dir = TempDir::new().expect("tmp");
    let provider = support_compose::composer().await;
    let server = support_compose::start(
        data_dir.path(),
        "test",
        &provider,
        support_harness::stub_dispatcher(),
        |spawn| spawn,
    )
    .await;
    let mut stream = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut stream, &server.token).await;
    let mut client = Client {
        stream,
        next_stream: 1,
    };
    client.create_space().await;

    // 1. ENCODE a memory naming an initials-form person, then a second one.
    let memory1 = client
        .encode("A. Cooper attended the planning session")
        .await;
    let memory2 = client.encode("B. Smith showed up to the meeting").await;

    // 2. Extraction is asynchronous: ENCODE queues each memory in the space,
    //    and the extractor worker derives it through the space owner. Wait on
    //    the space's own answer that both derivations attribute an entity to
    //    their memory.
    let counts = client.wait_for_derivations(&[memory1, memory2]).await;
    assert!(
        counts.values().all(|count| *count >= 1),
        "extraction surfaces at least one entity per memory: {counts:?}"
    );

    // 3. The detected names are the space's entities.
    let names = client.entity_names().await;
    for expected in ["A. Cooper", "B. Smith"] {
        assert!(
            names.iter().any(|name| name == expected),
            "{expected} must be a space entity: {names:?}"
        );
    }

    drop(client);
    server.stop().await;

    // 4. Each memory's extraction committed exactly one derivation record.
    assert_eq!(
        wal_extractions(data_dir.path()),
        BTreeMap::from([(memory1, 1), (memory2, 1)]),
        "one extraction derivation record per memory"
    );
}
