#![cfg(target_os = "linux")]

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::{
    EncodeRequest, ErrorCodeWire, Frame, RecallRequest, RequestBody, ResponseBody,
    SpaceCreateRequest, WaitMode,
};
use brain_server::config;
use redb::ReadableTableMetadata;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::time::{sleep, timeout};

mod support_derived;
mod support_harness;

use support_derived::{active_records, read_one_frame, Space, FLAG_EOS};
use support_harness::{start_with_real_keystore_with_dispatcher, KeywordDispatcher};

const WRITE_SPACE: Space = Space::new("tenant_write_profile", "memories");
const RECALL_SPACE: Space = Space::new(WRITE_SPACE.namespace, "recall-profile");
const SUBJECT: &str = "writer";
const SEED: u32 = 315;
const ENCODE_FIXTURE: usize = 5;
const RECALL_FIXTURE: usize = 10;
const FIXTURE: usize = ENCODE_FIXTURE + RECALL_FIXTURE;
const ENCODE_WARMUP: usize = 2;
const ENCODE_SAMPLES: usize = 8;
const RECALL_WARMUP: usize = 10;
const RECALL_SAMPLES: usize = 200;
const CUE: &str = "cobalt";
const LIMIT: u32 = 10;
const MAX_ADMISSION_RETRIES: usize = 8;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

enum Operation {
    Hello,
    Auth(Vec<u8>),
    Create,
    Encode(String),
    Recall { cue: String, limit: u32 },
}

fn request(space: Space, subject: &str, operation: Operation) -> RequestBody {
    let act_as = space.act_as(subject);
    match operation {
        Operation::Hello => RequestBody::Hello(HelloPayload {
            client_id: "memories-write-profile".into(),
            protocol_version: brain_protocol::PROTOCOL_VERSION,
            capabilities: HelloCapabilities { streaming: true },
        }),
        Operation::Auth(token) => RequestBody::Auth(AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(token),
        }),
        Operation::Create => RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as,
            extraction: brain_protocol::ExtractionMode::Enabled,
        }),
        Operation::Encode(text) => RequestBody::Encode(EncodeRequest {
            source_context: None,
            text,
            session_id: 0,
            txn_id: None,
            act_as,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }),
        Operation::Recall { cue, limit } => RequestBody::Recall(RecallRequest {
            cue_text: cue,
            subject_name: String::new(),
            max_results: limit,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: brain_protocol::ops::memory::MemoryListStateWire::Current,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            txn_id: None,
            trace: false,
            act_as,
            scope: Default::default(),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        }),
    }
}

fn encode_request(space: Space, index: usize) -> RequestBody {
    let topic = if index < RECALL_FIXTURE || index.is_multiple_of(16) {
        CUE
    } else {
        "catalogue"
    };
    let text = format!("The {topic:9} record has reference {SEED:04}-{index:05}.");
    request(space, SUBJECT, Operation::Encode(text))
}

fn recall_request() -> RequestBody {
    request(
        RECALL_SPACE,
        SUBJECT,
        Operation::Recall {
            cue: CUE.into(),
            limit: LIMIT,
        },
    )
}

struct Client {
    stream: TcpStream,
    next_stream: u32,
    admission_retries: usize,
}

impl Client {
    async fn connect(server: &support_harness::Server) -> Self {
        let token = server.mint_with_may_act(
            "svc",
            *uuid::Uuid::now_v7().as_bytes(),
            bits::ACT_AS | bits::STANDARD_SPACE,
            vec![WRITE_SPACE.namespace.into()],
        );
        let mut client = Self {
            stream: TcpStream::connect(server.data_plane_addr)
                .await
                .expect("connect native loopback"),
            next_stream: 1,
            admission_retries: 0,
        };
        for (operation, expected) in [
            (Operation::Hello, Opcode::Welcome),
            (Operation::Auth(token), Opcode::AuthOk),
        ] {
            let request = request(WRITE_SPACE, SUBJECT, operation);
            let reply = timeout(
                REQUEST_TIMEOUT,
                client.exchange(&request, 0, request.encode()),
            )
            .await
            .expect("native handshake deadline");
            assert_eq!(reply.header.opcode_u16(), expected.as_u16());
        }
        client
    }

    async fn exchange(&mut self, request: &RequestBody, stream_id: u32, payload: Vec<u8>) -> Frame {
        let frame = Frame::new(request.opcode().as_u16(), FLAG_EOS, stream_id, payload);
        self.stream
            .write_all(&frame.encode())
            .await
            .expect("send native frame");
        read_one_frame(&mut self.stream).await
    }

    async fn call(&mut self, request: &RequestBody) -> ResponseBody {
        let stream_id = self.next_stream;
        self.next_stream += 2;
        let payload = support_harness::operation_payload(request, None);
        let reply = self.exchange(request, stream_id, payload).await;
        let opcode = Opcode::from_u16(reply.header.opcode_u16()).expect("known response opcode");
        ResponseBody::decode(opcode, support_harness::operation_response(&reply.payload))
            .expect("decode native response")
    }
}

async fn round_trip(client: &mut Client, request: RequestBody) -> (Duration, ResponseBody) {
    let start = Instant::now();
    let response = timeout(REQUEST_TIMEOUT, async {
        for attempt in 0..=MAX_ADMISSION_RETRIES {
            let response = client.call(&request).await;
            if let ResponseBody::Error(error) = &response {
                if error.code == ErrorCodeWire::Overloaded
                    && matches!(request, RequestBody::Encode(_))
                    && attempt < MAX_ADMISSION_RETRIES
                {
                    let delay = error.retry_after_ms.expect("write admission retry delay");
                    assert!(delay > 0);
                    client.admission_retries += 1;
                    sleep(Duration::from_millis(u64::from(delay))).await;
                    continue;
                }
            }
            return response;
        }
        unreachable!("final attempt returns its response");
    })
    .await
    .expect("native operation deadline");
    (start.elapsed(), response)
}

async fn encode(client: &mut Client, space: Space, index: usize) -> Duration {
    let (elapsed, response) = round_trip(client, encode_request(space, index)).await;
    let ResponseBody::Encode(ack) = response else {
        panic!("ENCODE {index} failed: {response:?}");
    };
    assert_eq!(ack.space_id, space.id());
    assert!(!ack.was_deduplicated, "fixture must append row {index}");
    assert_ne!(ack.memory_id, 0);
    elapsed
}

async fn recall(client: &mut Client) -> Duration {
    let (elapsed, response) = round_trip(client, recall_request()).await;
    let ResponseBody::Recall(reply) = response else {
        panic!("RECALL failed: {response:?}");
    };
    assert!(reply.is_final, "RECALL must finish in one response");
    assert_eq!(reply.memories.len(), LIMIT as usize);
    elapsed
}

fn assert_persisted_rows(data: &Path, space: Space, expected_rows: usize) {
    let (_, records) = active_records(data, space, None);
    let db = brain_metadata::MetadataDb::open(records).expect("open stopped generation");
    let txn = db.read_txn().expect("read checkpoint");
    let memories = txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .expect("open memories");
    assert_eq!(
        memories.len().expect("count persisted memories"),
        expected_rows as u64,
        "persisted row count for {}",
        space.name
    );
}

fn persisted_bytes(path: &Path) -> u64 {
    fs::read_dir(path)
        .expect("read fixture directory")
        .map(|entry| {
            let entry = entry.expect("read persisted entry");
            let metadata = entry.metadata().expect("stat persisted entry");
            if metadata.is_dir() {
                persisted_bytes(&entry.path())
            } else {
                assert!(
                    metadata.is_file(),
                    "unexpected entry {}",
                    entry.path().display()
                );
                metadata.len()
            }
        })
        .sum()
}

fn rss_kib() -> u64 {
    let status = fs::read_to_string("/proc/self/status").expect("read process memory status");
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .expect("VmRSS present");
    let (amount, unit) = value.trim().split_once(' ').expect("VmRSS has units");
    assert_eq!(unit.trim(), "kB");
    amount.parse().expect("numeric VmRSS")
}

fn p99_ns(mut samples: Vec<Duration>, expected_samples: usize) -> u128 {
    assert_eq!(samples.len(), expected_samples);
    let rank = (samples.len() * 99).div_ceil(100);
    samples.sort_unstable();
    samples[rank - 1].as_nanos()
}

fn request_bytes(request: &RequestBody) -> usize {
    brain_protocol::HEADER_SIZE + support_harness::operation_payload(request, None).len()
}

async fn start(data: &Path) -> support_harness::Server {
    let embedder = KeywordDispatcher::new(&[(CUE, 1), ("catalogue", 2)], [0x31; 16]);
    start_with_real_keystore_with_dispatcher(data, embedder).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_write_recall_and_storage_profile() {
    let dir = tempfile::tempdir().expect("isolated real keystore and store");
    let data = dir.path();
    let rss_start = rss_kib();
    let server = start(data).await;
    let mut client = Client::connect(&server).await;
    let create_bytes = request_bytes(&request(WRITE_SPACE, SUBJECT, Operation::Create));
    for space in [WRITE_SPACE, RECALL_SPACE] {
        let create = request(space, SUBJECT, Operation::Create);
        let (_, response) = round_trip(&mut client, create).await;
        let ResponseBody::SpaceCreate(created) = response else {
            panic!("SPACE_CREATE failed: {response:?}");
        };
        assert!(created.created);
        assert_eq!(created.space, space.name);
        assert_eq!(created.memory_count, 0);
    }
    drop(client);
    server.stop().await;
    assert_persisted_rows(data, WRITE_SPACE, 0);
    assert_persisted_rows(data, RECALL_SPACE, 0);
    let empty_bytes = persisted_bytes(data);

    let server = start(data).await;
    let mut client = Client::connect(&server).await;
    for index in 0..RECALL_FIXTURE {
        encode(&mut client, RECALL_SPACE, index).await;
    }
    for index in RECALL_FIXTURE..FIXTURE {
        encode(&mut client, WRITE_SPACE, index).await;
    }
    let seed_retries = client.admission_retries;
    let rss_seeded = rss_kib();
    drop(client);
    server.stop().await;
    assert_persisted_rows(data, WRITE_SPACE, ENCODE_FIXTURE);
    assert_persisted_rows(data, RECALL_SPACE, RECALL_FIXTURE);
    let populated_bytes = persisted_bytes(data);
    let added_bytes = populated_bytes
        .checked_sub(empty_bytes)
        .expect("populated store must grow");
    assert!(added_bytes > 0);

    let server = start(data).await;
    let mut client = Client::connect(&server).await;
    let mut recall_samples = Vec::with_capacity(RECALL_SAMPLES);
    let mut encode_samples = Vec::with_capacity(ENCODE_SAMPLES);
    for index in 0..RECALL_WARMUP + RECALL_SAMPLES {
        let elapsed = recall(&mut client).await;
        if index >= RECALL_WARMUP {
            recall_samples.push(elapsed);
        }
    }
    let rss_recall = rss_kib();
    for index in 0..ENCODE_WARMUP + ENCODE_SAMPLES {
        let elapsed = encode(&mut client, WRITE_SPACE, FIXTURE + index).await;
        if index >= ENCODE_WARMUP {
            encode_samples.push(elapsed);
        }
    }
    let timed_phase_retries = client.admission_retries;
    let rss_encode = rss_kib();
    drop(client);
    server.stop().await;
    assert_persisted_rows(
        data,
        WRITE_SPACE,
        ENCODE_FIXTURE + ENCODE_WARMUP + ENCODE_SAMPLES,
    );
    assert_persisted_rows(data, RECALL_SPACE, RECALL_FIXTURE);
    dir.close().expect("remove fixture data");

    let encode_p99 = p99_ns(encode_samples, ENCODE_SAMPLES);
    let recall_p99 = p99_ns(recall_samples, RECALL_SAMPLES);
    let encode_bytes = request_bytes(&encode_request(WRITE_SPACE, 0));
    let recall_bytes = request_bytes(&recall_request());
    println!("write_profile seed={SEED} fixture={FIXTURE} write_fixture={ENCODE_FIXTURE} recall_fixture={RECALL_FIXTURE} concurrency=1 encode_warmup={ENCODE_WARMUP} recall_warmup={RECALL_WARMUP} seed_admission_retries={seed_retries} encode_phase_admission_retries={timed_phase_retries} create_request_bytes={create_bytes} encode_request_bytes={encode_bytes} recall_request_bytes={recall_bytes}");
    println!("write_profile encode_p99_ns={encode_p99} encode_samples={ENCODE_SAMPLES} recall_p99_ns={recall_p99} recall_samples={RECALL_SAMPLES} rss_start_kib={rss_start} rss_seeded_kib={rss_seeded} rss_recall_kib={rss_recall} rss_encode_kib={rss_encode}");
    println!(
        "write_profile empty_bytes={empty_bytes} populated_bytes={populated_bytes} added_bytes={added_bytes} bytes_per_memory={:.3}",
        added_bytes as f64 / FIXTURE as f64
    );
}
