//! Latency of mixed reads and writes across several spaces on one shard.
//!
//! Each space has two writer clients (ENCODE, acknowledged) and two reader
//! clients alternating MEMORY_LIST and RECALL, all driven through `act_as` by a
//! service principal with the extractor drain off. A run serves 2 spaces, then
//! 8, each for 20 s or 2,000 operations per space, whichever comes first.
//!
//! Every operation's latency is end to end: an Overloaded answer is retried
//! after the `retry_after_ms` it carries, and the retries are inside the
//! measured time. The run reports p50, p95, p99 and max per operation type,
//! throughput, and the Overloaded answers counted. It also reports what one
//! resident space costs: process RSS, its high-water mark and open file
//! descriptors after boot, after one space is opened and read, and after 200
//! RECALLs warm it.
//!
//! The result is one JSON line, printed to stdout prefixed `BRAIN_PERF_JSON`
//! and appended to `BRAIN_PERF_OUT` (default
//! `.work/scratchpad/space-owner-registry/perf/runs.jsonl` in the work tree
//! that holds this checkout) when that work tree is reachable.
//!
//! Run on demand:
//! `cargo test -p brain-server --test space_registry_latency -- --ignored --nocapture mixed_read_write_p99`

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::error::ErrorResponse;
use brain_protocol::envelope::request::{
    EncodeRequest, RecallRequest, RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::ErrorCodeWire;
use brain_protocol::{ActAs, Frame, MemoryListDirWire, MemoryListRequest, MemoryListSortWire};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore_drain_disabled;

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "tenant_registry_latency";
const WRITERS_PER_SPACE: usize = 2;
const READERS_PER_SPACE: usize = 2;
const OPS_PER_SPACE: usize = 2_000;
const RUN_FOR: Duration = Duration::from_secs(20);
const SEED_MEMORIES_PER_SPACE: usize = 20;
const LIST_LIMIT: u32 = 50;
const RECALL_MAX_RESULTS: u32 = 10;
const WARM_RECALLS: usize = 200;
const RUN_DEADLINE: Duration = Duration::from_secs(300);
/// The wait used when an Overloaded answer names no `retry_after_ms`.
const RETRY_WITHOUT_HINT: Duration = Duration::from_millis(10);
/// The longest single wait a client honours before it retries.
const RETRY_WAIT_CAP: Duration = Duration::from_secs(1);
/// Attempts one operation makes before it is counted as abandoned.
const MAX_ATTEMPTS: u32 = 2_000;

// ---------------------------------------------------------------------------
// Wire
// ---------------------------------------------------------------------------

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
        client_id: "space-registry-latency".into(),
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
        subject: String::new(),
        grant: bits::STANDARD_SPACE,
    })
}

fn space_name(index: usize) -> String {
    format!("latency-space-{index}")
}

fn encode_request(space: &str, text: String) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        source_context: None,
        text,
        session_id: 0,
        txn_id: None,
        act_as: act_as(space),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn list_request(space: &str) -> RequestBody {
    RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit: LIST_LIMIT,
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
    })
}

fn recall_request(space: &str, cue: &str) -> RequestBody {
    RequestBody::Recall(RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: RECALL_MAX_RESULTS,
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
        include_text: false,
        txn_id: None,
        act_as: act_as(space),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    })
}

// ---------------------------------------------------------------------------
// Operations and their measurements
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Op {
    Encode,
    MemoryList,
    Recall,
}

impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::Encode => "encode",
            Op::MemoryList => "memory_list",
            Op::Recall => "recall",
        }
    }

    fn answered(self, opcode: u16) -> bool {
        let expected = match self {
            Op::Encode => Opcode::EncodeResp,
            Op::MemoryList => Opcode::MemoryListResp,
            Op::Recall => Opcode::RecallResp,
        };
        opcode == expected.as_u16()
    }
}

/// What one client observed for one operation type.
#[derive(Default)]
struct Samples {
    latencies_us: Vec<u64>,
    overloaded: u64,
    errors: u64,
    abandoned: u64,
    first_error: Option<String>,
}

impl Samples {
    fn merge(&mut self, other: Samples) {
        self.latencies_us.extend(other.latencies_us);
        self.overloaded += other.overloaded;
        self.errors += other.errors;
        self.abandoned += other.abandoned;
        if self.first_error.is_none() {
            self.first_error = other.first_error;
        }
    }

    fn report(mut self, wall: Duration) -> Value {
        self.latencies_us.sort_unstable();
        let at = |q: f64| -> Option<u64> {
            if self.latencies_us.is_empty() {
                return None;
            }
            let rank = ((q * self.latencies_us.len() as f64).ceil() as usize).max(1);
            Some(self.latencies_us[rank.min(self.latencies_us.len()) - 1])
        };
        let completed = self.latencies_us.len();
        json!({
            "completed": completed,
            "p50_us": at(0.50),
            "p95_us": at(0.95),
            "p99_us": at(0.99),
            "max_us": self.latencies_us.last(),
            "throughput_per_s": completed as f64 / wall.as_secs_f64().max(f64::MIN_POSITIVE),
            "overloaded": self.overloaded,
            "errors": self.errors,
            "abandoned": self.abandoned,
            "first_error": self.first_error,
        })
    }
}

/// One authenticated service-principal connection acting on one namespace.
struct Conn {
    stream: TcpStream,
    next_stream_id: u32,
}

impl Conn {
    async fn service(server: &support_harness::Server) -> Self {
        let token = server.mint_with_may_act(
            "svc",
            *uuid::Uuid::now_v7().as_bytes(),
            bits::ACT_AS | bits::STANDARD_SPACE,
            vec![NAMESPACE.to_owned()],
        );
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect");
        handshake_as(&mut stream, &token).await;
        Self {
            stream,
            next_stream_id: 1,
        }
    }

    async fn call_once(&mut self, req: &RequestBody) -> (u16, ResponseBody) {
        let stream_id = self.next_stream_id;
        self.next_stream_id += 2;
        let opcode = req.opcode().as_u16();
        send_frame(
            &mut self.stream,
            Frame::new(
                opcode,
                FLAG_EOS,
                stream_id,
                support_harness::operation_payload(req, None),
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
        (resp_opcode, body)
    }

    /// Run one operation to an answer, honouring every Overloaded answer's
    /// `retry_after_ms`, and record its end-to-end latency.
    async fn measured(&mut self, op: Op, req: RequestBody, samples: &mut Samples) {
        let started = Instant::now();
        for _ in 0..MAX_ATTEMPTS {
            match self.call_once(&req).await {
                (_, ResponseBody::Error(error)) if is_overloaded(&error) => {
                    samples.overloaded += 1;
                    let wait = error
                        .retry_after_ms
                        .map_or(RETRY_WITHOUT_HINT, |ms| Duration::from_millis(ms.into()));
                    tokio::time::sleep(wait.min(RETRY_WAIT_CAP)).await;
                }
                (opcode, _) if op.answered(opcode) => {
                    samples.latencies_us.push(elapsed_us(started));
                    return;
                }
                (opcode, body) => {
                    samples.errors += 1;
                    if samples.first_error.is_none() {
                        samples.first_error = Some(format!(
                            "{} answered opcode {opcode:#06x}: {body:?}",
                            op.name()
                        ));
                    }
                    return;
                }
            }
        }
        samples.abandoned += 1;
    }

    /// Run one operation to its answer, failing the run on anything else.
    async fn must(&mut self, op: Op, req: RequestBody) {
        let mut samples = Samples::default();
        self.measured(op, req, &mut samples).await;
        assert_eq!(
            samples.latencies_us.len(),
            1,
            "{} must succeed during setup: {:?}",
            op.name(),
            samples.first_error
        );
    }

    async fn create_space(&mut self, space: &str) {
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: act_as(space),
            extraction: brain_protocol::ExtractionMode::Enabled,
        });
        loop {
            match self.call_once(&request).await {
                (_, ResponseBody::Error(error)) if is_overloaded(&error) => {
                    tokio::time::sleep(RETRY_WITHOUT_HINT).await;
                }
                (opcode, ResponseBody::SpaceCreate(response))
                    if opcode == Opcode::SpaceCreateResp.as_u16() =>
                {
                    assert!(response.created, "SPACE_CREATE publishes {space}");
                    return;
                }
                (opcode, body) => {
                    panic!("SPACE_CREATE {space} failed: opcode={opcode} body={body:?}")
                }
            }
        }
    }
}

fn is_overloaded(error: &ErrorResponse) -> bool {
    error.code == ErrorCodeWire::Overloaded
}

fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

// ---------------------------------------------------------------------------
// Process footprint
// ---------------------------------------------------------------------------

/// Resident and peak memory, from `/proc/self/status`, and open descriptors.
#[derive(Clone, Copy)]
struct Footprint {
    rss_kib: u64,
    hwm_kib: u64,
    fds: u64,
}

impl Footprint {
    fn now() -> Self {
        let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
        let field = |name: &str| -> u64 {
            status
                .lines()
                .find_map(|line| line.strip_prefix(name))
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|kib| kib.parse().ok())
                .unwrap_or_else(|| panic!("{name} in /proc/self/status"))
        };
        let fds = std::fs::read_dir("/proc/self/fd")
            .expect("read /proc/self/fd")
            .count() as u64;
        Self {
            rss_kib: field("VmRSS:"),
            hwm_kib: field("VmHWM:"),
            fds,
        }
    }

    fn report(self) -> Value {
        json!({ "vm_rss_kib": self.rss_kib, "vm_hwm_kib": self.hwm_kib, "fds": self.fds })
    }
}

/// Per-slot cost of `slots` resident spaces over the `base` footprint.
fn per_slot(base: Footprint, at: Footprint, slots: u64) -> Value {
    let slots = slots.max(1) as i64;
    json!({
        "rss_kib_per_slot": (at.rss_kib as i64 - base.rss_kib as i64) / slots,
        "fds_per_slot": (at.fds as i64 - base.fds as i64) / slots,
    })
}

/// Open one idle space, read one memory, then warm it with RECALLs, recording
/// the footprint at each step. One shard serves one resident space at a time,
/// so one slot is measured.
async fn slot_footprint() -> Value {
    const SLOTS: u64 = 1;
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let mut conn = Conn::service(&server).await;
    let booted = Footprint::now();

    let space = space_name(0);
    conn.create_space(&space).await;
    conn.must(
        Op::Encode,
        encode_request(&space, "the footprint probe memory".into()),
    )
    .await;
    conn.must(Op::MemoryList, list_request(&space)).await;
    let cold = Footprint::now();

    for i in 0..WARM_RECALLS {
        conn.must(
            Op::Recall,
            recall_request(&space, &format!("footprint probe {i}")),
        )
        .await;
    }
    let warm = Footprint::now();

    drop(conn);
    server.stop().await;
    json!({
        "slots": SLOTS,
        "after_boot": booted.report(),
        "after_open": cold.report(),
        "after_warm": warm.report(),
        "cold": per_slot(booted, cold, SLOTS),
        "warm": per_slot(booted, warm, SLOTS),
    })
}

// ---------------------------------------------------------------------------
// Workload (a)
// ---------------------------------------------------------------------------

/// Claims one operation of a space's budget, while time and budget remain.
struct Budget {
    used: AtomicUsize,
    ends_at: Instant,
}

impl Budget {
    fn take(&self) -> bool {
        Instant::now() < self.ends_at && self.used.fetch_add(1, Ordering::Relaxed) < OPS_PER_SPACE
    }
}

type ClientSamples = BTreeMap<Op, Samples>;

async fn writer(mut conn: Conn, space: String, index: usize, budget: Arc<Budget>) -> ClientSamples {
    let mut samples = Samples::default();
    let mut written = 0usize;
    while budget.take() {
        let text = format!("{space} writer {index} memory {written}");
        conn.measured(Op::Encode, encode_request(&space, text), &mut samples)
            .await;
        written += 1;
    }
    BTreeMap::from([(Op::Encode, samples)])
}

async fn reader(mut conn: Conn, space: String, index: usize, budget: Arc<Budget>) -> ClientSamples {
    let mut lists = Samples::default();
    let mut recalls = Samples::default();
    let mut turn = index;
    while budget.take() {
        if turn.is_multiple_of(2) {
            conn.measured(Op::MemoryList, list_request(&space), &mut lists)
                .await;
        } else {
            let cue = format!("{space} writer {} memory", turn % WRITERS_PER_SPACE);
            conn.measured(Op::Recall, recall_request(&space, &cue), &mut recalls)
                .await;
        }
        turn += 1;
    }
    BTreeMap::from([(Op::MemoryList, lists), (Op::Recall, recalls)])
}

async fn mixed_workload(spaces: usize) -> Value {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let mut setup = Conn::service(&server).await;
    let names: Vec<String> = (0..spaces).map(space_name).collect();
    for space in &names {
        setup.create_space(space).await;
        for i in 0..SEED_MEMORIES_PER_SPACE {
            setup
                .must(
                    Op::Encode,
                    encode_request(space, format!("{space} seed memory {i}")),
                )
                .await;
        }
    }

    let mut clients = Vec::new();
    for space in &names {
        for w in 0..WRITERS_PER_SPACE {
            clients.push((Conn::service(&server).await, space.clone(), Some(w), None));
        }
        for r in 0..READERS_PER_SPACE {
            clients.push((Conn::service(&server).await, space.clone(), None, Some(r)));
        }
    }

    let started = Instant::now();
    let budgets: BTreeMap<String, Arc<Budget>> = names
        .iter()
        .map(|space| {
            let budget = Budget {
                used: AtomicUsize::new(0),
                ends_at: started + RUN_FOR,
            };
            (space.clone(), Arc::new(budget))
        })
        .collect();
    let mut tasks = Vec::new();
    for (conn, space, w, r) in clients {
        let budget = Arc::clone(&budgets[&space]);
        tasks.push(match (w, r) {
            (Some(w), _) => tokio::spawn(writer(conn, space, w, budget)),
            (_, Some(r)) => tokio::spawn(reader(conn, space, r, budget)),
            _ => unreachable!("every client is a writer or a reader"),
        });
    }
    let mut merged: ClientSamples = BTreeMap::new();
    tokio::time::timeout(RUN_DEADLINE, async {
        for task in tasks {
            for (op, samples) in task.await.expect("a client completed") {
                merged.entry(op).or_default().merge(samples);
            }
        }
    })
    .await
    .expect("the workload finishes before its deadline");
    let wall = started.elapsed();

    drop(setup);
    server.stop().await;

    let ops: serde_json::Map<String, Value> = merged
        .into_iter()
        .map(|(op, samples)| (op.name().to_owned(), samples.report(wall)))
        .collect();
    json!({
        "workload": "a",
        "spaces": spaces,
        "writers_per_space": WRITERS_PER_SPACE,
        "readers_per_space": READERS_PER_SPACE,
        "ops_per_space": OPS_PER_SPACE,
        "run_for_s": RUN_FOR.as_secs(),
        "wall_s": wall.as_secs_f64(),
        "ops": ops,
    })
}

// ---------------------------------------------------------------------------
// The record
// ---------------------------------------------------------------------------

/// Where the JSON line is appended, or `None` when the work tree's scratchpad
/// is not reachable from this checkout.
fn perf_out() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("BRAIN_PERF_OUT") {
        return Some(PathBuf::from(path));
    }
    let work_tree = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let scratchpad = work_tree.join(".work/scratchpad");
    scratchpad.is_dir().then(|| {
        scratchpad
            .join("space-owner-registry")
            .join("perf")
            .join("runs.jsonl")
    })
}

fn record(line: &str) {
    println!("BRAIN_PERF_JSON {line}");
    let Some(path) = perf_out() else {
        eprintln!("work tree scratchpad not reachable; the JSON line is on stdout only");
        return;
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).expect("create the perf directory");
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .expect("open the perf record");
    writeln!(file, "{line}").expect("append the perf record");
    eprintln!("perf record appended to {}", path.display());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "latency measurement; run on demand with --ignored --nocapture"]
async fn mixed_read_write_p99() {
    let footprint = slot_footprint().await;
    let mut workloads = Vec::new();
    for spaces in [2usize, 8] {
        let result = mixed_workload(spaces).await;
        eprintln!("workload (a) with {spaces} spaces: {result}");
        workloads.push(result);
    }

    let machine = brain_core::bounds::active();
    let registry = brain_core::bounds::space_registry_bounds(machine, machine.requests_per_shard);
    let line = json!({
        "harness": "space_registry_latency",
        "unix_time_s": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        "label": std::env::var("BRAIN_PERF_LABEL").unwrap_or_else(|_| "unlabelled".into()),
        "shards": 1,
        "extractor_drain": false,
        "requests_per_shard": machine.requests_per_shard,
        "space_registry_bounds": registry,
        "slot_footprint": footprint,
        "workloads": workloads,
    });
    record(&line.to_string());

    for workload in &workloads {
        for (op, report) in workload["ops"].as_object().expect("ops by type") {
            assert!(
                report["completed"].as_u64().unwrap_or(0) > 0,
                "{op} completed no operation in {workload}"
            );
        }
    }
}
