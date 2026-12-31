//! Fan-out ENCODE to one space.
//!
//! Many clients write to the same space at once, each sending its next
//! ENCODE as soon as the previous one is answered or refused. Every write is
//! acknowledged, each at its own LSN, and the space applies them in the order
//! their records were logged: memory identifiers rise with the LSNs. Nothing
//! is lost: listing the space afterwards finds every acknowledged memory.
//!
//! Writes to different spaces of one shard share the WAL's syncs: far fewer
//! syncs than writes reach the device.
//!
//! An answer is never sent before the write's record is durable: a shard that
//! pauses right after the first sync of a space's records answers none of the
//! writes in flight, and the records that synced are replayed at restart. A
//! process that dies while writes are being acknowledged keeps every write it
//! acknowledged.
//!
//! The ignored `fan_out_ack_latency_by_width` reports, for 1, 8, 64 and 512
//! concurrent writers, end-to-end ack latency (p50/p99/max, Overloaded retries
//! included), writes per second, the per-stage mean the response receipts
//! carry, the lane's wait/service/append means from `/metrics`, the WAL
//! syncs the run took, and process RSS. One `BRAIN_PERF_JSON` line per width; nothing about its numbers is
//! asserted. Run on demand:
//! `cargo test -p brain-server --test space_write_fanout -- --ignored --nocapture fan_out_ack_latency_by_width`

#![cfg(target_os = "linux")]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::envelope::ResponseEnvelope;
use brain_protocol::receipt::Stage;
use brain_protocol::shared::enums::ErrorCodeWire;
use brain_protocol::{Frame, MemoryListDirWire, MemoryListRequest, MemoryListSortWire};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::tcp::OwnedReadHalf;
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore_with_dispatcher_drain_disabled;

const FLAG_EOS: u8 = 1 << 7;
/// Writes one connection keeps in flight at most; a connection never keeps
/// more than the server admits on one connection.
const STREAMS_PER_CONNECTION: usize = 8;
/// Connections one test client opens; the server's per-peer cap is 64.
const MAX_CONNECTIONS: usize = 64;
/// The wait used when an Overloaded answer names no `retry_after_ms`.
const RETRY_WITHOUT_HINT: Duration = Duration::from_millis(10);
/// Attempts one write makes before the run fails.
const MAX_ATTEMPTS: u32 = 10_000;
/// The longest a whole fan-out may take before the run fails.
const RUN_DEADLINE: Duration = Duration::from_secs(300);
/// The WAL sync count is process-wide: tests that measure it hold this so
/// no other test's syncs land in their count.
static SYNC_COUNT: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
/// Text bytes of one memory: a conversation turn of a few hundred words.
const TURN_BYTES: usize = 1_600;
/// One embedding provider round trip.
const PROVIDER_ROUND_TRIP: Duration = Duration::from_millis(40);
const LIST_PAGE: u32 = 100;

/// Writes one connection keeps in flight: [`STREAMS_PER_CONNECTION`], or
/// fewer when the server admits fewer concurrent requests per connection on
/// this machine.
fn streams_per_connection() -> usize {
    STREAMS_PER_CONNECTION
        .min(brain_core::bounds::active().max_dispatched_requests)
        .max(1)
}

// ---------------------------------------------------------------------------
// Embedding provider
// ---------------------------------------------------------------------------

/// An embedding provider that answers every call after one network round
/// trip, with a distinct vector per text, and counts its calls and rows.
struct RoundTripProvider {
    round_trip: Duration,
    calls: AtomicU64,
    rows: AtomicU64,
}

impl RoundTripProvider {
    fn new(round_trip: Duration) -> Arc<Self> {
        Arc::new(Self {
            round_trip,
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
        })
    }

    async fn answer(&self, texts: &[&str]) -> Vec<[f32; VECTOR_DIM]> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(texts.len() as u64, Ordering::Relaxed);
        let (done, waited) = flume::bounded::<()>(1);
        let round_trip = self.round_trip;
        std::thread::spawn(move || {
            std::thread::sleep(round_trip);
            let _ = done.send(());
        });
        let _ = waited.recv_async().await;
        texts.iter().map(|text| vector_of(text)).collect()
    }
}

fn vector_of(text: &str) -> [f32; VECTOR_DIM] {
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    let mut vector = [0.0; VECTOR_DIM];
    vector[(hash % VECTOR_DIM as u64) as usize] = 1.0;
    vector
}

impl Dispatcher for RoundTripProvider {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok(self.answer(&[text]).await.remove(0)) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(self.answer(texts).await) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0x5A; 16]
    }
}

// ---------------------------------------------------------------------------
// Wire: one multiplexed connection
// ---------------------------------------------------------------------------

async fn read_frame(stream: &mut (impl AsyncReadExt + Unpin)) -> Option<Frame> {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.ok()?;
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("frame header")
        .payload_len_u32() as usize;
    let mut buf = vec![0u8; brain_protocol::HEADER_SIZE + payload_len];
    buf[..brain_protocol::HEADER_SIZE].copy_from_slice(&header);
    stream
        .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
        .await
        .ok()?;
    let (frame, _) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    Some(frame)
}

async fn handshake(stream: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "space-write-fanout".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    };
    let frame = Frame::new(
        Opcode::Hello.as_u16(),
        FLAG_EOS,
        0,
        RequestBody::Hello(hello).encode(),
    );
    stream.write_all(&frame.encode()).await.expect("hello");
    let welcome = read_frame(stream).await.expect("welcome");
    assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
    let auth = AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token.to_vec()),
    };
    let frame = Frame::new(
        Opcode::Auth.as_u16(),
        FLAG_EOS,
        0,
        RequestBody::Auth(auth).encode(),
    );
    stream.write_all(&frame.encode()).await.expect("auth");
    let ok = read_frame(stream).await.expect("auth reply");
    assert_eq!(ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

/// One answer: its opcode, body and the stage timings its receipt carries.
struct Answer {
    opcode: u16,
    body: ResponseBody,
    stages_us: Vec<(usize, u64)>,
}

type Pending = Arc<Mutex<HashMap<u32, flume::Sender<Answer>>>>;

/// A connection carrying many requests at once: a writer task sends frames
/// in order and a reader task routes each answer to its stream.
#[derive(Clone)]
struct Conn {
    outgoing: flume::Sender<Vec<u8>>,
    pending: Pending,
    next_stream: Arc<AtomicU64>,
    /// One permit per request in flight on this connection.
    streams: Arc<tokio::sync::Semaphore>,
}

impl Conn {
    async fn open(server: &support_harness::Server) -> Self {
        Self::open_as(server, &server.token).await
    }

    async fn open_as(server: &support_harness::Server, token: &[u8]) -> Self {
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect");
        stream.set_nodelay(true).expect("nodelay");
        handshake(&mut stream, token).await;
        let (read, mut write) = stream.into_split();
        let (outgoing, frames) = flume::unbounded::<Vec<u8>>();
        tokio::spawn(async move {
            while let Ok(bytes) = frames.recv_async().await {
                if write.write_all(&bytes).await.is_err() {
                    return;
                }
            }
        });
        let pending: Pending = Arc::default();
        tokio::spawn(route_answers(read, Arc::clone(&pending)));
        Self {
            outgoing,
            pending,
            next_stream: Arc::new(AtomicU64::new(1)),
            streams: Arc::new(tokio::sync::Semaphore::new(streams_per_connection())),
        }
    }

    async fn call(&self, request: &RequestBody) -> Answer {
        let _stream = self
            .streams
            .acquire()
            .await
            .expect("the connection's stream permits stay open");
        let stream_id =
            u32::try_from(self.next_stream.fetch_add(2, Ordering::Relaxed)).expect("stream id");
        let (reply, answer) = flume::bounded(1);
        self.pending
            .lock()
            .expect("pending")
            .insert(stream_id, reply);
        let frame = Frame::new(
            request.opcode().as_u16(),
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(request, None),
        );
        self.outgoing.send(frame.encode()).expect("writer task");
        answer.recv_async().await.expect("an answer on the stream")
    }
}

async fn route_answers(mut read: OwnedReadHalf, pending: Pending) {
    while let Some(frame) = read_frame(&mut read).await {
        let opcode = frame.header.opcode_u16();
        let (envelope, body) =
            ResponseEnvelope::decode_prefix(&frame.payload).expect("decode the response envelope");
        let body = ResponseBody::decode(Opcode::from_u16(opcode).expect("known opcode"), body)
            .expect("decode response");
        let stages_us = envelope.receipt.stages_us.iter().collect();
        let waiter = pending
            .lock()
            .expect("pending")
            .remove(&frame.header.stream_id_u32());
        if let Some(waiter) = waiter {
            let _ = waiter.send(Answer {
                opcode,
                body,
                stages_us,
            });
        }
    }
}

fn encode_request(text: String) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        source_context: None,
        text,
        session_id: 0,
        txn_id: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn turn_text(round: &str, index: usize) -> String {
    let lead = format!("fan-out {round} write {index}: ");
    let filler = "the shipment cleared customs and the receiving dock signed for it ";
    let mut text = lead;
    while text.len() < TURN_BYTES {
        text.push_str(filler);
    }
    text.truncate(TURN_BYTES);
    text
}

async fn create_space(conn: &Conn) {
    let created = conn
        .call(&RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: Default::default(),
        }))
        .await;
    assert!(
        matches!(&created.body, ResponseBody::SpaceCreate(created) if created.created),
        "SPACE_CREATE failed: {:?}",
        created.body
    );
}

// ---------------------------------------------------------------------------
// The fan-out
// ---------------------------------------------------------------------------

/// One write's outcome as its client saw it.
struct Acked {
    lsn: u64,
    memory_id: u128,
    latency: Duration,
    overloaded: u32,
    stages_us: Vec<(usize, u64)>,
}

/// Send one ENCODE until it is acknowledged, honouring each Overloaded
/// answer's retry hint. Any other answer fails the run.
async fn write_until_acked(conn: Conn, text: String) -> Acked {
    let request = encode_request(text);
    let started = Instant::now();
    let mut overloaded = 0;
    for _ in 0..MAX_ATTEMPTS {
        let answer = conn.call(&request).await;
        match answer.body {
            ResponseBody::Encode(response) if answer.opcode == Opcode::EncodeResp.as_u16() => {
                return Acked {
                    lsn: response.lsn,
                    memory_id: response.memory_id,
                    latency: started.elapsed(),
                    overloaded,
                    stages_us: answer.stages_us,
                };
            }
            ResponseBody::Error(error) if error.code == ErrorCodeWire::Overloaded => {
                overloaded += 1;
                let wait = error
                    .retry_after_ms
                    .map_or(RETRY_WITHOUT_HINT, |ms| Duration::from_millis(ms.into()));
                tokio::time::sleep(wait).await;
            }
            other => panic!("ENCODE answered {}: {other:?}", answer.opcode),
        }
    }
    panic!("ENCODE was refused {MAX_ATTEMPTS} times");
}

/// `width` writers, spread over up to 64 connections, each sending one
/// ENCODE at once; every write is retried until acknowledged.
async fn fan_out(conns: &[Conn], round: &str, width: usize) -> (Vec<Acked>, Duration) {
    let started = Instant::now();
    let writers: Vec<_> = (0..width)
        .map(|index| {
            let conn = conns[index % conns.len()].clone();
            tokio::spawn(write_until_acked(conn, turn_text(round, index)))
        })
        .collect();
    let mut acked = Vec::with_capacity(width);
    for writer in writers {
        let outcome = tokio::time::timeout(RUN_DEADLINE, writer)
            .await
            .expect("the fan-out finished before its deadline")
            .expect("writer task");
        acked.push(outcome);
    }
    (acked, started.elapsed())
}

async fn connections(server: &support_harness::Server, width: usize) -> Vec<Conn> {
    let count = width
        .div_ceil(streams_per_connection())
        .clamp(1, MAX_CONNECTIONS);
    let mut conns = Vec::with_capacity(count);
    for _ in 0..count {
        conns.push(Conn::open(server).await);
    }
    conns
}

/// Every memory the space lists, oldest first.
async fn listed_memories(conn: &Conn) -> Vec<u128> {
    let mut ids = Vec::new();
    let mut cursor = Vec::new();
    loop {
        let answer = conn
            .call(&RequestBody::MemoryList(MemoryListRequest {
                sort: MemoryListSortWire::Created,
                dir: MemoryListDirWire::Asc,
                limit: LIST_PAGE,
                cursor: cursor.clone(),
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
            }))
            .await;
        let ResponseBody::MemoryList(page) = answer.body else {
            panic!("MEMORY_LIST answered {}: {:?}", answer.opcode, answer.body);
        };
        ids.extend(page.items.iter().map(|item| item.memory_id));
        if page.next_cursor.is_empty() {
            return ids;
        }
        cursor = page.next_cursor;
    }
}

/// 512 writers writing to one space at once are all acknowledged, each at an
/// LSN of its own; the space applies them in LSN order and lists every one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fan_out_writes_to_one_space_all_ack_in_log_order() {
    const WIDTH: usize = 512;
    let _counting = SYNC_COUNT.lock().await;
    let data_dir = tempfile::tempdir().expect("data dir");
    let provider = RoundTripProvider::new(Duration::ZERO);
    let server =
        start_with_real_keystore_with_dispatcher_drain_disabled(data_dir.path(), provider).await;
    let conns = connections(&server, WIDTH).await;
    create_space(&conns[0]).await;

    let syncs_before = brain_storage::wal::wal_syncs();
    let (mut acked, _) = fan_out(&conns, "order", WIDTH).await;
    let syncs = brain_storage::wal::wal_syncs() - syncs_before;
    assert_eq!(acked.len(), WIDTH, "every write is answered");
    assert!(
        syncs < WIDTH as u64,
        "{WIDTH} writes took {syncs} WAL syncs: concurrent writes share syncs"
    );
    println!("{WIDTH} writes to one space took {syncs} WAL syncs");
    acked.sort_by_key(|write| write.lsn);
    assert!(
        acked.windows(2).all(|pair| pair[0].lsn < pair[1].lsn),
        "every acknowledged write has an LSN of its own"
    );
    assert!(
        acked
            .windows(2)
            .all(|pair| pair[0].memory_id < pair[1].memory_id),
        "memories are applied in the order their records were logged"
    );

    let mut listed = listed_memories(&conns[0]).await;
    listed.sort_unstable();
    let mut written: Vec<_> = acked.iter().map(|write| write.memory_id).collect();
    written.sort_unstable();
    assert_eq!(listed, written, "the space lists every acknowledged write");
    server.stop().await;
}

/// Writers to two spaces of one shard at once, behind one embedding
/// provider: every write is acknowledged in its own space's LSN order, and
/// the two spaces' records share the WAL's syncs, so the shard syncs fewer
/// times than it acknowledges writes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_to_two_spaces_of_one_shard_share_syncs() {
    const WIDTH: usize = 128;
    let _counting = SYNC_COUNT.lock().await;
    let data_dir = tempfile::tempdir().expect("data dir");
    let server = start_with_real_keystore_with_dispatcher_drain_disabled(
        data_dir.path(),
        RoundTripProvider::new(PROVIDER_ROUND_TRIP),
    )
    .await;
    let mut spaces = Vec::new();
    for space in [[0x31; 16], [0x32; 16]] {
        let token = server.mint(
            "test",
            space,
            brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::RESOLVE,
        );
        let mut conns = Vec::new();
        for _ in 0..WIDTH.div_ceil(streams_per_connection()) {
            conns.push(Conn::open_as(&server, &token).await);
        }
        create_space(&conns[0]).await;
        spaces.push(conns);
    }

    let syncs_before = brain_storage::wal::wal_syncs();
    let (first, second) = tokio::join!(
        fan_out(&spaces[0], "space-a", WIDTH),
        fan_out(&spaces[1], "space-b", WIDTH)
    );
    let syncs = brain_storage::wal::wal_syncs() - syncs_before;
    let writes = (2 * WIDTH) as u64;
    assert!(
        syncs < writes,
        "{writes} writes to two spaces took {syncs} WAL syncs"
    );
    println!("{writes} writes to two spaces took {syncs} WAL syncs");
    for (mut acked, conns) in [(first.0, &spaces[0]), (second.0, &spaces[1])] {
        assert_eq!(acked.len(), WIDTH, "every write is answered");
        acked.sort_by_key(|write| write.lsn);
        assert!(
            acked
                .windows(2)
                .all(|pair| pair[0].lsn < pair[1].lsn && pair[0].memory_id < pair[1].memory_id),
            "each space applies its writes in LSN order"
        );
        let mut listed = listed_memories(&conns[0]).await;
        listed.sort_unstable();
        let mut written: Vec<_> = acked.iter().map(|write| write.memory_id).collect();
        written.sort_unstable();
        assert_eq!(listed, written, "each space lists every acknowledged write");
    }
    server.stop().await;
}

// ---------------------------------------------------------------------------
// Durability before the answer
// ---------------------------------------------------------------------------

#[cfg(feature = "wal-crash-test-hooks")]
mod crash {
    use std::path::Path;

    use super::support_harness::{
        start_with_real_keystore_with_dispatcher,
        start_with_real_keystore_with_dispatcher_paused_after_sync,
    };
    use super::*;

    const CHILD_ENV: &str = "BRAIN_SPACE_WRITE_FANOUT_CHILD";
    const CHILD_TEST: &str = "crash::fan_out_crash_child";
    const MARKER: &str = "space-write-fanout.marker";
    const ACKS: &str = "space-write-fanout.acks";
    /// Below one connection's request cap.
    const WIDTH: usize = 12;
    /// The space every run of the crash test writes, the same across boots.
    const SPACE: [u8; 16] = [0x77; 16];
    const SETTLE: Duration = Duration::from_millis(500);
    const DEADLINE: Duration = Duration::from_secs(60);

    /// A connection to [`SPACE`] holding every permission.
    async fn open_space(server: &support_harness::Server) -> Conn {
        let token = server.mint(
            "test",
            SPACE,
            brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::RESOLVE,
        );
        Conn::open_as(server, &token).await
    }

    struct KillOnDrop(std::process::Child);

    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    /// The crashing child: pauses after the first sync of the space's
    /// records, sends `WIDTH` writes at once, and once a record has synced
    /// records how many answers had arrived, then exits without applying.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fan_out_crash_child() {
        let Ok(data_dir) = std::env::var(CHILD_ENV) else {
            return;
        };
        let data_dir = Path::new(&data_dir);
        let marker = data_dir.join(MARKER);
        let server = start_with_real_keystore_with_dispatcher_paused_after_sync(
            data_dir,
            &marker,
            RoundTripProvider::new(Duration::ZERO),
            |spawn| spawn.with_fixture_extractor_drain_disabled(),
        )
        .await;
        let conn = open_space(&server).await;
        assert!(
            listed_memories(&conn).await.is_empty(),
            "the space opens empty"
        );
        let answered = Arc::new(AtomicU64::new(0));
        for index in 0..WIDTH {
            let conn = conn.clone();
            let answered = Arc::clone(&answered);
            tokio::spawn(async move {
                let answer = conn.call(&encode_request(turn_text("crash", index))).await;
                if answer.opcode == Opcode::EncodeResp.as_u16() {
                    answered.fetch_add(1, Ordering::SeqCst);
                }
            });
        }
        let started = Instant::now();
        while !marker.is_file() {
            assert!(started.elapsed() < DEADLINE, "no write record synced");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        tokio::time::sleep(SETTLE).await;
        std::fs::write(
            data_dir.join(ACKS),
            answered.load(Ordering::SeqCst).to_string(),
        )
        .expect("record the answers seen");
        std::process::exit(0);
    }

    /// No write is answered before its record is durable, and every write
    /// whose record synced before the crash is applied by replay.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fan_out_writes_are_answered_only_after_their_record_syncs() {
        let data_dir = tempfile::tempdir().expect("data dir");
        {
            let server = start_with_real_keystore_with_dispatcher(
                data_dir.path(),
                RoundTripProvider::new(Duration::ZERO),
            )
            .await;
            create_space(&open_space(&server).await).await;
            server.stop().await;
        }

        let mut child = KillOnDrop(
            std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", CHILD_TEST, "--nocapture"])
                .env(CHILD_ENV, data_dir.path())
                .spawn()
                .expect("start the crashing child"),
        );
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.0.try_wait().expect("poll child") {
                break status;
            }
            assert!(started.elapsed() < DEADLINE * 2, "the child never synced");
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        assert!(status.success(), "the child exited with {status}");
        let synced: u64 = std::fs::read_to_string(data_dir.path().join(MARKER))
            .expect("the synced LSN")
            .trim()
            .parse()
            .expect("an LSN");
        let answered: u64 = std::fs::read_to_string(data_dir.path().join(ACKS))
            .expect("the answers seen")
            .trim()
            .parse()
            .expect("a count");
        assert_eq!(answered, 0, "a write was answered before its record synced");
        assert!(synced > 0, "a record synced");

        let server = start_with_real_keystore_with_dispatcher_drain_disabled(
            data_dir.path(),
            RoundTripProvider::new(Duration::ZERO),
        )
        .await;
        let listed = listed_memories(&open_space(&server).await).await;
        assert!(
            !listed.is_empty(),
            "replay applies the writes whose records synced"
        );
        println!(
            "crash after the first sync at LSN {synced}: {} of {WIDTH} writes replayed",
            listed.len()
        );
        server.stop().await;
    }

    const ACKED_CHILD_ENV: &str = "BRAIN_SPACE_WRITE_FANOUT_ACKED_CHILD";
    const ACKED_CHILD_TEST: &str = "crash::acknowledged_writes_crash_child";
    const ACKED: &str = "space-write-fanout.acked";
    /// Writes the dying child keeps in flight.
    const ACKED_WIDTH: usize = 128;
    /// Acknowledgements the child records before it dies.
    const CRASH_AFTER: usize = 40;

    /// The dying child: sends `ACKED_WIDTH` writes at once, records the
    /// memory of each of the first `CRASH_AFTER` acknowledgements, then exits
    /// at once with the rest still in flight.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn acknowledged_writes_crash_child() {
        let Ok(data_dir) = std::env::var(ACKED_CHILD_ENV) else {
            return;
        };
        let data_dir = Path::new(&data_dir);
        let server = start_with_real_keystore_with_dispatcher_drain_disabled(
            data_dir,
            RoundTripProvider::new(Duration::ZERO),
        )
        .await;
        let mut conns = Vec::new();
        for _ in 0..ACKED_WIDTH.div_ceil(streams_per_connection()) {
            conns.push(open_space(&server).await);
        }
        let (acked_tx, acked_rx) = flume::unbounded::<u128>();
        for index in 0..ACKED_WIDTH {
            let conn = conns[index % conns.len()].clone();
            let acked_tx = acked_tx.clone();
            tokio::spawn(async move {
                let answer = conn.call(&encode_request(turn_text("acked", index))).await;
                if let ResponseBody::Encode(response) = answer.body {
                    let _ = acked_tx.send(response.memory_id);
                }
            });
        }
        let mut acked = String::new();
        for _ in 0..CRASH_AFTER {
            let memory = tokio::time::timeout(DEADLINE, acked_rx.recv_async())
                .await
                .expect("writes are acknowledged")
                .expect("a writer");
            acked.push_str(&format!("{memory}\n"));
        }
        std::fs::write(data_dir.join(ACKED), acked).expect("record the acknowledged writes");
        std::process::exit(0);
    }

    /// A process that dies while writes are being acknowledged keeps every
    /// write it acknowledged: replay at restart lists each one.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_acknowledged_write_survives_the_process_dying() {
        let data_dir = tempfile::tempdir().expect("data dir");
        {
            let server = start_with_real_keystore_with_dispatcher(
                data_dir.path(),
                RoundTripProvider::new(Duration::ZERO),
            )
            .await;
            create_space(&open_space(&server).await).await;
            server.stop().await;
        }

        let mut child = KillOnDrop(
            std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", ACKED_CHILD_TEST, "--nocapture"])
                .env(ACKED_CHILD_ENV, data_dir.path())
                .spawn()
                .expect("start the dying child"),
        );
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.0.try_wait().expect("poll child") {
                break status;
            }
            assert!(started.elapsed() < DEADLINE * 2, "the child never died");
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        assert!(status.success(), "the child exited with {status}");
        let acked: Vec<u128> = std::fs::read_to_string(data_dir.path().join(ACKED))
            .expect("the acknowledged writes")
            .lines()
            .map(|line| line.parse().expect("a memory id"))
            .collect();
        assert_eq!(acked.len(), CRASH_AFTER);

        let server = start_with_real_keystore_with_dispatcher_drain_disabled(
            data_dir.path(),
            RoundTripProvider::new(Duration::ZERO),
        )
        .await;
        let listed: std::collections::HashSet<u128> = listed_memories(&open_space(&server).await)
            .await
            .into_iter()
            .collect();
        let lost: Vec<_> = acked
            .iter()
            .filter(|memory| !listed.contains(memory))
            .collect();
        assert!(
            lost.is_empty(),
            "acknowledged writes lost at restart: {lost:?}"
        );
        println!(
            "{} of {ACKED_WIDTH} writes survived; all {CRASH_AFTER} acknowledged ones did",
            listed.len()
        );
        server.stop().await;
    }
}

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

fn percentile(sorted: &[Duration], q: f64) -> f64 {
    let rank = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1].as_secs_f64() * 1_000.0
}

fn rss_bytes(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                line.strip_prefix(field)
                    .and_then(|rest| rest.trim().strip_suffix("kB"))
                    .and_then(|kb| kb.trim().parse::<u64>().ok())
            })
        })
        .map_or(0, |kb| kb * 1024)
}

async fn scrape(server: &support_harness::Server) -> String {
    let mut stream = TcpStream::connect(server.admin_addr)
        .await
        .expect("metrics connect");
    stream
        .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .expect("metrics request");
    let mut metrics = String::new();
    stream
        .read_to_string(&mut metrics)
        .await
        .expect("metrics response");
    metrics
}

/// The `_sum` and `_count` of one histogram series, summed over shards.
fn histogram(metrics: &str, name: &str) -> (f64, f64) {
    let total = |suffix: &str| -> f64 {
        let prefix = format!("{name}{suffix}{{");
        metrics
            .lines()
            .filter(|line| line.starts_with(&prefix))
            .filter_map(|line| line.rsplit(' ').next()?.parse::<f64>().ok())
            .sum()
    };
    (total("_sum"), total("_count"))
}

/// The lane's mean wait, service and append, in microseconds, between two
/// scrapes, with the counts they average over.
fn lane_means(before: &str, after: &str) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for (key, name) in [
        ("wait", "brain_space_write_wait_seconds"),
        ("service", "brain_space_write_service_seconds"),
        ("append", "brain_space_write_append_seconds"),
    ] {
        let (sum_before, count_before) = histogram(before, name);
        let (sum_after, count_after) = histogram(after, name);
        let count = count_after - count_before;
        let mean_us = if count > 0.0 {
            (sum_after - sum_before) / count * 1e6
        } else {
            0.0
        };
        out.insert(format!("lane_{key}_mean_us"), json!(mean_us.round()));
        out.insert(format!("lane_{key}_count"), json!(count));
    }
    serde_json::Value::Object(out)
}

/// The mean of each stage the acknowledged writes' receipts timed.
fn stage_means(acked: &[Acked]) -> serde_json::Value {
    let mut sums = [0u64; Stage::COUNT];
    let mut counts = [0u64; Stage::COUNT];
    for write in acked {
        for &(stage, micros) in &write.stages_us {
            sums[stage] += micros;
            counts[stage] += 1;
        }
    }
    let labels = [
        "queue", "admit", "route", "embed", "plan", "retrieve", "rank", "wal", "apply", "index",
        "execute", "respond",
    ];
    let mut out = serde_json::Map::new();
    for ((label, sum), count) in labels.iter().zip(sums).zip(counts) {
        if let Some(mean) = sum.checked_div(count) {
            out.insert(format!("stage_{label}_mean_us"), json!(mean));
        }
    }
    serde_json::Value::Object(out)
}

/// Ack latency, throughput, stage means and RSS for 1, 8, 64 and 512
/// concurrent writers to one space, behind a 40 ms embedding provider.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measurement; run on demand"]
async fn fan_out_ack_latency_by_width() {
    let _counting = SYNC_COUNT.lock().await;
    // Size the process from the machine, as a server boot does.
    let sensed = brain_core::bounds::resolve(
        &brain_server::machine::probe(
            brain_server::machine::available_memory_bytes(),
            brain_server::machine::fd_soft_limit(),
            None,
            1,
        ),
        &brain_core::bounds::Overrides::default(),
    );
    brain_core::bounds::install(sensed);
    let data_dir = tempfile::tempdir().expect("data dir");
    let provider = RoundTripProvider::new(PROVIDER_ROUND_TRIP);
    let server = start_with_real_keystore_with_dispatcher_drain_disabled(
        data_dir.path(),
        Arc::clone(&provider) as Arc<dyn Dispatcher>,
    )
    .await;
    create_space(&Conn::open(&server).await).await;
    let dispatch_permits = brain_core::bounds::active().dispatch_permits_per_shard;

    for width in [1usize, 8, 64, 512] {
        let conns = connections(&server, width).await;
        let calls_before = provider.calls.load(Ordering::Relaxed);
        let rows_before = provider.rows.load(Ordering::Relaxed);
        let rss_before = rss_bytes("VmRSS:");
        let metrics_before = scrape(&server).await;
        let syncs_before = brain_storage::wal::wal_syncs();
        let (acked, wall) = fan_out(&conns, &format!("width-{width}"), width).await;
        let syncs = brain_storage::wal::wal_syncs() - syncs_before;
        let metrics_after = scrape(&server).await;
        let mut latencies: Vec<_> = acked.iter().map(|write| write.latency).collect();
        latencies.sort_unstable();
        let mut report = json!({
            "test": "space_write_fanout",
            "width": width,
            "connections": conns.len(),
            "dispatch_permits_per_shard": dispatch_permits,
            "round_trip_ms": PROVIDER_ROUND_TRIP.as_secs_f64() * 1e3,
            "acked": acked.len(),
            "refusals": acked.iter().map(|write| u64::from(write.overloaded)).sum::<u64>(),
            "wall_ms": (wall.as_secs_f64() * 1e6).round() / 1e3,
            "writes_per_s": (width as f64 / wall.as_secs_f64()).round(),
            "ack_p50_ms": percentile(&latencies, 0.50),
            "ack_p99_ms": percentile(&latencies, 0.99),
            "ack_max_ms": percentile(&latencies, 1.0),
            "provider_round_trips": provider.calls.load(Ordering::Relaxed) - calls_before,
            "provider_rows": provider.rows.load(Ordering::Relaxed) - rows_before,
            "wal_syncs": syncs,
            "rss_before_bytes": rss_before,
            "rss_after_bytes": rss_bytes("VmRSS:"),
            "rss_peak_bytes": rss_bytes("VmHWM:"),
        });
        let fields = report.as_object_mut().expect("an object");
        for extra in [
            stage_means(&acked),
            lane_means(&metrics_before, &metrics_after),
        ] {
            if let serde_json::Value::Object(extra) = extra {
                fields.extend(extra);
            }
        }
        println!("BRAIN_PERF_JSON {report}");
    }
    server.stop().await;
}
