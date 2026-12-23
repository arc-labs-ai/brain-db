//! Exact-space extraction keeps the provider at its admission limit.
//!
//! Every pending memory of a space gets its own derivation as soon as it is
//! pending: a memory written while an earlier one composes takes a free
//! provider permit at once instead of waiting for the earlier memory to
//! settle. What bounds the calls in flight is the tenant's share of its
//! provider key's adaptive window, held under the shard's resident-memory
//! bound, never a count of memories per cycle and never the shard's write
//! request lane.
//!
//! The provider here is a local chat endpoint that holds every compose call
//! for one provider latency and records how many overlap.

#![cfg(target_os = "linux")]

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{ActAs, Frame};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

use brain_server::config;

mod support_compose;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "tenant_extraction_throughput";
const SPACE: &str = "space-throughput";
const SUBJECT: &str = "end-user-1";
const LATENCY: Duration = Duration::from_secs(2);
const SETTLE_DEADLINE: Duration = Duration::from_secs(120);

/// Provider admission is process-wide, so the suite's deployments run one at
/// a time: each measures its own provider calls only.
static ONE_DEPLOYMENT: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// What the provider saw: when each compose call started and ended, and when
/// the calls in flight first reached each count, relative to the provider's
/// start.
#[derive(Clone, Default)]
struct Calls {
    active: usize,
    peak: usize,
    /// `reached[k - 1]`: when `k` calls were first in flight at once.
    reached: Vec<Duration>,
    starts: Vec<Duration>,
    ends: Vec<Duration>,
}

/// A chat endpoint answering every compose call with no fact after one
/// provider latency, serving each connection on its own task.
struct SlowProvider {
    base_url: String,
    started: Instant,
    calls: Arc<Mutex<Calls>>,
    listener: tokio::task::JoinHandle<()>,
}

impl SlowProvider {
    async fn start(latency: Duration) -> Self {
        brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the provider");
        let base_url = format!("http://{}/v1", listener.local_addr().expect("address"));
        let started = Instant::now();
        let calls = Arc::new(Mutex::new(Calls::default()));
        let recorded = calls.clone();
        let listener = tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.expect("accept a provider call");
                let calls = recorded.clone();
                tokio::spawn(answer(stream, latency, started, calls));
            }
        });
        Self {
            base_url,
            started,
            calls,
            listener,
        }
    }

    fn key(&self) -> support_harness::ProviderKey<'_> {
        support_harness::ProviderKey {
            namespace: NAMESPACE,
            provider: "openai",
            base_url: &self.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-throughput",
        }
    }

    fn completed(&self) -> usize {
        self.calls.lock().expect("calls").ends.len()
    }
}

impl Drop for SlowProvider {
    fn drop(&mut self) {
        self.listener.abort();
    }
}

async fn answer(
    mut stream: TcpStream,
    latency: Duration,
    started: Instant,
    calls: Arc<Mutex<Calls>>,
) {
    let request = read_request(&mut stream).await;
    let compose = request.to_string().contains("sentences");
    if compose {
        let mut calls = calls.lock().expect("calls");
        calls.active += 1;
        calls.starts.push(started.elapsed());
        if calls.active > calls.peak {
            calls.peak = calls.active;
            calls.reached.push(started.elapsed());
        }
    }
    if compose {
        tokio::time::sleep(latency).await;
    }
    let content = if compose {
        json!({"assertions": []})
    } else {
        json!({"version": 1, "records": [], "entities": [], "statements": [], "relations": [], "questions": []})
    };
    let body = json!({
        "model": "fixture-chat",
        "choices": [{
            "message": {"role": "assistant", "content": content.to_string()},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10}
    })
    .to_string();
    let response = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes()).await;
    if compose {
        let mut calls = calls.lock().expect("calls");
        calls.active -= 1;
        calls.ends.push(started.elapsed());
    }
}

async fn read_request(stream: &mut TcpStream) -> Value {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).await.expect("request line");
    let mut length = 0;
    loop {
        line.clear();
        assert_ne!(reader.read_line(&mut line).await.expect("header"), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().expect("numeric content length");
            }
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).await.expect("request body");
    serde_json::from_slice(&body).expect("provider JSON")
}

async fn read_frame(stream: &mut TcpStream) -> Frame {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header read");
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("frame header")
        .payload_len_u32() as usize;
    let mut buf = header.to_vec();
    buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
    stream
        .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
        .await
        .expect("payload read");
    Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32)
        .expect("decode")
        .0
}

async fn send_frame(stream: &mut TcpStream, opcode: Opcode, stream_id: u32, payload: Vec<u8>) {
    let frame = Frame::new(opcode.as_u16(), FLAG_EOS, stream_id, payload);
    stream.write_all(&frame.encode()).await.expect("send");
}

fn act_as_in(space: &str) -> Option<ActAs> {
    Some(ActAs {
        namespace: NAMESPACE.to_owned(),
        space: space.to_owned(),
        subject: SUBJECT.to_owned(),
        grant: bits::STANDARD_SPACE,
    })
}

/// A service principal writing into [`SPACE`] on behalf of [`SUBJECT`].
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
            .expect("connect");
        let hello = HelloPayload {
            client_id: "space-extraction-throughput".into(),
            protocol_version: brain_protocol::PROTOCOL_VERSION,
            capabilities: HelloCapabilities { streaming: true },
        };
        send_frame(
            &mut stream,
            Opcode::Hello,
            0,
            RequestBody::Hello(hello).encode(),
        )
        .await;
        assert_eq!(
            read_frame(&mut stream).await.header.opcode_u16(),
            Opcode::Welcome.as_u16()
        );
        let auth = AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(token),
        };
        send_frame(
            &mut stream,
            Opcode::Auth,
            0,
            RequestBody::Auth(auth).encode(),
        )
        .await;
        assert_eq!(
            read_frame(&mut stream).await.header.opcode_u16(),
            Opcode::AuthOk.as_u16()
        );
        Self {
            stream,
            next_stream: 1,
        }
    }

    async fn call(&mut self, request: RequestBody) -> ResponseBody {
        let opcode = request.opcode();
        let stream_id = self.next_stream;
        self.next_stream += 2;
        send_frame(
            &mut self.stream,
            opcode,
            stream_id,
            support_harness::operation_payload(&request, None),
        )
        .await;
        let response = read_frame(&mut self.stream).await;
        ResponseBody::decode(
            Opcode::from_u16(response.header.opcode_u16()).expect("known opcode"),
            support_harness::operation_response(&response.payload),
        )
        .expect("decode the response")
    }

    async fn create_space(&mut self) {
        self.create_space_named(SPACE).await;
    }

    async fn create_space_named(&mut self, space: &str) {
        let created = self
            .call(RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: act_as_in(space),
                extraction: Default::default(),
            }))
            .await;
        assert!(
            matches!(created, ResponseBody::SpaceCreate(ref response) if response.created),
            "SPACE_CREATE: {created:?}"
        );
        let declared = self
            .call(support_compose::declare(NAMESPACE, act_as_in(space)))
            .await;
        support_compose::assert_declared(&declared);
    }

    async fn encode(&mut self, text: String) {
        self.encode_in(SPACE, text).await;
    }

    async fn encode_in(&mut self, space: &str, text: String) {
        let encoded = self
            .call(RequestBody::Encode(EncodeRequest {
                text,
                session_id: 0,
                txn_id: None,
                source_context: None,
                act_as: act_as_in(space),
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            }))
            .await;
        assert!(
            matches!(encoded, ResponseBody::Encode(_)),
            "ENCODE: {encoded:?}"
        );
    }
}

/// Provider calls the deployment admits at once for one tenant on one shard
/// before the key's window has grown: the window a key starts at, under the
/// shard's resident-memory bound.
fn provider_permits() -> usize {
    let bounds = brain_core::bounds::active();
    bounds.tenant_llm_calls.min(bounds.inflight_memories)
}

/// Provider calls one tenant on one shard may ever have in flight: the
/// window's ceiling, under the shard's resident-memory bound.
fn provider_ceiling() -> usize {
    let bounds = brain_core::bounds::active();
    bounds.max_requests_in_flight.min(bounds.inflight_memories)
}

/// The calls in flight reached `floor` and never passed the ceiling.
fn assert_peak_within(peak: usize, floor: usize) {
    assert!(
        peak >= floor && peak <= provider_ceiling(),
        "calls in flight peaked at {peak}: at least {floor}, at most {}",
        provider_ceiling()
    );
}

async fn boot(data_dir: &std::path::Path, provider: &SlowProvider) -> support_harness::Server {
    support_harness::start_with_configured_provider(
        data_dir,
        support_harness::stub_dispatcher(),
        provider.key(),
        |spawn| spawn.with_fixture_classifier(Arc::new(support_compose::InitialsDetections)),
    )
    .await
}

async fn wait_for_compose_calls(provider: &SlowProvider, count: usize) -> Duration {
    let started = Instant::now();
    while provider.completed() < count {
        assert!(
            started.elapsed() < SETTLE_DEADLINE,
            "{} of {count} compose calls completed",
            provider.completed()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    provider.started.elapsed()
}

/// How long after the first call `count` calls were first in flight at once.
fn reached_after_first_call(calls: &Calls, count: usize) -> Duration {
    calls.reached[count - 1] - calls.starts[0]
}

/// Call start and end times in milliseconds, for the failure report.
fn timeline(calls: &Calls) -> String {
    let ms = |times: &[Duration]| {
        times
            .iter()
            .map(|time| time.as_millis().to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    format!("starts=[{}] ends=[{}]", ms(&calls.starts), ms(&calls.ends))
}

fn note(n: usize) -> String {
    format!("Throughput note {n}: the review moved to the morning slot.")
}

/// One memory, then fourteen more written 100 ms later while the first
/// composes: the later memories' calls start beside the first one's, so the
/// provider reaches its starting admission limit within one provider latency
/// and the fifteen settle in the time that limit allows, not one memory after
/// another; a window that grows meanwhile only settles them sooner.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_written_while_one_composes_start_their_provider_calls_at_once() {
    const LATER: usize = 14;
    let _alone = ONE_DEPLOYMENT.lock().await;
    let data_dir = tempfile::tempdir().expect("data directory");
    let provider = SlowProvider::start(LATENCY).await;
    let server = boot(data_dir.path(), &provider).await;
    let mut client = Client::connect(&server).await;
    client.create_space().await;

    client.encode(note(0)).await;
    let first_written = provider.started.elapsed();
    tokio::time::sleep(Duration::from_millis(100)).await;
    for n in 1..=LATER {
        client.encode(note(n)).await;
    }
    let settled = wait_for_compose_calls(&provider, 1 + LATER).await;

    let permits = provider_permits();
    let expected_peak = (1 + LATER).min(permits);
    let calls = provider.calls.lock().expect("calls").clone();
    let wall = settled - first_written;
    let waves = (1 + LATER).div_ceil(permits) as u32;
    let limit_reached = reached_after_first_call(&calls, expected_peak);
    eprintln!(
        "throughput.later_writes: permits={permits} peak={} limit_after_first_call_ms={} \
         wall_ms={} ideal_ms={}",
        calls.peak,
        limit_reached.as_millis(),
        wall.as_millis(),
        (LATENCY * waves + Duration::from_millis(100)).as_millis()
    );
    eprintln!("throughput.later_writes: {}", timeline(&calls));
    assert_peak_within(calls.peak, expected_peak);
    assert!(
        limit_reached < LATENCY,
        "the starting limit is reached while the first memory still composes: \
         {limit_reached:?}"
    );
    assert!(
        wall < LATENCY * waves + Duration::from_secs(1),
        "fifteen memories settle in {waves} provider latencies: {wall:?}"
    );
    drop(client);
    server.stop().await;
}

/// Pending memories filling the provider's starting admission [`WAVES`] times
/// over run at least at that limit from the first call, wave after wave, with
/// no gap between waves; a window that grows meanwhile only starts calls
/// sooner.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pending_memories_run_wave_after_wave_at_the_admission_limit_without_gaps() {
    /// Back-to-back waves of provider calls the pending memories need.
    const WAVES: usize = 4;
    let _alone = ONE_DEPLOYMENT.lock().await;
    let data_dir = tempfile::tempdir().expect("data directory");
    let provider = SlowProvider::start(LATENCY).await;
    let server = boot(data_dir.path(), &provider).await;
    let mut client = Client::connect(&server).await;
    client.create_space().await;

    let permits = provider_permits();
    let pending = WAVES * permits;
    let written = provider.started.elapsed();
    for n in 0..pending {
        client.encode(note(n)).await;
    }
    let settled = wait_for_compose_calls(&provider, pending).await;

    let calls = provider.calls.lock().expect("calls").clone();
    let waves = pending.div_ceil(permits) as u32;
    let wall = settled - written;
    let limit_reached = reached_after_first_call(&calls, pending.min(permits));
    eprintln!(
        "throughput.pending: permits={permits} peak={} limit_after_first_call_ms={} wall_ms={} \
         ideal_ms={}",
        calls.peak,
        limit_reached.as_millis(),
        wall.as_millis(),
        (LATENCY * waves).as_millis()
    );
    eprintln!("throughput.pending: {}", timeline(&calls));
    assert_peak_within(calls.peak, pending.min(permits));
    assert!(
        limit_reached < LATENCY,
        "the starting admission limit is reached within the first provider latency: \
         {limit_reached:?}"
    );
    // Every call starts as soon as an earlier one frees its permit: the k-th
    // call starts by the end of the (k - permits)-th.
    let mut ends = calls.ends.clone();
    ends.sort_unstable();
    for (index, start) in calls.starts.iter().enumerate().skip(permits) {
        let freed = ends[index - permits];
        assert!(
            *start < freed + Duration::from_millis(500),
            "call {index} started at {start:?}, its permit freed at {freed:?}"
        );
    }
    assert!(
        wall < LATENCY * waves + Duration::from_secs(2),
        "{pending} memories settle in {waves} provider latencies: {wall:?}"
    );
    drop(client);
    server.stop().await;
}

/// Memories queued in many spaces of one namespace share the provider's
/// admission limit in one derivation phase: the phase loads every space the
/// shard's resident bound holds, not a fixed pair of them. One memory is
/// written into each of twice as many spaces as there are permits, plus one;
/// whichever spaces the first phase did not load start together in the next,
/// one memory per space, up to the admission limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_memory_in_each_of_many_spaces_fills_the_admission_limit_in_one_phase() {
    let _alone = ONE_DEPLOYMENT.lock().await;
    let data_dir = tempfile::tempdir().expect("data directory");
    let provider = SlowProvider::start(LATENCY).await;
    let server = boot(data_dir.path(), &provider).await;
    let permits = provider_permits();
    let mut client = Client::connect(&server).await;
    let spaces: Vec<String> = (0..=2 * permits)
        .map(|n| format!("space-spread-{n}"))
        .collect();
    for space in &spaces {
        client.create_space_named(space).await;
    }

    let written = provider.started.elapsed();
    for (index, space) in spaces.iter().enumerate() {
        client.encode_in(space, note(index)).await;
    }
    let settled = wait_for_compose_calls(&provider, spaces.len()).await;

    let calls = provider.calls.lock().expect("calls").clone();
    let wall = settled - written;
    let waves = 1 + spaces.len().div_ceil(permits) as u32;
    eprintln!(
        "throughput.spaces: spaces={} permits={permits} peak={} wall_ms={} bound_ms={}",
        spaces.len(),
        calls.peak,
        wall.as_millis(),
        (LATENCY * waves).as_millis()
    );
    eprintln!("throughput.spaces: {}", timeline(&calls));
    assert_peak_within(calls.peak, permits);
    assert!(
        wall < LATENCY * waves + Duration::from_secs(2),
        "{} spaces' memories settle in {waves} provider latencies: {wall:?}",
        spaces.len()
    );
    drop(client);
    server.stop().await;
}
