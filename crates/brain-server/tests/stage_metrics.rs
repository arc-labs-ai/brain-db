#![cfg(all(target_os = "linux", feature = "telemetry"))]

use std::time::Duration;

use brain_protocol::{
    connection::handshake::{
        AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
    },
    envelope::{
        request::{EncodeRequest, RecallRequest, SpaceCreateRequest},
        response::ResponseBody,
        RequestEnvelope, ResponseEnvelope,
    },
    receipt::{Receipt, ReceiptOutcome, Stage},
    Frame, Opcode, RequestBody,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpSocket, TcpStream},
};

use brain_server::{config, export_request_traces, network::connection};
use tracing::Instrument;

mod metrics_catalog;
mod support_harness;

const FLAG_EOS: u8 = 1 << 7;
const TEXT: &str = "Maps show where rivers meet.";

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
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

async fn complete_handshake(client: &mut TcpStream, client_id: &str, token: &[u8]) {
    let hello = HelloPayload {
        client_id: client_id.into(),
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

fn recall_request(cue: &str) -> RecallRequest {
    RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 5,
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
        act_as: None,
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

struct Client {
    stream: TcpStream,
    next_stream: u32,
}

impl Client {
    async fn connect(server: &support_harness::Server, token: &[u8]) -> Self {
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect");
        complete_handshake(&mut stream, "telemetry", token).await;
        Self {
            stream,
            next_stream: 1,
        }
    }

    async fn call(&mut self, request: RequestBody, metadata: RequestEnvelope) -> Receipt {
        let mut payload = Vec::new();
        metadata
            .encode_into(&mut payload)
            .expect("request envelope");
        self.call_payload(request, payload).await
    }

    async fn call_payload(&mut self, request: RequestBody, mut payload: Vec<u8>) -> Receipt {
        let opcode = request.opcode();
        payload.extend(request.encode());
        send_frame(
            &mut self.stream,
            Frame::new(opcode.as_u16(), FLAG_EOS, self.next_stream, payload),
        )
        .await;
        let response =
            tokio::time::timeout(Duration::from_secs(5), read_one_frame(&mut self.stream))
                .await
                .expect("native response deadline");
        assert_eq!(response.header.stream_id_u32(), self.next_stream);
        self.next_stream += 2;
        let response_op = Opcode::from_u16(response.header.opcode_u16()).expect("response opcode");
        let (envelope, bytes) =
            ResponseEnvelope::decode_prefix(&response.payload).expect("response envelope");
        let body = ResponseBody::decode(response_op, bytes).expect("response body");
        assert_eq!(
            envelope.receipt.outcome,
            ReceiptOutcome::Ok,
            "{opcode:?}: {body:?}"
        );
        assert_eq!(envelope.receipt.op, opcode.as_u16());
        assert!(!envelope.receipt.replayed);
        envelope.receipt
    }

    async fn create_space(&mut self) {
        self.call(
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Enabled,
            }),
            RequestEnvelope::default(),
        )
        .await;
    }

    async fn encode(&mut self) -> Receipt {
        self.call(
            RequestBody::Encode(EncodeRequest {
                text: TEXT.into(),
                session_id: 0,
                txn_id: None,
                source_context: None,
                act_as: None,
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            }),
            RequestEnvelope {
                idempotency_key: Some([42; 16]),
                ..Default::default()
            },
        )
        .await
    }

    async fn space_list(&mut self) -> Receipt {
        self.call(
            RequestBody::SpaceList(brain_protocol::envelope::request::SpaceListRequest {
                limit: 1,
                cursor: Vec::new(),
                spaces: Vec::new(),
                act_as: None,
            }),
            RequestEnvelope::default(),
        )
        .await
    }

    async fn recall(&mut self, metadata: RequestEnvelope) -> Receipt {
        self.call(RequestBody::Recall(recall_request(TEXT)), metadata)
            .await
    }
}

static TELEMETRY_FIXTURE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn telemetry_fixture() -> tokio::sync::MutexGuard<'static, ()> {
    let guard = TELEMETRY_FIXTURE.lock().await;
    support_harness::install_multi_namespace_bounds();
    guard
}

async fn receipts() -> ([Receipt; 2], String) {
    let _fixture = telemetry_fixture().await;
    let data = tempfile::tempdir().expect("telemetry fixture");
    let server = support_harness::start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &server.token).await;
    client.create_space().await;
    let encode = client.encode().await;
    let recall = client.recall(RequestEnvelope::default()).await;
    let metrics = scrape(&server).await;
    drop(client);
    server.stop().await;
    ([encode, recall], metrics)
}

#[tokio::test]
async fn stage_sum_matches_request_total() {
    for receipt in receipts().await.0 {
        let sum: u64 = receipt.stages_us.iter().map(|(_, time)| time).sum();
        assert!(receipt.total_us > 0, "opcode={}", receipt.op);
        assert!(
            sum.abs_diff(receipt.total_us) * 20 <= receipt.total_us,
            "opcode={} sum={sum} total={}",
            receipt.op,
            receipt.total_us
        );
    }
}

#[tokio::test]
async fn every_stage_recorded_once() {
    let ([encode, recall], metrics) = receipts().await;
    for (receipt, op, stages) in [
        (
            encode,
            "encode",
            // The ack follows the durable record; the embedding comes after it.
            &[
                Stage::Queue,
                Stage::Admit,
                Stage::Route,
                Stage::Wal,
                Stage::Apply,
                Stage::Index,
                Stage::Respond,
            ][..],
        ),
        (
            recall,
            "recall",
            &[
                Stage::Queue,
                Stage::Admit,
                Stage::Route,
                Stage::Embed,
                Stage::Plan,
                Stage::Retrieve,
                Stage::Rank,
                Stage::Respond,
            ][..],
        ),
    ] {
        let actual: Vec<_> = receipt
            .stages_us
            .iter()
            .map(|(index, _)| Stage::ALL[index])
            .collect();
        assert_eq!(actual, stages, "opcode={}", receipt.op);
        let counts: Vec<_> = metrics
            .lines()
            .filter(|line| line.starts_with("brain_stage_duration_seconds_count{"))
            .filter(|line| line.contains(&format!("op=\"{op}\"")))
            .collect();
        assert_eq!(counts.len(), stages.len(), "{counts:?}");
        for &stage in stages {
            let label = Stage::LABELS[stage as usize];
            let count = counts
                .iter()
                .find(|line| line.contains(&format!("stage=\"{label}\"")))
                .expect("one histogram per expected stage");
            assert!(count.ends_with("} 1"), "{count}");
        }
    }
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
    assert!(metrics.starts_with("HTTP/1.1 200") || metrics.starts_with("HTTP/1.0 200"));
    metrics
}

#[tokio::test]
async fn drops_are_counted() {
    let _fixture = telemetry_fixture().await;
    let data = tempfile::tempdir().expect("telemetry fixture");
    let server = support_harness::start_with_sampled_tracing(data.path()).await;
    let mut client = Client::connect(&server, &server.token).await;
    let counter = |metrics: &str, series: &str| -> u64 {
        metrics
            .lines()
            .find_map(|line| line.strip_prefix(series))
            .expect("trace counter series")
            .parse()
            .expect("counter value")
    };
    let malformed = "brain_trace_context_malformed_total ";
    let drops = "brain_trace_spans_dropped_total{shard=\"0\"} ";
    let before = scrape(&server).await;
    for _ in 0..1024 {
        client.space_list().await;
    }
    let filled = scrape(&server).await;
    assert_eq!(counter(&before, drops), counter(&filled, drops));

    client.space_list().await;
    let overflowed = scrape(&server).await;
    let sampled = "brain_trace_spans_sampled_total{shard=\"0\"} ";
    assert_eq!(counter(&filled, sampled) - counter(&before, sampled), 1024);
    assert_eq!(counter(&overflowed, sampled) - counter(&filled, sampled), 1);
    assert_eq!(counter(&overflowed, drops) - counter(&filled, drops), 1);
    assert_eq!(counter(&overflowed, malformed), counter(&before, malformed));

    let traceparent = *b"00-01010101010101010101010101010101-0202020202020202-01";
    let mut malformed_payload = Vec::new();
    RequestEnvelope {
        trace_context: Some(brain_protocol::envelope::TraceContext {
            traceparent,
            tracestate: None,
        }),
        ..Default::default()
    }
    .encode_into(&mut malformed_payload)
    .expect("encode valid trace context");
    let start = malformed_payload
        .windows(traceparent.len())
        .position(|bytes| bytes == traceparent)
        .expect("encoded traceparent");
    malformed_payload[start] = b'X';
    client
        .call_payload(
            RequestBody::SpaceList(brain_protocol::envelope::request::SpaceListRequest {
                limit: 1,
                cursor: Vec::new(),
                spaces: Vec::new(),
                act_as: None,
            }),
            malformed_payload,
        )
        .await;
    let after = scrape(&server).await;
    assert_eq!(
        counter(&after, malformed),
        counter(&overflowed, malformed) + 1
    );
    drop(client);
    server.stop().await;
}

const IDENTITY_LABELS: &[&str] = &[
    "tenant",
    "namespace",
    "space",
    "subject",
    "user",
    "customer",
];

fn identity_label(key: &str) -> bool {
    let base = key
        .strip_suffix("_id")
        .or_else(|| key.strip_suffix("_name"))
        .unwrap_or(key);
    IDENTITY_LABELS.contains(&base)
}

#[tokio::test]
async fn no_tenant_labels() {
    let _fixture = telemetry_fixture().await;
    let catalog = metrics_catalog::Catalog::parse();
    let names = catalog.names();
    assert!(names.contains("brain_operation_duration_seconds"));
    for family in names {
        for label in &catalog.family(&family).expect("catalog family").labels {
            assert!(
                !identity_label(label),
                "{family} declares identity label {label}"
            );
        }
    }

    let data = tempfile::tempdir().expect("telemetry fixture");
    let server = support_harness::start_with_real_keystore(data.path()).await;
    let tenants = [
        "telemetry-fixture-tenant-one",
        "telemetry-fixture-tenant-two",
    ];
    let mut identities = Vec::new();
    for tenant in tenants {
        let space = uuid::Uuid::now_v7();
        let token = server.mint(
            tenant,
            *space.as_bytes(),
            brain_metadata::api_keys::bits::FULL,
        );
        let mut client = Client::connect(&server, &token).await;
        client.create_space().await;
        let receipt = client.encode().await;
        assert_eq!(receipt.space, Some(*space.as_bytes()));
        identities.push(space);
        identities.push(uuid::Uuid::from_bytes(
            receipt.namespace.expect("receipt namespace"),
        ));
    }
    assert_ne!(
        identities[1], identities[3],
        "two distinct tenant namespaces"
    );
    let metrics = scrape(&server).await;
    let (_, body) = metrics.split_once("\r\n\r\n").expect("metrics body");
    assert!(body
        .lines()
        .any(|line| line.starts_with("brain_operation_duration_seconds_count{")));
    for line in body.lines().filter(|line| !line.starts_with('#')) {
        let Some((_, labels)) = line.split_once('{') else {
            continue;
        };
        let (labels, _) = labels.rsplit_once('}').expect("metric label set");
        for part in labels.split(',') {
            if let Some((key, _)) = part.split_once("=\"") {
                assert!(!identity_label(key), "identity label in {line}");
            }
        }
        for tenant in tenants {
            assert!(!labels.contains(tenant), "tenant value in {line}");
        }
        for id in &identities {
            assert!(
                !labels.contains(&id.to_string()) && !labels.contains(&id.simple().to_string()),
                "tenant or space ID in {line}"
            );
        }
    }
    server.stop().await;
}

async fn space_list_p99(client: &mut Client) -> Duration {
    let mut samples = Vec::with_capacity(128);
    for _ in 0..128 {
        let receipt = client.space_list().await;
        samples.push(Duration::from_micros(receipt.total_us));
    }
    samples.sort_unstable();
    samples[(samples.len() * 99).div_ceil(100) - 1]
}

// Each phase samples three equal-sized p99 windows. The stalled median is
// compared with the pooled baseline median plus the baseline's observed spread.
const SPACE_LIST_P99_WINDOWS_PER_PHASE: usize = 3;

async fn space_list_p99_windows(
    client: &mut Client,
) -> [Duration; SPACE_LIST_P99_WINDOWS_PER_PHASE] {
    let mut windows = [Duration::ZERO; SPACE_LIST_P99_WINDOWS_PER_PHASE];
    for window in &mut windows {
        *window = space_list_p99(client).await;
    }
    windows
}

fn sort_and_median(windows: &mut [Duration]) -> Duration {
    windows.sort_unstable();
    let lower = windows[(windows.len() - 1) / 2];
    let upper = windows[windows.len() / 2];
    lower + (upper - lower) / 2
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_collector_does_not_slow_requests() {
    let _fixture = telemetry_fixture().await;
    let data = tempfile::tempdir().expect("telemetry fixture");
    let server = support_harness::start_with_sampled_tracing(data.path()).await;
    let mut client = Client::connect(&server, &server.token).await;
    client.create_space().await;
    let _warmup = space_list_p99(&mut client).await;
    let before = space_list_p99_windows(&mut client).await;

    let scrape_socket = TcpSocket::new_v4().expect("scrape socket");
    scrape_socket
        .set_recv_buffer_size(1024)
        .expect("bound scrape receive buffer");
    let mut slow_scrape = scrape_socket
        .connect(server.admin_addr)
        .await
        .expect("connect scrape");
    slow_scrape
        .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .expect("start scrape");
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(2), slow_scrape.peek(&mut [0]))
            .await
            .expect("scrape response deadline")
            .expect("peek scrape"),
        1,
    );

    let collector = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind collector");
    let addr = collector.local_addr().expect("collector address");
    let (trigger, shutdown) = connection::ShutdownSignal::channel();
    let exporter = tokio::spawn(
        export_request_traces(
            std::sync::Arc::new(server.handles.clone()),
            config::TracingConfig {
                enabled: true,
                endpoint: format!("http://{addr}/v1/traces"),
                ..Default::default()
            },
            shutdown,
        )
        .in_current_span(),
    );
    let (mut stalled, _) = tokio::time::timeout(Duration::from_secs(2), collector.accept())
        .await
        .expect("exporter connection deadline")
        .expect("accept export");
    let mut request = [0; 5];
    stalled
        .read_exact(&mut request)
        .await
        .expect("read export method");
    assert_eq!(&request, b"POST ");

    let mut discard = tokio::io::sink();
    let during_windows = tokio::select! {
        biased;
        result = tokio::io::copy(&mut stalled, &mut discard) => {
            panic!("collector connection closed during the latency sample: {result:?}");
        }
        result = tokio::time::timeout(
            Duration::from_millis(1500),
            space_list_p99_windows(&mut client),
        ) => result.expect("requests complete while the exporter awaits a response"),
    };
    drop((stalled, slow_scrape));
    trigger.signal();
    exporter.await.expect("exporter task");
    let after = space_list_p99_windows(&mut client).await;
    let mut sorted_during = during_windows;
    let during = sort_and_median(&mut sorted_during);
    let mut baseline = [before, after];
    let baseline = baseline.as_flattened_mut();
    let baseline_median = sort_and_median(baseline);
    let spread = baseline[baseline.len() - 1] - baseline[0];
    // A stalled exporter adds no latency beyond the run-to-run spread the
    // stall-free windows themselves show.
    let limit = baseline_median + spread;
    drop(client);
    server.stop().await;

    println!(
        "before_p99_us={:?} stalled_p99_us={:?} after_p99_us={:?} \
         stalled_median_us={} baseline_median_us={} limit_us={}",
        before.map(|window| window.as_micros()),
        during_windows.map(|window| window.as_micros()),
        after.map(|window| window.as_micros()),
        during.as_micros(),
        baseline_median.as_micros(),
        limit.as_micros(),
    );
    assert!(
        during <= limit,
        "stalled p99 {during:?} exceeded the measured limit {limit:?}"
    );
}

#[tokio::test]
async fn idle_process_has_no_short_timer_wakeups() {
    let _fixture = telemetry_fixture().await;
    let data = tempfile::tempdir().expect("idle shard fixture");
    let server = support_harness::start_with_sampled_tracing(data.path()).await;
    let (trigger, shutdown) = connection::ShutdownSignal::channel();
    let exporter = tokio::spawn(
        export_request_traces(
            std::sync::Arc::new(server.handles.clone()),
            config::TracingConfig::default(),
            shutdown,
        )
        .in_current_span(),
    );

    tokio::time::sleep(Duration::from_millis(500)).await;
    let shard = &server.handles[0];
    let span_cycles = shard
        .telemetry_snapshot(brain_telemetry::RecorderSnapshot::new())
        .await
        .expect("shard telemetry")
        .span_drain_cycles;
    let cycles = shard.scheduler_snapshot().await.expect("worker metrics");
    let edge_cycles: Vec<_> = cycles
        .into_iter()
        .filter(|(name, _, _)| {
            matches!(
                *name,
                "auto_edge" | "temporal_edge" | "causal_edge" | "space_link"
            )
        })
        .map(|(name, _, snapshot)| (name, snapshot.cycles_total))
        .collect();

    trigger.signal();
    exporter.await.expect("trace exporter stops");
    server.stop().await;

    assert_eq!(span_cycles, 0, "trace drain cycles without traffic");
    assert_eq!(edge_cycles.len(), 4, "every edge worker is registered");
    assert!(
        edge_cycles.iter().all(|(_, cycles)| *cycles == 0),
        "edge cycles without traffic: {edge_cycles:?}"
    );
}

#[tokio::test]
async fn sampled_request_wakes_the_trace_exporter() {
    let _fixture = telemetry_fixture().await;
    let data = tempfile::tempdir().expect("trace fixture");
    let server = support_harness::start_with_sampled_tracing(data.path()).await;
    let collector = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind collector");
    let addr = collector.local_addr().expect("collector address");
    let (trigger, shutdown) = connection::ShutdownSignal::channel();
    let exporter = tokio::spawn(
        export_request_traces(
            std::sync::Arc::new(server.handles.clone()),
            config::TracingConfig {
                enabled: true,
                endpoint: format!("http://{addr}/v1/traces"),
                ..Default::default()
            },
            shutdown,
        )
        .in_current_span(),
    );
    let mut client = Client::connect(&server, &server.token).await;
    client.create_space().await;
    tokio::time::timeout(Duration::from_millis(150), async {
        let (stream, _) = collector.accept().await.expect("accept trace export");
        let mut stream = BufReader::new(stream);
        let mut line = String::new();
        stream
            .read_line(&mut line)
            .await
            .expect("trace request line");
        assert_eq!(line, "POST /v1/traces HTTP/1.1\r\n");
        let mut length = None;
        loop {
            line.clear();
            assert!(stream.read_line(&mut line).await.expect("trace header") > 0);
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.strip_prefix("content-length:") {
                length = Some(value.trim().parse::<usize>().expect("body length"));
            }
        }
        let mut body = vec![0; length.expect("trace content-length")];
        stream
            .read_exact(&mut body)
            .await
            .expect("read trace payload");
        let batch: serde_json::Value = serde_json::from_slice(&body).expect("OTLP JSON");
        let spans = batch["resourceSpans"][0]["scopeSpans"][0]["spans"]
            .as_array()
            .expect("OTLP spans");
        assert!(!spans.is_empty(), "export contains a sampled request span");
        stream
            .get_mut()
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .await
            .expect("acknowledge export");
    })
    .await
    .expect("export after the 100 ms batching window");
    trigger.signal();
    exporter.await.expect("trace exporter stops");
    server.stop().await;
}
