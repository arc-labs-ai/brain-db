use std::num::NonZeroUsize;
use std::os::unix::net::UnixListener;
use std::sync::Barrier;
use std::thread;

use super::*;

#[derive(Deserialize)]
struct Received {
    batch_id: u64,
    threshold: f32,
    timeout_ms: u32,
    items: Vec<ReceivedInput>,
}

#[derive(Deserialize)]
struct ReceivedInput {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    text: String,
    groups: Vec<ReceivedGroup>,
}

#[derive(Deserialize)]
struct ReceivedGroup {
    group_id: u16,
    labels: Vec<ReceivedLabel>,
}

#[derive(Deserialize)]
struct ReceivedLabel {
    label_id: u16,
    prompt: String,
}

fn fixture(batch_max: NonZeroUsize) -> (tempfile::TempDir, UnixListener, ExtractionWorkerClient) {
    fixture_with_config(ExtractionWorkerConfig {
        batch_max,
        ..ExtractionWorkerConfig::default()
    })
}

fn fixture_with_config(
    config: ExtractionWorkerConfig,
) -> (tempfile::TempDir, UnixListener, ExtractionWorkerClient) {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("extraction.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut command = Command::new("/bin/sleep");
    command.arg("60");
    let client = ExtractionWorkerClient {
        inner: Arc::new(Inner {
            config,
            model_identity: "fixture".into(),
            command: Mutex::new(command),
            socket,
            process: Mutex::default(),
            metrics: Arc::new(ExtractionWorkerMetrics::new()),
            next_batch: AtomicU64::new(1),
            seats: Mutex::new(()),
            seat_freed: Condvar::new(),
        }),
        ids: Vec::new(),
        threshold: 0.75,
    };
    (dir, listener, client)
}

fn receive(listener: &UnixListener) -> (TimedStream, Vec<u8>) {
    receive_within(listener, Duration::from_secs(5))
}

/// The next request the fake worker accepts within `timeout`, read whole.
fn receive_within(listener: &UnixListener, timeout: Duration) -> (TimedStream, Vec<u8>) {
    let deadline = Instant::now() + timeout;
    let stream = loop {
        remaining(deadline).expect("fake worker received no request");
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("fake worker could not accept: {error}"),
        }
    };
    let mut stream = TimedStream { stream, deadline };
    let mut header = [0; 4];
    stream.read_exact(&mut header).unwrap();
    let mut body = vec![0; u32::from_be_bytes(header) as usize];
    stream.read_exact(&mut body).unwrap();
    (stream, body)
}

fn reply(stream: TimedStream, request: Received) {
    let response = Response {
        batch_id: request.batch_id,
        ok: Some(Success {
            items: request
                .items
                .into_iter()
                .rev()
                .map(|item| Output {
                    memory_id: item.memory_id,
                    groups: item
                        .groups
                        .into_iter()
                        .rev()
                        .map(|group| GroupOutput {
                            group_id: group.group_id,
                            spans: Some(vec![Span {
                                start: 0,
                                end: u32::try_from(item.text.len()).unwrap(),
                                label_id: group.labels[0].label_id,
                                score: request.threshold,
                            }]),
                            err: None,
                        })
                        .collect(),
                })
                .collect(),
        }),
        err: None,
    };
    send_response(stream, &response);
}

fn send_response(mut stream: TimedStream, response: &Response) {
    let mut body = Vec::new();
    ciborium::into_writer(response, &mut body).unwrap();
    let length = u32::try_from(body.len()).unwrap();
    stream.write_all(&length.to_be_bytes()).unwrap();
    stream.write_all(&body).unwrap();
}

#[test]
fn transact_refuses_a_truncated_response() {
    let (client, mut worker) = UnixStream::pair().unwrap();
    worker.write_all(&2_u32.to_be_bytes()).unwrap();
    worker.write_all(&[0xa1]).unwrap();
    worker.shutdown(std::net::Shutdown::Write).unwrap();

    let timeout = Duration::from_secs(5);
    let deadline = Instant::now() + timeout;
    let error = transact(client, &[], deadline, deadline, timeout, 1)
        .err()
        .expect("truncated response must be refused");
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn extraction_worker_client_preserves_siblings_of_oversized_item() {
    let (_dir, listener, client) = fixture(NonZeroUsize::new(3).unwrap());
    let server = thread::spawn(move || {
        let (stream, bytes) = receive(&listener);
        let request: Received = ciborium::from_reader(&bytes[..]).unwrap();
        send_response(
            stream,
            &Response {
                batch_id: request.batch_id,
                ok: Some(Success {
                    items: request
                        .items
                        .into_iter()
                        .enumerate()
                        .map(|(index, item)| Output {
                            memory_id: item.memory_id,
                            groups: item
                                .groups
                                .into_iter()
                                .map(|group| GroupOutput {
                                    group_id: group.group_id,
                                    spans: (index != 1).then(Vec::new),
                                    err: (index == 1).then(|| Failure {
                                        code: Code::MemoryLimit,
                                        retryable: true,
                                        _message: "window exceeds budget".into(),
                                    }),
                                })
                                .collect(),
                        })
                        .collect(),
                }),
                err: None,
            },
        );
    });
    let model = client
        .for_batch((1..=3).map(MemoryId::from_raw).collect(), 0.75)
        .unwrap();
    let rows = model
        .predict_batch_within(
            &[
                ("Ada", &["Person"]),
                ("Long", &["Person"]),
                ("Bob", &["Person"]),
            ],
            &ClassifyBudget::new(
                Instant::now() + Duration::from_secs(5),
                Arc::new(AtomicBool::new(false)),
            ),
        )
        .unwrap();
    assert!(rows.is_finished(0) && rows.failure(0).is_none());
    assert!(!rows.is_finished(1));
    assert!(matches!(
        rows.failure(1),
        Some(ExtractorError::ClassifierUnavailable {
            code: "memory_limit",
            ..
        })
    ));
    assert!(rows.is_finished(2) && rows.failure(2).is_none());
    server.join().unwrap();
}

#[test]
fn grouped_response_requires_complete_groups_and_valid_source_spans() {
    let prompts = [
        [Label {
            label_id: 7,
            prompt: "shared",
        }],
        [Label {
            label_id: 8,
            prompt: "shared",
        }],
    ];
    let input = Input::new(MemoryId::from_raw(1), "東京", prompts).unwrap();
    let first = || GroupOutput {
        group_id: 0,
        spans: Some(Vec::new()),
        err: None,
    };
    let second = |group_id, label_id, end, score| GroupOutput {
        group_id,
        spans: Some(vec![Span {
            start: 0,
            end,
            label_id,
            score,
        }]),
        err: None,
    };
    let decode = |groups| decode_groups(groups, &input, 1, |finding, _, _| finding);

    let complete = decode(vec![second(1, 8, 3, 0.9), first()]).unwrap();
    assert!(complete[0].is_empty());
    assert_eq!(complete[1][0].label, DetectionLabelId(8));
    assert_eq!(complete[1][0].span.slice(input.text).unwrap(), "東");

    for malformed in [
        vec![first()],
        vec![first(), second(0, 8, 3, 0.9)],
        vec![first(), second(2, 8, 3, 0.9)],
        vec![first(), second(1, 7, 3, 0.9)],
        vec![first(), second(1, 8, 2, 0.9)],
        vec![first(), second(1, 8, 7, 0.9)],
        vec![first(), second(1, 8, 3, f32::NAN)],
    ] {
        assert!(matches!(
            decode(malformed),
            Err(ExtractorError::ClassifierUnavailable { .. })
        ));
    }

    assert!(matches!(
        decode(vec![
            first(),
            GroupOutput {
                group_id: 1,
                spans: None,
                err: Some(Failure {
                    code: Code::BadRequest,
                    retryable: false,
                    _message: "invalid group".into(),
                }),
            },
        ]),
        Err(ExtractorError::InferenceFailed { .. })
    ));
}

fn classify_one(client: &ExtractionWorkerClient) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
    client
        .for_batch(vec![MemoryId::from_raw(1)], 0.75)
        .unwrap()
        .predict("Ada", &["Person"])
}

#[test]
fn concurrent_first_batches_start_one_worker() {
    let (_dir, listener, client) = fixture(NonZeroUsize::MIN);
    let barrier = Barrier::new(2);
    thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                barrier.wait();
                assert_eq!(classify_one(&client).unwrap()[0].text, "Ada");
            });
        }
        for _ in 0..2 {
            let (stream, bytes) = receive(&listener);
            reply(stream, ciborium::from_reader(bytes.as_slice()).unwrap());
        }
    });
    assert_eq!(client.inner.metrics.starts.get(), 1);
}

#[test]
fn classifications_beyond_the_in_flight_exchanges_wait_for_a_seat() {
    let (_dir, listener, client) = fixture_with_config(ExtractionWorkerConfig {
        batch_max: NonZeroUsize::MIN,
        max_inflight_batches: NonZeroUsize::MIN,
        ..ExtractionWorkerConfig::default()
    });
    let barrier = Barrier::new(3);
    thread::scope(|scope| {
        let callers: Vec<_> = (0..3)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    classify_one(&client)
                })
            })
            .collect();
        for _ in 0..3 {
            let (stream, bytes) = receive(&listener);
            assert_eq!(client.inner.metrics.active.load(Relaxed), 1);
            reply(stream, ciborium::from_reader(bytes.as_slice()).unwrap());
        }
        for caller in callers {
            assert_eq!(caller.join().unwrap().unwrap()[0].text, "Ada");
        }
    });
    assert_eq!(client.inner.metrics.active.load(Relaxed), 0);
}

#[test]
fn worker_exit_during_exchange_is_retryable() {
    let (_dir, listener, client) = fixture(NonZeroUsize::MIN);
    thread::scope(|scope| {
        let result = scope.spawn(|| classify_one(&client));
        let (stream, _) = receive(&listener);
        client
            .inner
            .process
            .lock()
            .worker
            .as_mut()
            .unwrap()
            .child
            .kill()
            .unwrap();
        drop(stream);
        assert!(matches!(
            result.join().unwrap(),
            Err(ExtractorError::ClassifierUnavailable { .. })
        ));
    });
}

#[test]
fn batching_preserves_memory_ids_and_input_order() {
    let (_dir, listener, client) = fixture(NonZeroUsize::new(2).unwrap());
    let model = client
        .for_batch((1..=5).map(MemoryId::from_raw).collect(), 0.9)
        .unwrap();
    let labels = ["Person"];
    let names = ["Ada", "Grace", "Edsger", "Barbara", "Donald"];
    let inputs = names.map(|text| (text, labels.as_slice()));
    thread::scope(|scope| {
        let result = scope.spawn(|| model.predict_batch(&inputs));
        for expected in [&[1_u128, 2][..], &[3, 4], &[5]] {
            let (stream, bytes) = receive(&listener);
            let request: Received = ciborium::from_reader(bytes.as_slice()).unwrap();
            for item in &request.items {
                let [group] = item.groups.as_slice() else {
                    panic!("expected one group");
                };
                assert_eq!(group.group_id, 0);
                assert_eq!(group.labels[0].label_id, 0);
                assert_eq!(group.labels[0].prompt, labels[0]);
                assert_eq!(group.labels.len(), labels.len());
            }
            assert!(request.timeout_ms > 0);
            assert_eq!(request.threshold.to_bits(), 0.9_f32.to_bits());
            let ids: Vec<_> = request
                .items
                .iter()
                .map(|item| u128::from_be_bytes(item.memory_id))
                .collect();
            assert_eq!(ids, expected);
            reply(stream, request);
        }
        let rows = result.join().unwrap().unwrap();
        for (row, name) in rows.iter().zip(names) {
            assert_eq!(row[0].text, name);
        }
    });
}

fn person_schema() -> brain_core::nodes::assertion_derivation::AssertionSchema {
    use brain_core::nodes::assertion_derivation::{
        AssertionSchema, DetectionLabel, DetectionLabelGroup, LabelGroupKind, SchemaGenerationId,
        SchemaViewLimits,
    };
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        vec![DetectionLabelGroup {
            key: "referents".into(),
            kind: LabelGroupKind::Entity,
            labels: vec![DetectionLabel {
                id: DetectionLabelId(0),
                key: "person".into(),
                prompt: "Person".into(),
                entity_type: Some(brain_core::EntityTypeId::from(1)),
            }]
            .into(),
        }]
        .into(),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 128,
            max_text_bytes: 8192,
        },
    )
    .unwrap()
}

fn grouped_request(
    schema: &brain_core::nodes::assertion_derivation::AssertionSchema,
    id: u128,
    text: &str,
) -> GroupedClassifyRequest {
    GroupedClassifyRequest::new(
        &DetectInput {
            memory_id: MemoryId::from_raw(id),
            text,
            schema,
            deadline: Instant::now() + Duration::from_secs(30),
            limits: brain_extractors::framework::assertion_stages::DetectLimits {
                max_group_windows: 8,
                max_findings: 16,
            },
        },
        None,
    )
    .unwrap()
}

/// Grouped detections of several memories share worker frames of up to
/// `batch_max` memories, and each memory gets back its own findings.
#[test]
fn grouped_detections_of_several_memories_share_worker_frames() {
    let (_dir, listener, client) = fixture(NonZeroUsize::new(2).unwrap());
    let schema = person_schema();
    let names = ["Ada", "Grace", "Edsger"];
    let mut requests: Vec<_> = (1..)
        .zip(names)
        .map(|(id, name)| grouped_request(&schema, id, name))
        .collect();
    let budget = ClassifyBudget::new(
        Instant::now() + Duration::from_secs(30),
        Arc::new(AtomicBool::new(false)),
    );
    thread::scope(|scope| {
        let result = scope.spawn(|| client.predict_grouped_many(&mut requests, &budget));
        for expected in [&[1_u128, 2][..], &[3]] {
            let (stream, bytes) = receive(&listener);
            let request: Received = ciborium::from_reader(bytes.as_slice()).unwrap();
            let ids: Vec<_> = request
                .items
                .iter()
                .map(|item| u128::from_be_bytes(item.memory_id))
                .collect();
            assert_eq!(ids, expected, "one frame carries several memories");
            reply(stream, request);
        }
        let outcomes = result.join().unwrap();
        assert_eq!(outcomes.len(), names.len());
        for (outcome, name) in outcomes.into_iter().zip(names) {
            let Ok(GroupedClassifyOutcome::Complete(groups)) = outcome else {
                panic!("{name} was not classified");
            };
            assert_eq!(groups[0][0].span.end() as usize, name.len(), "{name}");
        }
    });
}

const PROBE_LABELS: &[&str] = &["Person", "Organization", "Location", "Date"];
const PROBE_CORPUS: &[&str] = &[
    "In April 2024, Maya Patel joined Northstar Labs in Toronto.",
    "On Monday, Luis Ortega visited the University of Lisbon.",
    "Angela Merkel met Emmanuel Macron in Paris.",
    "Nería García trabaja en Cruz Roja en Madrid desde 2021.",
    "Léa Martin a rencontré Paul Leroy à Lyon le 12 juin.",
    "张伟于2023年在北京加入清华大学。",
    "زار أحمد القاهرة في يناير 2024.",
    "At 09:30 the team moved the notebook to a different shelf.",
    "Acme Robotics and Redwood Systems opened offices in Dublin and Berlin.",
    "When Jordan moved to Jordan, Jordan Lee stayed in Boston.",
];

fn real_fixture(runtime: &tokio::runtime::Runtime) -> (tempfile::TempDir, ExtractionWorkerClient) {
    let dir = tempfile::tempdir().unwrap();
    let client = real_client(runtime.handle(), dir.path(), 2);
    (dir, client)
}

fn real_client(
    runtime: &tokio::runtime::Handle,
    data_dir: &Path,
    idle_timeout_sec: u64,
) -> ExtractionWorkerClient {
    let config = ExtractionWorkerConfig {
        idle_timeout_sec: idle_timeout_sec.try_into().unwrap(),
        threads: 2,
        batch_max: NonZeroUsize::MIN,
        ..ExtractionWorkerConfig::default()
    };
    configured_real_client(runtime, data_dir, config)
}

fn configured_real_client(
    runtime: &tokio::runtime::Handle,
    data_dir: &Path,
    config: ExtractionWorkerConfig,
) -> ExtractionWorkerClient {
    let client = ExtractionWorkerClient::new(
        config,
        data_dir,
        1,
        crate::machine::available_memory_bytes(),
        Arc::new(ExtractionWorkerMetrics::new()),
        runtime,
    )
    .unwrap();
    let mut command = client.inner.command.lock();
    let mut worker =
        Command::new(std::env::var_os("BRAIN_TEST_EXTRACTION_WORKER").expect("worker binary"));
    worker
        .env_clear()
        .stdin(Stdio::null())
        .args(command.get_args())
        .arg("--model-dir")
        .arg(std::env::var_os("BRAIN_TEST_EXTRACTION_MODEL").expect("packed model directory"));
    *command = worker;
    drop(command);
    client
}

fn probe_row(client: &ExtractionWorkerClient, index: usize) -> Vec<ClassifiedSpan> {
    client
        .for_batch(vec![MemoryId::from_raw(index as u128 + 1)], 0.75)
        .unwrap()
        .predict(PROBE_CORPUS[index], PROBE_LABELS)
        .unwrap()
}

#[test]
#[ignore = "requires the Linux worker binary and packed extraction model bundle"]
fn real_worker_concurrent_start_and_idle_reap() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (_dir, client) = real_fixture(&runtime);
    let start = Barrier::new(2);
    thread::scope(|scope| {
        for index in [0, 1] {
            let start = &start;
            let client = &client;
            scope.spawn(move || {
                start.wait();
                assert!(!probe_row(client, index).is_empty());
            });
        }
    });
    assert_eq!(client.inner.metrics.starts.get(), 1, "W7");
    let pid = client
        .inner
        .process
        .lock()
        .worker
        .as_ref()
        .unwrap()
        .child
        .id();
    assert!(Path::new(&format!("/proc/{pid}")).exists());
    let deadline = Instant::now() + Duration::from_secs(8);
    while client.inner.metrics.up.load(Relaxed) {
        remaining(deadline).expect("W3: idle worker was not reaped");
        thread::sleep(Duration::from_millis(20));
    }
    assert!(!Path::new(&format!("/proc/{pid}")).exists(), "W3");
    assert_eq!(client.inner.metrics.restarts.get(), 0);
}

#[test]
#[ignore = "requires the Linux worker binary and packed extraction model bundle"]
fn real_worker_long_batch_under_memory_limit() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let client = configured_real_client(
        runtime.handle(),
        dir.path(),
        ExtractionWorkerConfig {
            threads: 11,
            batch_max: NonZeroUsize::new(16).unwrap(),
            memory_limit_mb: std::num::NonZeroU64::new(512),
            ..ExtractionWorkerConfig::default()
        },
    );
    let turns: Vec<String> = serde_json::from_str(include_str!(
        "../../tests/fixtures/synthetic-long-batch.json"
    ))
    .unwrap();
    let inputs: Vec<_> = turns
        .iter()
        .map(|text| (text.as_str(), PROBE_LABELS))
        .collect();
    let batch = client
        .for_batch(
            (1..=inputs.len())
                .map(|id| MemoryId::from_raw(id as u128))
                .collect(),
            0.75,
        )
        .unwrap();
    assert!(!probe_row(&client, 0).is_empty());
    let first_batch = client.inner.next_batch.load(Relaxed);
    let started = Instant::now();
    let rows = batch.predict_batch(&inputs).unwrap();
    let elapsed = started.elapsed();
    assert_eq!(rows.len(), 16);
    assert_eq!(client.inner.next_batch.load(Relaxed), first_batch + 1);
    assert_eq!(client.inner.metrics.restarts.get(), 0);
    assert_eq!(client.inner.metrics.batch_splits.get(), 0);
    let pid = client
        .inner
        .process
        .lock()
        .worker
        .as_ref()
        .unwrap()
        .child
        .id();
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
    let peak_kib: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:")?.split_whitespace().next())
        .unwrap()
        .parse()
        .unwrap();
    println!(
        "long batch threads=11 rows={} peak_rss_kib={peak_kib} batch_ms={} restarts=0",
        rows.len(),
        elapsed.as_millis()
    );
    assert!(peak_kib <= 512 * 1024);
    let mut metrics = String::new();
    client.inner.metrics.expose(&mut metrics);
    assert!(metrics.contains("brain_extraction_worker_window_refusals_total 0\n"));
    assert!(metrics.contains("brain_extraction_worker_windows_in_flight 0\n"));
}

async fn wait_until(timeout: Duration, condition: impl Fn() -> bool) {
    tokio::time::timeout(timeout, async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("classifier fixture condition did not become true");
}

fn pause_worker(client: &ExtractionWorkerClient) {
    let process = client.inner.process.lock();
    let pid = process.worker.as_ref().unwrap().child.id();
    // SAFETY: the process lock prevents reaping or replacing this child.
    assert_eq!(
        unsafe { libc::kill(i32::try_from(pid).unwrap(), libc::SIGSTOP) },
        0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires the Linux worker binary and packed extraction model bundle"]
async fn real_worker_batch_timeout_restarts() {
    let dir = tempfile::tempdir().unwrap();
    let client = configured_real_client(
        &tokio::runtime::Handle::current(),
        dir.path(),
        ExtractionWorkerConfig {
            progress_stall_sec: 5.try_into().unwrap(),
            ..ExtractionWorkerConfig::default()
        },
    );
    client
        .inner
        .start(Instant::now() + Duration::from_secs(5))
        .unwrap();
    wait_until(Duration::from_secs(5), || client.inner.socket.exists()).await;
    pause_worker(&client);

    tokio::task::block_in_place(|| {
        let request = Request {
            model: &client.inner.config.model,
            batch_id: 1,
            threshold: 0.75,
            items: vec![
                Input::single_group(MemoryId::from_raw(1), PROBE_CORPUS[0], PROBE_LABELS).unwrap(),
            ],
        };
        assert!(matches!(
            client.inner.exchange(&request, None),
            Err(ExchangeError::ProgressStall)
        ));
    });
    assert!(!tokio::task::block_in_place(|| probe_row(&client, 0)).is_empty());
    assert_eq!(client.inner.metrics.restarts.get(), 1);
}

async fn backlog_depth(addr: std::net::SocketAddr) -> u64 {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
    socket
        .write_all(b"GET /metrics HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut response = String::new();
    socket.read_to_string(&mut response).await.unwrap();
    assert!(response.starts_with("HTTP/1.1 200 "));
    response
        .lines()
        .find_map(|line| line.strip_prefix("brain_extraction_queue_depth{shard=\"0\"} "))
        .expect("extraction backlog gauge")
        .parse()
        .unwrap()
}

fn server_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|rss| rss.split_whitespace().next())
        .expect("server resident memory")
        .parse()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires the Linux worker binary and packed extraction model bundle"]
async fn real_worker_ack_backlog_recovery_and_space_fairness() {
    use crate::classifier_native_fixture::{
        generation_records, queued,
        support_harness::{
            start_with_real_keystore_and_classifier, start_with_real_keystore_drain_disabled,
            stub_dispatcher,
        },
        wal_extractions, Client, SIBLING, TARGET,
    };

    async fn writes(client: &mut Client, start: usize, count: usize) -> (Vec<u128>, Duration) {
        let mut ids = Vec::new();
        let mut latencies = Vec::new();
        for index in start..start + count {
            let text = format!("A. Johnson met B. Smith on 2024-03-01. Field note {index}.");
            let started = Instant::now();
            let response =
                tokio::time::timeout(Duration::from_secs(2), client.encode(TARGET, &text))
                    .await
                    .expect("W1: ENCODE ack waited for classification");
            latencies.push(started.elapsed());
            ids.push(response.memory_id);
        }
        latencies.sort_unstable();
        (ids, latencies[(count * 99).div_ceil(100) - 1])
    }

    let dir = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore_drain_disabled(dir.path()).await;
    let mut native = Client::connect(&server).await;
    native.create_space(TARGET).await;
    native.create_space(SIBLING).await;
    let (mut ids, stopped_p99) = writes(&mut native, 0, 16).await;
    drop(native);
    server.stop().await;

    let worker = Arc::new(real_client(
        &tokio::runtime::Handle::current(),
        dir.path(),
        60,
    ));
    worker
        .inner
        .start(Instant::now() + Duration::from_secs(5))
        .unwrap();
    wait_until(Duration::from_secs(5), || worker.inner.socket.exists()).await;
    pause_worker(&worker);

    let server = start_with_real_keystore_and_classifier(
        dir.path(),
        stub_dispatcher(),
        |config| {
            config.workers.extractor.interval_ms = 20;
            config.workers.extractor.batch_size = Some(1);
            config.workers.extractor.drain_per_cycle = 2;
            config.workers.extractor.channel_capacity = 2;
        },
        crate::shard::ShardClassifier::new(
            brain_extractors::ClassifierConfig::default(),
            worker.clone(),
        ),
    )
    .await;
    let mut native = Client::connect(&server).await;
    wait_until(Duration::from_secs(10), || {
        worker.inner.metrics.active.load(Relaxed) > 0
    })
    .await;

    let expected_before = ids.len() as u64;
    assert_eq!(backlog_depth(server.admin_addr).await, expected_before);
    let (small, small_p99) = writes(&mut native, ids.len(), 4).await;
    ids.extend(small);
    assert_eq!(worker.inner.metrics.active.load(Relaxed), 1);
    let rss_small = server_rss_kib();
    let (large, stalled_p99) = writes(&mut native, ids.len(), 16).await;
    ids.extend(large);
    assert_eq!(worker.inner.metrics.active.load(Relaxed), 1);
    let rss_large = server_rss_kib();
    let depth = backlog_depth(server.admin_addr).await;
    assert_eq!(depth, ids.len() as u64, "W4: excess work is durable");
    println!(
        "W4 queue depth {expected_before} → {depth}, server RSS {rss_small} → {rss_large} KiB"
    );
    assert!(rss_large.saturating_sub(rss_small) <= 32 * 1024, "W4");
    println!("W1 stopped p99={stopped_p99:?}, stalled p99={small_p99:?}/{stalled_p99:?}");
    assert!(stalled_p99 <= stopped_p99 + Duration::from_millis(100));
    let sibling_id = native
        .encode(SIBLING, "C. Brown met D. White on 2024-04-01.")
        .await
        .memory_id;
    ids.push(sibling_id);

    worker
        .inner
        .process
        .lock()
        .worker
        .as_mut()
        .unwrap()
        .child
        .kill()
        .unwrap();
    native.wait_for_entities(SIBLING).await;
    let backlog = server.handles[0]
        .extraction_backlog()
        .await
        .unwrap()
        .unwrap();
    assert!(
        backlog.depth > 0,
        "W6: sibling settled ahead of the busy backlog"
    );
    assert_eq!(worker.inner.metrics.restarts.get(), 1, "W2");

    tokio::time::timeout(Duration::from_secs(120), async {
        while server.handles[0]
            .extraction_backlog()
            .await
            .unwrap()
            .unwrap()
            .depth
            != 0
        {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("W2: every durable hint settles after restart");
    drop(native);
    server.stop().await;
    assert_eq!(queued(&generation_records(dir.path(), TARGET)), 0);
    assert_eq!(queued(&generation_records(dir.path(), SIBLING)), 0);
    assert_eq!(
        wal_extractions(dir.path()),
        ids.into_iter().map(|id| (id, 1)).collect(),
        "W2: one durable derivation per acknowledged memory"
    );
}

#[test]
fn restart_policy_process_fault_is_immediate_then_bounded_until_success() {
    let mut policy = RestartPolicy::default();
    let mut now = Instant::now();
    assert!(!policy.restarting());
    policy.failed(now, RestartCause::ProcessFault);
    assert!(policy.restarting());
    assert!(policy.check(now).is_ok());
    for millis in [250, 500, 1000, 2000, 4000, 8000, 8000] {
        policy.failed(now, RestartCause::ProcessFault);
        let retry = now + Duration::from_millis(millis);
        assert_eq!(
            policy.check(retry - Duration::from_millis(1)),
            Err(RestartBackoff {
                cause: RestartCause::ProcessFault,
                retry_after: Duration::from_millis(1),
            })
        );
        assert!(policy.check(retry).is_ok());
        now = retry;
    }
    policy.succeeded();
    assert!(!policy.restarting());
    policy.failed(now, RestartCause::ProcessFault);
    assert!(policy.check(now).is_ok());
}

#[test]
fn restart_policy_model_unavailable_has_separate_bounded_backoff() {
    let mut policy = RestartPolicy::default();
    let mut now = Instant::now();
    for millis in [250, 500, 1000, 2000, 4000, 8000, 8000] {
        policy.failed(now, RestartCause::ModelUnavailable);
        let retry = now + Duration::from_millis(millis);
        assert_eq!(
            policy.check(retry - Duration::from_millis(1)),
            Err(RestartBackoff {
                cause: RestartCause::ModelUnavailable,
                retry_after: Duration::from_millis(1),
            })
        );
        assert!(policy.check(retry).is_ok());
        now = retry;
    }

    policy.failed(now, RestartCause::ProcessFault);
    assert!(policy.check(now).is_ok());
    policy.succeeded();
    policy.failed(now, RestartCause::ModelUnavailable);
    assert!(policy.check(now + RESTART_BACKOFF).is_ok());
}

#[test]
fn a_restart_refusal_keeps_its_cause_kind_and_names_the_backoff_left() {
    let retry_after = Duration::from_millis(1500);
    let process = RestartBackoff {
        cause: RestartCause::ProcessFault,
        retry_after,
    }
    .into_error();
    assert!(
        matches!(&process, ExtractorError::ClassifierUnavailable { code: "internal", reason }
            if reason.contains("retry after 1500 ms")),
        "{process:?}"
    );
    let model = RestartBackoff {
        cause: RestartCause::ModelUnavailable,
        retry_after,
    }
    .into_error();
    assert!(
        matches!(&model, ExtractorError::InferenceFailed { reason }
            if reason.contains("retry after 1500 ms")),
        "{model:?}"
    );
}

#[test]
fn a_retired_worker_schedules_its_restart_when_the_failure_is_observed() {
    let mut command = Command::new("/bin/sleep");
    command.arg("60");
    let mut process = Process {
        worker: Some(Worker {
            child: command.spawn().unwrap(),
            generation: 1,
            retiring: false,
        }),
        generation: 1,
        restart: RestartPolicy::default(),
    };
    process.retire(RestartCause::ModelUnavailable).unwrap();
    let observed = Instant::now();
    let refused = process.restart.check(observed).unwrap_err();
    assert_eq!(refused.cause, RestartCause::ModelUnavailable);
    assert!(refused.retry_after <= RESTART_BACKOFF, "{refused:?}");
    assert!(
        process
            .restart
            .check(Instant::now() + RESTART_BACKOFF)
            .is_ok(),
        "the restart is due one backoff after the failure, before any reap"
    );
    let metrics = ExtractionWorkerMetrics::new();
    wait_for_reap(&mut process, &metrics);
    assert!(
        process
            .restart
            .check(Instant::now() + RESTART_BACKOFF)
            .is_ok(),
        "reaping the retired worker schedules no second backoff"
    );
}

/// Reaps the killed worker of `process`.
fn wait_for_reap(process: &mut Process, metrics: &ExtractionWorkerMetrics) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while process.worker.is_some() {
        assert!(Instant::now() < deadline, "the killed worker is reaped");
        process.refresh(metrics).unwrap();
        thread::sleep(Duration::from_millis(5));
    }
}

/// A worker whose model is unavailable fails the memory's detection and every
/// failure is counted. The first failure keeps the write queued as one durable
/// detection catch-up that spends no apply attempt and calls no provider; the
/// catch-up detects the same memory again after its backoff. A failed catch-up
/// spends the write's one attempt, so the write settles failed and leaves the
/// queue; the catch-up and the failure are each recorded once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unavailable_model_queues_a_free_detection_catch_up_whose_failure_spends_the_budget() {
    use crate::classifier_native_fixture::{
        generation_records, queued,
        support_harness::{
            start_with_real_keystore_classifier_and_provider, stub_dispatcher, ProviderKey,
        },
        wal_extractions, Client, NAMESPACE, TARGET,
    };

    /// The catch-up's retry backoff and the worker's restart backoff, with room.
    const CATCH_UP_WITHIN: Duration = Duration::from_secs(20);

    fn answer_model_unavailable(stream: TimedStream, request: &Received) {
        send_response(
            stream,
            &Response {
                batch_id: request.batch_id,
                ok: None,
                err: Some(Failure {
                    code: Code::ModelUnavailable,
                    retryable: false,
                    _message: "bundle unreadable".into(),
                }),
            },
        );
    }

    let (_socket_dir, listener, client) = fixture(NonZeroUsize::MIN);
    let worker = Arc::new(client);
    let dir = tempfile::tempdir().unwrap();
    // Detection runs inside composition, so the namespace holds a chat
    // provider; a failed detection is recorded before any provider call.
    let server = start_with_real_keystore_classifier_and_provider(
        dir.path(),
        stub_dispatcher(),
        ProviderKey {
            namespace: NAMESPACE,
            provider: "openai",
            base_url: "https://provider.invalid/v1",
            model: "fixture-chat",
            api_key: "sk-fixture-model-unavailable",
        },
        |config| {
            config.workers.extractor.interval_ms = 20;
            config.workers.extractor.batch_size = Some(1);
            config.workers.extractor.max_apply_attempts_per_memory = 1;
        },
        crate::shard::ShardClassifier::new(
            brain_extractors::ClassifierConfig::default(),
            worker.clone(),
        ),
    )
    .await;
    let mut native = Client::connect(&server).await;
    native.create_space(TARGET).await;
    let id = native
        .encode(TARGET, "Ada met Grace in London.")
        .await
        .memory_id;

    for (expected, within) in [(1, Duration::from_secs(5)), (2, CATCH_UP_WITHIN)] {
        tokio::task::block_in_place(|| {
            let (stream, bytes) = receive_within(&listener, within);
            let request: Received = ciborium::from_reader(bytes.as_slice()).unwrap();
            let [item] = request.items.as_slice() else {
                panic!("detection asks for its one memory");
            };
            assert_eq!(u128::from_be_bytes(item.memory_id), id);
            answer_model_unavailable(stream, &request);
        });
        let counted = tokio::time::timeout(Duration::from_secs(5), async {
            while worker.inner.metrics.model_load_failures.get() != expected {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(counted.is_ok(), "model failure {expected} is counted");
        let mut metrics = String::new();
        worker.inner.metrics.expose(&mut metrics);
        let sample = format!("brain_extraction_worker_model_load_failures_total {expected}");
        assert!(metrics.lines().any(|line| line == sample));
        if expected == 1 {
            assert_eq!(
                backlog_depth(server.admin_addr).await,
                1,
                "a failed first detection keeps its write queued without spending its attempt"
            );
        }
    }
    let settled = tokio::time::timeout(Duration::from_secs(5), async {
        while backlog_depth(server.admin_addr).await != 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    assert!(
        settled.is_ok(),
        "a failed catch-up spends the write's one attempt and settles it"
    );
    drop(native);
    server.stop().await;
    assert_eq!(queued(&generation_records(dir.path(), TARGET)), 0);
    assert_eq!(
        wal_extractions(dir.path()),
        [(id, 2)].into_iter().collect(),
        "one catch-up record and one failed settlement"
    );
}

#[test]
fn slow_worker_progress_extends_exchange_past_thirty_seconds() {
    let (_dir, listener, client) = fixture_with_config(ExtractionWorkerConfig {
        progress_stall_sec: 5.try_into().unwrap(),
        batch_item_budget_sec: 3.try_into().unwrap(),
        ..ExtractionWorkerConfig::default()
    });
    let batch = Request {
        batch_id: 1,
        model: &client.inner.config.model,
        threshold: 0.75,
        items: (1_u128..=16)
            .map(|id| Input::single_group(MemoryId::from_raw(id), "Ada", &["Person"]).unwrap())
            .collect(),
    };
    thread::scope(|scope| {
        scope.spawn(move || {
            let (mut stream, bytes) = receive(&listener);
            let request: Received = ciborium::from_reader(&bytes[..]).unwrap();
            assert_eq!(request.items.len(), 16);
            for _ in 0..16 {
                thread::sleep(Duration::from_secs(2));
                stream.deadline = Instant::now() + Duration::from_secs(1);
                stream.write_all(&[0; 4]).unwrap();
            }
            reply(stream, request);
        });
        let started = Instant::now();
        let rows = client.inner.exchange(&batch, None).unwrap().items;
        assert!(started.elapsed() > Duration::from_secs(30));
        assert_eq!(rows.len(), 16);
    });
    assert_eq!(client.inner.metrics.progress_stalls.get(), 0);
    assert_eq!(client.inner.metrics.restarts.get(), 0);
}

#[test]
fn worker_without_progress_or_liveness_restarts_once() {
    let (_dir, listener, client) = fixture_with_config(ExtractionWorkerConfig {
        progress_stall_sec: 1.try_into().unwrap(),
        ..ExtractionWorkerConfig::default()
    });
    thread::scope(|scope| {
        let started = Instant::now();
        let result = scope.spawn(|| classify_one(&client));
        let (_stall, _) = receive(&listener);
        let (_probe, ping) = receive(&listener);
        assert!(ping.is_empty());
        assert!(started.elapsed() >= Duration::from_secs(1));
        assert!(matches!(
            result.join().unwrap(),
            Err(ExtractorError::ClassifierUnavailable {
                code: "progress_stall",
                ..
            })
        ));
        let recovery = scope.spawn(|| classify_one(&client));
        let (stream, bytes) = receive(&listener);
        reply(stream, ciborium::from_reader(&bytes[..]).unwrap());
        assert!(recovery.join().unwrap().is_ok());
    });
    assert_eq!(client.inner.metrics.progress_stalls.get(), 1);
    assert_eq!(client.inner.metrics.restarts.get(), 1);
}

#[test]
fn timed_out_batch_splits_and_isolates_stalled_memory() {
    let (_dir, listener, client) = fixture_with_config(ExtractionWorkerConfig {
        progress_stall_sec: 1.try_into().unwrap(),
        ..ExtractionWorkerConfig::default()
    });
    let model = client
        .for_batch((1..=4).map(MemoryId::from_raw).collect(), 0.75)
        .unwrap();
    thread::scope(|scope| {
        scope.spawn(move || {
            for (width, poison) in [(4, true), (2, true), (1, true), (1, false), (2, false)] {
                let (stream, bytes) = receive(&listener);
                let request: Received = ciborium::from_reader(&bytes[..]).unwrap();
                assert_eq!(request.items.len(), width);
                assert_eq!(
                    request.items.iter().any(|item| item.text == "Poison"),
                    poison
                );
                if poison {
                    let (mut probe, ping) = receive(&listener);
                    assert!(ping.is_empty());
                    probe.write_all(&[0; 4]).unwrap();
                    drop(stream);
                } else {
                    reply(stream, request);
                }
            }
        });
        let rows = model
            .predict_batch_within(
                &[
                    ("Poison", &["Person"]),
                    ("Ada", &["Person"]),
                    ("A", &["Person"]),
                    ("B", &["Person"]),
                ],
                &ClassifyBudget::new(Instant::now() + Duration::from_secs(12), Arc::default()),
            )
            .unwrap();
        assert!(!rows.is_finished(0));
        assert!(matches!(
            rows.failure(0),
            Some(ExtractorError::ClassifierUnavailable {
                code: "progress_stall",
                ..
            })
        ));
        for index in 1..4 {
            assert!(rows.is_finished(index) && rows.failure(index).is_none());
        }
    });
    assert_eq!(client.inner.metrics.progress_stalls.get(), 3);
    assert_eq!(client.inner.metrics.batch_splits.get(), 2);
    assert_eq!(client.inner.metrics.restarts.get(), 0);
}

#[test]
fn continuing_progress_cannot_extend_the_overall_batch_budget() {
    let (_dir, listener, client) = fixture_with_config(ExtractionWorkerConfig {
        progress_stall_sec: 4.try_into().unwrap(),
        batch_item_budget_sec: 1.try_into().unwrap(),
        ..ExtractionWorkerConfig::default()
    });
    thread::scope(|scope| {
        let started = Instant::now();
        let result = scope.spawn(|| classify_one(&client));
        let (mut stream, _) = receive(&listener);
        thread::sleep(Duration::from_millis(500));
        stream.write_all(&[0; 4]).unwrap();
        assert!(matches!(
            result.join().unwrap(),
            Err(ExtractorError::ClassifierUnavailable {
                code: "batch_deadline",
                ..
            })
        ));
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "the exchange outlasted the overall budget"
        );
    });
    assert_eq!(client.inner.metrics.progress_stalls.get(), 0);
    assert_eq!(client.inner.metrics.restarts.get(), 0);
}
