use std::num::NonZeroUsize;
use std::os::unix::net::UnixListener;
use std::sync::Barrier;
use std::thread;

use super::*;

#[derive(Deserialize)]
struct Received {
    v: u8,
    batch_id: u64,
    labels: Vec<String>,
    threshold: f32,
    items: Vec<ReceivedInput>,
}

#[derive(Deserialize)]
struct ReceivedInput {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    text: String,
}

fn fixture(batch_max: NonZeroUsize) -> (tempfile::TempDir, UnixListener, ClassifierClient) {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("classifier.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut command = Command::new("/bin/sleep");
    command.arg("60");
    let client = ClassifierClient {
        inner: Arc::new(Inner {
            config: ClassifierWorkerConfig {
                batch_max,
                ..ClassifierWorkerConfig::default()
            },
            command: Mutex::new(command),
            socket,
            process: Mutex::default(),
            metrics: Arc::new(ClassifierMetrics::new()),
            active: AtomicUsize::new(0),
            next_batch: AtomicU64::new(1),
        }),
        ids: Vec::new(),
        threshold: 0.75,
    };
    (dir, listener, client)
}

fn receive(listener: &UnixListener) -> (TimedStream, Vec<u8>) {
    let deadline = Instant::now() + Duration::from_secs(5);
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

fn reply(mut stream: TimedStream, request: Received) {
    let response = Response {
        v: request.v,
        batch_id: request.batch_id,
        ok: Some(Success {
            items: request
                .items
                .into_iter()
                .rev()
                .map(|item| Output {
                    memory_id: item.memory_id,
                    spans: vec![Span {
                        start: 0,
                        end: u32::try_from(item.text.len()).unwrap(),
                        label: request.labels[0].clone(),
                        score: request.threshold,
                    }],
                })
                .collect(),
        }),
        err: None,
    };
    let mut body = Vec::new();
    ciborium::into_writer(&response, &mut body).unwrap();
    let length = u32::try_from(body.len()).unwrap();
    stream.write_all(&length.to_be_bytes()).unwrap();
    stream.write_all(&body).unwrap();
}

fn classify_one(client: &ClassifierClient) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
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
            assert_eq!(request.v, VERSION);
            assert_eq!(request.labels, labels);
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
