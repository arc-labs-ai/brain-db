//! Consolidation of a created space's near-duplicates, over the wire.
//!
//! Two memories of one subject that the link worker finds near-identical are
//! queued for consolidation. The consolidation worker summarises them
//! through the namespace's own LLM credential, embeds the summary and writes
//! one `Consolidated` memory derived from both. RECALL keeps matching
//! sources and can retrieve the summary on its own. A sibling space holding a similar memory
//! is untouched, and the space's consolidation queue and hint clear.
//!
//! The server embeds on a keyword fixture, so texts sharing a keyword embed
//! to the same unit vector, and its namespace's chat credential names a
//! fixture provider on the loopback.

#![cfg(target_os = "linux")]

use std::sync::{Arc, Mutex};
use std::time::Instant;

use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{EncodeRequest, MemoryKindWire, MemoryResult, RecallRequest};
use brain_server::shard::WorkerAction;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{
    active_records, control_store, hint_pending, open_copy, Client, Space, Subscription,
    POLL_DEADLINE, POLL_INTERVAL,
};
use support_harness::{start_with_real_keystore_and_provider, KeywordDispatcher, ProviderKey};

const NAMESPACE: &str = "tenant_space_consolidation";
const TARGET: Space = Space::new(NAMESPACE, "space-target");
const SIBLING: Space = Space::new(NAMESPACE, "space-sibling");
const SUBJECT: &str = "end-user-1";
const MODEL: [u8; 16] = [0x52; 16];
const KEYWORDS: &[(&str, usize)] = &[("invoice", 0), ("lunch", 1)];
const API_KEY: &str = "sk-fixture-consolidation-key";

const INVOICE: &str = "K. Lane says the invoice is overdue at Acme.";
const INVOICE_AGAIN: &str = "K. Lane says the invoice is still overdue at Acme.";
const LUNCH: &str = "M. Park has lunch plans for Friday.";
const EARLIEST: u64 = 1_700_000_000_000_000_000;
const LATEST: u64 = EARLIEST + 1_000_000_000;
const SUMMARY: &str = "K. Lane reports that the Acme invoice is overdue.";

/// The marker of the consolidation prompt's system block.
const CONSOLIDATION_PROMPT: &str = "memory consolidation system";

/// An OpenAI-dialect chat endpoint on the loopback that answers every
/// completion with [`SUMMARY`] and keeps each request it served.
struct FixtureProvider {
    base_url: String,
    requests: Arc<Mutex<Vec<String>>>,
}

impl FixtureProvider {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let served = Arc::clone(&requests);
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let served = Arc::clone(&served);
                tokio::spawn(async move {
                    let request = read_request(&mut stream).await;
                    served.lock().unwrap().push(request);
                    let body = serde_json::json!({
                        "model": "fixture-chat",
                        "choices": [{
                            "message": {"role": "assistant", "content": SUMMARY},
                            "finish_reason": "stop",
                        }],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    })
                    .to_string();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                         content-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.flush().await;
                });
            }
        });
        Self { base_url, requests }
    }

    /// The consolidation requests served so far, headers and body.
    fn consolidations(&self) -> Vec<String> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|request| request.contains(CONSOLIDATION_PROMPT))
            .cloned()
            .collect()
    }
}

/// One HTTP request's head and body, read to its `content-length`.
async fn read_request(stream: &mut tokio::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream.read(&mut chunk).await.unwrap_or(0);
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        let text = String::from_utf8_lossy(&buf);
        if let Some(head_end) = text.find("\r\n\r\n") {
            let length = text[..head_end]
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())?
                })
                .unwrap_or(0);
            if buf.len() >= head_end + 4 + length {
                break;
            }
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// The hits RECALL answers for `cue` in `space`, with their text.
async fn recall(
    client: &mut Client,
    space: Space,
    cue: &str,
    age_bound: Option<u64>,
    max_results: u32,
) -> Vec<MemoryResult> {
    let request = RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: age_bound,
        as_of_record_time_unix_nanos: None,
        kind_filter: None,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id: None,
        act_as: space.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
    };
    match client.call(RequestBody::Recall(request)).await {
        (_, ResponseBody::Recall(response)) => response.memories,
        (opcode, body) => panic!("RECALL in {space:?} failed: opcode={opcode} {body:?}"),
    }
}

/// Whether `space`'s consolidation hint is set and how many memories its
/// queue holds, read from copies of the running server's files.
fn consolidation_backlog(data_dir: &std::path::Path, scratch: &std::path::Path) -> (bool, usize) {
    let control = control_store(data_dir, NAMESPACE, Some(scratch));
    let hinted = open_copy(&control, scratch).is_some_and(|control| {
        hint_pending(&control, TARGET, brain_metadata::SpaceWork::Consolidation)
    });
    let (_, records) = active_records(data_dir, TARGET, Some(scratch));
    let queued = open_copy(&records, scratch).map_or(usize::MAX, |records| {
        let txn = records.read_txn().expect("read generation records");
        brain_metadata::consolidation_queue(&txn, 64)
            .expect("read consolidation queue")
            .len()
    });
    (hinted, queued)
}

async fn encode_dated(client: &mut Client, text: &str, time: u64) -> u128 {
    let request = RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        occurred_at_unix_nanos: Some(time),
        act_as: TARGET.act_as(SUBJECT),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    });
    match client.call(request).await {
        (_, ResponseBody::Encode(response)) => response.memory_id,
        (opcode, body) => panic!("dated ENCODE failed: opcode={opcode} {body:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn near_duplicates_consolidate_into_a_dated_summary_and_recall_keeps_evidence() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = FixtureProvider::start().await;
    let server = start_with_real_keystore_and_provider(
        data_dir.path(),
        KeywordDispatcher::new(KEYWORDS, MODEL),
        ProviderKey {
            namespace: NAMESPACE,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: API_KEY,
        },
    )
    .await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    for space in [TARGET, SIBLING] {
        svc.create_space(space, SUBJECT).await;
    }
    let mut target_events = Subscription::open(&server, TARGET).await;
    let mut sibling_events = Subscription::open(&server, SIBLING).await;

    let a = encode_dated(&mut svc, INVOICE, LATEST).await;
    let b = encode_dated(&mut svc, INVOICE_AGAIN, EARLIEST).await;
    let c = svc.encode(TARGET, SUBJECT, LUNCH).await.memory_id;
    let e = svc.encode(SIBLING, SUBJECT, INVOICE).await.memory_id;
    target_events.link_events(&[a, b, c]).await;
    sibling_events.link_events(&[e]).await;

    let shard = &server.handles[0];
    let started = Instant::now();
    let hits = loop {
        assert!(
            shard
                .worker_control("space_consolidation".into(), WorkerAction::RunNow)
                .await
                .expect("the shard answers"),
            "the space consolidation worker is registered"
        );
        let hits = recall(&mut svc, TARGET, "reports", None, 20).await;
        if hits.iter().any(|hit| hit.text == SUMMARY) {
            break hits;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the target never answered its summary: {hits:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    };

    let summary = hits.iter().find(|hit| hit.text == SUMMARY).unwrap();
    assert_eq!(summary.kind, MemoryKindWire::Consolidated);
    assert!(![a, b, c, e].contains(&summary.memory_id));
    assert_eq!(summary.occurred_at_unix_nanos, Some(LATEST));
    let (_, path) = active_records(data_dir.path(), TARGET, Some(scratch.path()));
    let records = open_copy(&path, scratch.path()).expect("open copied generation");
    let txn = records.read_txn().unwrap();
    let table = txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .unwrap();
    let row = redb::ReadableTable::get(&table, &summary.memory_id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    let span = row.source_time_span().expect("consolidated source span");
    assert_eq!((span.earliest(), span.latest()), (EARLIEST, LATEST));

    let on_boundary = recall(&mut svc, TARGET, "reports", Some(LATEST), 20).await;
    assert!(on_boundary
        .iter()
        .any(|hit| hit.memory_id == summary.memory_id));
    let too_old = recall(&mut svc, TARGET, "reports", Some(LATEST + 1), 20).await;
    assert!(too_old.iter().all(|hit| hit.memory_id != summary.memory_id));

    let evidence = recall(&mut svc, TARGET, "invoice", None, 20).await;
    assert!(evidence.iter().any(|hit| hit.memory_id == a));
    assert!(evidence.iter().any(|hit| hit.memory_id == b));
    assert!(evidence
        .iter()
        .all(|hit| hit.memory_id != summary.memory_id));

    let diverse = recall(&mut svc, TARGET, "invoice lunch", None, 2).await;
    assert_eq!(diverse.len(), 2);
    assert!([a, b].contains(&diverse[0].memory_id));
    assert_eq!(diverse[1].memory_id, c);

    let consolidations = provider.consolidations();
    let [request] = consolidations.as_slice() else {
        panic!("one summary request: {consolidations:?}");
    };
    assert!(
        request.contains(&format!("Bearer {API_KEY}")),
        "the summary is billed to the namespace's own key"
    );
    assert!(request.contains(INVOICE) && request.contains(INVOICE_AGAIN));
    assert!(!request.contains(LUNCH), "only the cluster is summarised");

    let sibling = recall(&mut svc, SIBLING, "invoice", None, 20).await;
    assert!(
        sibling.iter().any(|hit| hit.memory_id == e),
        "the sibling answers its own memory: {sibling:?}"
    );
    assert!(
        sibling
            .iter()
            .all(|hit| hit.text != SUMMARY && hit.kind != MemoryKindWire::Consolidated),
        "the sibling holds no summary: {sibling:?}"
    );

    let started = Instant::now();
    loop {
        let backlog = consolidation_backlog(data_dir.path(), scratch.path());
        if backlog == (false, 0) {
            break;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the target's consolidation queue and hint never cleared: {backlog:?}"
        );
        shard
            .worker_control("space_consolidation".into(), WorkerAction::RunNow)
            .await
            .expect("the shard answers");
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    assert_eq!(
        provider.consolidations().len(),
        1,
        "a consolidated cluster is summarised once"
    );
    server.stop().await;
}
