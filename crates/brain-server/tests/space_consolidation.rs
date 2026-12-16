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

use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
use brain_core::time::TimePrecision;
use brain_metadata::api_keys::bits;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EncodeRequest, MemoryKindWire, MemoryResult, RecallRequest, SchemaScope, SchemaUploadRequest,
};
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
use support_harness::{
    start_with_configured_provider, start_with_real_keystore_and_provider, KeywordDispatcher,
    NamedDetections, ProviderKey,
};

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
/// A compose answer that finds no fact.
const NO_FACTS: &str = r#"{"assertions":[]}"#;

/// An OpenAI-dialect chat endpoint on the loopback that records the requests it serves.
struct FixtureProvider {
    base_url: String,
    requests: Arc<Mutex<Vec<String>>>,
}

impl FixtureProvider {
    /// Answers each request with `reply`'s text, finished cleanly.
    async fn start(reply: impl Fn(&str) -> String + Send + Sync + 'static) -> Self {
        Self::start_finishing(move |request| (reply(request), "stop")).await
    }

    /// Answers each request with `reply`'s text and finish reason.
    async fn start_finishing(
        reply: impl Fn(&str) -> (String, &'static str) + Send + Sync + 'static,
    ) -> Self {
        brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let served = Arc::clone(&requests);
        let reply = Arc::new(reply);
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let served = Arc::clone(&served);
                let reply = Arc::clone(&reply);
                tokio::spawn(async move {
                    let request = read_request(&mut stream).await;
                    let (content, finish_reason) = reply(&request);
                    served.lock().unwrap().push(request);
                    let body = serde_json::json!({
                        "model": "fixture-chat",
                        "choices": [{
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": finish_reason,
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
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: brain_protocol::ops::memory::MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id: None,
        act_as: space.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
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

fn created_at(nanos: u64) -> CreatedAt {
    CreatedAt::new(
        brain_core::time::TimePoint::Instant(i128::from(nanos)),
        TimePrecision::Nanos,
        None,
    )
    .unwrap()
}

async fn encode_dated(
    client: &mut Client,
    text: &str,
    time: u64,
) -> brain_protocol::EncodeResponse {
    let source_context = SourceContext::new(
        SourceContextParts {
            created_at: Some(created_at(time)),
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .expect("dated source context");
    let request = RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: Some((&source_context).into()),
        act_as: TARGET.act_as(SUBJECT),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    });
    match client.call(request).await {
        (_, ResponseBody::Encode(response)) => response,
        (opcode, body) => panic!("dated ENCODE failed: opcode={opcode} {body:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn near_duplicates_consolidate_into_an_undated_summary_and_recall_keeps_evidence() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = FixtureProvider::start(|request| {
        if request.contains(CONSOLIDATION_PROMPT) {
            SUMMARY.into()
        } else {
            NO_FACTS.into()
        }
    })
    .await;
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

    let first = encode_dated(&mut svc, INVOICE, LATEST).await;
    target_events.wait_for_settlement(first.lsn).await;
    let second = encode_dated(&mut svc, INVOICE_AGAIN, EARLIEST).await;
    target_events.wait_for_settlement(second.lsn).await;
    let lunch = svc.encode(TARGET, SUBJECT, LUNCH).await;
    target_events.wait_for_settlement(lunch.lsn).await;
    let sibling = svc.encode(SIBLING, SUBJECT, INVOICE).await;
    sibling_events.wait_for_settlement(sibling.lsn).await;
    let (a, b, c, e) = (
        first.memory_id,
        second.memory_id,
        lunch.memory_id,
        sibling.memory_id,
    );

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
    assert_eq!(summary.created_at, None);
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
    assert!(row.sealed_source_context().is_empty());
    assert_eq!(summary.ingested_at, row.ingested_at);

    let bounded_summary = recall(&mut svc, TARGET, "reports", Some(LATEST), 20).await;
    assert!(bounded_summary
        .iter()
        .all(|hit| hit.memory_id != summary.memory_id));

    let evidence = recall(&mut svc, TARGET, "invoice", None, 20).await;
    for (encoded, time) in [(first, LATEST), (second, EARLIEST)] {
        let source = evidence
            .iter()
            .find(|hit| hit.memory_id == encoded.memory_id)
            .unwrap();
        assert_eq!(source.created_at, Some((&created_at(time)).into()));
        assert_eq!(source.ingested_at, encoded.ingested_at);
    }
    assert!(evidence
        .iter()
        .all(|hit| hit.memory_id != summary.memory_id));

    let on_boundary = recall(&mut svc, TARGET, "invoice", Some(LATEST), 20).await;
    assert!(on_boundary.iter().any(|hit| hit.memory_id == a));
    assert!(on_boundary.iter().all(|hit| hit.memory_id != b));
    let too_old = recall(&mut svc, TARGET, "invoice", Some(LATEST + 1), 20).await;
    assert!(too_old.iter().all(|hit| hit.memory_id != a));

    // Coverage keeps rank order: both near-duplicate sources stay distinct
    // evidence ahead of the lunch memory, which the next slot returns.
    let diverse = recall(&mut svc, TARGET, "invoice lunch", None, 3).await;
    let order: Vec<_> = diverse.iter().map(|hit| hit.memory_id).collect();
    assert_eq!(order.len(), 3, "{diverse:?}");
    assert!(
        order[..2].contains(&a) && order[..2].contains(&b),
        "{diverse:?}"
    );
    assert_eq!(order[2], c);
    assert_eq!(diverse[2].created_at, None);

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
    assert!(
        !request.contains("\"temperature\"") && !request.contains("\"response_format\""),
        "the summary asks for nothing a model may refuse: {request}"
    );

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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recall_returns_a_memory_through_its_extracted_statement() {
    const TURN: &str = "Frank Brown traveled to the planetarium on 2020-01-15T00:00:00Z.";
    const TRAVEL_SCHEMA: &str = r#"
namespace tenant_space_consolidation
define entity_type Person {}
define label_group travellers {
    kind: Entity
    labels: [traveller: "named traveller" -> Person]
}
define predicate traveled_to {
    kind: Event
    subject: Entity<Person>
    object: Value<text>
    roles: [subject: required Entity<Person> slot subject, place: required text slot object]
    aliases: ["travel"]
    description: "Go to a place."
}
"#;
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let provider = FixtureProvider::start(|request| {
        if !request.contains(TURN) {
            return NO_FACTS.into();
        }
        serde_json::json!({"assertions": [{
            "id": null, "quote": TURN,
            "predicate": {"base_form": "travel", "definition": "Go to a place."},
            "roles": [
                {"role": "subject", "quote": "Frank Brown"},
                {"role": "object", "quote": "the planetarium"}
            ],
            "circumstances": [], "polarity": "positive", "modality": "actual",
            "recurrence": "single", "property": null, "basis": "stated", "links": [],
            "time": {"value": "2020-01-15T00:00:00Z", "precision": "second", "anchor": "explicit UTC timestamp", "quote": "2020-01-15T00:00:00Z"},
            "source": {"who": "unknown creator", "relayed_by": null}
        }]})
        .to_string()
    })
    .await;
    let server = start_with_configured_provider(
        data_dir.path(),
        KeywordDispatcher::new(
            &[("traveled", 0), ("inventory", 1), ("planetarium", 2)],
            MODEL,
        ),
        ProviderKey {
            namespace: NAMESPACE,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: API_KEY,
        },
        |spawn| {
            spawn.with_fixture_classifier(Arc::new(NamedDetections {
                label: "named traveller",
                names: &["Frank Brown"],
            }))
        },
    )
    .await;
    let grant = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD;
    let token = server.mint_with_may_act(
        "svc",
        TARGET.id(),
        bits::ACT_AS | grant,
        vec![NAMESPACE.into()],
    );
    let mut client = Client::connect_with_token(&server, &token).await;
    client.create_space(TARGET, SUBJECT).await;
    let mut schema_authority = TARGET.act_as(SUBJECT).expect("space authority");
    schema_authority.grant = grant;
    let (_, declared) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: TRAVEL_SCHEMA.into(),
            dry_run: false,
            act_as: Some(schema_authority),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(&declared, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "{declared:?}"
    );
    let mut extraction = Subscription::open(&server, TARGET).await;
    let distractor = client
        .encode(TARGET, SUBJECT, "The inventory count was complete.")
        .await
        .memory_id;
    extraction.wait_for_extraction(&[distractor]).await;
    let source = client.encode(TARGET, SUBJECT, TURN).await.memory_id;
    extraction.wait_for_extraction(&[source]).await;
    let started = Instant::now();
    loop {
        let hits = recall(&mut client, TARGET, "planetarium", None, 1).await;
        if let Some(hit) = hits
            .iter()
            .find(|hit| hit.memory_id == source && !hit.matched_statements.is_empty())
        {
            assert_eq!(hits[0].memory_id, source);
            assert_eq!(hit.text, TURN);
            assert!(hit
                .contributing_retrievers
                .contains(&brain_protocol::RetrieverNameWire::Statement));
            let matched = &hit.matched_statements[0];
            assert_eq!(matched.subject, "Frank Brown");
            assert!(matched.text.contains("planetarium"));
            assert_eq!(matched.event_at_unix_nanos, Some(1_579_046_400_000_000_000));
            break;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "statement did not surface its source: {hits:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    server.stop().await;
}

/// A provider that cuts every summary off at its output budget fails the
/// cluster visibly under `truncated`, a bounded number of times, and the
/// cluster is then given up: its memories leave the queue unconsolidated and
/// the worker stops asking.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_summary_cut_off_at_its_budget_fails_visibly_then_gives_the_cluster_up() {
    use brain_workers::workers::space_consolidation::{ConsolidationFailure, MAX_CLUSTER_ATTEMPTS};

    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = FixtureProvider::start_finishing(|request| {
        if request.contains(CONSOLIDATION_PROMPT) {
            ("K. Lane reports that the".into(), "length")
        } else {
            (NO_FACTS.into(), "stop")
        }
    })
    .await;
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
    svc.create_space(TARGET, SUBJECT).await;
    let mut events = Subscription::open(&server, TARGET).await;
    for text in [INVOICE, INVOICE_AGAIN] {
        let written = svc.encode(TARGET, SUBJECT, text).await;
        events.wait_for_settlement(written.lsn).await;
    }

    let shard = &server.handles[0];
    let started = Instant::now();
    loop {
        shard
            .worker_control("space_consolidation".into(), WorkerAction::RunNow)
            .await
            .expect("the shard answers");
        let metrics = shard.space_consolidation_metrics().snapshot();
        let backlog = consolidation_backlog(data_dir.path(), scratch.path());
        if metrics.abandoned(ConsolidationFailure::Truncated) == 1 && backlog == (false, 0) {
            assert_eq!(
                metrics.failures(ConsolidationFailure::Truncated),
                u64::from(MAX_CLUSTER_ATTEMPTS)
            );
            assert_eq!(
                metrics.last_failure().map(|(reason, _)| reason),
                Some(ConsolidationFailure::Truncated)
            );
            break;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the cluster was never given up: {metrics:?} backlog {backlog:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }

    let hits = recall(&mut svc, TARGET, "invoice", None, 20).await;
    assert!(
        hits.iter()
            .all(|hit| hit.kind != MemoryKindWire::Consolidated),
        "a cut-off summary is never stored: {hits:?}"
    );
    let asked = provider.consolidations().len();
    assert_eq!(asked, MAX_CLUSTER_ATTEMPTS as usize);
    for _ in 0..3 {
        shard
            .worker_control("space_consolidation".into(), WorkerAction::RunNow)
            .await
            .expect("the shard answers");
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    assert_eq!(
        provider.consolidations().len(),
        asked,
        "a given-up cluster is not retried"
    );
    server.stop().await;
}
