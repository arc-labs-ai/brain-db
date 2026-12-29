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
use brain_protocol::ops::memory::RecallTrace;
use brain_protocol::ops::space_state::Known;
use brain_protocol::shared::primitives::EdgeKindWire;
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
    active_records, calibrate, control_store, hint_pending, open_copy, Client, Space, Subscription,
    ORTHOGONAL, POLL_DEADLINE, POLL_INTERVAL,
};
use support_harness::{
    start_with_configured_provider, start_with_real_keystore_and_provider, KeywordDispatcher,
    NamedDetections, ProviderKey, Server,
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
        time_window: None,
    };
    match client.call(RequestBody::Recall(request)).await {
        (_, ResponseBody::Recall(response)) => response.memories,
        (opcode, body) => panic!("RECALL in {space:?} failed: opcode={opcode} {body:?}"),
    }
}

/// RECALL for `cue` in `space` with its trace and each hit's edges.
async fn traced_recall(
    client: &mut Client,
    space: Space,
    cue: &str,
    max_results: u32,
) -> (Vec<MemoryResult>, Box<RecallTrace>) {
    traced_recall_of(client, space, cue, max_results, Vec::new()).await
}

/// [`traced_recall`] over the memories of `kinds` only.
async fn traced_recall_of(
    client: &mut Client,
    space: Space,
    cue: &str,
    max_results: u32,
    kinds: Vec<MemoryKindWire>,
) -> (Vec<MemoryResult>, Box<RecallTrace>) {
    let request = RecallRequest {
        scope: Default::default(),
        trace: true,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds,
        speaker: None,
        entity: None,
        state: brain_protocol::ops::memory::MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: true,
        include_graph: false,
        include_text: true,
        txn_id: None,
        act_as: space.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    match client.call(RequestBody::Recall(request)).await {
        (_, ResponseBody::Recall(response)) => (
            response.memories,
            response.trace.expect("a traced RECALL answers its trace"),
        ),
        (opcode, body) => panic!("traced RECALL in {space:?} failed: opcode={opcode} {body:?}"),
    }
}

/// Every fused candidate is returned or named in exactly one drop list.
fn assert_every_candidate_accounted(hits: &[MemoryResult], trace: &RecallTrace) {
    let chain = &trace.filter_chain;
    let dropped = [
        &chain.dropped_by_salience,
        &chain.dropped_by_supersession,
        &chain.dropped_by_as_of,
        &chain.dropped_by_summary,
        &chain.dropped_by_limit,
    ];
    let plain = [
        &chain.dropped_by_type,
        &chain.dropped_by_temporal,
        &chain.dropped_by_confidence,
        &chain.dropped_by_tombstone,
    ];
    let mut ids: Vec<u128> = hits.iter().map(|hit| hit.memory_id).collect();
    ids.extend(
        dropped
            .iter()
            .flat_map(|list| list.iter().map(|drop| drop.id)),
    );
    ids.extend(plain.iter().flat_map(|list| list.iter().copied()));
    let named = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), named, "a candidate is named twice: {chain:?}");
    assert_eq!(chain.before as usize, named, "{chain:?} hits {hits:?}");
    assert_eq!(chain.after_limit as usize, hits.len(), "{chain:?}");
    assert_eq!(
        chain.after_salience as usize,
        chain.before as usize - chain.dropped_by_salience.len()
    );
    assert_eq!(
        chain.after_summary as usize,
        chain.after_as_of as usize - chain.dropped_by_summary.len()
    );
}

/// A returned summary ranks behind every source of it that is returned, and
/// is returned only while one of its sources is not; it is withheld, named in
/// the trace, only when all of them rank ahead of it.
fn assert_summary_placement(
    hits: &[MemoryResult],
    trace: &RecallTrace,
    summary: u128,
    sources: &[u128],
) {
    let rank = |id: u128| hits.iter().position(|hit| hit.memory_id == id);
    let withheld = trace
        .filter_chain
        .dropped_by_summary
        .iter()
        .any(|drop| drop.id == summary);
    match rank(summary) {
        Some(at) => {
            assert!(!withheld);
            assert!(
                sources
                    .iter()
                    .all(|&source| rank(source).is_none_or(|r| r < at)),
                "a returned summary never outranks a returned source: {hits:?}"
            );
            assert!(
                sources
                    .iter()
                    .any(|&source| rank(source).is_none_or(|r| r > at)),
                "a returned summary leads one of its sources: {hits:?}"
            );
        }
        None => assert!(
            withheld
                || trace
                    .filter_chain
                    .dropped_by_limit
                    .iter()
                    .any(|d| d.id == summary),
            "a summary missing from the page is named in the trace: {:?}",
            trace.filter_chain
        ),
    }
    if withheld {
        for &source in sources {
            assert!(
                rank(source).is_some(),
                "a withheld summary's sources are returned: {hits:?}"
            );
        }
    }
}

/// Whether `space`'s consolidation hint is set and how many memories its
/// queue holds, read from copies of the running server's files.
async fn consolidation_backlog(
    server: &Server,
    data_dir: &std::path::Path,
    scratch: &std::path::Path,
) -> (bool, usize) {
    let control = control_store(data_dir, NAMESPACE, Some(scratch));
    let hinted = open_copy(&control, scratch).is_some_and(|control| {
        hint_pending(&control, TARGET, brain_metadata::SpaceWork::Consolidation)
    });
    let (_, records) = active_records(data_dir, TARGET, Some(scratch));
    server.checkpoint().await;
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
async fn near_duplicates_consolidate_into_a_summary_said_at_its_latest_source_and_recall_keeps_evidence(
) {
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
    let start = || {
        start_with_real_keystore_and_provider(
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
    };
    let server = start().await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    for space in [TARGET, SIBLING] {
        svc.create_space(space, SUBJECT).await;
    }
    drop(svc);
    server.stop().await;
    calibrate(data_dir.path(), &[TARGET, SIBLING], MODEL, ORTHOGONAL);
    let server = start().await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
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
    // The summary inherits the latest said-at of its sources.
    assert_eq!(summary.created_at, Some((&created_at(LATEST)).into()));
    let (_, path) = active_records(data_dir.path(), TARGET, Some(scratch.path()));
    server.checkpoint().await;
    let records = open_copy(&path, scratch.path()).expect("open copied generation");
    let txn = records.read_txn().unwrap();
    let table = txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .unwrap();
    let row = redb::ReadableTable::get(&table, &summary.memory_id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    assert!(!row.sealed_source_context().is_empty());
    assert_eq!(summary.ingested_at, row.ingested_at);

    let bounded_summary = recall(&mut svc, TARGET, "reports", Some(LATEST), 20).await;
    assert!(bounded_summary
        .iter()
        .any(|hit| hit.memory_id == summary.memory_id));
    let after_summary = recall(&mut svc, TARGET, "reports", Some(LATEST + 1), 20).await;
    assert!(after_summary
        .iter()
        .all(|hit| hit.memory_id != summary.memory_id));

    let (evidence, trace) = traced_recall(&mut svc, TARGET, "invoice", 20).await;
    for (encoded, time) in [(first, LATEST), (second, EARLIEST)] {
        let source = evidence
            .iter()
            .find(|hit| hit.memory_id == encoded.memory_id)
            .unwrap();
        assert_eq!(source.created_at, Some((&created_at(time)).into()));
        assert_eq!(source.ingested_at, encoded.ingested_at);
    }
    assert_every_candidate_accounted(&evidence, &trace);
    assert_summary_placement(&evidence, &trace, summary.memory_id, &[a, b]);

    let on_boundary = recall(&mut svc, TARGET, "invoice", Some(LATEST), 20).await;
    assert!(on_boundary.iter().any(|hit| hit.memory_id == a));
    assert!(on_boundary.iter().all(|hit| hit.memory_id != b));
    let too_old = recall(&mut svc, TARGET, "invoice", Some(LATEST + 1), 20).await;
    assert!(too_old.iter().all(|hit| hit.memory_id != a));

    // Coverage keeps both near-duplicate sources as distinct evidence beside
    // the lunch memory. "invoice" is held by half the space's memories, so
    // only "lunch" carries lexical weight and the page's order is the fused
    // rank, not the sources first.
    let diverse = recall(&mut svc, TARGET, "invoice lunch", None, 3).await;
    let order: Vec<_> = diverse.iter().map(|hit| hit.memory_id).collect();
    assert_eq!(order.len(), 3, "{diverse:?}");
    assert!(
        order.contains(&a) && order.contains(&b) && order.contains(&c),
        "{diverse:?}"
    );
    let lunch = diverse.iter().find(|hit| hit.memory_id == c).unwrap();
    assert_eq!(lunch.created_at, None);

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
        let backlog = consolidation_backlog(&server, data_dir.path(), scratch.path()).await;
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
            "predicate": {"base_form": "travel", "definition": "Go to a place.", "symmetric": false},
            "roles": [
                {"role": "subject", "quote": "Frank Brown", "description": null},
                {"role": "object", "quote": "the planetarium", "description": null}
            ],
            "circumstances": [], "polarity": "positive", "modality": "actual",
            "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
            "time": {"value": "2020-01-15T00:00:00Z", "precision": "second", "anchor": "explicit UTC timestamp", "quote": "2020-01-15T00:00:00Z", "rule": null},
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
            .find(|hit| hit.memory_id == source && !hit.claims.is_empty())
        {
            assert_eq!(hits[0].memory_id, source);
            assert_eq!(hit.text, TURN);
            assert!(hit
                .contributing_retrievers
                .contains(&brain_protocol::RetrieverNameWire::Statement));
            let claim = &hit.claims[0];
            assert_eq!(claim.subject_text, "Frank Brown");
            assert!(
                matches!(&claim.value, brain_protocol::ClaimValueWire::Literal { text } if text.contains("planetarium"))
            );
            // The event's authored time travels as its cited assertion time,
            // at the precision the source stated it.
            assert_eq!(claim.event_at_unix_nanos, None);
            assert!(claim
                .assertion_times
                .as_deref()
                .unwrap_or_default()
                .iter()
                .any(|cited| matches!(
                    cited.time,
                    brain_core::nodes::ProjectedAssertionTime::Stated { bounds, precision, .. }
                    if precision == TimePrecision::Second
                        && bounds.start() == brain_core::nodes::AssertionTimeBound::Known(
                            brain_core::time::TimePoint::Instant(1_579_046_400_000_000_000),
                        )
                )));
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
    let start = || {
        start_with_real_keystore_and_provider(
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
    };
    let server = start().await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    svc.create_space(TARGET, SUBJECT).await;
    drop(svc);
    server.stop().await;
    calibrate(data_dir.path(), &[TARGET], MODEL, ORTHOGONAL);
    let server = start().await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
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
        let backlog = consolidation_backlog(&server, data_dir.path(), scratch.path()).await;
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

/// One domain's near-duplicate pair, the summary the provider writes for it,
/// the named referent the summary's fact is about, and two cues: one only the
/// summary matches lexically, and one only the sources match lexically while a
/// synonym of the domain's keyword matches all three semantically.
struct Domain {
    name: &'static str,
    sources: [&'static str; 2],
    summary: &'static str,
    referent: &'static str,
    matter: &'static str,
    summary_cue: &'static str,
    source_cue: &'static str,
}

const DOMAINS: [Domain; 3] = [
    Domain {
        name: "ticket",
        sources: [
            "Dana Ortiz reports the export button fails on ticket 4821.",
            "Dana Ortiz reports the export button still fails on ticket 4821.",
        ],
        summary: "Dana Ortiz escalated the failing export button on ticket 4821.",
        referent: "Dana Ortiz",
        matter: "ticket 4821",
        summary_cue: "escalated export",
        source_cue: "reports still defect",
    },
    Domain {
        name: "clinical",
        sources: [
            "Amara Singh noted dizziness after the morning dose.",
            "Amara Singh noted dizziness again after the morning dose.",
        ],
        summary: "Amara Singh has recurring dizziness following the morning dose.",
        referent: "Amara Singh",
        matter: "the morning dose",
        summary_cue: "recurring dizziness",
        source_cue: "noted again vertigo",
    },
    Domain {
        name: "sensor",
        sources: [
            "Pump P-7 logged vibration above the limit at the north station.",
            "Pump P-7 logged vibration above the limit again at the north station.",
        ],
        summary: "Pump P-7 vibration keeps exceeding the limit.",
        referent: "Pump P-7",
        matter: "the limit",
        summary_cue: "exceeding vibration",
        source_cue: "logged north tremor",
    },
];

const REFERENT_SCHEMA: &str = r#"
namespace tenant_space_consolidation
define entity_type Referent {}
define label_group referents {
    kind: Entity
    labels: [referent: "named referent" -> Referent]
}
define predicate bears_on {
    kind: Event
    subject: Entity<Referent>
    object: Value<text>
    roles: [subject: required Entity<Referent> slot subject, matter: required text slot object]
    aliases: ["concern"]
    description: "Be the state of a referent."
}
"#;

/// The provider's answer: a summary for a consolidation request, one fact
/// about the named referent for the composition of a source or a summary,
/// none otherwise.
fn domain_reply(request: &str) -> String {
    if request.contains(CONSOLIDATION_PROMPT) {
        return DOMAINS
            .iter()
            .find(|domain| request.contains(domain.sources[0]))
            .map_or_else(|| NO_FACTS.into(), |domain| domain.summary.into());
    }
    let Some((domain, quote)) = DOMAINS.iter().find_map(|domain| {
        std::iter::once(domain.summary)
            .chain(domain.sources)
            .find(|text| request.contains(text))
            .map(|text| (domain, text))
    }) else {
        return NO_FACTS.into();
    };
    serde_json::json!({"assertions": [{
        "id": null, "quote": quote,
        "predicate": {"base_form": "concern", "definition": "Be the state of a referent.", "symmetric": false},
        "roles": [
            {"role": "subject", "quote": domain.referent, "description": null},
            {"role": "object", "quote": domain.matter, "description": null}
        ],
        "circumstances": [], "polarity": "positive", "modality": "actual",
        "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null}
    }]})
    .to_string()
}

/// Consolidated memories in three unrelated domains are derived like any
/// memory — they bind the named referent their sources bind — and RECALL returns each
/// summary alongside its sources when it leads one of them, withholds it only
/// when both sources rank ahead, reaches its sources through `DerivedFrom`
/// edges, and accounts for every fused candidate in the trace.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn consolidated_summaries_are_derived_and_every_recall_candidate_is_accounted() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let provider = FixtureProvider::start(domain_reply).await;
    let start = || {
        start_with_configured_provider(
            data_dir.path(),
            KeywordDispatcher::new(
                &[
                    ("export", 0),
                    ("defect", 0),
                    ("dizziness", 1),
                    ("vertigo", 1),
                    ("vibration", 2),
                    ("tremor", 2),
                ],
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
                    label: "named referent",
                    names: &["Dana Ortiz", "Amara Singh", "Pump P-7"],
                }))
            },
        )
    };
    let server = start().await;
    let grant = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD;
    let token = server.mint_with_may_act(
        "svc",
        TARGET.id(),
        bits::ACT_AS | grant,
        vec![NAMESPACE.into()],
    );
    let mut client = Client::connect_with_token(&server, &token).await;
    client.create_space(TARGET, SUBJECT).await;
    drop(client);
    server.stop().await;
    calibrate(data_dir.path(), &[TARGET], MODEL, ORTHOGONAL);
    let server = start().await;
    let token = server.mint_with_may_act(
        "svc",
        TARGET.id(),
        bits::ACT_AS | grant,
        vec![NAMESPACE.into()],
    );
    let mut client = Client::connect_with_token(&server, &token).await;
    let mut schema_authority = TARGET.act_as(SUBJECT).expect("space authority");
    schema_authority.grant = grant;
    let (_, declared) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: REFERENT_SCHEMA.into(),
            dry_run: false,
            act_as: Some(schema_authority),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(&declared, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "{declared:?}"
    );
    let mut events = Subscription::open(&server, TARGET).await;
    let mut sources = Vec::new();
    for domain in &DOMAINS {
        let mut pair = Vec::new();
        for text in domain.sources {
            let written = client.encode(TARGET, SUBJECT, text).await;
            events.wait_for_settlement(written.lsn).await;
            pair.push(written.memory_id);
        }
        sources.push(pair);
    }

    let shard = &server.handles[0];
    let started = Instant::now();
    let summaries: Vec<u128> = loop {
        shard
            .worker_control("space_consolidation".into(), WorkerAction::RunNow)
            .await
            .expect("the shard answers");
        let mut found = Vec::new();
        for domain in &DOMAINS {
            let (hits, _) = traced_recall_of(
                &mut client,
                TARGET,
                domain.summary_cue,
                20,
                vec![MemoryKindWire::Consolidated],
            )
            .await;
            if let Some(hit) = hits.iter().find(|hit| {
                hit.text == domain.summary
                    && matches!(hit.counts, Known::Exact { value } if value.entities > 0)
            }) {
                found.push(hit.memory_id);
            }
        }
        if found.len() == DOMAINS.len() {
            break found;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "not every domain answered a derived summary: {found:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    };

    for ((domain, summary), pair) in DOMAINS.iter().zip(&summaries).zip(&sources) {
        let (hits, trace) = traced_recall(&mut client, TARGET, domain.summary_cue, 20).await;
        assert_every_candidate_accounted(&hits, &trace);
        assert_summary_placement(&hits, &trace, *summary, pair);
        assert!(
            trace
                .filter_chain
                .dropped_by_summary
                .iter()
                .any(|drop| drop.id == *summary),
            "{}: a summary whose sources both rank on the page yields to them: {:?} {hits:?}",
            domain.name,
            trace.filter_chain
        );

        let (hits, _) = traced_recall_of(
            &mut client,
            TARGET,
            domain.summary_cue,
            20,
            vec![MemoryKindWire::Consolidated],
        )
        .await;
        let hit = hits
            .iter()
            .find(|hit| hit.memory_id == *summary)
            .unwrap_or_else(|| panic!("{}: the summary leads its cue: {hits:?}", domain.name));
        assert_eq!(hit.kind, MemoryKindWire::Consolidated, "{}", domain.name);
        // No source states a said-at, so the summary has none either.
        assert_eq!(hit.created_at, None, "{}", domain.name);
        let Known::Exact { value: counts } = hit.counts else {
            panic!("{}: counts are exact: {hit:?}", domain.name);
        };
        assert!(counts.entities >= 1, "{}: {counts:?}", domain.name);
        assert!(counts.statements >= 1, "{}: {counts:?}", domain.name);
        let derived: Vec<u128> = hit
            .edges
            .iter()
            .flatten()
            .filter(|edge| edge.kind == EdgeKindWire::DerivedFrom)
            .map(|edge| edge.target)
            .collect();
        for source in pair {
            assert!(
                derived.contains(source),
                "{}: the summary reaches its source {source}: {derived:?}",
                domain.name
            );
        }

        let (hits, trace) = traced_recall(&mut client, TARGET, domain.source_cue, 20).await;
        assert_every_candidate_accounted(&hits, &trace);
        assert_summary_placement(&hits, &trace, *summary, pair);
        assert!(
            trace
                .filter_chain
                .dropped_by_summary
                .iter()
                .any(|drop| drop.id == *summary),
            "{}: a summary behind both sources is withheld and named: {:?} {hits:?}",
            domain.name,
            trace.filter_chain
        );
    }
    server.stop().await;
}

/// Runs the space consolidation and link workers once each.
async fn run_consolidation_pass(server: &Server) {
    let shard = &server.handles[0];
    for worker in ["space_link", "space_consolidation"] {
        assert!(
            shard
                .worker_control(worker.into(), WorkerAction::RunNow)
                .await
                .expect("the shard answers"),
            "{worker} is registered"
        );
    }
}

/// Settled writes whose near-duplicates still await consolidation report the
/// backlog and keep the space from being quiescent, also while a pass holds
/// them; once consolidation drains, the space is quiescent and a further
/// pass appends nothing. Each domain lives in its own space.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_is_quiescent_only_after_consolidation_drains_and_an_idle_pass_appends_nothing() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let domains = [(TARGET, &DOMAINS[0]), (SIBLING, &DOMAINS[1])];
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let released = Arc::new(AtomicBool::new(false));
    let gate = Arc::clone(&released);
    let provider = FixtureProvider::start(move |request| {
        if !request.contains(CONSOLIDATION_PROMPT) {
            return NO_FACTS.into();
        }
        // The fixture's runtime keeps serving while this summary is held.
        tokio::task::block_in_place(|| {
            while !gate.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        });
        DOMAINS
            .iter()
            .find(|domain| request.contains(domain.sources[0]))
            .map_or_else(|| NO_FACTS.into(), |domain| domain.summary.into())
    })
    .await;
    let start = || {
        start_with_real_keystore_and_provider(
            data_dir.path(),
            KeywordDispatcher::new(&[("export", 0), ("dizziness", 1)], MODEL),
            ProviderKey {
                namespace: NAMESPACE,
                provider: "openai",
                base_url: &provider.base_url,
                model: "fixture-chat",
                api_key: API_KEY,
            },
        )
    };
    let server = start().await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    for (space, _) in domains {
        svc.create_space(space, SUBJECT).await;
    }
    drop(svc);
    server.stop().await;
    calibrate(data_dir.path(), &[TARGET, SIBLING], MODEL, ORTHOGONAL);
    let server = start().await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    for (space, domain) in domains {
        let mut events = Subscription::open(&server, space).await;
        for text in domain.sources {
            let written = svc.encode(space, SUBJECT, text).await;
            events.wait_for_settlement(written.lsn).await;
        }
    }

    for (space, domain) in domains {
        let started = Instant::now();
        let status = loop {
            let status = svc.space_status(space, SUBJECT).await;
            if status.settled && status.consolidation_pending >= 2 {
                break status;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "{}: the near-duplicates were never queued for consolidation: {status:?}",
                domain.name
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        };
        assert!(
            !status.quiescent,
            "{}: settled writes awaiting consolidation are not quiescent: {status:?}",
            domain.name
        );
    }

    // A pass now holds the queued memories while its summary is composed.
    run_consolidation_pass(&server).await;
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    for (space, domain) in domains {
        let status = svc.space_status(space, SUBJECT).await;
        assert!(
            status.consolidation_pending >= 2 && !status.quiescent,
            "{}: memories a running pass holds are still pending: {status:?}",
            domain.name
        );
    }

    released.store(true, Ordering::Release);
    let mut drained = Vec::new();
    for (space, domain) in domains {
        let started = Instant::now();
        let status = loop {
            let status = svc.space_status(space, SUBJECT).await;
            if status.quiescent {
                break status;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "{}: the space never became quiescent: {status:?}",
                domain.name
            );
            run_consolidation_pass(&server).await;
            tokio::time::sleep(POLL_INTERVAL).await;
        };
        assert!(status.settled, "{}: {status:?}", domain.name);
        assert_eq!(status.consolidation_pending, 0, "{}", domain.name);
        assert_eq!(status.links_pending, 0, "{}", domain.name);
        let (hits, _) = traced_recall_of(
            &mut svc,
            space,
            domain.summary_cue,
            20,
            vec![MemoryKindWire::Consolidated],
        )
        .await;
        assert!(
            hits.iter().any(|hit| hit.text == domain.summary),
            "{}: a quiescent space holds its summary: {hits:?}",
            domain.name
        );
        drained.push(status);
    }
    let summaries = provider.consolidations().len();
    assert_eq!(summaries, domains.len(), "each cluster is summarised once");

    for _ in 0..3 {
        run_consolidation_pass(&server).await;
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    }
    for ((space, domain), before) in domains.into_iter().zip(drained) {
        let after = svc.space_status(space, SUBJECT).await;
        assert_eq!(
            after.accepted_write_lsn, before.accepted_write_lsn,
            "{}: an idle consolidation pass appends no record: {after:?}",
            domain.name
        );
        assert!(after.quiescent, "{}: {after:?}", domain.name);
    }
    assert_eq!(provider.consolidations().len(), summaries);
    server.stop().await;
}
