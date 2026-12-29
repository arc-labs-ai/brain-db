//! A cue word held by half the space's memories or more carries no weight in
//! lexical or statement matching whenever another cue word tells memories
//! apart.
//!
//! A memory holds a word when its text or one of the questions it answers
//! does. The answered questions of a clinical, a logistics and a legal pair
//! of notes use the same question words, so those words are held by most
//! memories even where few memory texts use them. A memory sharing only such
//! words with the cue is no lexical or statement match; the memory that holds
//! the cue's telling words is.
//!
//! The scripted composer files one fact and one answered question for each
//! memory.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::Arc;

use brain_protocol::ops::memory::{RecallTrace, RecallTraceLane};
use brain_protocol::{
    RecallRequest, RecallResponseFrame, RecallScopeWire, RequestBody, ResponseBody,
};
use serde_json::{json, Value};

use brain_server::config;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{Client, Space, Subscription, POLL_DEADLINE, POLL_INTERVAL};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, Server};

const NAMESPACE: &str = "tenant_cue_term_weight";
const SPACE: Space = Space::new(NAMESPACE, "notes");
const SUBJECT: &str = "owner";
const MODEL: [u8; 16] = [0xC7; 16];
const KEYWORDS: &[(&str, usize)] = &[("patient", 1), ("sensor", 2), ("lease", 3)];

const STARTED: &str = "Patient started amlodipine 5 mg once daily.";
const READING: &str = "Blood pressure was 130/85 at the visit.";
const SENSOR: &str = "Sensor T-12 was recalibrated on Friday and was checked on Monday.";
const WAREHOUSE: &str = "Warehouse B is managed by Priya.";
const LEASE: &str = "The lease was signed on March 3 and was filed on March 4.";
const NOTICE: &str = "Tenants give 60 days written notice.";

/// Each memory, the question it answers and the quoted answer.
const NOTES: &[(&str, &str, &str)] = &[
    (
        STARTED,
        "What medication was the patient started on?",
        "amlodipine 5 mg once daily",
    ),
    (
        READING,
        "What was the blood pressure at the visit?",
        "130/85",
    ),
    (SENSOR, "When was the sensor recalibrated?", "on Friday"),
    (WAREHOUSE, "Who manages the warehouse?", "Priya"),
    (LEASE, "When was the lease signed?", "on March 3"),
    (
        NOTICE,
        "What notice do tenants give?",
        "60 days written notice",
    ),
];

/// The cue shares "what", "was", "the" and "on" with most memories and
/// "patient" and "started" with one.
const CUE: &str = "What was the patient started on?";

static HARNESS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const PERSON_PROMPT: &str = "named person";
const PLACE_PROMPT: &str = "named place";
const THING_PROMPT: &str = "named thing or product";

const DETECTED: &[(&str, &str)] = &[
    ("Priya", PERSON_PROMPT),
    ("Warehouse B", PLACE_PROMPT),
    ("Sensor T-12", THING_PROMPT),
    ("amlodipine", THING_PROMPT),
];

/// Detects every occurrence of each [`DETECTED`] name under its prompt.
struct ListedDetections;

impl brain_extractors::ClassifierModel for ListedDetections {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        Ok(DETECTED
            .iter()
            .filter(|(_, prompt)| labels.contains(prompt))
            .flat_map(|(name, prompt)| {
                text.match_indices(name)
                    .map(move |(start, _)| brain_extractors::ClassifiedSpan {
                        label: (*prompt).into(),
                        text: (*name).into(),
                        char_start: text[..start].chars().count(),
                        char_end: text[..start].chars().count() + name.chars().count(),
                        confidence: 0.95,
                    })
            })
            .collect())
    }

    fn version(&self) -> &str {
        "listed-names"
    }
}

/// One stated fact by an unknown creator, with no time and no links.
fn fact(quote: &str, (base_form, definition): (&str, &str), roles: Value) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": base_form, "definition": definition, "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated",
        "links": [], "value_time": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null}
    })
}

fn quoted(role: &str, quote: &str) -> Value {
    json!({"role": role, "quote": quote, "description": null})
}

fn facts(text: &str) -> Vec<Value> {
    let (quote, sense, roles) = match text {
        STARTED => (
            "Patient started amlodipine 5 mg once daily",
            ("start", "begin taking a medication"),
            json!([quoted("subject", "Patient"), quoted("object", "amlodipine")]),
        ),
        READING => (
            "Blood pressure was 130/85",
            ("measure", "have a recorded reading"),
            json!([
                quoted("subject", "Blood pressure"),
                quoted("object", "130/85")
            ]),
        ),
        SENSOR => (
            "Sensor T-12 was recalibrated on Friday",
            ("recalibrate", "adjust an instrument to a standard"),
            json!([quoted("object", "Sensor T-12")]),
        ),
        WAREHOUSE => (
            "Warehouse B is managed by Priya",
            ("manage", "oversee the operation of a facility"),
            json!([quoted("subject", "Priya"), quoted("object", "Warehouse B")]),
        ),
        LEASE => (
            "The lease was signed on March 3",
            ("sign", "put one's signature on a document"),
            json!([quoted("object", "The lease")]),
        ),
        NOTICE => (
            "Tenants give 60 days written notice",
            ("give", "provide something owed"),
            json!([
                quoted("subject", "Tenants"),
                quoted("object", "60 days written notice")
            ]),
        ),
        other => panic!("no facts scripted for {other:?}"),
    };
    vec![fact(quote, sense, roles)]
}

/// Answers each memory's compose call with its fact and its question, and a
/// recall follow-up with no further facts.
async fn composer() -> Provider {
    Provider::scripted(|request| {
        let parts: Vec<Value> = request["messages"]
            .as_array()?
            .iter()
            .filter_map(|message| serde_json::from_str(message["content"].as_str()?).ok())
            .collect();
        let text = parts.iter().find(|part| part["sentences"].is_array())?["text"].as_str()?;
        let task = parts.iter().find(|part| part["instruction"].is_string())?;
        if task["target_mentions"].is_array() {
            return Some(json!({"assertions": []}));
        }
        let questions: Vec<Value> = NOTES
            .iter()
            .filter(|(memory, _, _)| *memory == text)
            .map(|(_, question, answer)| json!({"question": question, "answer": answer}))
            .collect();
        Some(json!({"assertions": facts(text), "questions": questions}))
    })
    .await
}

async fn boot(data: &Path, provider: &Provider) -> Server {
    support_harness::install_multi_namespace_bounds();
    support_harness::start_with_statement_vectors_and_provider(
        data,
        KeywordDispatcher::new(KEYWORDS, MODEL),
        &[support_compose::provider_key(NAMESPACE, provider)],
        |cfg: &mut config::Config| {
            cfg.retrieval.query_embed_hedge_ms = 0;
            cfg.workers.extractor.interval_ms = 50;
        },
        |spawn| spawn.with_fixture_classifier(Arc::new(ListedDetections)),
    )
    .await
}

/// Encode each text and wait until its extraction commits.
async fn write(server: &Server, client: &mut Client, texts: &[&str]) -> Vec<u128> {
    let mut events = Subscription::open(server, SPACE).await;
    let mut memories = Vec::with_capacity(texts.len());
    for text in texts {
        let memory = client.encode(SPACE, SUBJECT, text).await.memory_id;
        events.wait_for_extraction(&[memory]).await;
        memories.push(memory);
    }
    memories
}

async fn recall(client: &mut Client, cue: &str) -> RecallResponseFrame {
    let request = RecallRequest {
        scope: RecallScopeWire::Space,
        trace: true,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 10,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id: None,
        act_as: SPACE.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    let (_, body) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed for {cue:?}: {body:?}");
    };
    frame
}

/// The memories one lane of a traced recall surfaced, in lane order.
fn surfaced_by(trace: &RecallTrace, lane: RecallTraceLane) -> Vec<u128> {
    trace
        .retrievers
        .iter()
        .filter(|retriever| retriever.lane == lane)
        .flat_map(|retriever| retriever.candidates.iter().map(|hit| hit.item_id))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn words_most_memories_hold_never_match_a_memory_in_clinical_logistics_and_legal_notes() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    let texts: Vec<&str> = NOTES.iter().map(|(text, _, _)| *text).collect();
    let memories = write(&server, &mut client, &texts).await;
    let started = memories[0];
    let named = |order: &[u128]| -> Vec<&str> {
        order
            .iter()
            .filter_map(|id| memories.iter().position(|memory| memory == id))
            .map(|index| texts[index])
            .collect()
    };

    // The answered questions are indexed after extraction commits; poll until
    // the recall weighs the cue by them.
    let expected_terms = brain_index::lexical_terms("patient started");
    let begun = std::time::Instant::now();
    let frame = loop {
        let frame = recall(&mut client, CUE).await;
        let trace = frame.trace.as_ref().expect("requested trace");
        if trace.diagnostics.lexical_terms == expected_terms || begun.elapsed() >= POLL_DEADLINE {
            break frame;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    };
    let trace = frame.trace.as_ref().expect("requested trace");

    // Only the clinical note's own words carry weight.
    assert_eq!(trace.diagnostics.lexical_terms, expected_terms);
    // The sensor and lease notes share "was", "on" and "the" with the cue,
    // and their questions share "when", "was" and "the": neither is a
    // lexical or statement match.
    for (name, lane) in [
        ("memory text", RecallTraceLane::MemoryLexical),
        ("statement", RecallTraceLane::StatementLexical),
    ] {
        let surfaced = surfaced_by(trace, lane);
        assert!(
            surfaced.iter().all(|id| *id == started),
            "{name} matching surfaced {:?}",
            named(&surfaced)
        );
        assert!(
            surfaced.contains(&started),
            "{name} matching missed the clinical note"
        );
    }
    let order: Vec<u128> = frame.memories.iter().map(|hit| hit.memory_id).collect();
    assert_eq!(order.first(), Some(&started), "ranked {:?}", named(&order));
    drop(client);
    server.stop().await;
}
