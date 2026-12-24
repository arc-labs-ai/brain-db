//! The answered-question graph (HyPE entities) on exact spaces.
//!
//! Each answered question is linked to the in-space entities it names, and a
//! cue that names one of those entities reaches the question's memory through
//! the question-entity index even when the memory's own text never names it.
//!
//! The fixture detector types the names of [`NAMES`] as people; the scripted
//! composer files one fact per memory citing its names and proposes the
//! questions of [`QUESTIONS`].

#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use brain_protocol::ops::memory::{
    RecallTraceAdmission, RecallTraceLane, RecallTraceStatementBucket, RecallTraceWork,
};
use brain_protocol::{
    ForgetMode, ForgetRequest, RecallRequest, RecallResponseFrame, RecallScopeWire, RequestBody,
    ResponseBody,
};
use serde_json::{json, Value};

use brain_server::config;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, open_copy, table_rows, Client, Space, Subscription, POLL_DEADLINE,
    POLL_INTERVAL,
};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, Server};

const NAMESPACE: &str = "tenant_space_hype_entities";
const SPACE: Space = Space::new(NAMESPACE, "hype_entities");
const OTHER: Space = Space::new(NAMESPACE, "hype_entities_other");
const SUBJECT: &str = "owner";
const MODEL: [u8; 16] = [0xB3; 16];
const POSTINGS: &str = "__space_hype_entity_questions";
const ASKS_ABOUT: &str = "__space_hype_question_entities";

/// The names the fixture detector finds.
const NAMES: &[&str] = &["Orchid", "Juniper"];

/// Names Orchid, who becomes an entity of its space.
const FOUNDING: &str = "Orchid founded the rowing club in the spring.";
/// Never names Orchid; its question does.
const TROPHY: &str = "The regatta trophy sits in the hallway cabinet.";
/// Names Juniper, and its own question asks about Juniper.
const BOATHOUSE: &str = "Juniper repaired the boathouse roof.";

/// The questions each memory answers: (memory, question, answer quote).
const QUESTIONS: &[(&str, &str, &str)] = &[
    (FOUNDING, "Who started the rowing club?", "Orchid"),
    (
        TROPHY,
        "Where does Orchid keep the regatta trophy?",
        "the hallway cabinet",
    ),
    (BOATHOUSE, "What did Juniper repair?", "the boathouse roof"),
];

/// Detects every occurrence of [`NAMES`] under the fixture person label.
struct NameDetections;

impl brain_extractors::ClassifierModel for NameDetections {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        if !labels.contains(&support_compose::LABEL) {
            return Ok(Vec::new());
        }
        Ok(NAMES
            .iter()
            .flat_map(|name| text.match_indices(name))
            .map(|(start, name)| brain_extractors::ClassifiedSpan {
                label: support_compose::LABEL.into(),
                text: name.into(),
                char_start: start,
                char_end: start + name.len(),
                confidence: 0.99,
            })
            .collect())
    }

    fn version(&self) -> &str {
        "name-detections"
    }
}

async fn composer() -> Provider {
    Provider::scripted(|request| {
        let parts: Vec<Value> = request["messages"]
            .as_array()?
            .iter()
            .filter_map(|message| serde_json::from_str(message["content"].as_str()?).ok())
            .collect();
        let text = parts.iter().find(|part| part["sentences"].is_array())?["text"].as_str()?;
        let task = parts.iter().find(|part| part["instruction"].is_string())?;
        let names: Vec<&str> = task["hints"]
            .as_array()
            .or_else(|| task["target_mentions"].as_array())
            .into_iter()
            .flatten()
            .filter_map(|mention| mention["text"].as_str())
            .collect();
        let questions: Vec<Value> = QUESTIONS
            .iter()
            .filter(|(memory, _, _)| text.contains(memory))
            .map(|(_, question, answer)| json!({"question": question, "answer": answer}))
            .collect();
        Some(json!({
            "assertions": support_compose::facts(text, &names),
            "questions": questions,
        }))
    })
    .await
}

async fn start(data: &Path, provider: &Provider) -> support_harness::Server {
    let keys = [support_compose::provider_key(NAMESPACE, provider)];
    support_harness::start_with_statement_vectors_and_provider(
        data,
        KeywordDispatcher::new(&[], MODEL),
        &keys,
        |_| {},
        |spawn| spawn.with_fixture_classifier(Arc::new(NameDetections)),
    )
    .await
}

/// A service principal that may declare a schema in the spaces it acts in.
async fn connect(server: &support_harness::Server) -> Client {
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        brain_metadata::api_keys::bits::ACT_AS | support_compose::GRANT,
        vec![NAMESPACE.into()],
    );
    Client::connect_with_token(server, &token).await
}

async fn create_space(client: &mut Client, space: Space) {
    client.create_space(space, SUBJECT).await;
    let (_, declared) = client
        .call(support_compose::declare_names(
            space.namespace,
            space.act_as(SUBJECT),
        ))
        .await;
    support_compose::assert_declared(&declared);
}

/// Encodes the memories in order, each derived before the next is written.
async fn encode_all(
    server: &support_harness::Server,
    client: &mut Client,
    space: Space,
    texts: &[&str],
) -> Vec<u128> {
    let mut events = Subscription::open(server, space).await;
    let mut memories = Vec::new();
    for text in texts {
        let memory = client.encode(space, SUBJECT, text).await.memory_id;
        events.wait_for_extraction(&[memory]).await;
        memories.push(memory);
    }
    memories
}

async fn recall(client: &mut Client, space: Space, cue: &str) -> RecallResponseFrame {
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
        act_as: space.act_as(SUBJECT),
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

/// The sources the answered-question (`hype`) trace lane admitted in this
/// traced recall once the question-entity lane read questions.
fn question_entity_sources(frame: &RecallResponseFrame) -> Vec<u128> {
    let Some(multihop) = frame
        .trace
        .as_ref()
        .and_then(|trace| trace.diagnostics.multihop.as_ref())
    else {
        return Vec::new();
    };
    let read_questions = multihop.lanes.as_ref().is_some_and(|lanes| {
        lanes.rows.iter().any(|row| {
            row.lane == RecallTraceLane::Hype
                && row.statement_bucket == Some(RecallTraceStatementBucket::GeneratedQuestions)
                && row.work == RecallTraceWork::Candidates
                && row.consumed > 0
        })
    });
    if !read_questions {
        return Vec::new();
    }
    multihop
        .dispositions
        .as_ref()
        .map(|dispositions| {
            dispositions
                .rows
                .iter()
                .filter(|row| {
                    row.lane == RecallTraceLane::Hype
                        && row.admission == RecallTraceAdmission::Admitted
                })
                .filter_map(|row| row.source_memory_id)
                .collect()
        })
        .unwrap_or_default()
}

/// Polls until the cue reaches `memory` through the question-entity lane.
async fn recall_by_entity(
    client: &mut Client,
    space: Space,
    cue: &str,
    memory: u128,
) -> RecallResponseFrame {
    let started = Instant::now();
    loop {
        let frame = recall(client, space, cue).await;
        if frame.memories.iter().any(|hit| hit.memory_id == memory)
            && question_entity_sources(&frame).contains(&memory)
        {
            return frame;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "cue {cue:?} should reach memory {memory} through a question naming its entity: memories={:?}, trace={:?}",
            frame.memories,
            frame.trace
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Rows of the generation table `table` of the space's active generation.
async fn stored(server: &Server, data: &Path, space: Space, scratch: &Path, table: &str) -> u64 {
    let (_, records) = active_records(data, space, Some(scratch));
    server.checkpoint().await;
    let db = open_copy(&records, scratch).expect("open a copy of the generation records");
    table_rows(&db, table)
}

async fn hard_forget(client: &mut Client, space: Space, memory: u128) {
    let request = RequestBody::Forget(ForgetRequest {
        memory_id: memory,
        mode: ForgetMode::Hard,
        txn_id: None,
        act_as: space.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::Forget(_)) => {}
        (opcode, body) => panic!("hard FORGET failed: opcode={opcode:#06x} {body:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cue_naming_an_entity_reaches_the_memory_whose_question_asks_about_it() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = composer().await;
    let server = start(data.path(), &provider).await;
    let mut client = connect(&server).await;
    create_space(&mut client, SPACE).await;

    let memories = encode_all(&server, &mut client, SPACE, &[FOUNDING, TROPHY, BOATHOUSE]).await;
    let (founding, trophy, boathouse) = (memories[0], memories[1], memories[2]);
    // Orchid in the trophy's question (named by an earlier memory) and Juniper
    // in the boathouse's question (named by its own memory).
    assert_eq!(
        stored(&server, data.path(), SPACE, scratch.path(), POSTINGS).await,
        2
    );
    assert_eq!(
        stored(&server, data.path(), SPACE, scratch.path(), ASKS_ABOUT).await,
        2
    );

    let orchid = recall_by_entity(&mut client, SPACE, "Orchid", trophy).await;
    assert!(
        !question_entity_sources(&orchid).contains(&founding),
        "the founding memory's question names no entity"
    );
    recall_by_entity(&mut client, SPACE, "Juniper", boathouse).await;

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hard_forget_removes_a_memorys_question_postings_and_edges_at_once() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = composer().await;
    let server = start(data.path(), &provider).await;
    let mut client = connect(&server).await;
    create_space(&mut client, SPACE).await;

    let memories = encode_all(&server, &mut client, SPACE, &[FOUNDING, TROPHY, BOATHOUSE]).await;
    let (trophy, boathouse) = (memories[1], memories[2]);
    recall_by_entity(&mut client, SPACE, "Orchid", trophy).await;

    hard_forget(&mut client, SPACE, trophy).await;
    assert_eq!(
        stored(&server, data.path(), SPACE, scratch.path(), POSTINGS).await,
        1
    );
    assert_eq!(
        stored(&server, data.path(), SPACE, scratch.path(), ASKS_ABOUT).await,
        1
    );
    let frame = recall(&mut client, SPACE, "Orchid").await;
    assert!(
        frame.memories.iter().all(|hit| hit.memory_id != trophy)
            && !question_entity_sources(&frame).contains(&trophy),
        "a hard-forgotten memory is not reached through its question: {:?}",
        frame.memories
    );
    recall_by_entity(&mut client, SPACE, "Juniper", boathouse).await;

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn question_entity_links_survive_restart() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = composer().await;
    let server = start(data.path(), &provider).await;
    let mut client = connect(&server).await;
    create_space(&mut client, SPACE).await;
    let memories = encode_all(&server, &mut client, SPACE, &[FOUNDING, TROPHY]).await;
    let trophy = memories[1];
    assert_eq!(
        stored(&server, data.path(), SPACE, scratch.path(), POSTINGS).await,
        1
    );
    drop(client);
    server.stop().await;

    let server = start(data.path(), &provider).await;
    let mut client = connect(&server).await;
    assert_eq!(
        stored(&server, data.path(), SPACE, scratch.path(), POSTINGS).await,
        1
    );
    assert_eq!(
        stored(&server, data.path(), SPACE, scratch.path(), ASKS_ABOUT).await,
        1
    );
    recall_by_entity(&mut client, SPACE, "Orchid", trophy).await;
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn question_entity_links_stay_within_their_space() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = composer().await;
    let server = start(data.path(), &provider).await;
    let mut client = connect(&server).await;
    create_space(&mut client, SPACE).await;
    create_space(&mut client, OTHER).await;

    let ours = encode_all(&server, &mut client, SPACE, &[FOUNDING, TROPHY]).await;
    // The other space never learns Orchid, so its trophy question links nothing.
    let theirs = encode_all(&server, &mut client, OTHER, &[TROPHY, BOATHOUSE]).await;
    assert_eq!(
        stored(&server, data.path(), SPACE, scratch.path(), POSTINGS).await,
        1
    );
    assert_eq!(
        stored(&server, data.path(), OTHER, scratch.path(), POSTINGS).await,
        1
    );

    let frame = recall_by_entity(&mut client, SPACE, "Orchid", ours[1]).await;
    assert!(frame
        .memories
        .iter()
        .all(|hit| !theirs.contains(&hit.memory_id)));
    let other = recall_by_entity(&mut client, OTHER, "Juniper", theirs[1]).await;
    assert!(other
        .memories
        .iter()
        .all(|hit| !ours.contains(&hit.memory_id)));
    let missing = recall(&mut client, OTHER, "Orchid").await;
    assert!(
        question_entity_sources(&missing).is_empty(),
        "an entity of another space reaches no question here"
    );

    drop(client);
    server.stop().await;
}
