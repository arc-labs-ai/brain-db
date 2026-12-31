//! Hypothetical-question recall (HyPE) on exact spaces.
//!
//! The compose call that derives a memory also proposes the questions the
//! memory answers. Each question is stored with its embedding in the memory's
//! space generation, and a cue that paraphrases a question recalls the memory
//! through the answered-question lane even when it shares no word with it.
//!
//! The scripted composer files the fixture fact of `support_compose::facts`
//! and the questions of [`QUESTIONS`]; the keyword embedder places `violin`
//! and `fiddle` (and `bicycle` and `pedaling`) on one axis, so only the
//! question vector links each cue to its memory.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::time::Instant;

use brain_protocol::ops::memory::{
    MultihopRecallTrace, RecallRelevanceWire, RecallTraceAdmission, RecallTraceLane,
    RecallTraceStatementBucket, RecallTraceWork,
};
use brain_protocol::{
    ForgetMode, ForgetRequest, MatchedQuestionSourceWire, RecallRequest, RecallResponseFrame,
    RecallScopeWire, RecallTraceRetrieverStatus, RequestBody, ResponseBody, RetrieverNameWire,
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

const NAMESPACE: &str = "tenant_space_hype";
const SPACE: Space = Space::new(NAMESPACE, "hype");
const OTHER: Space = Space::new(NAMESPACE, "hype_other");
const SUBJECT: &str = "owner";
const MODEL: [u8; 16] = [0xA7; 16];
const HYPE_TABLE: &str = "__space_hype_questions";
const KEYWORDS: &[(&str, usize)] = &[
    ("violin", 1),
    ("fiddle", 1),
    ("bicycle", 2),
    ("pedaling", 2),
    ("antibiotic", 3),
    ("medication", 3),
    ("begin", 4),
    ("kickoff", 4),
    ("plane", 5),
    ("boarding", 5),
    ("takeoff", 6),
    ("liftoff", 6),
];

const NOTEBOOK: &str = "The first notebook belongs to A. Johnson.";
const JOURNAL: &str = "The second journal belongs to B. Smith.";
const ARCHIVE: &str = "The third archive belongs to C. Martin.";
const CLINIC: &str = "The clinic prescribed amoxicillin to D. Patel.";
const STANDUP: &str = "The weekly standup starts at 9:30, not 9:00.";
const FLIGHT: &str = "Flight QF12 departs from gate B7 at noon.";
const DRAFT: &str = "The untitled draft mentions nothing in particular.";
const RECITAL: &str = "The violin recital is on Friday in Hall C.";

/// The questions each memory answers: (memory, question, answer quote).
const QUESTIONS: &[(&str, &str, &str)] = &[
    (NOTEBOOK, "Who keeps the violin notebook?", "A. Johnson"),
    (
        JOURNAL,
        "Who rides the bicycle with the journal?",
        "B. Smith",
    ),
    (ARCHIVE, "Who keeps the violin archive?", "C. Martin"),
    (
        CLINIC,
        "Which antibiotic did D. Patel receive?",
        "amoxicillin",
    ),
    (STANDUP, "What time does the weekly standup begin?", "9:30"),
    (FLIGHT, "Which gate does the plane leave from?", "gate B7"),
    (FLIGHT, "What is the takeoff hour for QF12?", "noon"),
    (RECITAL, "When is the violin recital?", "Friday"),
    (RECITAL, "Where is the fiddle recital held?", "Hall C"),
];

/// The contrast questions each memory's compose call proposes: questions on
/// subjects the memory does not mention.
const CONTRAST: &[(&str, &str)] = &[
    (RECITAL, "Which gate does the plane leave from?"),
    (RECITAL, "Where is the pedaling machine kept?"),
];

fn is_question(text: &str) -> bool {
    QUESTIONS.iter().any(|(_, question, _)| *question == text)
}

/// The memories that share the cues' question words without their meaning:
/// each answers three questions worded like every cue below.
const LEDGER: &str = "Ledger entry";

fn ledger(entry: usize) -> String {
    format!("{LEDGER} {entry} lists crate {entry} for the depot clerk.")
}

/// The questions a ledger memory answers: each shares the words `which`,
/// `what`, `did` and `the` with the cues, and no keyword axis.
fn ledger_questions(text: &str) -> Vec<Value> {
    let Some(entry) = text
        .strip_prefix(LEDGER)
        .and_then(|rest| rest.split_whitespace().next())
    else {
        return Vec::new();
    };
    [
        (
            format!("Which crate did the ledger entry {entry} list?"),
            format!("crate {entry}"),
        ),
        (
            format!("What did the ledger entry {entry} list for the depot?"),
            format!("crate {entry}"),
        ),
        (
            format!("Which clerk did the ledger entry {entry} list the crate for?"),
            "the depot clerk".to_owned(),
        ),
    ]
    .into_iter()
    .map(|(question, answer)| json!({"question": question, "answer": answer}))
    .collect()
}

/// The fixture composer of `support_compose`, also proposing the questions
/// its memory answers.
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
        let mut questions: Vec<Value> = QUESTIONS
            .iter()
            .filter(|(memory, _, _)| text.contains(memory))
            .map(|(_, question, answer)| json!({"question": question, "answer": answer}))
            .collect();
        questions.extend(ledger_questions(text));
        let contrast: Vec<&str> = CONTRAST
            .iter()
            .filter(|(memory, _)| text.contains(memory))
            .map(|(_, question)| *question)
            .collect();
        Some(json!({
            "assertions": support_compose::facts(text, &names),
            "questions": questions,
            "contrast_questions": contrast,
        }))
    })
    .await
}

async fn start(
    data: &Path,
    provider: &Provider,
    writer: std::sync::Arc<KeywordDispatcher>,
) -> support_harness::Server {
    support_compose::start_with_statement_vectors(data, &[NAMESPACE], provider, writer, |_| {})
        .await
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

fn multihop(frame: &RecallResponseFrame) -> Option<&MultihopRecallTrace> {
    frame
        .trace
        .as_ref()
        .and_then(|trace| trace.diagnostics.multihop.as_ref())
}

/// Candidates the answered-question lane read in this traced recall. The
/// statement-vector lane never reports the generated-question bucket.
fn hype_candidates(frame: &RecallResponseFrame) -> u64 {
    multihop(frame)
        .and_then(|multihop| multihop.lanes.as_ref())
        .map_or(0, |lanes| {
            assert!(
                lanes.rows.iter().all(|row| {
                    row.lane != RecallTraceLane::StatementVector
                        || row.statement_bucket
                            != Some(RecallTraceStatementBucket::GeneratedQuestions)
                }),
                "answered questions are traced under the hype lane: {:?}",
                lanes.rows
            );
            lanes
                .rows
                .iter()
                .filter(|row| {
                    row.lane == RecallTraceLane::Hype
                        && row.statement_bucket
                            == Some(RecallTraceStatementBucket::GeneratedQuestions)
                        && row.work == RecallTraceWork::Candidates
                })
                .map(|row| row.consumed)
                .sum()
        })
}

/// The raw rank the answered-question lane gave `memory`, if it ranked it.
fn hype_rank(frame: &RecallResponseFrame, memory: u128) -> Option<u32> {
    multihop(frame)
        .and_then(|multihop| multihop.ranks.as_ref())
        .and_then(|ranks| {
            ranks.rows.iter().find_map(|row| {
                (row.lane == Some(RecallTraceLane::Hype) && row.memory_id == memory)
                    .then_some(row.raw_rank)
                    .flatten()
            })
        })
}

/// Answered-question candidates the lane refused in this traced recall.
fn hype_refusals(frame: &RecallResponseFrame) -> u64 {
    multihop(frame)
        .and_then(|multihop| multihop.dispositions.as_ref())
        .map_or(0, |dispositions| {
            dispositions
                .rows
                .iter()
                .filter(|row| {
                    row.lane == RecallTraceLane::Hype
                        && matches!(row.admission, RecallTraceAdmission::Refused { .. })
                })
                .map(|row| row.count)
                .sum()
        })
}

/// Polls until the cue recalls `memory` through the answered-question lane.
async fn recall_by_question(
    client: &mut Client,
    space: Space,
    cue: &str,
    memory: u128,
) -> RecallResponseFrame {
    let started = Instant::now();
    loop {
        let frame = recall(client, space, cue).await;
        if frame.memories.iter().any(|hit| hit.memory_id == memory) && hype_candidates(&frame) > 0 {
            return frame;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "cue {cue:?} should recall memory {memory} through its answered question: memories={:?}, trace={:?}",
            frame.memories,
            frame.trace
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Stored answered-question rows of the space's active generation.
async fn stored_questions(server: &Server, data: &Path, space: Space, scratch: &Path) -> u64 {
    let (_, records) = active_records(data, space, Some(scratch));
    server.checkpoint().await;
    let db = open_copy(&records, scratch).expect("open a copy of the generation records");
    table_rows(&db, HYPE_TABLE)
}

async fn encode(client: &mut Client, events: &mut Subscription, space: Space, text: &str) -> u128 {
    let memory = client.encode(space, SUBJECT, text).await.memory_id;
    events.wait_for_extraction(&[memory]).await;
    memory
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paraphrased_question_recalls_its_memory_within_its_own_space() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let writer = KeywordDispatcher::new(KEYWORDS, MODEL);
    let provider = composer().await;
    let server = start(data.path(), &provider, writer.clone()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    client.create_space(OTHER, SUBJECT).await;

    let mut events = Subscription::open(&server, SPACE).await;
    let notebook = encode(&mut client, &mut events, SPACE, NOTEBOOK).await;
    let journal = encode(&mut client, &mut events, SPACE, JOURNAL).await;
    drop(events);
    let mut events = Subscription::open(&server, OTHER).await;
    let archive = encode(&mut client, &mut events, OTHER, ARCHIVE).await;
    drop(events);

    assert_eq!(
        stored_questions(&server, data.path(), SPACE, scratch.path()).await,
        2
    );
    assert_eq!(
        stored_questions(&server, data.path(), OTHER, scratch.path()).await,
        1
    );
    assert!(
        writer.calls_matching(is_question) > 0,
        "questions were embedded"
    );

    let fiddle = recall_by_question(&mut client, SPACE, "fiddle", notebook).await;
    assert!(fiddle.memories.iter().all(|hit| hit.memory_id != archive));
    recall_by_question(&mut client, SPACE, "pedaling", journal).await;
    let other = recall_by_question(&mut client, OTHER, "fiddle", archive).await;
    assert!(other
        .memories
        .iter()
        .all(|hit| hit.memory_id != notebook && hit.memory_id != journal));

    drop(client);
    server.stop().await;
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

/// A soft-forgotten memory keeps its questions, as it keeps every derived
/// document, so a restore can bring it back; recall no longer returns it. A
/// hard FORGET erases them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgetting_a_memory_withdraws_its_answered_questions() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;

    let mut events = Subscription::open(&server, SPACE).await;
    let notebook = encode(&mut client, &mut events, SPACE, NOTEBOOK).await;
    let journal = encode(&mut client, &mut events, SPACE, JOURNAL).await;
    drop(events);
    recall_by_question(&mut client, SPACE, "fiddle", notebook).await;

    client.forget(SPACE, SUBJECT, notebook).await;
    assert_eq!(
        stored_questions(&server, data.path(), SPACE, scratch.path()).await,
        2
    );
    let frame = recall(&mut client, SPACE, "fiddle").await;
    assert!(
        frame.memories.iter().all(|hit| hit.memory_id != notebook),
        "a forgotten memory is not recalled by its question: {:?}",
        frame.memories
    );
    hard_forget(&mut client, SPACE, notebook).await;
    assert_eq!(
        stored_questions(&server, data.path(), SPACE, scratch.path()).await,
        1
    );
    recall_by_question(&mut client, SPACE, "pedaling", journal).await;

    drop(client);
    server.stop().await;
}

/// A hard FORGET takes the memory's questions out of the resident set in the
/// same commit, without a restart: the lane no longer reads them. While both
/// memories' questions are resident, the one the cue does not paraphrase is
/// no candidate; once it is the only one left there is nothing to compare it
/// with, and it takes the first rank.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hard_forgotten_memory_frees_its_answered_question_slots_at_once() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;

    let mut events = Subscription::open(&server, SPACE).await;
    let notebook = encode(&mut client, &mut events, SPACE, NOTEBOOK).await;
    let journal = encode(&mut client, &mut events, SPACE, JOURNAL).await;
    drop(events);
    let before = recall_by_question(&mut client, SPACE, "fiddle", notebook).await;
    assert_eq!(hype_candidates(&before), 1, "trace={:?}", before.trace);
    assert_eq!(hype_rank(&before, notebook), Some(1));
    assert_eq!(hype_rank(&before, journal), None);

    hard_forget(&mut client, SPACE, notebook).await;
    let after = recall(&mut client, SPACE, "fiddle").await;
    assert!(after.memories.iter().all(|hit| hit.memory_id != notebook));
    assert_eq!(
        hype_candidates(&after),
        1,
        "the forgotten memory's question no longer occupies a candidate slot: {:?}",
        after.trace
    );
    assert_eq!(hype_refusals(&after), 0, "trace={:?}", after.trace);
    assert_eq!(hype_rank(&after, notebook), None);
    assert_eq!(
        hype_rank(&after, journal),
        Some(1),
        "the weaker match fills the slot: {:?}",
        after.trace
    );

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn answered_questions_survive_restart_without_re_embedding() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let notebook = encode(&mut client, &mut events, SPACE, NOTEBOOK).await;
    drop(events);
    assert_eq!(
        stored_questions(&server, data.path(), SPACE, scratch.path()).await,
        1
    );
    drop(client);
    server.stop().await;

    let restarted = KeywordDispatcher::new(KEYWORDS, MODEL);
    let server = start(data.path(), &provider, restarted.clone()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    assert_eq!(
        stored_questions(&server, data.path(), SPACE, scratch.path()).await,
        1
    );
    recall_by_question(&mut client, SPACE, "fiddle", notebook).await;
    assert_eq!(
        restarted.calls_matching(is_question),
        0,
        "restart re-embedded answered questions"
    );
    drop(client);
    server.stop().await;
}

/// Asserts that `memory` came back carrying `question` as its matched
/// question, with the answer range quoting `answer` from `text`, and that the
/// trace names the answered-question lane among the retrievers that ran.
fn assert_matched_question(
    frame: &RecallResponseFrame,
    memory: u128,
    text: &str,
    question: &str,
    answer: &str,
) {
    let hit = frame
        .memories
        .iter()
        .find(|hit| hit.memory_id == memory)
        .expect("the memory is recalled");
    let matched = hit
        .matched_question
        .as_ref()
        .unwrap_or_else(|| panic!("{text:?} names the question it answered: {hit:?}"));
    assert_eq!(matched.text, question);
    assert_eq!(matched.source, MatchedQuestionSourceWire::Hyde);
    let range = matched.answer_range.start as usize..matched.answer_range.end as usize;
    assert_eq!(&text[range], answer, "the answer range quotes the memory");
    assert!(
        (matched.ordinal as usize) < QUESTIONS.iter().filter(|(m, _, _)| *m == text).count(),
        "the ordinal indexes the memory's stored questions: {matched:?}"
    );
    let retrievers = &frame.trace.as_ref().expect("traced recall").retrievers;
    assert!(
        retrievers
            .iter()
            .any(|retriever| retriever.lane == RecallTraceLane::Hype
                && retriever.name == RetrieverNameWire::Statement
                && retriever.status == RecallTraceRetrieverStatus::Success
                && retriever.candidate_count > 0),
        "the trace names the answered-question lane: {retrievers:?}"
    );
}

/// Whatever the domain, a cue that paraphrases one of a memory's stored
/// questions returns that memory with the question it matched — the best one
/// when the memory answers several — and the traced retrievers name the
/// `hype` lane. A memory reached without an answered question carries none.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recalled_memory_names_the_stored_question_its_cue_paraphrased_in_any_domain() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;

    let mut events = Subscription::open(&server, SPACE).await;
    let notebook = encode(&mut client, &mut events, SPACE, NOTEBOOK).await;
    let clinic = encode(&mut client, &mut events, SPACE, CLINIC).await;
    let standup = encode(&mut client, &mut events, SPACE, STANDUP).await;
    let flight = encode(&mut client, &mut events, SPACE, FLIGHT).await;
    let draft = encode(&mut client, &mut events, SPACE, DRAFT).await;
    drop(events);

    for (cue, memory, text, question, answer) in [
        (
            "fiddle",
            notebook,
            NOTEBOOK,
            "Who keeps the violin notebook?",
            "A. Johnson",
        ),
        (
            "medication",
            clinic,
            CLINIC,
            "Which antibiotic did D. Patel receive?",
            "amoxicillin",
        ),
        (
            "kickoff",
            standup,
            STANDUP,
            "What time does the weekly standup begin?",
            "9:30",
        ),
        (
            "boarding",
            flight,
            FLIGHT,
            "Which gate does the plane leave from?",
            "gate B7",
        ),
        (
            "liftoff",
            flight,
            FLIGHT,
            "What is the takeoff hour for QF12?",
            "noon",
        ),
    ] {
        let frame = recall_by_question(&mut client, SPACE, cue, memory).await;
        assert_matched_question(&frame, memory, text, question, answer);
    }

    let frame = recall(&mut client, SPACE, "untitled draft").await;
    let hit = frame
        .memories
        .iter()
        .find(|hit| hit.memory_id == draft)
        .expect("the draft is recalled by its words");
    assert_eq!(
        hit.matched_question, None,
        "a memory with no stored question names none"
    );

    drop(client);
    server.stop().await;
}

/// After a restart, a cue that paraphrases one stored question recalls its
/// memory through the answered-question lane first, in every domain, although
/// many other memories' questions share the cue's words and fill the lexical
/// lane; and a cue whose meaning no stored question shares promotes no memory
/// through the lane, however its words overlap.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paraphrase_reaches_its_memory_through_the_question_lane_after_restart_in_any_domain() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    for entry in 1..=24 {
        encode(&mut client, &mut events, SPACE, &ledger(entry)).await;
    }
    let notebook = encode(&mut client, &mut events, SPACE, NOTEBOOK).await;
    let clinic = encode(&mut client, &mut events, SPACE, CLINIC).await;
    let standup = encode(&mut client, &mut events, SPACE, STANDUP).await;
    let flight = encode(&mut client, &mut events, SPACE, FLIGHT).await;
    drop(events);
    drop(client);
    server.stop().await;

    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    for (cue, memory, text, question, answer) in [
        (
            "Which fiddle did the owner keep?",
            notebook,
            NOTEBOOK,
            "Who keeps the violin notebook?",
            "A. Johnson",
        ),
        (
            "Which medication did the patient get?",
            clinic,
            CLINIC,
            "Which antibiotic did D. Patel receive?",
            "amoxicillin",
        ),
        (
            "What kickoff time did the team list?",
            standup,
            STANDUP,
            "What time does the weekly standup begin?",
            "9:30",
        ),
        (
            "What boarding gate did the crew list?",
            flight,
            FLIGHT,
            "Which gate does the plane leave from?",
            "gate B7",
        ),
    ] {
        let frame = recall_by_question(&mut client, SPACE, cue, memory).await;
        assert_eq!(
            hype_rank(&frame, memory),
            Some(1),
            "{cue:?} ranks its paraphrased question first: {:?}",
            frame.trace
        );
        assert_matched_question(&frame, memory, text, question, answer);
    }

    let unrelated = recall(
        &mut client,
        SPACE,
        "Which pedaling route did the clerk list?",
    )
    .await;
    assert_eq!(
        hype_candidates(&unrelated),
        0,
        "no stored question shares the cue's meaning: {:?}",
        unrelated.trace
    );
    for memory in [notebook, clinic, standup, flight] {
        assert_eq!(hype_rank(&unrelated, memory), None);
    }

    drop(client);
    server.stop().await;
}

/// Restarts the server over `data` and recalls `cue` twice in `space`: the
/// first recall after the restart and the one after it.
async fn first_and_second_recall_after_restart(
    data: &Path,
    provider: &Provider,
    space: Space,
    cue: &str,
) -> (RecallResponseFrame, RecallResponseFrame) {
    let server = start(data, provider, KeywordDispatcher::new(KEYWORDS, MODEL)).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    let first = recall(&mut client, space, cue).await;
    let second = recall(&mut client, space, cue).await;
    drop(client);
    server.stop().await;
    (first, second)
}

fn recalled(frame: &RecallResponseFrame) -> Vec<u128> {
    frame.memories.iter().map(|hit| hit.memory_id).collect()
}

/// The first recall after a restart judges its cue against the space's
/// answered questions exactly as every later recall does: a cue that
/// paraphrases a stored question is a match, and a cue no memory answers is
/// no match, with the same hits as the recall after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_first_recall_after_a_restart_is_judged_like_the_next() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    for entry in 1..=8 {
        encode(&mut client, &mut events, SPACE, &ledger(entry)).await;
    }
    let notebook = encode(&mut client, &mut events, SPACE, NOTEBOOK).await;
    encode(&mut client, &mut events, SPACE, CLINIC).await;
    encode(&mut client, &mut events, SPACE, FLIGHT).await;
    drop(events);
    drop(client);
    server.stop().await;

    for (cue, verdict) in [
        (
            "Which fiddle did the owner keep?",
            RecallRelevanceWire::Matched,
        ),
        (
            "Where is the pedaling bicycle parked?",
            RecallRelevanceWire::NoMatch,
        ),
    ] {
        let (first, second) =
            first_and_second_recall_after_restart(data.path(), &provider, SPACE, cue).await;
        assert_eq!(
            second.relevance, verdict,
            "{cue:?} is judged once the space is serving: {:?}",
            second.trace
        );
        assert_eq!(
            first.relevance, second.relevance,
            "{cue:?}: the first recall after a restart is judged like the next: {:?}",
            first.trace
        );
        assert_eq!(recalled(&first), recalled(&second), "{cue:?}");
        if verdict == RecallRelevanceWire::Matched {
            assert_eq!(hype_rank(&first, notebook), Some(1), "{:?}", first.trace);
        }
    }
}

/// Recalls `cue` in `space` until the space's question populations are
/// measured, and returns the judged frame.
async fn judged_recall(client: &mut Client, space: Space, cue: &str) -> RecallResponseFrame {
    let started = Instant::now();
    loop {
        let frame = recall(client, space, cue).await;
        if frame.relevance != RecallRelevanceWire::Unjudged {
            return frame;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "cue {cue:?} should be judged: {:?}",
            frame.trace
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Encodes `memories` into a fresh space and judges a cue one memory's
/// answered questions paraphrase, an unrelated cue, and a cue paraphrasing
/// only a contrast question.
async fn judge_small_space(memories: &[&str]) {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let mut recital = None;
    for memory in memories {
        let id = encode(&mut client, &mut events, SPACE, memory).await;
        if *memory == RECITAL {
            recital = Some(id);
        }
    }
    drop(events);
    let recital = recital.expect("the recital memory is encoded");
    let answered = QUESTIONS
        .iter()
        .filter(|(memory, _, _)| memories.contains(memory))
        .count() as u64;
    assert_eq!(
        stored_questions(&server, data.path(), SPACE, scratch.path()).await,
        answered,
        "contrast questions are never stored as answered questions"
    );

    let related = recall_by_question(
        &mut client,
        SPACE,
        "Which day is the fiddle recital?",
        recital,
    )
    .await;
    assert_eq!(
        related.relevance,
        RecallRelevanceWire::Matched,
        "{:?}",
        related.trace
    );
    let unrelated =
        judged_recall(&mut client, SPACE, "Which antibiotic did the patient take?").await;
    assert_eq!(
        unrelated.relevance,
        RecallRelevanceWire::NoMatch,
        "{:?}",
        unrelated.trace
    );
    let contrast = judged_recall(&mut client, SPACE, "Which gate does the plane leave from?").await;
    assert_eq!(
        contrast.relevance,
        RecallRelevanceWire::NoMatch,
        "{:?}",
        contrast.trace
    );
    let evidence = contrast
        .trace
        .as_ref()
        .and_then(|trace| trace.diagnostics.relevance.as_ref())
        .expect("a traced recall reports its relevance evidence");
    assert!(
        evidence
            .hits
            .iter()
            .all(|hit| hit.question_cosine.is_none_or(|cosine| cosine < 0.5)),
        "a contrast question is never matched as a question the memory answers: {evidence:?}"
    );

    drop(client);
    server.stop().await;
}

/// A space holding one memory judges relevance from that memory's answered
/// and contrast questions: a paraphrase of a question it answers matches, and
/// a cue on a subject it never mentions answers no match.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_one_memory_space_matches_a_question_it_answers_and_answers_no_match_to_an_unrelated_one()
{
    judge_small_space(&[RECITAL]).await;
}

/// A space holding a few memories judges the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_few_memory_space_matches_a_question_it_answers_and_answers_no_match_to_an_unrelated_one()
{
    judge_small_space(&[RECITAL, NOTEBOOK, STANDUP]).await;
}

/// The rank `lane` gave `memory` in this traced recall, if that lane ranked it.
fn lane_rank(frame: &RecallResponseFrame, lane: RecallTraceLane, memory: u128) -> Option<u32> {
    multihop(frame)
        .and_then(|multihop| multihop.ranks.as_ref())
        .and_then(|ranks| {
            ranks.rows.iter().find_map(|row| {
                (row.lane == Some(lane) && row.memory_id == memory)
                    .then_some(row.raw_rank)
                    .flatten()
            })
        })
}

/// Candidates the statement lexical lane read from the answered-question
/// bucket in this traced recall.
fn answered_question_lexical_candidates(frame: &RecallResponseFrame) -> u64 {
    multihop(frame)
        .and_then(|multihop| multihop.lanes.as_ref())
        .map_or(0, |lanes| {
            lanes
                .rows
                .iter()
                .filter(|row| {
                    row.lane == RecallTraceLane::StatementLexical
                        && row.statement_bucket
                            == Some(RecallTraceStatementBucket::GeneratedQuestions)
                        && row.work == RecallTraceWork::Candidates
                })
                .map(|row| row.consumed)
                .sum()
        })
}

/// The medication axis of [`KEYWORDS`] with the clinic memory's own word on
/// it: the cue `antibiotic` and the clinic memory's text embed to one vector,
/// so the semantic lane can rank the memory as well.
const CLINIC_ON_CUE_AXIS: &[(&str, usize)] =
    &[("antibiotic", 3), ("medication", 3), ("amoxicillin", 3)];

/// A cue sharing a word only with one of a memory's answered questions, never
/// with its text, finds that memory by a lexical match on the question: the
/// statement lexical lane reads the cue's term from the answered-question
/// bucket, ranks the memory first, and is among the retrievers the returned
/// hit names, while the semantic lane, whose vectors place the memory's text
/// on the cue's axis, ranks it too.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cue_worded_only_like_an_answered_question_finds_its_memory_by_a_lexical_match_on_that_question(
) {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(CLINIC_ON_CUE_AXIS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;

    let mut events = Subscription::open(&server, SPACE).await;
    let clinic = encode(&mut client, &mut events, SPACE, CLINIC).await;
    encode(&mut client, &mut events, SPACE, STANDUP).await;
    drop(events);
    assert!(!CLINIC.contains("antibiotic"));
    let stem = brain_index::lexical_terms("antibiotic").remove(0);

    let started = Instant::now();
    let frame = loop {
        let frame = recall(&mut client, SPACE, "antibiotic").await;
        if lane_rank(&frame, RecallTraceLane::StatementLexical, clinic).is_some() {
            break frame;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the answered question's word reaches the statement lexical lane: {:?}",
            frame.trace
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    };
    assert_eq!(
        lane_rank(&frame, RecallTraceLane::StatementLexical, clinic),
        Some(1),
        "the statement lexical lane ranks the memory first: {:?}",
        frame.trace
    );
    let hit = frame
        .memories
        .iter()
        .find(|hit| hit.memory_id == clinic)
        .unwrap_or_else(|| panic!("the memory is returned: {:?}", frame.trace));
    assert!(
        hit.contributing_retrievers
            .contains(&RetrieverNameWire::Statement),
        "the statement lexical lane contributes the returned memory: {:?}",
        hit.contributing_retrievers
    );
    let trace = frame.trace.as_ref().expect("traced recall");
    assert!(
        trace.diagnostics.lexical_terms.contains(&stem),
        "the cue's term {stem:?} is matched lexically: {:?}",
        trace.diagnostics.lexical_terms
    );
    assert!(
        answered_question_lexical_candidates(&frame) > 0,
        "the statement lexical lane reads the answered-question bucket: {:?}",
        frame.trace
    );
    assert!(
        lane_rank(&frame, RecallTraceLane::Semantic, clinic).is_some(),
        "the semantic lane could supply the memory: {:?}",
        frame.trace
    );

    drop(client);
    server.stop().await;
}

/// The rows a derived memory stores: one row per answered question, its
/// contrast questions once for the memory, and no evidence-as-of history
/// for the statements it evidences.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stored_memory_keeps_its_contrast_questions_once_and_no_evidence_as_of_rows() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = composer().await;
    let server = start(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;

    let mut events = Subscription::open(&server, SPACE).await;
    encode(&mut client, &mut events, SPACE, RECITAL).await;
    drop(events);
    drop(client);
    server.stop().await;

    let (_, records) = active_records(data.path(), SPACE, Some(scratch.path()));
    let db = open_copy(&records, scratch.path()).expect("open a copy of the generation records");
    assert_eq!(table_rows(&db, HYPE_TABLE), 2);
    assert_eq!(table_rows(&db, "__space_hype_contrasts"), 1);
    let txn = db.read_txn().expect("read generation records");
    let tables: Vec<String> = txn
        .list_tables()
        .expect("list tables")
        .map(|handle| redb::TableHandle::name(&handle).to_owned())
        .collect();
    assert!(
        tables.iter().all(|name| !name.contains("as_of")),
        "no evidence-as-of table is written: {tables:?}"
    );
}
