//! A space that declares no schema of its own projects every asserted fact.
//!
//! The system schema declares no predicate, so each composed fact keeps an
//! open predicate sense. That sense still files a statement under the
//! space's own open predicate, the statement reaches the statement text index
//! and the statement-vector index, and a fact between two entities also
//! becomes a `brain:related_to` relation labelled with the sense. A literal
//! object gives a statement and no relation.
//!
//! The detector finds initials-form names (`A. Johnson`) under the system
//! schema's person label, and the scripted composer files one `mention` fact
//! per memory citing them (`support_compose::facts`).

#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::Arc;

use brain_metadata::statement_vector_count;
use brain_metadata::tables::predicate::PREDICATES_BY_SCOPE_TABLE;
use brain_metadata::SpaceWork;
use brain_protocol::{
    RecallRequest, RecallResponseFrame, RecallScopeWire, RelationListFromRequest, RelationView,
    RequestBody, ResponseBody, RetrieverNameWire, StatementListRequest, StatementObjectWire,
    StatementValueWire, StatementView, TypedRelationView,
};
use redb::ReadableTable;

use brain_server::config;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, open_copy, wait_hint_cleared, Client, Space, Subscription, POLL_DEADLINE,
    POLL_INTERVAL,
};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, Server};

const NAMESPACE: &str = "tenant_projection_without_schema";
const PEOPLE: Space = Space::new(NAMESPACE, "people");
const SIBLING: Space = Space::new(NAMESPACE, "sibling");
const SUBJECT: &str = "owner";
const MODEL: [u8; 16] = [0xE4; 16];

/// A fact between two named people.
const BETWEEN_PEOPLE: &str = "A. Johnson thanked B. Smith.";
/// A fact whose object is the words after the only name.
const ABOUT_A_THING: &str = "C. Martin kept the violin.";

/// The open sense every fixture fact carries.
const BASE_FORM: &str = "mention";
const DEFINITION: &str = "Name the participants of a statement.";

/// `mention` appears in no memory text, only in the statement text a fact
/// projects; `citation` is its synonym and appears in no stored text at all.
const KEYWORDS: &[(&str, usize)] = &[(BASE_FORM, 1), ("citation", 1)];

/// The system schema's person prompt.
const PERSON_PROMPT: &str = "named person";

static HARNESS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Detects initials-form names under the system schema's person prompt.
struct PersonDetections;

impl brain_extractors::ClassifierModel for PersonDetections {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        if !labels.contains(&PERSON_PROMPT) {
            return Ok(Vec::new());
        }
        Ok(support_compose::InitialsDetections::spans(text)
            .into_iter()
            .map(|(start, end)| brain_extractors::ClassifiedSpan {
                label: PERSON_PROMPT.into(),
                text: text[start..end].into(),
                char_start: start,
                char_end: end,
                confidence: 0.99,
            })
            .collect())
    }

    fn version(&self) -> &str {
        "system-person-initials"
    }
}

async fn boot(data: &Path, provider: &Provider, dispatcher: Arc<KeywordDispatcher>) -> Server {
    support_harness::install_multi_namespace_bounds();
    support_harness::start_with_statement_vectors_and_provider(
        data,
        dispatcher,
        &[support_compose::provider_key(NAMESPACE, provider)],
        |cfg| {
            cfg.retrieval.query_embed_hedge_ms = 0;
            cfg.workers.extractor.interval_ms = 50;
        },
        |spawn| spawn.with_fixture_classifier(Arc::new(PersonDetections)),
    )
    .await
}

/// Encode each text into `space` and wait until its extraction commits.
async fn write(server: &Server, client: &mut Client, space: Space, texts: &[&str]) -> Vec<u128> {
    let mut events = Subscription::open(server, space).await;
    let mut memories = Vec::with_capacity(texts.len());
    for text in texts {
        let memory = client.encode(space, SUBJECT, text).await.memory_id;
        events.wait_for_extraction(&[memory]).await;
        memories.push(memory);
    }
    memories
}

async fn statements(client: &mut Client, space: Space) -> Vec<StatementView> {
    let request = RequestBody::StatementList(StatementListRequest {
        subject: [0; 16],
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: false,
        include_tombstoned: false,
        limit: 100,
        cursor: Vec::new(),
        act_as: space.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::StatementList(frame)) => frame.items,
        (opcode, body) => panic!("STATEMENT_LIST failed: opcode={opcode} {body:?}"),
    }
}

/// The typed relations leaving `from`; open generic edges are left out.
async fn typed_relations(
    client: &mut Client,
    space: Space,
    from: [u8; 16],
) -> Vec<TypedRelationView> {
    let request = RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity: from,
        relation_type_filter: String::new(),
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        include_superseded: false,
        include_tombstoned: false,
        limit: 32,
        cursor: Vec::new(),
        act_as: space.act_as(SUBJECT),
    });
    let (_, body) = client.call(request).await;
    let ResponseBody::RelationListFrom(page) = body else {
        panic!("RELATION_LIST_FROM failed: {body:?}");
    };
    page.items
        .into_iter()
        .filter_map(|edge| match edge {
            RelationView::Typed(edge) => Some(edge),
            RelationView::Generic(_) => None,
        })
        .collect()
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
        act_as: PEOPLE.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
    };
    let (_, body) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(frame) = body else {
        panic!("RECALL failed for {cue:?}: {body:?}");
    };
    frame
}

/// Candidates of each statement lane: the text lane first, then the
/// statement-vector lane once it is admitted.
fn statement_lanes(answer: &RecallResponseFrame) -> Vec<u32> {
    answer
        .trace
        .as_ref()
        .expect("requested RECALL trace")
        .retrievers
        .iter()
        .filter(|lane| lane.name == RetrieverNameWire::Statement)
        .map(|lane| lane.candidate_count)
        .collect()
}

fn cited_by_statement(answer: &RecallResponseFrame, memory: u128) -> bool {
    answer.memories.iter().any(|hit| {
        hit.memory_id == memory
            && hit
                .contributing_retrievers
                .contains(&RetrieverNameWire::Statement)
            && !hit.matched_statements.is_empty()
    })
}

/// Poll RECALL for `cue` until at least `lanes` statement lanes run and
/// `memory` is cited through a statement.
async fn recall_through_statements(
    client: &mut Client,
    cue: &str,
    memory: u128,
    lanes: usize,
) -> RecallResponseFrame {
    let started = std::time::Instant::now();
    loop {
        let answer = recall(client, cue).await;
        if statement_lanes(&answer).len() >= lanes && cited_by_statement(&answer, memory) {
            return answer;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "{cue:?} never cited memory {memory} through a statement: {answer:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// The identity of each statement: id, subject, predicate and object.
fn identities(
    statements: &[StatementView],
) -> Vec<([u8; 16], [u8; 16], String, StatementObjectWire)> {
    let mut rows: Vec<_> = statements
        .iter()
        .map(|s| {
            (
                s.statement_id,
                s.subject,
                s.predicate.clone(),
                s.object.clone(),
            )
        })
        .collect();
    rows.sort_by_key(|row| row.0);
    rows
}

fn statement_vectors(data: &Path, space: Space, scratch: &Path) -> u64 {
    let (_, records) = active_records(data, space, Some(scratch));
    let db = open_copy(&records, scratch).expect("copy generation records");
    let txn = db.read_txn().expect("read copied generation records");
    statement_vector_count(&txn).expect("count durable statement vectors")
}

/// Each open predicate qname `space`'s records file binds, with the space
/// it is bound in.
fn open_predicate_bindings(data: &Path, space: Space, scratch: &Path) -> Vec<([u8; 16], String)> {
    let (_, records) = active_records(data, space, Some(scratch));
    let db = open_copy(&records, scratch).expect("copy generation records");
    let txn = db.read_txn().expect("read copied generation records");
    let table = txn
        .open_table(PREDICATES_BY_SCOPE_TABLE)
        .expect("open predicate bindings");
    let prefix = format!("brain:{BASE_FORM}--");
    table
        .iter()
        .expect("iterate predicate bindings")
        .map(|entry| {
            let (key, _) = entry.expect("read predicate binding");
            let (space, qname) = key.value();
            (space, qname.to_owned())
        })
        .filter(|(_, qname)| qname.starts_with(&prefix))
        .collect()
}

async fn wait_until_forgotten(client: &mut Client, kept: [u8; 16]) -> Vec<StatementView> {
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let remaining = statements(client, PEOPLE).await;
            if remaining.iter().all(|s| s.subject == kept) {
                return remaining;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("FORGET withdraws the forgotten memory's statement")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn space_without_a_schema_projects_open_facts_into_statements_vectors_and_related_to_edges() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = support_compose::composer().await;
    let dispatcher = KeywordDispatcher::new(KEYWORDS, MODEL);
    let server = boot(data.path(), &provider, dispatcher.clone()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(PEOPLE, SUBJECT).await;
    let memories = write(
        &server,
        &mut client,
        PEOPLE,
        &[BETWEEN_PEOPLE, ABOUT_A_THING],
    )
    .await;
    let between = memories[0];
    let (johnson, _) = client.extracted_entity(PEOPLE, "A. Johnson").await;
    let (smith, _) = client.extracted_entity(PEOPLE, "B. Smith").await;
    let (martin, _) = client.extracted_entity(PEOPLE, "C. Martin").await;

    // Both facts are statements under the space's open `mention` predicate.
    let listed = statements(&mut client, PEOPLE).await;
    assert_eq!(listed.len(), 2, "{listed:?}");
    let open_predicate = format!("brain:{BASE_FORM}--");
    assert!(
        listed
            .iter()
            .all(|s| s.predicate.starts_with(&open_predicate)),
        "{listed:?}"
    );
    assert_eq!(
        listed[0].predicate, listed[1].predicate,
        "one open sense files under one predicate"
    );
    let between_people = listed
        .iter()
        .find(|s| s.subject == johnson)
        .expect("a statement about A. Johnson");
    assert_eq!(between_people.object, StatementObjectWire::EntityRef(smith));
    let about_a_thing = listed
        .iter()
        .find(|s| s.subject == martin)
        .expect("a statement about C. Martin");
    assert_eq!(
        about_a_thing.object,
        StatementObjectWire::Value(StatementValueWire::Text("kept the violin".into()))
    );

    // The fact between two entities is a related_to edge carrying the sense;
    // the literal-object fact adds no relation.
    let edges = typed_relations(&mut client, PEOPLE, johnson).await;
    assert_eq!(edges.len(), 1, "{edges:?}");
    assert_eq!(edges[0].identity.relation_type, "brain:related_to");
    assert_eq!(edges[0].to_entity, smith);
    let label = edges[0]
        .identity
        .open_label
        .as_deref()
        .expect("the related_to edge carries the predicate sense");
    assert_eq!(
        (label.text.as_str(), label.definition.as_str()),
        (BASE_FORM, DEFINITION)
    );
    assert!(typed_relations(&mut client, PEOPLE, martin)
        .await
        .is_empty());

    // Statement text and statement vectors reach both statement lanes.
    wait_hint_cleared(
        data.path(),
        NAMESPACE,
        PEOPLE.id(),
        SpaceWork::StatementVectors,
        scratch.path(),
    )
    .await;
    assert_eq!(statement_vectors(data.path(), PEOPLE, scratch.path()), 2);
    let lexical = recall_through_statements(&mut client, "violin", memories[1], 1).await;
    assert!(
        statement_lanes(&lexical)[0] >= 1,
        "the statement text lane finds the literal fact: {:?}",
        lexical.trace
    );
    // `citation` is in no stored text: only the statement vector finds it.
    let semantic = recall_through_statements(&mut client, "citation", between, 2).await;
    assert_eq!(statement_lanes(&semantic)[0], 0, "{:?}", semantic.trace);
    assert!(
        statement_lanes(&semantic)[1..]
            .iter()
            .any(|&found| found >= 1),
        "{:?}",
        semantic.trace
    );

    // A restart replays the same statements and edges.
    let before = identities(&listed);
    let edges_before = edges;
    drop(client);
    server.stop().await;
    let restarted = KeywordDispatcher::new(KEYWORDS, MODEL);
    let server = boot(data.path(), &provider, restarted.clone()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    assert_eq!(identities(&statements(&mut client, PEOPLE).await), before);
    assert_eq!(
        typed_relations(&mut client, PEOPLE, johnson).await,
        edges_before
    );
    assert_eq!(statement_vectors(data.path(), PEOPLE, scratch.path()), 2);
    recall_through_statements(&mut client, "citation", between, 2).await;
    assert_eq!(
        restarted.calls_matching(|text| text.contains(BASE_FORM)),
        0,
        "replay keeps the statement vectors without embedding again"
    );

    // FORGET withdraws the memory's statement and its edge.
    client.forget(PEOPLE, SUBJECT, between).await;
    let remaining = wait_until_forgotten(&mut client, martin).await;
    assert_eq!(identities(&remaining).len(), 1);
    assert!(typed_relations(&mut client, PEOPLE, johnson)
        .await
        .is_empty());
    let after = recall(&mut client, "citation").await;
    assert!(!cited_by_statement(&after, between), "{after:?}");
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_space_coins_its_own_open_predicate() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = support_compose::composer().await;
    let server = boot(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    for space in [PEOPLE, SIBLING] {
        client.create_space(space, SUBJECT).await;
        write(&server, &mut client, space, &[BETWEEN_PEOPLE]).await;
    }

    let people = statements(&mut client, PEOPLE).await;
    let sibling = statements(&mut client, SIBLING).await;
    assert_eq!((people.len(), sibling.len()), (1, 1));
    assert_ne!(people[0].statement_id, sibling[0].statement_id);
    assert_ne!(people[0].subject, sibling[0].subject);

    // The same sense is bound in each space's own registry and only there.
    for space in [PEOPLE, SIBLING] {
        let bindings = open_predicate_bindings(data.path(), space, scratch.path());
        assert_eq!(bindings.len(), 1, "{space:?}: {bindings:?}");
        assert_eq!(bindings[0].0, space.id(), "{space:?}: {bindings:?}");
        assert_eq!(bindings[0].1, people[0].predicate);
    }
    drop(client);
    server.stop().await;
}
