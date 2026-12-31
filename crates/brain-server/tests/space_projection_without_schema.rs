//! A space that declares no schema of its own projects every asserted fact.
//!
//! The system schema declares no predicate, so each composed fact keeps an
//! open predicate sense. That sense still files a statement under the
//! space's own open predicate, the statement reaches the statement text index
//! and the statement-vector index, and a fact between two entities also
//! becomes a relation labelled with the sense and typed by the predicate its
//! statement is filed under (`brain:predicate_<id>`). A literal object gives a statement and
//! no relation.
//!
//! The detector finds initials-form names (`A. Johnson`) under the system
//! schema's person label, and the scripted composer files one `mention` fact
//! per memory citing them (`support_compose::facts`).
//!
//! A composed fact may fill its subject or object twice, with the verbatim
//! surface ("I", "my first table game tournament") and the referent resolved
//! from context (the creator, "Velk’s first table game tournament"). The
//! statement reads the resolved referent. Every entity the fact links to its
//! subject — in any participant role, such as a greeting's recipient, a move's
//! origin and destination, an employment's organization qualifier or a
//! ticket's location — gives a sense-typed relation labelled with that role,
//! directed from the subject.
//!
//! A role whose quoted words the composer names ("Our team standup" →
//! "team standup") holds that named referent, in any domain or language and
//! whether or not a detector spelled it; a name inside the quote ("Fabrikam"
//! in "The CEO of Fabrikam") never replaces it. A fact without an object
//! states its cited time as the statement's value.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::Arc;

use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{AudienceMember, CreatedAt, SourceContext, SourceContextParts, Zone};
use brain_core::time::{CivilDateTime, TimePoint, TimePrecision};
use brain_metadata::statement_vector_count;
use brain_metadata::tables::predicate::PREDICATES_BY_SCOPE_TABLE;
use brain_metadata::tables::scope::RowScope;
use brain_metadata::SpaceWork;
use brain_metadata::{OccurrenceProjection, MAX_OCCURRENCE_LOOKUP};
use brain_protocol::{
    EncodeRequest, EntityGetRequest, ErrorCodeWire, RecallRequest, RecallResponseFrame,
    RecallScopeWire, RelationListFromRequest, RelationView, RequestBody, ResponseBody,
    RetrieverNameWire, StatementKindWire, StatementListRequest, StatementObjectWire,
    StatementRetractRequest, StatementTombstoneRequest, StatementValueWire, StatementView,
    WaitMode,
};
use redb::ReadableTable;
use serde_json::{json, Value};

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
    boot_detecting(data, provider, dispatcher, Arc::new(PersonDetections)).await
}

async fn boot_detecting(
    data: &Path,
    provider: &Provider,
    dispatcher: Arc<KeywordDispatcher>,
    detector: Arc<dyn brain_extractors::ClassifierModel>,
) -> Server {
    support_harness::install_multi_namespace_bounds();
    support_harness::start_with_statement_vectors_and_provider(
        data,
        dispatcher,
        &[support_compose::provider_key(NAMESPACE, provider)],
        |cfg| {
            cfg.retrieval.query_embed_hedge_ms = 0;
            cfg.workers.extractor.interval_ms = 50;
        },
        |spawn| spawn.with_fixture_classifier(detector.clone()),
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

/// Every relation listed from `from`: the relations it is the source of and
/// the symmetric relations it takes part in.
async fn relations_from(client: &mut Client, space: Space, from: [u8; 16]) -> Vec<RelationView> {
    let request = RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity: from,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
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
        time_window: None,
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
            && !hit.claims.is_empty()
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

async fn statement_vectors(server: &Server, data: &Path, space: Space, scratch: &Path) -> u64 {
    let (_, records) = active_records(data, space, Some(scratch));
    server.checkpoint().await;
    let db = open_copy(&records, scratch).expect("copy generation records");
    let txn = db.read_txn().expect("read copied generation records");
    statement_vector_count(&txn).expect("count durable statement vectors")
}

/// The ordinals of `memory`'s assertions witnessing `entity` as an occurrence
/// in the stopped generation of `space`.
fn occurrence_ordinals(
    data: &Path,
    space: Space,
    scratch: &Path,
    memory: u128,
    entity: [u8; 16],
) -> Vec<u32> {
    let (identity, records) = active_records(data, space, Some(scratch));
    let db = open_copy(&records, scratch).expect("copy generation records");
    let txn = db.read_txn().expect("read copied generation records");
    let memory = brain_core::MemoryId::from_raw(memory);
    let scope = RowScope::new(memory.namespace(), identity.space());
    let entity = brain_core::EntityId::from_bytes(entity);
    let mut ordinals: Vec<u32> =
        OccurrenceProjection::lookup(&txn, scope, entity, MAX_OCCURRENCE_LOOKUP)
            .expect("read occurrences")
            .into_iter()
            .filter(|(origin, _)| origin.key().memory_id() == memory)
            .map(|(origin, _)| origin.ordinal())
            .collect();
    ordinals.sort_unstable();
    ordinals.dedup();
    ordinals
}

/// Each open predicate qname `space`'s records file binds, with the space
/// it is bound in.
async fn open_predicate_bindings(
    server: &Server,
    data: &Path,
    space: Space,
    scratch: &Path,
) -> Vec<([u8; 16], String)> {
    let (_, records) = active_records(data, space, Some(scratch));
    server.checkpoint().await;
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
async fn space_without_a_schema_projects_open_facts_into_statements_vectors_and_sense_typed_edges()
{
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

    // The fact between two entities is an edge typed by its open sense and
    // carrying it; the literal-object fact adds no relation.
    let edges = relations_from(&mut client, PEOPLE, johnson).await;
    assert_eq!(edges.len(), 1, "{edges:?}");
    assert_eq!(
        edges[0].identity.relation_type,
        sense_relation_type(&edges[0])
    );
    assert_eq!(edges[0].to_entity, smith);
    let label = edges[0]
        .identity
        .open_label
        .as_deref()
        .expect("the sense edge carries the predicate sense");
    assert_eq!(
        (label.text.as_str(), label.definition.as_str()),
        (BASE_FORM, DEFINITION)
    );
    assert!(relations_from(&mut client, PEOPLE, martin).await.is_empty());

    // Statement text and statement vectors reach both statement lanes.
    wait_hint_cleared(
        data.path(),
        NAMESPACE,
        PEOPLE.id(),
        SpaceWork::StatementVectors,
        scratch.path(),
    )
    .await;
    assert_eq!(
        statement_vectors(&server, data.path(), PEOPLE, scratch.path()).await,
        2
    );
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
        relations_from(&mut client, PEOPLE, johnson).await,
        edges_before
    );
    assert_eq!(
        statement_vectors(&server, data.path(), PEOPLE, scratch.path()).await,
        2
    );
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
    assert!(relations_from(&mut client, PEOPLE, johnson)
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
        let bindings = open_predicate_bindings(&server, data.path(), space, scratch.path()).await;
        assert_eq!(bindings.len(), 1, "{space:?}: {bindings:?}");
        assert_eq!(bindings[0].0, space.id(), "{space:?}: {bindings:?}");
        assert_eq!(bindings[0].1, people[0].predicate);
    }
    drop(client);
    server.stop().await;
}

/// A chat turn from Velk to Jivara.
const TOURNAMENT_TURN: &str =
    "Hey Jivara! That's neat! I won my first table game tournament last week - quite a finish!";
const CREATOR: &str = "Velk";
const AUDIENCE: &str = "Jivara";
const RESOLVED_TOURNAMENT: &str = "Velk’s first table game tournament";
const RESOLVED_WIN: &str = "winning Velk’s first table game tournament";

fn tournament_source() -> SourceContext {
    let identity = |name: &str| SourceIdentity::new(name.into()).expect("valid source identity");
    let created_at = CreatedAt::new(
        TimePoint::Civil(CivilDateTime::new(2022, 1, 21, 19, 31, 0, 0).expect("valid date")),
        TimePrecision::Minute,
        Some(Zone::Floating),
    )
    .expect("valid creation time");
    SourceContext::new(
        SourceContextParts {
            created_at: Some(created_at),
            creator: Some(identity(CREATOR)),
            submitter: None,
            audience: vec![AudienceMember {
                agent: identity(AUDIENCE),
                primary: true,
            }],
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        TOURNAMENT_TURN,
    )
    .expect("valid source context")
}

/// A stated fact by the creator with no links.
fn tournament_fact(
    id: Option<&str>,
    quote: &str,
    (base_form, definition): (&str, &str),
    roles: Value,
    circumstances: Value,
    time: Value,
) -> Value {
    json!({
        "id": id, "quote": quote,
        "predicate": {"base_form": base_form, "definition": definition, "symmetric": false},
        "roles": roles, "circumstances": circumstances, "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
        "time": time, "source": {"who": CREATOR, "relayed_by": null}
    })
}

/// The five facts a model composed for [`TOURNAMENT_TURN`]: a greeting to the
/// audience, an unresolved evaluation, the win (also linked as the reason of
/// the excitement), taking part in the tournament, and the excitement. Subject
/// and object of the win and of taking part are each given twice, as the
/// verbatim surface and as the referent resolved from context.
fn tournament_facts() -> Vec<Value> {
    let today = |anchor: &str| json!({"value": "2022-01-21", "precision": "day", "anchor": anchor, "quote": null, "rule": null});
    let last_week = json!({
        "value": "2022-01-10/2022-01-16", "precision": "unknown_within_range",
        "anchor": "the calendar week before the creation date", "quote": "last week",
        "rule": null
    });
    let tournament_roles = json!([
        {"role": "subject", "quote": "I", "description": null},
        {"role": "subject", "value": CREATOR},
        {"role": "object", "quote": "my first table game tournament", "description": null},
        {"role": "object", "value": RESOLVED_TOURNAMENT}
    ]);
    let mut compete = tournament_fact(
        None,
        "I won my first table game tournament last week",
        ("compete", "take part as a contestant in a competition"),
        tournament_roles.clone(),
        json!([]),
        last_week.clone(),
    );
    compete["basis"] = json!("inferred");
    let mut excitement = tournament_fact(
        None,
        "quite a finish!",
        (
            "find",
            "experience something as having a particular quality",
        ),
        json!([{"role": "subject", "value": CREATOR}, {"role": "object", "value": RESOLVED_WIN}]),
        json!([{"kind": "evaluation", "quote": "quite a finish"}]),
        today("as of message creation"),
    );
    excitement["links"] = json!([{"relation": "reason", "target": "f3"}]);
    vec![
        tournament_fact(
            None,
            "Hey Jivara!",
            ("greet", "address someone with a salutation"),
            json!([{"role": "subject", "value": CREATOR}, {"role": "recipient", "value": AUDIENCE}]),
            json!([]),
            json!({"value": "2022-01-21T19:31:00", "precision": "second", "anchor": "at message creation", "quote": null, "rule": null}),
        ),
        tournament_fact(
            None,
            "That's neat!",
            ("be", "have a quality in the speaker’s judgment"),
            json!([{"role": "subject", "quote": "That", "description": null}, {"role": "object", "quote": "neat", "description": null}]),
            json!([{"kind": "coreference", "value": "The referent of “That” is not identified in this memory."}]),
            today("as of message creation"),
        ),
        tournament_fact(
            Some("f3"),
            "I won my first table game tournament last week",
            ("win", "finish as the victor in a competition"),
            tournament_roles,
            json!([{"kind": "ordinal", "quote": "first"}]),
            last_week,
        ),
        compete,
        excitement,
    ]
}

/// Answers the memory's compose call with [`tournament_facts`] and a recall
/// follow-up with no further facts.
async fn tournament_composer() -> Provider {
    Provider::scripted(|request| {
        let parts: Vec<Value> = request["messages"]
            .as_array()?
            .iter()
            .filter_map(|message| serde_json::from_str(message["content"].as_str()?).ok())
            .collect();
        let task = parts.iter().find(|part| part["instruction"].is_string())?;
        let facts = if task["target_mentions"].is_array() {
            Vec::new()
        } else {
            tournament_facts()
        };
        Some(json!({"assertions": facts}))
    })
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resolved_subject_and_object_project_a_statement_and_a_recipient_a_labelled_edge() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = tournament_composer().await;
    let server = boot(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(PEOPLE, SUBJECT).await;
    let mut events = Subscription::open(&server, PEOPLE).await;
    let source = tournament_source();
    let (_, reply) = client
        .call(RequestBody::Encode(EncodeRequest {
            text: TOURNAMENT_TURN.into(),
            session_id: 0,
            txn_id: None,
            source_context: Some((&source).into()),
            act_as: PEOPLE.act_as(SUBJECT),
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }))
        .await;
    let ResponseBody::Encode(encoded) = reply else {
        panic!("ENCODE of the tournament turn failed: {reply:?}");
    };
    events.wait_for_extraction(&[encoded.memory_id]).await;
    let (velk, _) = client.extracted_entity(PEOPLE, CREATOR).await;
    let (jivara, _) = client.extracted_entity(PEOPLE, AUDIENCE).await;

    // The win and taking part are statements about Velk with their resolved
    // objects: the win is stated by Velk even though the excitement gives it
    // as its reason. The greeting states its recipient, Jivara, as its value.
    // The unresolved evaluation is listed as a statement about its subject's
    // words. The excitement's object is a value the memory never spells, so it
    // is left out as ungrounded and the fact cites no time to state instead.
    let (literal, entity_subjects): (Vec<_>, Vec<_>) = statements(&mut client, PEOPLE)
        .await
        .into_iter()
        .partition(|statement| statement.flags & 4 != 0);
    let claim = |statement: StatementView| {
        let base_form = statement
            .predicate
            .strip_prefix("brain:")
            .and_then(|name| name.split_once("--"))
            .map(|(base_form, _)| base_form.to_owned())
            .unwrap_or_else(|| panic!("an open predicate: {}", statement.predicate));
        (
            base_form,
            statement.subject,
            statement.object,
            statement.kind,
        )
    };
    let mut listed: Vec<_> = entity_subjects.into_iter().map(claim).collect();
    listed.sort_by(|left, right| left.0.cmp(&right.0));
    let text = |value: &str| StatementObjectWire::Value(StatementValueWire::Text(value.into()));
    assert_eq!(
        listed,
        vec![
            (
                "compete".to_owned(),
                velk,
                text(RESOLVED_TOURNAMENT),
                StatementKindWire::Event
            ),
            (
                "greet".to_owned(),
                velk,
                StatementObjectWire::EntityRef(jivara),
                StatementKindWire::Event
            ),
            (
                "win".to_owned(),
                velk,
                text(RESOLVED_TOURNAMENT),
                StatementKindWire::Event
            ),
        ]
    );
    let [statement]: [StatementView; 1] = literal
        .try_into()
        .unwrap_or_else(|literal| panic!("one statement about literal words: {literal:?}"));
    let (base_form, subject, object, kind) = claim(statement);
    assert_eq!(
        (base_form.as_str(), object, kind),
        ("be", text("neat"), StatementKindWire::Fact)
    );
    let (_, reply) = client
        .call(RequestBody::EntityGet(EntityGetRequest {
            entity_id: subject,
            act_as: PEOPLE.act_as(SUBJECT),
        }))
        .await;
    assert!(
        matches!(&reply, ResponseBody::Error(error) if error.code == ErrorCodeWire::EntityNotFound),
        "the evaluation's subject names no entity: {reply:?}"
    );

    // The greeting links Velk to Jivara through its recipient role, as one
    // labelled relation of the greeting's sense.
    assert_eq!(
        role_links(&relations_from(&mut client, PEOPLE, velk).await),
        vec![(jivara, GenericRelationSlot::Recipient, None)]
    );
    drop(client);
    server.stop().await;

    // The win (ordinal 3) is an occurrence of Velk alongside the greeting,
    // taking part and the excitement.
    let scratch = tempfile::tempdir().expect("scratch for the records copy");
    assert_eq!(
        occurrence_ordinals(data.path(), PEOPLE, scratch.path(), encoded.memory_id, velk),
        [1, 3, 4, 5]
    );
}

/// A chat turn correcting a schedule, a log line, a clinical note, a legal
/// filing, a ticket and a Hindi chat turn, each quoting its subject with the
/// words around its referent.
const STANDUP: &str = "Our team standup is at 9:30, not 9:00.";
const RESTART: &str = "service auth-gateway-2 restarted at 03:12";
const STOPPED: &str = "Patient's lisinopril was stopped on 2026-03-02.";
const FILING: &str = "Defendant Northwind Holdings filed a motion on 2026-05-14.";
const RESIGNED: &str = "The CEO of Fabrikam resigned on 2026-05-20.";
const HINDI: &str = "हमारी टीम की स्टैंडअप 9:30 बजे है।";

const THING_PROMPT: &str = "named thing or product";
const ORGANISATION_PROMPT: &str = "named organisation or group";
const TIME_PROMPT: &str = "date or time expression";

/// What a detector finds in the memories above: each name under its prompt.
/// It misses `auth-gateway-2` and the Hindi standup, whose names only the
/// composer gives.
const DETECTED: &[(&str, &str)] = &[
    ("team standup", THING_PROMPT),
    ("lisinopril", THING_PROMPT),
    ("Northwind Holdings", ORGANISATION_PROMPT),
    ("Fabrikam", ORGANISATION_PROMPT),
    ("9:30", TIME_PROMPT),
    ("9:00", TIME_PROMPT),
    ("03:12", TIME_PROMPT),
    ("2026-03-02", TIME_PROMPT),
    ("2026-05-14", TIME_PROMPT),
    ("2026-05-20", TIME_PROMPT),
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
        "listed-detections"
    }
}

/// One stated fact by an unknown creator with no links.
fn cited_fact(
    quote: &str,
    (base_form, definition): (&str, &str),
    roles: Value,
    time: Value,
) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": base_form, "definition": definition, "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
        "time": time, "source": {"who": "unknown creator", "relayed_by": null}
    })
}

fn clock(quote: &str) -> Value {
    json!({"value": null, "precision": "unknown", "anchor": "the date is unstated", "quote": quote, "rule": null})
}

fn day(quote: &str) -> Value {
    json!({"value": quote, "precision": "day", "anchor": "explicit date", "quote": quote, "rule": null})
}

/// A subject quoting `quote` and naming the referent it denotes, classified as
/// `kind`.
fn named_subject(quote: &str, name: &str, kind: &str) -> Value {
    json!([{"role": "subject", "quote": quote, "description": null, "name": name, "kind": kind}])
}

/// The facts a model composed for each memory. [`STANDUP`] gives the four
/// facts a live compose returned: the time it is at, the time it is not at
/// (negative), the team having the standup, and the speaker belonging to the
/// team, with the standup named where its words are quoted.
fn evidence_facts(text: &str) -> Vec<Value> {
    match text {
        STANDUP => {
            let be = ("be", "be scheduled for a specified time");
            let standup = named_subject("Our team standup", "team standup", "thing");
            let mut at = cited_fact(
                "Our team standup is at 9:30",
                be,
                standup.clone(),
                clock("9:30"),
            );
            at["modality"] = json!("scheduled");
            at["links"] = json!([{"relation": "instead_of", "target": "f2"}]);
            let mut not_at = cited_fact(
                "Our team standup is at 9:30, not 9:00",
                be,
                standup,
                clock("9:00"),
            );
            not_at["id"] = json!("f2");
            not_at["modality"] = json!("scheduled");
            not_at["polarity"] = json!("negative");
            let unstated = json!({"value": null, "precision": "unknown", "anchor": "as of creation", "quote": null, "rule": null});
            vec![
                at,
                not_at,
                cited_fact(
                    "Our team standup",
                    ("have", "have a meeting for the team"),
                    json!([
                        {"role": "subject", "quote": "Our team", "description": null},
                        {"role": "object", "quote": "Our team standup", "description": null, "name": "team standup", "kind": "thing"}
                    ]),
                    unstated.clone(),
                ),
                cited_fact(
                    "Our team",
                    ("belong to", "be a member of a team"),
                    json!([{"role": "subject", "quote": "Our", "description": null}, {"role": "object", "quote": "Our team", "description": null}]),
                    unstated,
                ),
            ]
        }
        RESTART => vec![cited_fact(
            RESTART,
            ("restart", "start a process again"),
            named_subject("service auth-gateway-2", "auth-gateway-2", "thing"),
            clock("03:12"),
        )],
        STOPPED => vec![cited_fact(
            "Patient's lisinopril was stopped on 2026-03-02",
            ("stop", "discontinue a medication"),
            named_subject("Patient's lisinopril", "lisinopril", "thing"),
            day("2026-03-02"),
        )],
        FILING => vec![cited_fact(
            "Defendant Northwind Holdings filed a motion on 2026-05-14",
            ("file", "submit a document to a court"),
            json!([
                {"role": "subject", "quote": "Defendant Northwind Holdings", "description": null, "name": "Northwind Holdings", "kind": "organization"},
                {"role": "object", "quote": "a motion", "description": null}
            ]),
            day("2026-05-14"),
        )],
        RESIGNED => vec![cited_fact(
            "The CEO of Fabrikam resigned on 2026-05-20",
            ("resign", "leave an office voluntarily"),
            named_subject("The CEO of Fabrikam", "Fabrikam’s CEO", "person"),
            day("2026-05-20"),
        )],
        HINDI => vec![cited_fact(
            "हमारी टीम की स्टैंडअप 9:30 बजे है",
            ("होना", "be scheduled for a specified time"),
            named_subject("हमारी टीम की स्टैंडअप", "टीम की स्टैंडअप", "thing"),
            clock("9:30"),
        )],
        other => panic!("no facts scripted for {other:?}"),
    }
}

/// Answers each memory's compose call with [`evidence_facts`] and a recall
/// follow-up with no further facts.
async fn evidence_composer() -> Provider {
    Provider::scripted(|request| {
        let parts: Vec<Value> = request["messages"]
            .as_array()?
            .iter()
            .filter_map(|message| serde_json::from_str(message["content"].as_str()?).ok())
            .collect();
        let text = parts.iter().find(|part| part["sentences"].is_array())?["text"].as_str()?;
        let task = parts.iter().find(|part| part["instruction"].is_string())?;
        let facts = if task["target_mentions"].is_array() {
            Vec::new()
        } else {
            evidence_facts(text)
        };
        Some(json!({"assertions": facts}))
    })
    .await
}

/// The polarity byte stored for each statement in `space`.
fn statement_polarities(
    data: &Path,
    space: Space,
    scratch: &Path,
) -> std::collections::HashMap<[u8; 16], u8> {
    use brain_metadata::tables::statement::OpenStatementRows;
    let (_, records) = active_records(data, space, Some(scratch));
    let db = open_copy(&records, scratch).expect("copy generation records");
    let txn = db.read_txn().expect("read copied generation records");
    let rows = txn.open_statement_rows().expect("open statements");
    rows.iter()
        .expect("iterate statements")
        .map(|row| {
            let (id, row) = row.expect("read statement row");
            (id.value(), row.value().polarity)
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subject_named_by_the_composer_projects_statements_in_every_domain_and_language() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = evidence_composer().await;
    let server = boot_detecting(
        data.path(),
        &provider,
        KeywordDispatcher::new(KEYWORDS, MODEL),
        Arc::new(ListedDetections),
    )
    .await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(PEOPLE, SUBJECT).await;
    let memories = write(
        &server,
        &mut client,
        PEOPLE,
        &[STANDUP, RESTART, STOPPED, FILING, RESIGNED, HINDI],
    )
    .await;
    let mut names = std::collections::HashMap::new();
    for name in [
        "team standup",
        "auth-gateway-2",
        "lisinopril",
        "Northwind Holdings",
        "Fabrikam’s CEO",
        "टीम की स्टैंडअप",
    ] {
        names.insert(client.extracted_entity(PEOPLE, name).await.0, name);
    }
    // Fabrikam, detected only inside the CEO's quote, holds no role of an
    // admitted fact and is no entity.
    assert_eq!(
        client.resolve(PEOPLE, "Fabrikam", 0).await.outcome,
        brain_protocol::ResolutionOutcomeWire::NotFound
    );
    let (standup, _) = client.extracted_entity(PEOPLE, "team standup").await;
    let listed = statements(&mut client, PEOPLE).await;
    drop(client);
    server.stop().await;

    // Each subject is the referent the composer named, whether a detector
    // spelled it or not; Fabrikam's CEO never collapses to Fabrikam. A fact
    // without an object states its cited time, resolved when the time is
    // ("2026-03-02") and as worded otherwise ("9:30"); an object wins over the
    // time. The team and the speaker, never named, give no statement.
    let scratch = tempfile::tempdir().expect("scratch for the records copy");
    let polarities = statement_polarities(data.path(), PEOPLE, scratch.path());
    let denied = brain_metadata::statement::resolve::polarity_to_byte(brain_core::Polarity::Denied);
    let mut projected: Vec<_> = listed
        .iter()
        .map(|statement| {
            let base_form = statement
                .predicate
                .strip_prefix("brain:")
                .and_then(|name| name.split_once("--"))
                .map(|(base_form, _)| base_form.to_owned())
                .unwrap_or_else(|| panic!("an open predicate: {}", statement.predicate));
            let object = match &statement.object {
                StatementObjectWire::Value(StatementValueWire::Text(object)) => object.clone(),
                StatementObjectWire::Value(StatementValueWire::Time(time)) => {
                    time.as_str().to_owned()
                }
                _ => panic!("a text or time object: {statement:?}"),
            };
            (
                base_form,
                *names
                    .get(&statement.subject)
                    .unwrap_or_else(|| panic!("a named subject: {statement:?}")),
                object,
                polarities[&statement.statement_id] == denied,
            )
        })
        .collect();
    projected.sort();
    let row = |base_form: &str, subject: &'static str, object: &str, denied: bool| {
        (base_form.to_owned(), subject, object.to_owned(), denied)
    };
    let mut expected = vec![
        row("be", "team standup", "9:00", true),
        row("be", "team standup", "9:30", false),
        row("file", "Northwind Holdings", "a motion", false),
        row("resign", "Fabrikam’s CEO", "2026-05-20", false),
        row("restart", "auth-gateway-2", "03:12", false),
        row("stop", "lisinopril", "2026-03-02", false),
        row("होना", "टीम की स्टैंडअप", "9:30", false),
    ];
    expected.sort();
    assert_eq!(projected, expected);

    // The standup's occurrences are the two schedule facts; the team
    // "having" its own standup restates a noun phrase and is refused.
    let occurrences = tempfile::tempdir().expect("scratch for the occurrence copy");
    assert_eq!(
        occurrence_ordinals(
            data.path(),
            PEOPLE,
            occurrences.path(),
            memories[0],
            standup
        ),
        [1, 2]
    );
}

/// Memories from unrelated domains whose time and amount spans a classifier
/// also scores under a referent label, with the system schema's prompts.
const VALUE_MEMORIES: &[(&str, &[(&str, &str)])] = &[
    (
        "Our team standup is at 9:30, not 9:00.",
        &[
            ("named place", "9:30"),
            ("date or time expression", "9:30"),
            ("named place", "9:00"),
            ("date or time expression", "9:00"),
        ],
    ),
    (
        "The invoice was 420 EUR.",
        &[
            ("named thing or product", "420 EUR"),
            ("quantity", "420 EUR"),
        ],
    ),
    (
        "Probe T2 read 37.5 C at 06:15.",
        &[
            ("named thing or product", "Probe T2"),
            ("named thing or product", "37.5 C"),
            ("quantity", "37.5 C"),
            ("named place", "06:15"),
            ("date or time expression", "at 06:15"),
        ],
    ),
];

/// The spans no entity may be minted for, by memory.
const VALUE_SPANS: &[&str] = &["9:30", "9:00", "420 EUR", "37.5 C", "06:15"];

struct ValueDetections;

impl brain_extractors::ClassifierModel for ValueDetections {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        let Some((_, spans)) = VALUE_MEMORIES.iter().find(|(memory, _)| *memory == text) else {
            return Ok(Vec::new());
        };
        Ok(spans
            .iter()
            .filter(|(prompt, _)| labels.contains(prompt))
            .map(|(prompt, quote)| {
                let start = text.find(quote).unwrap();
                brain_extractors::ClassifiedSpan {
                    label: (*prompt).into(),
                    text: (*quote).into(),
                    char_start: start,
                    char_end: start + quote.len(),
                    confidence: 0.95,
                }
            })
            .collect())
    }

    fn version(&self) -> &str {
        "value-and-referent-detections"
    }
}

fn value_fact(quote: &str, roles: Value, time: Value) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": "be", "definition": "have a stated value", "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive", "modality": "actual",
        "recurrence": "recurring", "property": null, "basis": "stated", "links": [], "value_time": null, "time": time,
        "source": {"who": "unknown creator", "relayed_by": null}
    })
}

/// The facts a model composes for each [`VALUE_MEMORIES`] text.
fn value_facts(text: &str) -> Vec<Value> {
    let clock = |value: &str, quote: &str| json!({"value": value, "precision": "minute", "anchor": "stated clock time", "quote": quote, "rule": null});
    let unstated = json!({"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null});
    match text {
        "Our team standup is at 9:30, not 9:00." => vec![
            value_fact(
                "Our team standup is at 9:30",
                json!([{"role": "subject", "quote": "Our team standup", "description": null},
                       {"role": "object", "quote": "9:30", "description": null}]),
                clock("T09:30", "9:30"),
            ),
            value_fact(
                "not 9:00",
                json!([{"role": "subject", "value": "Our team standup"}]),
                clock("T09:00", "9:00"),
            ),
        ],
        "The invoice was 420 EUR." => vec![value_fact(
            "The invoice was 420 EUR",
            json!([{"role": "subject", "quote": "The invoice", "description": null},
                   {"role": "object", "quote": "420 EUR", "quantity": {"value": "420", "high": null,
                       "unit": "EUR", "bound": "exact", "property": null, "duration": null}}]),
            unstated,
        )],
        "Probe T2 read 37.5 C at 06:15." => vec![value_fact(
            "Probe T2 read 37.5 C at 06:15",
            json!([{"role": "subject", "quote": "Probe T2", "description": null, "name": "Probe T2", "kind": "thing"},
                   {"role": "object", "quote": "37.5 C", "quantity": {"value": "37.5", "high": null,
                       "unit": "C", "bound": "exact", "property": null, "duration": null}}]),
            clock("T06:15", "06:15"),
        )],
        other => panic!("unexpected compose input {other:?}"),
    }
}

async fn value_composer() -> Provider {
    Provider::scripted(|request| {
        let parts: Vec<Value> = request["messages"]
            .as_array()?
            .iter()
            .filter_map(|message| serde_json::from_str(message["content"].as_str()?).ok())
            .collect();
        let text = parts.iter().find(|part| part["sentences"].is_array())?["text"].as_str()?;
        let task = parts.iter().find(|part| part["instruction"].is_string())?;
        let facts = if task["target_mentions"].is_array() {
            Vec::new()
        } else {
            value_facts(text)
        };
        Some(json!({"assertions": facts}))
    })
    .await
}

async fn boot_values(data: &Path, provider: &Provider) -> Server {
    support_harness::install_multi_namespace_bounds();
    support_harness::start_with_statement_vectors_and_provider(
        data,
        KeywordDispatcher::new(KEYWORDS, MODEL),
        &[support_compose::provider_key(NAMESPACE, provider)],
        |cfg| {
            cfg.retrieval.query_embed_hedge_ms = 0;
            cfg.workers.extractor.interval_ms = 50;
        },
        |spawn| spawn.with_fixture_classifier(Arc::new(ValueDetections)),
    )
    .await
}

async fn inspect_values(
    client: &mut Client,
    memory: u128,
) -> brain_protocol::MemoryInspectResponse {
    let request = RequestBody::MemoryInspect(brain_protocol::MemoryInspectRequest {
        memory_id: memory,
        section_limit: None,
        as_of: None,
        include: Vec::new(),
        act_as: PEOPLE.act_as(SUBJECT),
        trace: true,
        limit: None,
        cursors: None,
    });
    match client.call(request).await {
        (_, ResponseBody::MemoryInspect(view)) => *view,
        (opcode, body) => panic!("MEMORY_INSPECT failed: opcode={opcode} {body:?}"),
    }
}

/// What a memory's derivation stored: its assertion rows and its entities.
fn stored_values(
    view: &brain_protocol::MemoryInspectResponse,
) -> (
    Vec<brain_protocol::ops::assertion_read::AssertionInspectRow>,
    Vec<Option<String>>,
) {
    let rows = view
        .assertion_inspect
        .as_ref()
        .expect("traced assertions")
        .assertions()
        .to_vec();
    let entities = view
        .entities
        .iter()
        .flat_map(|section| &section.rows)
        .map(|entity| entity.name.clone())
        .collect();
    (rows, entities)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clock_times_and_amounts_are_stored_as_values_and_never_become_entities() {
    use brain_protocol::ops::assertion_read::AssertionValueView;

    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = value_composer().await;
    let server = boot_values(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(PEOPLE, SUBJECT).await;
    let texts: Vec<&str> = VALUE_MEMORIES.iter().map(|(text, _)| *text).collect();
    let memories = write(&server, &mut client, PEOPLE, &texts).await;

    let mut before = Vec::new();
    for (&memory, text) in memories.iter().zip(&texts) {
        let view = inspect_values(&mut client, memory).await;
        let (rows, entities) = stored_values(&view);
        assert!(!rows.is_empty(), "{text}: {view:?}");
        for name in entities.iter().flatten() {
            assert!(
                !VALUE_SPANS.contains(&name.as_str()),
                "{text}: entity minted for the value {name:?}"
            );
        }
        let mut times = Vec::new();
        let mut quantities = Vec::new();
        for filler in rows
            .iter()
            .flat_map(|row| row.roles().iter().chain(row.circumstances()))
        {
            match &filler.value {
                AssertionValueView::Entity {
                    text: Some(name), ..
                } => assert!(
                    !VALUE_SPANS.contains(&name.as_ref()),
                    "{text}: {name} grounded as an entity"
                ),
                AssertionValueView::Literal(literal) => assert!(
                    !VALUE_SPANS.contains(&literal.as_ref()),
                    "{text}: {literal} stored untyped"
                ),
                AssertionValueView::Time(time) => {
                    if let Some(value) = &time.value {
                        times.push((value.to_string(), time.precision));
                    }
                }
                AssertionValueView::Quantity(quantity) => quantities.push(quantity.clone()),
                _ => {}
            }
        }
        let minute = brain_core::time::TimePrecision::Minute;
        match *text {
            "Our team standup is at 9:30, not 9:00." => {
                assert!(times.contains(&("T09:30".into(), minute)), "{times:?}");
                assert!(times.contains(&("T09:00".into(), minute)), "{times:?}");
            }
            "Probe T2 read 37.5 C at 06:15." => {
                assert!(times.contains(&("T06:15".into(), minute)), "{times:?}");
                assert_eq!(quantities.len(), 1, "{rows:?}");
                // The named probe is still a referent.
                client.extracted_entity(PEOPLE, "Probe T2").await;
            }
            _ => assert_eq!(quantities.len(), 1, "{text}: {rows:?}"),
        }
        before.push((rows, entities));
    }

    // A restart replays the same assertions and entities.
    drop(client);
    server.stop().await;
    let server = boot_values(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    for (memory, expected) in memories.iter().zip(&before) {
        let view = inspect_values(&mut client, *memory).await;
        assert_eq!(&stored_values(&view), expected);
    }
    drop(client);
    server.stop().await;
}

/// The relation type of an edge an open sense projects: the space's
/// `brain:predicate_<id>` of the canonical predicate the fact is filed under.
fn sense_relation_type(edge: &RelationView) -> String {
    let predicate = edge
        .identity
        .open_label
        .as_deref()
        .and_then(|label| label.predicate)
        .unwrap_or_else(|| panic!("a projected edge names its canonical predicate: {edge:?}"));
    format!("brain:predicate_{}", predicate.raw())
}

/// Each sense-typed edge's target with the participant slot and role name
/// its label carries, sorted.
fn role_links(edges: &[RelationView]) -> Vec<([u8; 16], GenericRelationSlot, Option<String>)> {
    let mut links: Vec<_> = edges
        .iter()
        .map(|edge| {
            assert_eq!(
                edge.identity.relation_type,
                sense_relation_type(edge),
                "{edge:?}"
            );
            let role = edge
                .identity
                .open_label
                .as_deref()
                .and_then(|label| label.role.as_ref())
                .unwrap_or_else(|| panic!("a projected edge names its role: {edge:?}"));
            (edge.to_entity, role.slot(), role.name().map(str::to_owned))
        })
        .collect();
    links.sort_by_key(|(to, slot, name)| (*to, *slot as u8, name.clone()));
    links
}

/// A move between places (travel note).
const MOVE: &str = "R. Okafor moved from Lagos to Accra.";
/// A role held at an organization (employment record).
const POSITION: &str = "D. Park is the procurement lead at Vantage Corp.";
/// A prescription for a patient (clinical note).
const PRESCRIPTION: &str = "Dr. Ruiz prescribed amlodipine to J. Wu.";
/// A ticket handed to an assignee in a service (ticket log).
const ASSIGNMENT: &str = "K. Lee assigned INC-7 to M. Diaz in the billing service.";

/// A later clinical note whose quote only names the medication.
const FOLLOW_UP: &str = "J. Wu felt better after the amlodipine dose.";
/// A later visit note whose quote only names the organization.
const VISIT: &str = "K. Lee left the Vantage Corp offices.";

/// The surfaces the fixture detector finds in the four memories above.
const ROLE_SURFACES: &[(&str, &str)] = &[
    ("R. Okafor", PERSON_PROMPT),
    ("Lagos", PERSON_PROMPT),
    ("Accra", PERSON_PROMPT),
    ("D. Park", PERSON_PROMPT),
    ("Vantage Corp", PERSON_PROMPT),
    ("Dr. Ruiz", PERSON_PROMPT),
    ("amlodipine", THING_PROMPT),
    ("J. Wu", PERSON_PROMPT),
    ("K. Lee", PERSON_PROMPT),
    ("INC-7", PERSON_PROMPT),
    ("M. Diaz", PERSON_PROMPT),
    ("billing service", THING_PROMPT),
];

/// The kind the composer names each fixture surface with: a detection label
/// is never a kind.
const ROLE_KINDS: &[(&str, &str)] = &[
    ("R. Okafor", "person"),
    ("Lagos", "place"),
    ("Accra", "place"),
    ("D. Park", "person"),
    ("Vantage Corp", "organization"),
    ("Dr. Ruiz", "person"),
    ("amlodipine", "thing"),
    ("J. Wu", "person"),
    ("K. Lee", "person"),
    ("INC-7", "thing"),
    ("M. Diaz", "person"),
    ("billing service", "thing"),
];

/// Every fixture name `text` mentions, with its kind, as the composer lists
/// the proper names of a memory.
fn role_names(text: &str) -> Vec<Value> {
    ROLE_KINDS
        .iter()
        .filter(|(name, _)| text.contains(name))
        .map(|(name, kind)| json!({"name": name, "kind": kind}))
        .collect()
}

/// Detects every fixture surface: the medications and the service under the
/// system schema's thing prompt, every other surface, each written as a
/// proper name, under its person prompt.
struct SurfaceDetections;

impl brain_extractors::ClassifierModel for SurfaceDetections {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        Ok(ROLE_SURFACES
            .iter()
            .filter(|(_, prompt)| labels.contains(prompt))
            .filter_map(|(surface, prompt)| {
                let start = text.find(surface)?;
                Some(brain_extractors::ClassifiedSpan {
                    label: (*prompt).into(),
                    text: (*surface).into(),
                    char_start: start,
                    char_end: start + surface.len(),
                    confidence: 0.99,
                })
            })
            .collect())
    }

    fn version(&self) -> &str {
        "fixture-role-surfaces"
    }
}

/// One stated fact quoting the whole memory.
fn role_fact(
    memory: &str,
    (base_form, definition): (&str, &str),
    roles: Value,
    circumstances: Value,
) -> Value {
    json!({
        "id": null, "quote": memory.trim_end_matches('.'),
        "predicate": {"base_form": base_form, "definition": definition, "symmetric": false},
        "roles": roles, "circumstances": circumstances, "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null}
    })
}

/// The fact a model composes for each role memory. Each referent the
/// memory names is quoted under its name and kind; other words are quoted
/// alone.
fn role_facts(memory: &str) -> Vec<Value> {
    let quote =
        |role: &str, quote: &str| json!({"role": role, "quote": quote, "description": null});
    let named = |role: &str, name: &str| {
        let (_, kind) = ROLE_KINDS
            .iter()
            .find(|(surface, _)| *surface == name)
            .unwrap_or_else(|| panic!("a fixture kind for {name}"));
        json!({"role": role, "quote": name, "description": null, "name": name, "kind": kind})
    };
    let fact = match memory {
        MOVE => role_fact(
            memory,
            ("move", "change where one lives"),
            json!([
                named("subject", "R. Okafor"),
                named("origin", "Lagos"),
                named("destination", "Accra")
            ]),
            json!([]),
        ),
        POSITION => role_fact(
            memory,
            ("be", "hold a position in an organization"),
            json!([
                named("subject", "D. Park"),
                quote("object", "the procurement lead"),
                named("organization", "Vantage Corp")
            ]),
            json!([]),
        ),
        PRESCRIPTION => role_fact(
            memory,
            ("prescribe", "order a medication for a patient"),
            json!([
                named("subject", "Dr. Ruiz"),
                named("object", "amlodipine"),
                named("recipient", "J. Wu")
            ]),
            json!([]),
        ),
        ASSIGNMENT => role_fact(
            memory,
            ("assign", "make someone responsible for a work item"),
            json!([
                named("subject", "K. Lee"),
                named("object", "INC-7"),
                named("recipient", "M. Diaz")
            ]),
            json!([{"kind": "location", "quote": "billing service"}]),
        ),
        FOLLOW_UP => role_fact(
            memory,
            ("feel", "experience a physical state"),
            json!([named("subject", "J. Wu"), quote("object", "better")]),
            json!([]),
        ),
        VISIT => role_fact(
            memory,
            ("leave", "go away from a place"),
            json!([
                named("subject", "K. Lee"),
                quote("object", "the Vantage Corp offices")
            ]),
            json!([]),
        ),
        _ => return Vec::new(),
    };
    vec![fact]
}

/// Answers each role memory's compose call with [`role_facts`] and a recall
/// follow-up with no further facts.
async fn role_composer() -> Provider {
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
        Some(json!({"assertions": role_facts(text), "names": role_names(text)}))
    })
    .await
}

async fn role_boot(data: &Path, provider: &Provider) -> Server {
    support_harness::install_multi_namespace_bounds();
    support_harness::start_with_statement_vectors_and_provider(
        data,
        KeywordDispatcher::new(KEYWORDS, MODEL),
        &[support_compose::provider_key(NAMESPACE, provider)],
        |cfg| {
            cfg.retrieval.query_embed_hedge_ms = 0;
            cfg.workers.extractor.interval_ms = 50;
        },
        |spawn| spawn.with_fixture_classifier(Arc::new(SurfaceDetections)),
    )
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_entity_role_projects_a_labelled_directed_sense_edge() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = role_composer().await;
    let server = role_boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(PEOPLE, SUBJECT).await;
    write(
        &server,
        &mut client,
        PEOPLE,
        &[MOVE, POSITION, PRESCRIPTION, ASSIGNMENT],
    )
    .await;
    let mut entity = std::collections::BTreeMap::new();
    for (surface, _) in ROLE_SURFACES {
        entity.insert(*surface, client.extracted_entity(PEOPLE, surface).await.0);
    }
    let link =
        |surface: &str, slot, name: Option<&str>| (entity[surface], slot, name.map(str::to_owned));
    let sorted = |mut links: Vec<([u8; 16], GenericRelationSlot, Option<String>)>| {
        links.sort_by_key(|(to, slot, name)| (*to, *slot as u8, name.clone()));
        links
    };
    use GenericRelationSlot::{Destination, Location, Object, Origin, Qualifier, Recipient};
    let expected = [
        (
            "R. Okafor",
            sorted(vec![
                link("Lagos", Origin, None),
                link("Accra", Destination, None),
            ]),
        ),
        (
            "D. Park",
            vec![link("Vantage Corp", Qualifier, Some("organization"))],
        ),
        (
            "Dr. Ruiz",
            sorted(vec![
                link("amlodipine", Object, None),
                link("J. Wu", Recipient, None),
            ]),
        ),
        (
            "K. Lee",
            sorted(vec![
                link("INC-7", Object, None),
                link("M. Diaz", Recipient, None),
                link("billing service", Location, None),
            ]),
        ),
    ];

    // Each subject reaches every entity in its fact through an edge of the
    // fact's sense labelled with the role, directed from the subject.
    let mut before = Vec::new();
    for (subject, links) in &expected {
        let edges = relations_from(&mut client, PEOPLE, entity[subject]).await;
        assert_eq!(&role_links(&edges), links, "{subject}: {edges:?}");
        assert!(
            edges.iter().all(|edge| !edge.identity.symmetric),
            "a role edge is directed: {edges:?}"
        );
        before.push(edges);
    }

    // A directed edge is not listed from its target.
    let from_destination = relations_from(&mut client, PEOPLE, entity["Accra"]).await;
    assert!(from_destination.is_empty(), "{from_destination:?}");

    // The literal object keeps its statement beside the organization edge.
    let position = statements(&mut client, PEOPLE)
        .await
        .into_iter()
        .find(|statement| statement.subject == entity["D. Park"])
        .expect("a statement about D. Park");
    assert_eq!(
        position.object,
        StatementObjectWire::Value(StatementValueWire::Text("the procurement lead".into()))
    );

    // A restart replays the same edges.
    drop(client);
    server.stop().await;
    let server = role_boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    for ((subject, _), edges) in expected.iter().zip(&before) {
        assert_eq!(
            &relations_from(&mut client, PEOPLE, entity[subject]).await,
            edges,
            "{subject} after replay"
        );
    }
    drop(client);
    server.stop().await;
}

/// A connection whose key may correct claims in `space`.
async fn claim_editor(server: &Server, space: Space) -> Client {
    use brain_metadata::api_keys::bits;
    let token = server.mint(space.namespace, space.id(), bits::FULL | bits::RESOLVE);
    Client::connect_with_token(server, &token).await
}

/// Withdraw `statement` by retraction or, when `retract` is false, by a
/// caller's tombstone.
async fn withdraw_fact(editor: &mut Client, statement: [u8; 16], retract: bool) {
    const USER_REQUEST: u8 = 2;
    let request = if retract {
        RequestBody::StatementRetract(StatementRetractRequest {
            statement_id: statement,
            reason: USER_REQUEST,
            reason_message: "entered in error".into(),
            act_as: None,
        })
    } else {
        RequestBody::StatementTombstone(StatementTombstoneRequest {
            statement_id: statement,
            reason: USER_REQUEST,
            reason_message: "no longer true".into(),
            act_as: None,
        })
    };
    let (_, body) = editor.call(request).await;
    assert!(
        matches!(
            body,
            ResponseBody::StatementRetract(_) | ResponseBody::StatementTombstone(_)
        ),
        "{body:?}"
    );
}

/// Whether the statement lanes still bring `memory` into the answer.
fn promoted_through_statements(answer: &RecallResponseFrame, memory: u128) -> bool {
    answer.memories.iter().any(|hit| {
        hit.memory_id == memory
            && hit
                .contributing_retrievers
                .contains(&RetrieverNameWire::Statement)
    })
}

/// The derived search documents `memory` keeps in the stopped generation,
/// and the relations its history records as tombstoned.
fn withdrawn_records(
    data: &Path,
    space: Space,
    scratch: &Path,
    memory: u128,
) -> (usize, Vec<[u8; 16]>) {
    use brain_metadata::{HistoryChange, HistorySnapshot};
    let (identity, records) = active_records(data, space, Some(scratch));
    let db = open_copy(&records, scratch).expect("copy generation records");
    let txn = db.read_txn().expect("read copied generation records");
    let memory = brain_core::MemoryId::from_raw(memory);
    let scope = RowScope::new(memory.namespace(), identity.space());
    let documents = brain_metadata::read_space_search_documents(&txn, scope, memory)
        .expect("read derived search documents")
        .len();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after the epoch")
        .as_nanos() as u64;
    let history = HistorySnapshot::open(&txn, db.history_retention(), now)
        .expect("open history")
        .page(memory, None, std::num::NonZeroUsize::new(64).unwrap())
        .expect("read history");
    let mut tombstoned: Vec<[u8; 16]> = history
        .items
        .iter()
        .filter_map(|entry| match &entry.event.change {
            HistoryChange::RelationTombstoned(before) => Some(before.id),
            _ => None,
        })
        .collect();
    tombstoned.sort_unstable();
    (documents, tombstoned)
}

/// Each withdrawn fact's subject has no relation left, and a
/// cue naming the fact no longer reaches its memory through the statement
/// lanes; the control subject keeps `control`.
async fn assert_withdrawn(
    client: &mut Client,
    withdrawn: &[([u8; 16], &str, u128)],
    kept: [u8; 16],
    control: &[RelationView],
) {
    for &(subject, cue, memory) in withdrawn {
        let left = relations_from(client, PEOPLE, subject).await;
        assert!(left.is_empty(), "{cue}: {left:?}");
        let answer = recall(client, cue).await;
        assert!(
            !promoted_through_statements(&answer, memory),
            "{cue}: {answer:?}"
        );
    }
    assert_eq!(relations_from(client, PEOPLE, kept).await, control);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn withdrawing_a_fact_withdraws_the_role_relations_and_search_document_it_projected() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = role_composer().await;
    let server = role_boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(PEOPLE, SUBJECT).await;
    // A clinical note, an employment record and a ticket log; the ticket's
    // fact stays as the control.
    let memories = write(
        &server,
        &mut client,
        PEOPLE,
        &[PRESCRIPTION, POSITION, ASSIGNMENT],
    )
    .await;
    let (prescription, position) = (memories[0], memories[1]);
    let mut entity = std::collections::BTreeMap::new();
    for surface in ["Dr. Ruiz", "amlodipine", "D. Park", "K. Lee"] {
        entity.insert(surface, client.extracted_entity(PEOPLE, surface).await.0);
    }
    let listed = statements(&mut client, PEOPLE).await;
    let fact = |subject: &str| {
        listed
            .iter()
            .find(|statement| statement.subject == entity[subject])
            .unwrap_or_else(|| panic!("a statement about {subject}: {listed:?}"))
            .statement_id
    };
    // The prescription projects one relation per pair of its entity roles:
    // the prescriber to the medication and to the patient, and the
    // medication to the patient.
    let mut prescribed: Vec<[u8; 16]> = Vec::new();
    for from in ["Dr. Ruiz", "amlodipine"] {
        prescribed.extend(
            relations_from(&mut client, PEOPLE, entity[from])
                .await
                .iter()
                .map(|edge| edge.identity.relation_id),
        );
    }
    prescribed.sort_unstable();
    assert_eq!(
        prescribed.len(),
        3,
        "prescriber, medication and patient links"
    );
    assert_eq!(
        relations_from(&mut client, PEOPLE, entity["D. Park"])
            .await
            .len(),
        1,
        "the organization link"
    );
    let control = relations_from(&mut client, PEOPLE, entity["K. Lee"]).await;
    assert!(!control.is_empty());
    recall_through_statements(&mut client, "amlodipine", prescription, 1).await;
    recall_through_statements(&mut client, "procurement", position, 1).await;

    // Retracting one claim of a fact and tombstoning the other's withdraws
    // every claim and relation each fact filed; the untouched fact keeps its
    // own.
    let mut editor = claim_editor(&server, PEOPLE).await;
    withdraw_fact(&mut editor, fact("Dr. Ruiz"), true).await;
    withdraw_fact(&mut editor, fact("D. Park"), false).await;
    // A repeated withdrawal changes nothing.
    withdraw_fact(&mut editor, fact("Dr. Ruiz"), true).await;
    let standing = statements(&mut client, PEOPLE).await;
    for subject in ["Dr. Ruiz", "D. Park"] {
        assert!(
            standing
                .iter()
                .all(|statement| statement.subject != entity[subject]),
            "{subject}: {standing:?}"
        );
    }
    let withdrawn = [
        (entity["Dr. Ruiz"], "amlodipine", prescription),
        (entity["D. Park"], "procurement", position),
    ];
    assert_withdrawn(&mut client, &withdrawn, entity["K. Lee"], &control).await;

    // Replay withdraws the same projections.
    drop(editor);
    drop(client);
    server.stop().await;
    let server = role_boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    assert_withdrawn(&mut client, &withdrawn, entity["K. Lee"], &control).await;
    drop(client);
    server.stop().await;

    // Each withdrawn fact's search document is gone and its memory's history
    // records the relations it tombstoned; the control keeps its document.
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    assert_eq!(
        withdrawn_records(data.path(), PEOPLE, scratch.path(), prescription),
        (0, prescribed)
    );
    let (documents, tombstoned) = withdrawn_records(data.path(), PEOPLE, scratch.path(), position);
    assert_eq!((documents, tombstoned.len()), (0, 1));
    assert_eq!(
        withdrawn_records(data.path(), PEOPLE, scratch.path(), memories[2]),
        (1, Vec::new())
    );
}

/// Whether any edge in `edges` has `entity` as an endpoint.
fn touches(edges: &[RelationView], entity: [u8; 16]) -> bool {
    edges
        .iter()
        .any(|edge| edge.from_entity == entity || edge.to_entity == entity)
}

async fn mention_count(client: &mut Client, entity: [u8; 16]) -> u32 {
    let request = RequestBody::EntityGet(brain_protocol::EntityGetRequest {
        entity_id: entity,
        act_as: PEOPLE.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::EntityGet(got)) => got.entity.mention_count,
        (opcode, body) => panic!("ENTITY_GET failed: opcode={opcode} {body:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_name_only_mentioned_in_a_fact_is_a_mention_and_never_a_relation() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = role_composer().await;
    let server = role_boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(PEOPLE, SUBJECT).await;
    // A clinical note and an employment record make the medication and the
    // organization known; a later note in each domain only names them.
    write(&server, &mut client, PEOPLE, &[PRESCRIPTION, POSITION]).await;
    write(&server, &mut client, PEOPLE, &[FOLLOW_UP, VISIT]).await;
    let mut entity = std::collections::BTreeMap::new();
    for surface in [
        "Dr. Ruiz",
        "amlodipine",
        "J. Wu",
        "D. Park",
        "Vantage Corp",
        "K. Lee",
    ] {
        entity.insert(surface, client.extracted_entity(PEOPLE, surface).await.0);
    }

    // Each later note mentions the name its quote holds, and its subject is
    // related to nothing through it.
    for (subject, named) in [("J. Wu", "amlodipine"), ("K. Lee", "Vantage Corp")] {
        assert_eq!(
            mention_count(&mut client, entity[named]).await,
            2,
            "{named} is mentioned by its role memory and by the later note"
        );
        let edges = relations_from(&mut client, PEOPLE, entity[subject]).await;
        assert!(!touches(&edges, entity[named]), "{subject}: {edges:?}");
    }
    assert!(relations_from(&mut client, PEOPLE, entity["K. Lee"])
        .await
        .is_empty());

    // The recipient and organization roles still link their subjects.
    use GenericRelationSlot::{Object, Qualifier, Recipient};
    let mut prescribed = vec![
        (entity["amlodipine"], Object, None),
        (entity["J. Wu"], Recipient, None),
    ];
    prescribed.sort_by_key(|(to, slot, name)| (*to, *slot as u8, name.clone()));
    assert_eq!(
        role_links(&relations_from(&mut client, PEOPLE, entity["Dr. Ruiz"]).await),
        prescribed
    );
    assert_eq!(
        role_links(&relations_from(&mut client, PEOPLE, entity["D. Park"]).await),
        vec![(
            entity["Vantage Corp"],
            Qualifier,
            Some("organization".to_owned())
        )]
    );
    drop(client);
    server.stop().await;
}
