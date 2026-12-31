//! A projected relation reads the way its fact does, once per fact, with the
//! statement's times and the evidence behind it.
//!
//! - Direction: an edge from a fact's subject to the filler of a directed role
//!   (object, recipient, destination) is listed and traversed only from the
//!   subject; a co-participant edge reads the same from either side.
//! - One relation per fact: the same canonical predicate in the same role
//!   between the same entities, asserted by several memories in different
//!   words, is one relation whose evidence counts every memory; senses filed
//!   under no common predicate stay separate relations. Superseding the fact
//!   ends that one relation, and forgetting a backing memory withdraws only
//!   its evidence until none is left.
//! - One owner: a relation carries the validity of the statement its
//!   assertion projected.
//! - Provenance: list rows, RELATION_GET, traversal steps and graph exports
//!   name the memories and assertions behind each relation; a retraction
//!   withdraws only the retracted fact's evidence.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use brain_protocol::{
    GraphFetchRequest, GraphFetchResponseFrame, RelationGetRequest, RelationListFromRequest,
    RelationListToRequest, RelationTraverseRequest, RelationTraverseResponseFrame, RelationView,
    RequestBody, ResponseBody, StatementListRequest, StatementObjectWire, StatementRetractRequest,
    StatementView, StepDirectionWire,
};
use serde_json::{json, Value};

use brain_server::config;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{Client, Space, Subscription};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, Server};

const NAMESPACE: &str = "tenant_relation_model";
const GRAPH: Space = Space::new(NAMESPACE, "graph");
const SUBJECT: &str = "owner";
const MODEL: [u8; 16] = [0xE6; 16];
const KEYWORDS: &[(&str, usize)] = &[("report", 1)];
const PERSON_PROMPT: &str = "named person";
/// The system schema's prompt for a named thing or product.
const THING_PROMPT: &str = "named thing or product";

/// Org chart: a reporting line.
const REPORTS: &str = "M. Chen reports to D. Park.";
/// Clinical note: a prescription for a patient.
const PRESCRIPTION: &str = "Dr. Ruiz prescribed amlodipine to J. Wu.";
/// A later clinical note: another prescription for the same patient.
const SECOND_PRESCRIPTION: &str = "Dr. Ruiz prescribed insulin to J. Wu.";
/// Logistics log: a shipment to a depot.
const SHIPMENT: &str = "Pallet P-9 shipped to Depot D2.";
/// Bakery note: two people working side by side.
const COWORKERS: &str = "L. Ortiz works with T. Novak.";
/// Sensor logs stating one location in three wordings.
const SENSOR_IN: &str = "Sensor T-4 is in Hall C.";
const SENSOR_SITS: &str = "Sensor T-4 sits in Hall C.";
const SENSOR_LOCATED: &str = "Sensor T-4 is located in Hall C.";
/// A later sensor log: the sensor's location changes.
const SENSOR_MOVED: &str = "Sensor T-4 is in Hall D.";
/// Plant logs linking a pump to a tank in three wordings that state no
/// property.
const PUMP_FEEDS: &str = "Pump P-2 feeds Tank K.";
const PUMP_FILLS: &str = "Pump P-2 fills Tank K.";
const PUMP_SUPPLIES: &str = "Pump P-2 supplies Tank K.";

const SURFACES: &[(&str, &str)] = &[
    ("M. Chen", PERSON_PROMPT),
    ("D. Park", PERSON_PROMPT),
    ("Dr. Ruiz", PERSON_PROMPT),
    ("amlodipine", THING_PROMPT),
    ("insulin", THING_PROMPT),
    ("J. Wu", PERSON_PROMPT),
    ("Pallet P-9", PERSON_PROMPT),
    ("Depot D2", PERSON_PROMPT),
    ("L. Ortiz", PERSON_PROMPT),
    ("T. Novak", PERSON_PROMPT),
    ("Sensor T-4", PERSON_PROMPT),
    ("Hall C", PERSON_PROMPT),
    ("Hall D", PERSON_PROMPT),
    ("Pump P-2", PERSON_PROMPT),
    ("Tank K", PERSON_PROMPT),
];

static HARNESS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Detects every fixture surface: the medications under the system schema's
/// thing prompt, every other surface, each written as a proper name, under
/// its person prompt.
struct SurfaceDetections;

impl brain_extractors::ClassifierModel for SurfaceDetections {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        Ok(SURFACES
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
        "fixture-relation-surfaces"
    }
}

/// One stated fact quoting the whole memory.
fn fact(
    memory: &str,
    (base_form, definition): (&str, &str),
    roles: Value,
    property: Value,
) -> Value {
    json!({
        "id": null, "quote": memory.trim_end_matches('.'),
        "predicate": {"base_form": base_form, "definition": definition, "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": property, "basis": "stated",
        "links": [], "value_time": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null}
    })
}

/// The kind the composer names each fixture surface with: a detection label
/// is never a kind.
const KINDS: &[(&str, &str)] = &[
    ("M. Chen", "person"),
    ("D. Park", "person"),
    ("Dr. Ruiz", "person"),
    ("amlodipine", "thing"),
    ("insulin", "thing"),
    ("J. Wu", "person"),
    ("Pallet P-9", "thing"),
    ("Depot D2", "place"),
    ("L. Ortiz", "person"),
    ("T. Novak", "person"),
    ("Sensor T-4", "thing"),
    ("Hall C", "place"),
    ("Hall D", "place"),
    ("Pump P-2", "thing"),
    ("Tank K", "thing"),
];

/// A role naming the fixture surface `name` with its kind.
fn role(role: &str, name: &str) -> Value {
    let (_, kind) = KINDS
        .iter()
        .find(|(surface, _)| *surface == name)
        .unwrap_or_else(|| panic!("a fixture kind for {name}"));
    json!({"role": role, "quote": name, "description": null, "name": name, "kind": kind})
}

/// The fact a model composes for each memory.
fn facts(memory: &str) -> Vec<Value> {
    let prescribe = ("prescribe", "order a medication for a patient");
    let located = |base_form| (base_form, "be situated at a place");
    let location = json!({"name": "location", "values": "one", "known": null});
    let sensor = |base_form, hall| {
        fact(
            memory,
            located(base_form),
            json!([role("subject", "Sensor T-4"), role("object", hall)]),
            location.clone(),
        )
    };
    let pump = |base_form, definition| {
        fact(
            memory,
            (base_form, definition),
            json!([role("subject", "Pump P-2"), role("object", "Tank K")]),
            Value::Null,
        )
    };
    let fact = match memory {
        REPORTS => fact(
            memory,
            ("report to", "work under someone's supervision"),
            json!([role("subject", "M. Chen"), role("object", "D. Park")]),
            json!({"name": "manager", "values": "one", "known": null}),
        ),
        PRESCRIPTION => fact(
            memory,
            prescribe,
            json!([
                role("subject", "Dr. Ruiz"),
                role("object", "amlodipine"),
                role("recipient", "J. Wu")
            ]),
            Value::Null,
        ),
        SECOND_PRESCRIPTION => fact(
            memory,
            prescribe,
            json!([
                role("subject", "Dr. Ruiz"),
                role("object", "insulin"),
                role("recipient", "J. Wu")
            ]),
            Value::Null,
        ),
        SHIPMENT => fact(
            memory,
            ("ship", "send goods to a place"),
            json!([
                role("subject", "Pallet P-9"),
                role("destination", "Depot D2")
            ]),
            Value::Null,
        ),
        COWORKERS => {
            let mut coworkers = fact(
                memory,
                ("work with", "do one's job alongside someone"),
                json!([role("subject", "L. Ortiz"), role("participant", "T. Novak")]),
                Value::Null,
            );
            // Working with someone holds the same with the two swapped.
            coworkers["predicate"]["symmetric"] = json!(true);
            coworkers
        }
        SENSOR_IN => sensor("be in", "Hall C"),
        SENSOR_SITS => sensor("sit in", "Hall C"),
        SENSOR_LOCATED => sensor("be located in", "Hall C"),
        SENSOR_MOVED => sensor("be in", "Hall D"),
        PUMP_FEEDS => pump("feed", "send fluid into"),
        PUMP_FILLS => pump("fill", "make full of fluid"),
        PUMP_SUPPLIES => pump("supply", "provide a steady flow to"),
        _ => return Vec::new(),
    };
    vec![fact]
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
        let facts = if task["target_mentions"].is_array() {
            Vec::new()
        } else {
            facts(text)
        };
        Some(json!({"assertions": facts}))
    })
    .await
}

async fn boot(data: &Path, provider: &Provider) -> Server {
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

/// Encode each text and wait until its extraction commits.
async fn write(server: &Server, client: &mut Client, texts: &[&str]) -> Vec<u128> {
    let mut events = Subscription::open(server, GRAPH).await;
    let mut memories = Vec::with_capacity(texts.len());
    for text in texts {
        let memory = client.encode(GRAPH, SUBJECT, text).await.memory_id;
        events.wait_for_extraction(&[memory]).await;
        memories.push(memory);
    }
    memories
}

/// The entity each of `surfaces` names.
async fn entities(
    client: &mut Client,
    surfaces: &[&'static str],
) -> BTreeMap<&'static str, [u8; 16]> {
    let mut entity = BTreeMap::new();
    for surface in surfaces {
        entity.insert(*surface, client.extracted_entity(GRAPH, surface).await.0);
    }
    entity
}

async fn listed(client: &mut Client, entity: [u8; 16], from_side: bool) -> Vec<RelationView> {
    let request = if from_side {
        RequestBody::RelationListFrom(RelationListFromRequest {
            from_entity: entity,
            relation_type_filter: String::new(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 32,
            cursor: Vec::new(),
            act_as: GRAPH.act_as(SUBJECT),
        })
    } else {
        RequestBody::RelationListTo(RelationListToRequest {
            to_entity: entity,
            relation_type_filter: String::new(),
            label_filter: String::new(),
            validity: brain_protocol::ValidityFilterWire::Any,
            include_superseded: false,
            include_tombstoned: false,
            limit: 32,
            cursor: Vec::new(),
            act_as: GRAPH.act_as(SUBJECT),
        })
    };
    match client.call(request).await {
        (_, ResponseBody::RelationListFrom(page)) => page.items,
        (_, ResponseBody::RelationListTo(page)) => page.items,
        (opcode, body) => panic!("RELATION_LIST failed: opcode={opcode} {body:?}"),
    }
}

async fn get(client: &mut Client, relation: [u8; 16]) -> RelationView {
    let request = RequestBody::RelationGet(RelationGetRequest {
        relation_id: relation,
        follow_supersession: false,
        act_as: GRAPH.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::RelationGet(got)) => got.relation,
        (opcode, body) => panic!("RELATION_GET failed: opcode={opcode} {body:?}"),
    }
}

/// Direction: 0 outgoing, 1 incoming, 2 both.
async fn traverse(
    client: &mut Client,
    start: [u8; 16],
    direction: u8,
) -> RelationTraverseResponseFrame {
    let request = RequestBody::RelationTraverse(RelationTraverseRequest {
        start_entity: start,
        relation_types: Vec::new(),
        direction,
        max_depth: 1,
        max_nodes: 100,
        labels: Vec::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_qualified: false,
        act_as: GRAPH.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::RelationTraverse(frame)) => frame,
        (opcode, body) => panic!("RELATION_TRAVERSE failed: opcode={opcode} {body:?}"),
    }
}

/// The steps of a one-hop traversal as `(relation, stored source, stored target)`.
async fn reached(
    client: &mut Client,
    start: [u8; 16],
    direction: u8,
) -> Vec<([u8; 16], [u8; 16], [u8; 16])> {
    let mut steps: Vec<_> = traverse(client, start, direction)
        .await
        .paths
        .into_iter()
        .flat_map(|path| path.steps)
        .map(|step| match step.direction {
            StepDirectionWire::Forward => (step.identity.relation_id, step.from, step.to),
            StepDirectionWire::Reverse => (step.identity.relation_id, step.to, step.from),
        })
        .collect();
    steps.sort_unstable();
    steps
}

async fn graph(client: &mut Client) -> GraphFetchResponseFrame {
    let request = RequestBody::GraphFetch(GraphFetchRequest {
        limit: 200,
        cursor: Vec::new(),
        include_statements: false,
        include_memories: false,
        include_memory_edges: false,
        include_tombstoned: false,
        validity: brain_protocol::ValidityFilterWire::Any,
        act_as: GRAPH.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::GraphFetch(frame)) => frame,
        (opcode, body) => panic!("GRAPH_FETCH failed: opcode={opcode} {body:?}"),
    }
}

async fn statements(client: &mut Client) -> Vec<StatementView> {
    let request = RequestBody::StatementList(StatementListRequest {
        subject: [0; 16],
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: true,
        include_tombstoned: false,
        limit: 100,
        cursor: Vec::new(),
        act_as: GRAPH.act_as(SUBJECT),
    });
    match client.call(request).await {
        (_, ResponseBody::StatementList(frame)) => frame.items,
        (opcode, body) => panic!("STATEMENT_LIST failed: opcode={opcode} {body:?}"),
    }
}

/// The relations listed from `subject` to `target`.
fn between(edges: &[RelationView], subject: [u8; 16], target: [u8; 16]) -> Vec<&RelationView> {
    edges
        .iter()
        .filter(|edge| (edge.from_entity, edge.to_entity) == (subject, target))
        .collect()
}

/// Each source as `(memory, the memory its assertion belongs to)`.
fn sources(edge: &RelationView) -> Vec<(u128, Option<u128>)> {
    edge.identity
        .evidence
        .sources
        .iter()
        .map(|source| {
            (
                source.memory_id,
                source
                    .assertion_id
                    .map(|assertion| assertion.key().memory_id().raw()),
            )
        })
        .collect()
}

/// A relation projected by one assertion of each of `memories`.
fn assert_projected_by(edge: &RelationView, memories: &[u128]) {
    assert_eq!(
        edge.identity.evidence.count as usize,
        memories.len(),
        "{edge:?}"
    );
    let mut expected: Vec<_> = memories
        .iter()
        .map(|&memory| (memory, Some(memory)))
        .collect();
    expected.sort_unstable();
    let mut actual = sources(edge);
    actual.sort_unstable();
    assert_eq!(actual, expected, "each memory and its projecting assertion");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn directed_relations_keep_their_direction_in_lists_traversal_and_export() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(GRAPH, SUBJECT).await;
    let memories = write(
        &server,
        &mut client,
        &[REPORTS, PRESCRIPTION, SHIPMENT, COWORKERS],
    )
    .await;
    let entity = entities(
        &mut client,
        &[
            "M. Chen",
            "D. Park",
            "Dr. Ruiz",
            "amlodipine",
            "J. Wu",
            "Pallet P-9",
            "Depot D2",
            "L. Ortiz",
            "T. Novak",
        ],
    )
    .await;

    // Org chart, clinical note and logistics log: each edge runs from the
    // fact's subject to the role's filler, is listed only from the subject
    // and arrives at the filler.
    for (memory, subject, target) in [
        (memories[0], "M. Chen", "D. Park"),
        (memories[1], "Dr. Ruiz", "J. Wu"),
        (memories[2], "Pallet P-9", "Depot D2"),
    ] {
        let (subject, target) = (entity[subject], entity[target]);
        let outgoing = listed(&mut client, subject, true).await;
        let [edge] = between(&outgoing, subject, target)[..] else {
            panic!("one relation from the subject: {outgoing:?}");
        };
        assert!(!edge.identity.symmetric, "{edge:?}");
        assert_projected_by(edge, &[memory]);
        let id = edge.identity.relation_id;
        assert!(
            listed(&mut client, target, true)
                .await
                .iter()
                .all(|row| row.identity.relation_id != id),
            "a directed relation is not listed from its target"
        );
        let incoming = listed(&mut client, target, false).await;
        assert!(incoming.iter().any(|row| row.identity == edge.identity));

        // RELATION_GET names the same identity and evidence.
        assert_eq!(get(&mut client, id).await.identity, edge.identity);

        // Traversal follows the direction: out of the subject, into the
        // target, never out of the target.
        assert!(reached(&mut client, subject, 0)
            .await
            .contains(&(id, subject, target)));
        assert!(reached(&mut client, target, 1)
            .await
            .contains(&(id, subject, target)));
        assert!(reached(&mut client, target, 2)
            .await
            .contains(&(id, subject, target)));
        assert!(
            reached(&mut client, target, 0)
                .await
                .iter()
                .all(|(step, ..)| *step != id),
            "the filler does not lead back to the subject"
        );
        let step = traverse(&mut client, subject, 0)
            .await
            .paths
            .into_iter()
            .flat_map(|path| path.steps)
            .find(|step| step.identity.relation_id == id)
            .expect("traversal step");
        assert_eq!(
            step.identity, edge.identity,
            "traversal steps carry evidence"
        );
    }

    // The bakery's co-participants: one symmetric relation, listed and
    // traversed from either side, in the direction the fact was stated.
    let (ortiz, novak) = (entity["L. Ortiz"], entity["T. Novak"]);
    let from_ortiz = listed(&mut client, ortiz, true).await;
    let [shared] = between(&from_ortiz, ortiz, novak)[..] else {
        panic!("{from_ortiz:?}");
    };
    assert!(shared.identity.symmetric);
    assert_projected_by(shared, &[memories[3]]);
    let from_novak = listed(&mut client, novak, true).await;
    assert_eq!(
        from_novak
            .iter()
            .filter(|row| row.identity == shared.identity)
            .count(),
        1
    );
    let id = shared.identity.relation_id;
    assert!(reached(&mut client, novak, 0)
        .await
        .contains(&(id, ortiz, novak)));

    // The graph export lists each relation once, in its direction, with its
    // evidence.
    let exported = graph(&mut client).await;
    let all_relations: Vec<_> = exported
        .edges
        .iter()
        .filter_map(|edge| Some((edge.relation.clone()?, edge.from_id, edge.to_id)))
        .collect();
    for (subject, target) in [
        ("M. Chen", "D. Park"),
        ("Dr. Ruiz", "J. Wu"),
        ("Pallet P-9", "Depot D2"),
        ("L. Ortiz", "T. Novak"),
    ] {
        let (subject, target) = (entity[subject], entity[target]);
        let listed_edge = between(&listed(&mut client, subject, true).await, subject, target)[0]
            .identity
            .clone();
        let exported: Vec<_> = all_relations
            .iter()
            .filter(|(identity, ..)| identity.relation_id == listed_edge.relation_id)
            .collect();
        assert_eq!(
            exported,
            vec![&(listed_edge, subject, target)],
            "one exported edge with its evidence"
        );
    }

    // A restart replays the same relations.
    let mut before = Vec::new();
    for id in entity.values() {
        before.push(listed(&mut client, *id, true).await);
    }
    drop(client);
    server.stop().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    for ((surface, id), rows) in entity.iter().zip(&before) {
        assert_eq!(
            &listed(&mut client, *id, true).await,
            rows,
            "{surface} after replay"
        );
    }
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_fact_in_several_memories_is_one_relation_with_the_statement_times() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(GRAPH, SUBJECT).await;
    let memories = write(
        &server,
        &mut client,
        &[
            SENSOR_IN,
            SENSOR_SITS,
            SENSOR_LOCATED,
            REPORTS,
            PRESCRIPTION,
            SECOND_PRESCRIPTION,
        ],
    )
    .await;
    let entity = entities(
        &mut client,
        &[
            "Sensor T-4",
            "Hall C",
            "M. Chen",
            "D. Park",
            "Dr. Ruiz",
            "amlodipine",
            "insulin",
            "J. Wu",
        ],
    )
    .await;

    // Three sensor logs state the sensor's location in three wordings: one
    // relation, evidenced by all three memories, under the property they
    // state.
    let (sensor, hall) = (entity["Sensor T-4"], entity["Hall C"]);
    let from_sensor = listed(&mut client, sensor, true).await;
    let [located] = between(&from_sensor, sensor, hall)[..] else {
        panic!("one relation for one fact: {from_sensor:?}");
    };
    assert_projected_by(located, &memories[..3]);
    let label = located.identity.open_label.as_deref().expect("labelled");
    assert!(label.predicate.is_some(), "{label:?}");

    // Two clinical notes prescribe for the same patient: one recipient
    // relation evidenced by both, beside one relation per medication.
    let (ruiz, wu) = (entity["Dr. Ruiz"], entity["J. Wu"]);
    let from_ruiz = listed(&mut client, ruiz, true).await;
    let [patient] = between(&from_ruiz, ruiz, wu)[..] else {
        panic!("{from_ruiz:?}");
    };
    assert_projected_by(patient, &memories[4..6]);
    for medication in ["amlodipine", "insulin"] {
        assert_eq!(between(&from_ruiz, ruiz, entity[medication]).len(), 1);
    }

    // Every relation to a statement's object holds exactly when the statement
    // does: the sensor's location, the reporting line, the medication of each
    // prescription and the patient both prescriptions name.
    let current = statements(&mut client).await;
    let mut compared = 0;
    for statement in &current {
        let StatementObjectWire::EntityRef(object) = statement.object else {
            continue;
        };
        for edge in between(
            &listed(&mut client, statement.subject, true).await,
            statement.subject,
            object,
        ) {
            assert_eq!(
                (edge.valid_from_unix_nanos, edge.valid_to_unix_nanos),
                (
                    statement.valid_from_unix_nanos.unwrap_or_default(),
                    statement.valid_to_unix_nanos.unwrap_or_default()
                ),
                "relation and statement times agree: {edge:?} {statement:?}"
            );
            compared += 1;
        }
    }
    assert_eq!(
        compared, 5,
        "sensor, reporting line, two medications, one patient"
    );
    let reports = between(
        &listed(&mut client, entity["M. Chen"], true).await,
        entity["M. Chen"],
        entity["D. Park"],
    )[0]
    .clone();
    assert_ne!(
        reports.valid_from_unix_nanos, 0,
        "a stated value holds from when it was said"
    );
    assert_eq!(
        reports.valid_to_unix_nanos, 0,
        "until a later value replaces it"
    );

    // Retracting the second prescription withdraws its memory's evidence: the
    // insulin relation goes, the patient relation keeps the first note.
    let insulin = current
        .iter()
        .find(|statement| statement.object == StatementObjectWire::EntityRef(entity["insulin"]))
        .expect("the insulin statement")
        .statement_id;
    let token = server.mint(
        GRAPH.namespace,
        GRAPH.id(),
        brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::RESOLVE,
    );
    let mut editor = Client::connect_with_token(&server, &token).await;
    let (_, body) = editor
        .call(RequestBody::StatementRetract(StatementRetractRequest {
            statement_id: insulin,
            reason: 2,
            reason_message: "entered in error".into(),
            act_as: None,
        }))
        .await;
    assert!(
        matches!(body, ResponseBody::StatementRetract(_)),
        "{body:?}"
    );
    let after = listed(&mut client, ruiz, true).await;
    assert!(
        between(&after, ruiz, entity["insulin"]).is_empty(),
        "{after:?}"
    );
    let [patient_after] = between(&after, ruiz, wu)[..] else {
        panic!("{after:?}");
    };
    assert_eq!(
        patient_after.identity.relation_id,
        patient.identity.relation_id
    );
    assert_projected_by(patient_after, &memories[4..5]);

    // A restart replays one relation per fact with the same evidence.
    let mut before = Vec::new();
    for id in entity.values() {
        before.push(listed(&mut client, *id, true).await);
    }
    drop(editor);
    drop(client);
    server.stop().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    for ((surface, id), rows) in entity.iter().zip(&before) {
        assert_eq!(
            &listed(&mut client, *id, true).await,
            rows,
            "{surface} after replay"
        );
    }
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn senses_filed_under_no_common_predicate_stay_separate_relations() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(GRAPH, SUBJECT).await;
    let memories = write(
        &server,
        &mut client,
        &[PUMP_FEEDS, PUMP_FILLS, PUMP_SUPPLIES],
    )
    .await;
    let entity = entities(&mut client, &["Pump P-2", "Tank K"]).await;

    // Three plant logs link the pump to the tank in three senses and name no
    // property: three relations, each typed by its own sense's predicate and
    // evidenced by its own memory.
    let (pump, tank) = (entity["Pump P-2"], entity["Tank K"]);
    let from_pump = listed(&mut client, pump, true).await;
    let edges = between(&from_pump, pump, tank);
    assert_eq!(edges.len(), 3, "one relation per sense: {from_pump:?}");
    let mut types: Vec<_> = edges
        .iter()
        .map(|edge| edge.identity.relation_type.clone())
        .collect();
    types.sort_unstable();
    types.dedup();
    assert_eq!(types.len(), 3, "{types:?}");
    let mut backing: Vec<_> = edges
        .iter()
        .map(|edge| {
            assert_eq!(edge.identity.evidence.count, 1, "{edge:?}");
            sources(edge)[0].0
        })
        .collect();
    backing.sort_unstable();
    let mut expected = memories.clone();
    expected.sort_unstable();
    assert_eq!(backing, expected);
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn superseding_a_fact_ends_the_one_relation_every_wording_backs() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(GRAPH, SUBJECT).await;
    let memories = write(
        &server,
        &mut client,
        &[SENSOR_IN, SENSOR_SITS, SENSOR_LOCATED, SENSOR_MOVED],
    )
    .await;
    let entity = entities(&mut client, &["Sensor T-4", "Hall C", "Hall D"]).await;

    // The sensor's later location replaces the one three logs stated: the
    // one relation to Hall C ends, and the relation to Hall D holds open.
    let sensor = entity["Sensor T-4"];
    let from_sensor = listed(&mut client, sensor, true).await;
    let [earlier] = between(&from_sensor, sensor, entity["Hall C"])[..] else {
        panic!("one relation for the earlier location: {from_sensor:?}");
    };
    assert_projected_by(earlier, &memories[..3]);
    let [later] = between(&from_sensor, sensor, entity["Hall D"])[..] else {
        panic!("one relation for the later location: {from_sensor:?}");
    };
    assert_projected_by(later, &memories[3..]);
    assert_eq!(
        earlier.identity.relation_type, later.identity.relation_type,
        "both locations are filed under one predicate"
    );
    assert_ne!(earlier.valid_to_unix_nanos, 0, "{earlier:?}");
    assert!(
        earlier.valid_to_unix_nanos >= earlier.valid_from_unix_nanos,
        "{earlier:?}"
    );
    assert_eq!(later.valid_to_unix_nanos, 0, "{later:?}");
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgetting_a_backing_memory_keeps_the_relation_until_the_last_is_gone() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(GRAPH, SUBJECT).await;
    let memories = write(
        &server,
        &mut client,
        &[SENSOR_IN, SENSOR_SITS, SENSOR_LOCATED],
    )
    .await;
    let entity = entities(&mut client, &["Sensor T-4", "Hall C"]).await;
    let (sensor, hall) = (entity["Sensor T-4"], entity["Hall C"]);
    let from_sensor = listed(&mut client, sensor, true).await;
    let [located] = between(&from_sensor, sensor, hall)[..] else {
        panic!("one relation for one fact: {from_sensor:?}");
    };
    let id = located.identity.relation_id;

    // Forgetting one of the three logs leaves the relation backed by the
    // other two.
    client.forget(GRAPH, SUBJECT, memories[0]).await;
    let after = listed(&mut client, sensor, true).await;
    let [kept] = between(&after, sensor, hall)[..] else {
        panic!("the relation outlives one forgotten memory: {after:?}");
    };
    assert_eq!(kept.identity.relation_id, id);
    assert_projected_by(kept, &memories[1..]);

    // Forgetting the remaining two removes it.
    for memory in &memories[1..] {
        client.forget(GRAPH, SUBJECT, *memory).await;
    }
    let gone = listed(&mut client, sensor, true).await;
    assert!(between(&gone, sensor, hall).is_empty(), "{gone:?}");
    drop(client);
    server.stop().await;
}
