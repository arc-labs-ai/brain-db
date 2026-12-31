//! An entity's aliases are names the text uses for it, never words that only
//! refer to it.
//!
//! The composer resolves a pronoun ("she", "sie"), a relative word ("who"), a
//! place adverb ("there", "dort") or a descriptive phrase ("the on-call
//! rotation") to the referent it names. That role mentions the entity under
//! its name; the quoted words never become a spelling the entity resolves by.
//! So a cue word such as "Who" never resolves to the person a relative clause
//! once described, and a question about someone else keeps its own memory
//! first.
//!
//! The detector finds each listed proper name under its referent prompt, and
//! the scripted composer files the facts and answered questions of
//! [`facts`] and [`QUESTIONS`] for each memory.

#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::Arc;

use brain_protocol::ops::memory::{RecallTraceSlot, RecallTraceSlotResolution};
use brain_protocol::{
    EntityGetRequest, RecallRequest, RecallResponseFrame, RecallScopeWire, RequestBody,
    ResolutionOutcomeWire, ResponseBody,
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

const NAMESPACE: &str = "tenant_entity_alias_names";
const SPACE: Space = Space::new(NAMESPACE, "aliases");
const SUBJECT: &str = "owner";
const MODEL: [u8; 16] = [0xA1; 16];
const KEYWORDS: &[(&str, usize)] = &[("warehouse", 1), ("report", 2)];

/// An operations note with a relative clause, a business fact about someone
/// else, a clinical note with a pronoun, a chat turn with a pronoun and a
/// place adverb, a legal note with a pronoun for a thing, and a German chat
/// turn with a pronoun and a place adverb.
const OPERATIONS: &str = "Warehouse B is managed by Priya, who also owns the on-call rotation.";
const REPORTING: &str = "Neria Chen is the procurement lead and reports to David Park.";
const CLINICAL: &str = "Dr. Imani examined the patient, and she prescribed amlodipine.";
const CHAT: &str = "Leah moved to Denver last year, and Tom joined her there.";
const LEGAL: &str = "Northwind Holdings signed the Harbor lease; it ends in May.";
const GERMAN: &str = "Anna leitet das Labor in Berlin, und sie wohnt dort gern.";
/// Two more operations notes about Priya and a contract note about Neria Chen,
/// each answering a "Who" question.
const ROLLBACK: &str = "Priya rolled back payments-api to v3.8.1 during INC-2041.";
const LEAK: &str = "Priya also fixed the payments-api connection-pool leak in INC-2055.";
const SIGNING: &str = "Neria Chen signed the Acme Corp contract on March 3.";

const PERSON_PROMPT: &str = "named person";
const PLACE_PROMPT: &str = "named place";
const THING_PROMPT: &str = "named thing or product";
const ORGANISATION_PROMPT: &str = "named organisation or group";

/// Every proper name the detector finds, under its prompt.
const DETECTED: &[(&str, &str)] = &[
    ("Warehouse B", PLACE_PROMPT),
    ("Priya", PERSON_PROMPT),
    ("Neria Chen", PERSON_PROMPT),
    ("David Park", PERSON_PROMPT),
    ("Dr. Imani", PERSON_PROMPT),
    ("amlodipine", THING_PROMPT),
    ("Leah", PERSON_PROMPT),
    ("Denver", PLACE_PROMPT),
    ("Tom", PERSON_PROMPT),
    ("Northwind Holdings", ORGANISATION_PROMPT),
    ("Anna", PERSON_PROMPT),
    ("Berlin", PLACE_PROMPT),
    ("payments-api", THING_PROMPT),
    ("INC-2041", THING_PROMPT),
    ("INC-2055", THING_PROMPT),
    ("Acme Corp", ORGANISATION_PROMPT),
];

/// The questions each memory answers: (memory, question, answer quote).
const QUESTIONS: &[(&str, &str, &str)] = &[
    (OPERATIONS, "Who manages Warehouse B?", "Priya"),
    (REPORTING, "Who is the procurement lead?", "Neria Chen"),
    (ROLLBACK, "Who rolled back payments-api?", "Priya"),
    (LEAK, "Who fixed the connection-pool leak?", "Priya"),
    (SIGNING, "Who signed the Acme Corp contract?", "Neria Chen"),
];

/// Each quoted word that only refers to a referent, with the name the
/// composer resolved it to.
const REFERENCES: &[(&str, &str)] = &[
    ("who", "Priya"),
    ("the on-call rotation", "on-call rotation"),
    ("she", "Dr. Imani"),
    ("her", "Leah"),
    ("there", "Denver"),
    ("it", "Harbor lease"),
    ("sie", "Anna"),
    ("dort", "Berlin"),
];

static HARNESS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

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

/// A role quoting `quote`: a detected proper name is named as itself, any
/// other words stay quoted alone.
fn quoted(role: &str, quote: &str) -> Value {
    if DETECTED.iter().any(|(name, _)| *name == quote) {
        return named(role, quote, quote);
    }
    json!({"role": role, "quote": quote, "description": null})
}

/// A role whose quoted words the composer resolves to the referent `name`,
/// with the referent label key of its kind.
fn named(role: &str, quote: &str, name: &str) -> Value {
    let kind = match name {
        "Priya" | "Dr. Imani" | "Leah" | "Anna" | "Neria Chen" | "David Park" | "Tom" => "person",
        "Denver" | "Berlin" | "Warehouse B" => "place",
        "Northwind Holdings" | "Acme Corp" => "organization",
        _ => "thing",
    };
    json!({"role": role, "quote": quote, "description": null, "name": name, "kind": kind})
}

/// The facts a model composes for each memory: each referring word is quoted
/// and named for the referent it denotes.
fn facts(text: &str) -> Vec<Value> {
    match text {
        OPERATIONS => vec![
            fact(
                "Warehouse B is managed by Priya",
                ("manage", "oversee the operation of a facility"),
                json!([quoted("subject", "Priya"), quoted("object", "Warehouse B")]),
            ),
            fact(
                "who also owns the on-call rotation",
                ("own", "hold responsibility for an on-call rotation"),
                json!([
                    named("subject", "who", "Priya"),
                    named("object", "the on-call rotation", "on-call rotation")
                ]),
            ),
        ],
        REPORTING => vec![
            fact(
                "Neria Chen is the procurement lead",
                ("be", "hold a position in an organization"),
                json!([
                    quoted("subject", "Neria Chen"),
                    quoted("object", "the procurement lead")
                ]),
            ),
            fact(
                "Neria Chen is the procurement lead and reports to David Park",
                ("report to", "be directly managed by"),
                json!([
                    quoted("subject", "Neria Chen"),
                    quoted("object", "David Park")
                ]),
            ),
        ],
        CLINICAL => vec![
            fact(
                "Dr. Imani examined the patient",
                ("examine", "inspect a patient for signs of illness"),
                json!([
                    quoted("subject", "Dr. Imani"),
                    quoted("object", "the patient")
                ]),
            ),
            fact(
                "she prescribed amlodipine",
                ("prescribe", "order a medication for a patient"),
                json!([
                    named("subject", "she", "Dr. Imani"),
                    quoted("object", "amlodipine")
                ]),
            ),
        ],
        CHAT => vec![
            fact(
                "Leah moved to Denver last year",
                ("move", "change where one lives"),
                json!([quoted("subject", "Leah"), quoted("destination", "Denver")]),
            ),
            fact(
                "Tom joined her there",
                ("join", "come to be with someone at a place"),
                json!([
                    quoted("subject", "Tom"),
                    named("object", "her", "Leah"),
                    named("destination", "there", "Denver")
                ]),
            ),
        ],
        LEGAL => vec![
            fact(
                "Northwind Holdings signed the Harbor lease",
                ("sign", "put one's signature on a document"),
                json!([
                    quoted("subject", "Northwind Holdings"),
                    named("object", "the Harbor lease", "Harbor lease")
                ]),
            ),
            fact(
                "it ends in May",
                ("end", "come to the end of its term"),
                json!([named("subject", "it", "Harbor lease")]),
            ),
        ],
        GERMAN => vec![
            fact(
                "Anna leitet das Labor in Berlin",
                ("leiten", "für eine Einrichtung verantwortlich sein"),
                json!([quoted("subject", "Anna"), quoted("object", "das Labor")]),
            ),
            fact(
                "sie wohnt dort gern",
                ("wohnen", "an einem Ort leben"),
                json!([
                    named("subject", "sie", "Anna"),
                    named("destination", "dort", "Berlin")
                ]),
            ),
        ],
        ROLLBACK => vec![fact(
            "Priya rolled back payments-api to v3.8.1 during INC-2041",
            (
                "roll back",
                "restore a previously deployed software version",
            ),
            json!([
                quoted("subject", "Priya"),
                quoted("object", "payments-api"),
                quoted("incident", "INC-2041")
            ]),
        )],
        LEAK => vec![fact(
            "Priya also fixed the payments-api connection-pool leak in INC-2055",
            ("fix", "repair a software defect"),
            json!([
                quoted("subject", "Priya"),
                quoted("object", "the payments-api connection-pool leak"),
                quoted("incident", "INC-2055")
            ]),
        )],
        SIGNING => vec![fact(
            "Neria Chen signed the Acme Corp contract on March 3",
            ("sign", "put one's signature on a document"),
            json!([
                quoted("subject", "Neria Chen"),
                quoted("object", "the Acme Corp contract")
            ]),
        )],
        other => panic!("no facts scripted for {other:?}"),
    }
}

/// Answers each memory's compose call with [`facts`] and its [`QUESTIONS`],
/// and a recall follow-up with no further facts.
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
        let questions: Vec<Value> = QUESTIONS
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

/// The canonical name and aliases of the entity `name` resolves to.
async fn spellings(client: &mut Client, name: &str) -> (String, Vec<String>) {
    let (entity, _) = client.extracted_entity(SPACE, name).await;
    let request = RequestBody::EntityGet(EntityGetRequest {
        entity_id: entity,
        act_as: SPACE.act_as("reader"),
    });
    match client.call(request).await {
        (_, ResponseBody::EntityGet(got)) => (
            got.entity.canonical_name.unwrap_or_default(),
            got.entity.aliases,
        ),
        (opcode, body) => panic!("ENTITY_GET {name} failed: opcode={opcode} {body:?}"),
    }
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

/// The entities the cue's subject slots resolved to in a traced RECALL.
fn cue_subjects(frame: &RecallResponseFrame) -> Vec<[u8; 16]> {
    let slots = frame
        .trace
        .as_ref()
        .and_then(|trace| trace.diagnostics.multihop.as_ref())
        .and_then(|multihop| multihop.slots.as_ref())
        .expect("a traced RECALL reports its cue slots");
    slots
        .rows
        .iter()
        .filter_map(|slot| match slot {
            RecallTraceSlot::Subject {
                resolution: RecallTraceSlotResolution::Resolved { value },
                ..
            } => Some(value.0),
            _ => None,
        })
        .collect()
}

/// The memories RECALL ranks for `cue`, once it ranks `expected` first or
/// the poll deadline passes.
async fn ranked(client: &mut Client, cue: &str, expected: u128) -> Vec<u128> {
    let started = std::time::Instant::now();
    loop {
        let order: Vec<u128> = recall(client, cue)
            .await
            .memories
            .iter()
            .map(|hit| hit.memory_id)
            .collect();
        if order.first() == Some(&expected) || started.elapsed() >= POLL_DEADLINE {
            return order;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn referring_words_are_mentions_never_aliases_in_every_domain_and_language() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    write(
        &server,
        &mut client,
        &[OPERATIONS, REPORTING, CLINICAL, CHAT, LEGAL, GERMAN],
    )
    .await;

    // Each referent keeps the name the composer gave it, and none of the
    // words that referred to it is one of its spellings.
    for (surface, name) in REFERENCES {
        let (canonical, aliases) = spellings(&mut client, name).await;
        assert_eq!(&canonical, name, "{name} keeps its own name");
        assert!(
            !aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(surface)),
            "{surface:?} referred to {name} but became its alias: {aliases:?}"
        );
    }
    // No referring word resolves to any entity of the space, except a
    // description that is the entity's own name behind leading words half
    // the space's memories hold: that names the entity at tier 2.
    for (surface, name) in REFERENCES {
        let answer = client.resolve(SPACE, surface, 0).await;
        if surface
            .strip_suffix(name)
            .is_some_and(|leading| leading.ends_with(' '))
        {
            let named = client.resolve(SPACE, name, 0).await;
            assert_eq!(
                (answer.outcome, answer.tier, answer.resolved_entity),
                (ResolutionOutcomeWire::Resolved, 2, named.resolved_entity),
                "{surface:?} names {name}: {answer:?}"
            );
            continue;
        }
        assert_eq!(
            answer.outcome,
            ResolutionOutcomeWire::NotFound,
            "{surface:?} resolved to an entity: {answer:?}"
        );
    }
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relative_clause_never_makes_its_referent_answer_every_who_question() {
    let _harness = HARNESS.lock().await;
    let data = tempfile::tempdir().expect("isolated real-keystore data");
    let provider = composer().await;
    let server = boot(data.path(), &provider).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    let texts = [OPERATIONS, REPORTING, ROLLBACK, LEAK, SIGNING, CLINICAL];
    let memories = write(&server, &mut client, &texts).await;
    let (operations, reporting) = (memories[0], memories[1]);
    let named = |order: &[u128]| -> Vec<&str> {
        order
            .iter()
            .filter_map(|id| memories.iter().position(|memory| memory == id))
            .map(|index| texts[index])
            .collect()
    };

    // A question naming no one recalls the memory that answers it first, not
    // a memory of Priya, whom a relative clause once called "who"; the
    // question about Priya's warehouse still recalls hers first.
    let (priya, _) = client.extracted_entity(SPACE, "Priya").await;
    let (neria, _) = client.extracted_entity(SPACE, "Neria Chen").await;
    let asked = recall(&mut client, "Who is the procurement lead?").await;
    assert!(
        !cue_subjects(&asked).contains(&priya),
        "\"Who\" resolved to Priya"
    );
    assert!(
        cue_subjects(&recall(&mut client, "Which warehouse does Priya manage?").await)
            .contains(&priya)
    );
    assert!(
        cue_subjects(&recall(&mut client, "Whom does Neria Chen report to?").await)
            .contains(&neria)
    );
    for (cue, expected) in [
        ("Who is the procurement lead?", reporting),
        ("Who manages Warehouse B?", operations),
    ] {
        let order = ranked(&mut client, cue, expected).await;
        assert_eq!(
            order.first(),
            Some(&expected),
            "{cue:?} ranked {:?}",
            named(&order)
        );
    }
    drop(client);
    server.stop().await;
}
