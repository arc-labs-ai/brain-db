#![allow(dead_code)]

use std::path::Path;
use std::sync::{Arc, Mutex};

use brain_core::{EntityId, MemoryId};
use brain_metadata::{MetadataDb, OccurrenceRole};
use brain_protocol::{RecallRequest, RequestBody, ResponseBody};
use serde_json::{json, Value};

use crate::support_304::Provider;
use crate::support_derived::{active_records, Client, Space, Subscription};
use crate::support_harness::{self, KeywordDispatcher, ProviderKey, Server};

pub const SPACE: Space = Space::new("tenant_occurrence", "evidence");
pub const SIBLING: Space = Space::new("tenant_occurrence", "sibling");
pub const SUBJECT: &str = "reader";
pub const PREDICATE: &str = "brain:catalogued";

pub type Script = Arc<Mutex<std::collections::HashMap<String, Value>>>;

pub async fn provider() -> (Provider, Script) {
    let script = Script::default();
    let responses = script.clone();
    let provider = Provider::scripted(move |request| {
        let messages = request["messages"].as_array().expect("provider messages");
        let current = messages.iter().rev().find_map(|message| {
            let content = message["content"].as_str()?;
            let (_, input) = content.rsplit_once("Input text:\n```\n")?;
            input.split_once("\n```").map(|(turn, _)| turn)
        })?;
        responses
            .lock()
            .expect("fixture script")
            .get(current)
            .cloned()
    })
    .await;
    (provider, script)
}

pub async fn boot(path: &Path, provider: &Provider) -> (Server, Client) {
    support_harness::install_multi_namespace_bounds();
    let embed = KeywordDispatcher::new(&[("unmatched-embedding-token", 0)], [0x34; 16]);
    embed.fail_texts(&[
        "inventory",
        "Which items did Alice catalogue?",
        "Alice catalogued",
    ]);
    let server = support_harness::start_with_real_keystore_and_provider(
        path,
        embed,
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-occurrence",
        },
    )
    .await;
    let client = Client::connect(&server, &[SPACE.namespace]).await;
    (server, client)
}

pub fn record(id: u16, evidence: &str, kind: &str, roles: &[(&str, &str)]) -> Value {
    json!({
        "local_id": id, "kind": kind, "turn": "current", "predicate": PREDICATE,
        "modality": "asserted", "polarity": "affirmed", "reporter": null,
        "evidence": evidence, "roles": roles.iter().map(|(role, quote)| {
            json!({"role": role, "quote": quote, "turn": "current"})
        }).collect::<Vec<_>>(),
        "time": null, "numbers": [], "questions": [], "plan_status": null, "link": null
    })
}

pub fn payload(entities: &[(&str, &str)], records: Vec<Value>) -> Value {
    json!({
        "version": 1,
        "entities": entities.iter().map(|(name, kind)| {
            json!({"name": name, "type": kind, "confidence": 0.99})
        }).collect::<Vec<_>>(),
        "records": records, "statements": [], "relations": [], "questions": [], "hyde_questions": []
    })
}

pub async fn write(
    client: &mut Client,
    events: &mut Subscription,
    script: &Script,
    space: Space,
    text: &str,
    response: Value,
) -> MemoryId {
    script
        .lock()
        .expect("fixture script")
        .insert(text.into(), response);
    let id = client.encode(space, SUBJECT, text).await.memory_id;
    events.wait_for_extraction(&[id]).await;
    MemoryId::from_raw(id)
}

pub async fn holder(client: &mut Client, space: Space) -> EntityId {
    EntityId::from_bytes(client.extracted_entity(space, "Alice").await.0)
}

pub fn read(path: &Path, space: Space) -> MetadataDb {
    let (_, records) = active_records(path, space, None);
    MetadataDb::open(records).expect("open stopped generation")
}

pub fn count(
    txn: &redb::ReadTransaction,
    holder: EntityId,
    role: OccurrenceRole,
    kind: Option<&str>,
    limit: usize,
) -> brain_metadata::OccurrencePage {
    brain_metadata::occurrence_distinct(txn, holder, role, PREDICATE, kind, limit)
        .expect("read distinct dimension")
}

pub async fn recall(
    client: &mut Client,
    cue: &str,
) -> brain_protocol::ops::memory::RecallResponseFrame {
    let (_, response) = client
        .call(RequestBody::Recall(RecallRequest {
            act_as: SPACE.act_as(SUBJECT),
            trace: true,
            ..crate::support_exchange::request(cue, 10)
        }))
        .await;
    let ResponseBody::Recall(answer) = response else {
        panic!("RECALL failed: {response:?}");
    };
    assert!(answer.is_final);
    answer
}
