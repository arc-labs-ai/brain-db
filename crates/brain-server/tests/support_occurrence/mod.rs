//! Occurrence fixtures: memories whose composed facts are scripted per text.
//!
//! Brain grounds an entity only on a detected referent a composed fact cites.
//! [`support_compose::InitialsDetections`] detects initials-form names
//! (`A. Alice`), which the declared schema types as `Person`, and the scripted
//! provider answers each compose call with the facts [`write`] registered for
//! that exact memory text. Every fact maps to the declared Event predicate
//! [`PREDICATE`], so it is also a statement with an event posting.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use brain_core::nodes::assertion_derivation::AssertionId;
use brain_core::{EntityId, MemoryId};
use brain_metadata::tables::scope::RowScope;
use brain_metadata::{MetadataDb, OccurrenceProjection};
use brain_protocol::{RecallRequest, RequestBody, ResponseBody};
use serde_json::{json, Value};

use crate::support_compose;
use crate::support_derived::{active_records, Client, Space, Subscription};
use crate::support_extraction_provider::Provider;
use crate::support_harness::{KeywordDispatcher, Server};

pub const SPACE: Space = Space::new("tenant_occurrence", "evidence");
pub const SIBLING: Space = Space::new("tenant_occurrence", "sibling");
pub const SUBJECT: &str = "reader";
/// The declared Event predicate every scripted fact maps to.
pub const PREDICATE: &str = "tenant_occurrence:mentions";

/// The facts the provider composes for each memory text.
pub type Script = Arc<Mutex<HashMap<String, Vec<Value>>>>;

/// A chat provider composing the scripted facts of the memory text it is
/// asked about, and no fact for any other text.
pub async fn provider() -> (Provider, Script) {
    let script = Script::default();
    let facts = script.clone();
    let provider = Provider::scripted(move |request| {
        let parts: Vec<Value> = request["messages"]
            .as_array()?
            .iter()
            .filter_map(|message| serde_json::from_str(message["content"].as_str()?).ok())
            .collect();
        let text = parts.iter().find(|part| part["sentences"].is_array())?["text"].as_str()?;
        let assertions = facts
            .lock()
            .expect("fixture script")
            .get(text)
            .cloned()
            .unwrap_or_default();
        Some(json!({ "assertions": assertions }))
    })
    .await;
    (provider, script)
}

/// Boot one shard with `provider` registered for the fixture namespace.
pub async fn boot(path: &Path, provider: &Provider) -> (Server, Client) {
    crate::support_harness::install_multi_namespace_bounds();
    let embed = KeywordDispatcher::new(&[("unmatched-embedding-token", 0)], [0x34; 16]);
    let server =
        support_compose::start(path, SPACE.namespace, provider, embed, |spawn| spawn).await;
    let client = Client::connect(&server, &[SPACE.namespace]).await;
    (server, client)
}

/// Create `space` and declare the schema its facts resolve under.
pub async fn create(server: &Server, client: &mut Client, space: Space) {
    client.create_space(space, SUBJECT).await;
    crate::support_derived::declare_schema(
        server,
        space,
        SUBJECT,
        &support_compose::schema(space.namespace),
    )
    .await;
}

/// One fact quoting `quote`, with `subject` (a detected name) as its subject
/// and `object`, a detected name or a literal quote, as its object.
pub fn fact(quote: &str, subject: &str, object: &str) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": "mention", "definition": "Name the participants of a statement.", "symmetric": false},
        "roles": [{"role": "subject", "quote": subject, "description": null}, {"role": "object", "quote": object, "description": null}],
        "circumstances": [], "polarity": "positive", "modality": "actual",
        "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null}
    })
}

/// [`fact`] dated at the UTC instant `at`, quoted verbatim from the text.
pub fn dated_fact(quote: &str, subject: &str, object: &str, at: &str) -> Value {
    let mut fact = fact(quote, subject, object);
    fact["time"] = json!({"value": at, "precision": "second", "anchor": "explicit date", "quote": at, "rule": null});
    fact
}

/// Script `facts` for `text`.
pub fn script(script: &Script, text: &str, facts: Vec<Value>) {
    script
        .lock()
        .expect("fixture script")
        .insert(text.into(), facts);
}

/// Encode `text` with `facts` scripted for it and wait for its extraction.
pub async fn write(
    client: &mut Client,
    events: &mut Subscription,
    script_map: &Script,
    space: Space,
    text: &str,
    facts: Vec<Value>,
) -> MemoryId {
    script(script_map, text, facts);
    let id = client.encode(space, SUBJECT, text).await.memory_id;
    events.wait_for_extraction(&[id]).await;
    MemoryId::from_raw(id)
}

pub async fn entity(client: &mut Client, space: Space, name: &str) -> EntityId {
    EntityId::from_bytes(client.extracted_entity(space, name).await.0)
}

/// Open the stopped generation of `space`.
pub fn read(path: &Path, space: Space) -> MetadataDb {
    let (_, records) = active_records(path, space, None);
    MetadataDb::open(records).expect("open stopped generation")
}

/// The occurrence witnesses of `entity` in the stopped generation of `space`,
/// whose memories carry `source`'s namespace.
pub fn occurrences(
    path: &Path,
    space: Space,
    source: MemoryId,
    entity: EntityId,
) -> Vec<(AssertionId, brain_core::nodes::StructuralSlot, (u32, u32))> {
    let (identity, records) = active_records(path, space, None);
    let db = MetadataDb::open(records).expect("open stopped generation");
    let txn = db.read_txn().expect("generation snapshot");
    let scope = RowScope::new(source.namespace(), identity.space());
    OccurrenceProjection::lookup(&txn, scope, entity, brain_metadata::MAX_OCCURRENCE_LOOKUP)
        .expect("read occurrences")
        .into_iter()
        .map(|(origin, witness)| {
            let brain_core::nodes::Citation::Span(span) = witness.citation else {
                panic!("a role witness cites its source span: {witness:?}");
            };
            assert_eq!(witness.entity, entity);
            (
                origin,
                witness.slot.expect("a role witness has a slot"),
                (span.start(), span.end()),
            )
        })
        .collect()
}

pub async fn recall(
    client: &mut Client,
    cue: &str,
) -> brain_protocol::ops::memory::RecallResponseFrame {
    let (_, response) = client
        .call(RequestBody::Recall(RecallRequest {
            act_as: SPACE.act_as(SUBJECT),
            trace: true,
            include_graph: true,
            ..crate::support_exchange::request(cue, 10)
        }))
        .await;
    let ResponseBody::Recall(answer) = response else {
        panic!("RECALL failed: {response:?}");
    };
    assert!(answer.is_final);
    answer
}
