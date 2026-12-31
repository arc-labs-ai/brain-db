//! A name reaches the same entity wherever it appears, and an entity carries
//! the kind of the evidence that named it.
//!
//! A known entity is linked when a later memory names it inside a longer
//! noun phrase or in text the detector stays silent on, and a name the
//! compose model marks becomes an entity even with no detector finding. The
//! kind the compose model names the creating evidence with becomes the
//! entity's open kind, so people, organisations, places and things are
//! counted and listed without any declared type; a detector label alone is
//! never a kind.

#![cfg(target_os = "linux")]

use brain_core::MemoryId;
use brain_protocol::ops::entity::{EntityListRequest, EntityView};
use brain_protocol::ops::memory::{
    MemoryInspectResponse, MemoryListDirWire, MemoryListRequest, MemoryListSortWire,
    MemoryRowCounts,
};
use brain_protocol::ops::space_state::Known;
use brain_protocol::{RequestBody, ResponseBody};
use brain_server::config;
use serde_json::{json, Value};

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

#[path = "support_assertions/quote_fact.rs"]
mod quote_fixture;

use quote_fixture::quote_fact;
use support_assertions::{encode, seed_retry, settled, wait_for_inspect, Script, SPACE, SUBJECT};
use support_derived::Client;

/// One name, first stated on its own and later inside a longer phrase.
struct Domain {
    name: &'static str,
    kind: &'static str,
    /// The detector label that finds the name in `first`; `None` when only
    /// the compose model marks it.
    detected: Option<&'static str>,
    first: &'static str,
    later: &'static str,
    /// The later memory's subject: a longer noun phrase holding the name.
    phrase: &'static str,
}

const DOMAINS: [Domain; 5] = [
    Domain {
        name: "payments-api",
        kind: "thing",
        detected: Some("thing"),
        first: "The payments-api restarted after the deploy.",
        later: "The payments-api connection-pool leak was fixed on Friday.",
        phrase: "The payments-api connection-pool leak",
    },
    Domain {
        name: "Dr. Imani",
        kind: "person",
        detected: Some("person"),
        first: "Dr. Imani reviewed the biopsy scan.",
        later: "Dr. Imani's follow-up plan starts next week.",
        phrase: "Dr. Imani's follow-up plan",
    },
    Domain {
        name: "Novum Ltd",
        kind: "organization",
        detected: Some("organization"),
        first: "Novum Ltd signed the warehouse lease.",
        later: "The Novum Ltd renewal clause expires in March.",
        phrase: "The Novum Ltd renewal clause",
    },
    Domain {
        name: "Porto",
        kind: "place",
        detected: Some("place"),
        first: "Porto hosted the family reunion.",
        later: "The Porto apartment lease ended in June.",
        phrase: "The Porto apartment lease",
    },
    Domain {
        name: "Pump P-7",
        kind: "thing",
        detected: None,
        first: "Pump P-7 tripped at 14:05 UTC.",
        later: "The Pump P-7 pressure log shows a spike.",
        phrase: "The Pump P-7 pressure log",
    },
];

fn fact(quote: &str, predicate: &str, subject: &str) -> Value {
    let mut fact = quote_fact(quote, predicate, "unknown creator");
    fact["roles"] = json!([{"role": "subject", "quote": subject, "description": null}]);
    fact
}

fn script_domains(script: &Script) {
    for domain in &DOMAINS {
        let detections: Vec<(&str, &str)> = domain
            .detected
            .map(|label| (domain.name, label))
            .into_iter()
            .collect();
        let (name, kind, first) = (domain.name, domain.kind, domain.first);
        let marked = domain.detected.is_none();
        script.set(first, &detections, move |_| {
            let mut subject = fact(first, "state", name);
            if marked {
                return vec![subject, json!({"name": name, "kind": kind})];
            }
            // The role naming a detected referent gives its kind.
            subject["roles"][0]["name"] = json!(name);
            subject["roles"][0]["kind"] = json!(kind);
            vec![subject]
        });
        let (later, phrase) = (domain.later, domain.phrase);
        script.set(later, &[], move |_| vec![fact(later, "state", phrase)]);
    }
}

fn entities(response: &MemoryInspectResponse) -> Vec<(String, Option<String>, [u8; 16])> {
    response
        .entities
        .as_ref()
        .expect("traced inspect lists entities")
        .rows
        .iter()
        .map(|row| {
            (
                row.name.clone().unwrap_or_default(),
                row.kind.clone(),
                row.id,
            )
        })
        .collect()
}

fn entity_named(response: &MemoryInspectResponse, name: &str) -> Option<[u8; 16]> {
    entities(response)
        .into_iter()
        .find(|(spelling, _, _)| spelling == name)
        .map(|(_, _, id)| id)
}

async fn list_all(client: &mut Client, limit: u32) -> (Vec<EntityView>, usize) {
    let mut cursor = Vec::new();
    let mut views = Vec::new();
    let mut pages = 0;
    loop {
        let (_, response) = client
            .call(RequestBody::EntityList(EntityListRequest {
                entity_type_id: 0,
                name_prefix: String::new(),
                kind: String::new(),
                mention_count_min: 0,
                include_tombstoned: false,
                include_merged: false,
                limit,
                cursor,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::EntityList(page) = response else {
            panic!("ENTITY_LIST without a type: {response:?}");
        };
        pages += 1;
        assert!(page.items.len() <= limit as usize);
        views.extend(page.items.into_iter().map(|item| item.entity));
        if page.next_cursor.is_empty() {
            return (views, pages);
        }
        cursor = page.next_cursor;
    }
}

async fn counts(client: &mut Client, memory: MemoryId) -> MemoryRowCounts {
    let (_, response) = client
        .call(RequestBody::MemoryList(MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 1,
            cursor: Vec::new(),
            kinds: Vec::new(),
            q: None,
            state: Default::default(),
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: vec![u128::from_be_bytes(memory.to_be_bytes())],
            ingested_from: None,
            ingested_to: None,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::MemoryList(page) = response else {
        panic!("MEMORY_LIST: {response:?}");
    };
    match &page.items[..] {
        [item] => match item.counts {
            Known::Exact { value } => value,
            Known::Unknown { reason } => panic!("counts unknown: {reason:?}"),
        },
        items => panic!("one listed memory, got {items:?}"),
    }
}

#[tokio::test]
async fn a_known_name_inside_a_longer_phrase_reaches_the_same_entity_in_every_domain() {
    let script = Script::new().await;
    script_domains(&script);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let (server, mut client, mut events) = script.start(path).await;

    let mut linked = Vec::new();
    for domain in &DOMAINS {
        let first = encode(&mut client, domain.first, None).await;
        let first_view = settled(&mut client, &mut events, first).await;
        let id = entity_named(&first_view, domain.name).unwrap_or_else(|| {
            panic!(
                "{} grounded in {:?}: {:?}",
                domain.name,
                domain.first,
                entities(&first_view)
            )
        });
        let kinds: Vec<_> = entities(&first_view)
            .into_iter()
            .filter(|(_, _, entity)| *entity == id)
            .map(|(_, kind, _)| kind)
            .collect();
        assert_eq!(kinds, [Some(domain.kind.to_owned())], "{}", domain.name);
        let people = u64::from(domain.kind == "person");
        assert_eq!(
            counts(&mut client, first).await.people,
            people,
            "{}",
            domain.name
        );

        let later = encode(&mut client, domain.later, None).await;
        let later_view = settled(&mut client, &mut events, later).await;
        assert!(
            entities(&later_view)
                .iter()
                .any(|(_, _, entity)| *entity == id),
            "{} inside {:?} links the entity of {:?}: {:?}",
            domain.name,
            domain.phrase,
            domain.first,
            entities(&later_view),
        );
        linked.push((domain, id, later, later_view));
    }

    let (listed, pages) = list_all(&mut client, 2).await;
    let mut ids: Vec<_> = listed.iter().map(|view| view.entity_id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), listed.len(), "every entity is listed once");
    assert_eq!(pages, listed.len().div_ceil(2).max(1));
    for (domain, id, _, _) in &linked {
        let view = listed
            .iter()
            .find(|view| view.entity_id == *id)
            .unwrap_or_else(|| panic!("{} is listed without a type filter", domain.name));
        assert_eq!(view.kind.as_deref(), Some(domain.kind), "{}", domain.name);
        assert_eq!(view.canonical_name.as_deref(), Some(domain.name));
    }

    // Re-deriving the later memories replays the same links.
    let before: Vec<_> = linked
        .iter()
        .map(|(_, _, memory, view)| {
            let ingested_at = view.artifact.record.as_ref().unwrap().ingested_at;
            (*memory, ingested_at, entities(view))
        })
        .collect();
    let calls = script.calls();
    server.stop().await;
    for (memory, ingested_at, _) in &before {
        seed_retry(path, *memory, *ingested_at);
    }
    let (server, mut client) = script.boot(path).await;
    for (memory, _, entities_before) in &before {
        let replayed = wait_for_inspect(&mut client, *memory, |response| {
            response.assertion_inspect.as_ref().is_some_and(|view| {
                view.assertions()
                    .first()
                    .is_some_and(|row| row.assertion_id.generation().get() == 2)
            })
        })
        .await
        .expect("re-derivation settles");
        assert_eq!(&entities(&replayed), entities_before);
    }
    assert!(script.calls() > calls);
    let identity = |views: &[EntityView]| {
        views
            .iter()
            .map(|view| {
                (
                    view.entity_id,
                    view.kind.clone(),
                    view.canonical_name.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    let (relisted, _) = list_all(&mut client, 1000).await;
    assert_eq!(identity(&relisted), identity(&listed));
    server.stop().await;
}
