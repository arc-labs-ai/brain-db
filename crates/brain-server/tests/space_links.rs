//! Links between the memories of a created space, over the wire.
//!
//! An ENCODE into a created space queues its memory for links in the
//! space's generation. The link worker settles each queued memory's two
//! stages, AutoEdges (`SimilarTo` to memories of the same subject whose
//! vectors the space's calibration relates) and TemporalEdges (`FollowedBy`
//! from the same subject's previous memory of the session), commits
//! them as one record per batch, and delivers one lifecycle completion with
//! its edge count per stage and memory to the space's subscribers. Edges
//! never cross a space, a namespace or a subject.
//!
//! Every server here embeds on a keyword fixture: texts that share a keyword
//! embed to the same unit vector, and texts that do not are orthogonal.

#![cfg(target_os = "linux")]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::EdgeKind;
use brain_protocol::{LifecycleStage, StageKind};

use brain_server::config;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, all_memory_edges, calibrate, declare_schema, edges_from, embed_queue_len,
    extraction_queue_len, link_queue_len, memory_bytes, only_event, open_copy, Client, Space,
    Subscription, ORTHOGONAL, POLL_DEADLINE, POLL_INTERVAL,
};
use support_harness::{start_with_real_keystore_from_config, KeywordDispatcher, Server};

const NAMESPACE: &str = "tenant_space_links";
const OTHER_NAMESPACE: &str = "tenant_space_links_other";
const TARGET: Space = Space::new(NAMESPACE, "space-target");
const SIBLING: Space = Space::new(NAMESPACE, "space-sibling");
/// The target's space name under another namespace.
const NAMESAKE: Space = Space::new(OTHER_NAMESPACE, "space-target");
const SUBJECT: &str = "end-user-1";
const OTHER_SUBJECT: &str = "end-user-2";
const MODEL: [u8; 16] = [0x51; 16];
const KEYWORDS: &[(&str, usize)] = &[("invoice", 0), ("lunch", 1)];

const INVOICE: &str = "K. Lane says the invoice is overdue at Acme.";
const INVOICE_AGAIN: &str = "K. Lane says the invoice is still overdue at Acme.";
const LUNCH: &str = "M. Park has lunch plans for Friday.";
const OTHER_INVOICE: &str = "J. Doe forwarded another invoice.";

/// SimilarTo and FollowedBy as GRAPH_FETCH reports them.
const WIRE_FOLLOWED_BY: u8 = 5;
const WIRE_SIMILAR_TO: u8 = 7;

fn keyword_dispatcher() -> Arc<KeywordDispatcher> {
    KeywordDispatcher::new(KEYWORDS, MODEL)
}

/// Declare the initials-form name label in `space`, so its memories derive
/// their named people.
async fn declare_extraction(server: &Server, space: Space) {
    declare_schema(
        server,
        space,
        SUBJECT,
        &support_compose::names_schema(space.namespace),
    )
    .await;
}

/// The memory-to-memory edges of `space`'s GRAPH_FETCH page: `(from, kind,
/// to)` over memory ids.
async fn wire_memory_edges(client: &mut Client, space: Space) -> Vec<([u8; 16], u8, [u8; 16])> {
    let page = client.memory_graph(space).await;
    let mut edges: Vec<_> = page
        .edges
        .iter()
        .filter(|edge| edge.kind == WIRE_FOLLOWED_BY || edge.kind == WIRE_SIMILAR_TO)
        .map(|edge| (edge.from_id, edge.kind, edge.to_id))
        .collect();
    edges.sort_unstable();
    edges
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn link_stages_settle_in_their_space_and_edges_stay_there() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let provider = support_compose::composer().await;
    let start = || {
        support_compose::start_with_statement_vectors(
            data_dir.path(),
            &[NAMESPACE, OTHER_NAMESPACE],
            &provider,
            keyword_dispatcher(),
            |_| {},
        )
    };
    let server = start().await;
    let mut svc = Client::connect(&server, &[NAMESPACE, OTHER_NAMESPACE]).await;
    for space in [TARGET, SIBLING, NAMESAKE] {
        svc.create_space(space, SUBJECT).await;
    }
    // A space relates vectors only once it knows its own arbitrary pairs.
    drop(svc);
    server.stop().await;
    calibrate(
        data_dir.path(),
        &[TARGET, SIBLING, NAMESAKE],
        MODEL,
        ORTHOGONAL,
    );
    let server = start().await;
    let mut svc = Client::connect(&server, &[NAMESPACE, OTHER_NAMESPACE]).await;
    declare_extraction(&server, TARGET).await;
    let mut target_events = Subscription::open(&server, TARGET).await;
    let mut extraction_events = Subscription::open(&server, TARGET).await;
    let mut sibling_events = Subscription::open(&server, SIBLING).await;
    let mut namesake_events = Subscription::open(&server, NAMESAKE).await;

    let first = svc.encode(TARGET, SUBJECT, INVOICE).await;
    assert_eq!(
        first.pending_stages,
        [
            StageKind::Embedding,
            StageKind::AutoEdge,
            StageKind::TemporalEdge,
            StageKind::Extractor
        ]
    );
    let a = first.memory_id;
    let b = svc.encode(TARGET, SUBJECT, INVOICE_AGAIN).await.memory_id;
    let c = svc.encode(TARGET, SUBJECT, LUNCH).await.memory_id;
    let d = svc
        .encode(TARGET, OTHER_SUBJECT, OTHER_INVOICE)
        .await
        .memory_id;
    let target_memories = [a, b, c, d];

    let events = target_events.link_events(&target_memories).await;
    assert!(
        events.iter().all(|e| target_memories.contains(&e.memory)),
        "the target's subscribers hear only the target's memories: {events:?}"
    );
    let auto = |m| only_event(&events, m, LifecycleStage::AutoEdges).count;
    let temporal = |m| only_event(&events, m, LifecycleStage::TemporalEdges).count;
    // A and B find each other in whichever of them is linked second, or both
    // at once when they share a batch.
    let pair = (auto(a), auto(b));
    assert!(
        matches!(pair, (0, 1) | (1, 0) | (1, 1)),
        "{pair:?} {events:?}"
    );
    assert_eq!(temporal(a), 0, "A has no predecessor: {events:?}");
    assert_eq!(temporal(b), 1, "A precedes B in the session: {events:?}");
    assert_eq!(auto(c), 0, "nothing else is about lunch: {events:?}");
    assert_eq!(temporal(c), 1, "B precedes C in the session: {events:?}");
    assert_eq!(
        (auto(d), temporal(d)),
        (0, 0),
        "another subject's memories are never linked to the first subject's"
    );

    // The sibling and the namesake hold the same text as A, but link only
    // within themselves.
    let e = svc.encode(SIBLING, SUBJECT, INVOICE).await.memory_id;
    let f = svc.encode(NAMESAKE, SUBJECT, INVOICE).await.memory_id;
    let sibling = sibling_events.link_events(&[e]).await;
    // The namesake settles its own link stages before its records are read.
    let namesake = namesake_events.link_events(&[f]).await;
    assert!(
        namesake.iter().all(|event| event.memory == f),
        "the namesake's subscribers hear none of the target's memories: {namesake:?}"
    );
    assert!(
        sibling.iter().all(|event| event.memory == e),
        "the sibling's subscribers hear none of the target's memories: {sibling:?}"
    );
    assert_eq!(
        (
            only_event(&sibling, e, LifecycleStage::AutoEdges).count,
            only_event(&sibling, e, LifecycleStage::TemporalEdges).count
        ),
        (0, 0),
        "a sibling's memory finds no similar memory or predecessor in the target"
    );
    while let Some(event) = target_events.next_stage(Duration::from_millis(500)).await {
        assert!(
            ![e, f].contains(&event.memory),
            "the target's subscribers hear another space's memory: {event:?}"
        );
    }

    // GRAPH_FETCH reads the links once extraction has put the memories on
    // the page.
    let (ab, ba) = (
        (memory_bytes(a), WIRE_SIMILAR_TO, memory_bytes(b)),
        (memory_bytes(b), WIRE_SIMILAR_TO, memory_bytes(a)),
    );
    let followed = (memory_bytes(a), WIRE_FOLLOWED_BY, memory_bytes(b));
    extraction_events.wait_for_extraction(&[a, b]).await;
    drop(extraction_events);
    let wire = wire_memory_edges(&mut svc, TARGET).await;
    assert!(
        wire.contains(&followed) && (wire.contains(&ab) || wire.contains(&ba)),
        "{wire:?}"
    );
    let target_ids: Vec<[u8; 16]> = target_memories.iter().copied().map(memory_bytes).collect();
    assert!(
        wire.iter()
            .all(|(from, _, to)| target_ids.contains(from) && target_ids.contains(to)),
        "{wire:?}"
    );
    for space in [SIBLING, NAMESAKE] {
        let page = svc.memory_graph(space).await;
        assert!(
            page.nodes.iter().all(|node| !target_ids.contains(&node.id))
                && page
                    .edges
                    .iter()
                    .all(|edge| !target_ids.contains(&edge.from_id)
                        && !target_ids.contains(&edge.to_id)),
            "{space:?} reads none of the target's memories or links: {page:?}"
        );
    }
    drop(svc);
    server.stop().await;

    let target = brain_metadata::MetadataDb::open(active_records(data_dir.path(), TARGET, None).1)
        .expect("open target records");
    assert_eq!(edges_from(&target, a, EdgeKind::SimilarTo), [b]);
    assert_eq!(edges_from(&target, b, EdgeKind::SimilarTo), [a]);
    assert_eq!(edges_from(&target, a, EdgeKind::FollowedBy), [b]);
    assert_eq!(
        all_memory_edges(&target, &target_memories),
        {
            let mut expected = vec![
                (a, EdgeKind::FollowedBy as u8, b),
                (a, EdgeKind::SimilarTo as u8, b),
                (b, EdgeKind::SimilarTo as u8, a),
                (b, EdgeKind::FollowedBy as u8, c),
                // The second invoice note continues the first one's thread.
                (a, EdgeKind::ContinuedBy as u8, b),
            ];
            expected.sort_unstable();
            expected
        },
        "C only follows B, B continues A's thread, and D is linked to nothing"
    );
    assert_eq!(link_queue_len(&target), 0);
    for (space, memory) in [(SIBLING, e), (NAMESAKE, f)] {
        let records =
            brain_metadata::MetadataDb::open(active_records(data_dir.path(), space, None).1)
                .expect("open records");
        assert!(
            all_memory_edges(&records, &[memory]).is_empty(),
            "{space:?} holds no link"
        );
        assert_eq!(link_queue_len(&records), 0, "{space:?} settled its memory");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_disabled_link_stage_settles_empty() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server =
        start_with_real_keystore_from_config(data_dir.path(), keyword_dispatcher(), |cfg| {
            cfg.workers.auto_edge.enabled = false;
        })
        .await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    svc.create_space(TARGET, SUBJECT).await;
    let mut events = Subscription::open(&server, TARGET).await;
    let a = svc.encode(TARGET, SUBJECT, INVOICE).await.memory_id;
    let b = svc.encode(TARGET, SUBJECT, INVOICE_AGAIN).await.memory_id;

    let seen = events.link_events(&[a, b]).await;
    for memory in [a, b] {
        let auto = only_event(&seen, memory, LifecycleStage::AutoEdges);
        assert!(
            auto.skipped && auto.count == 0,
            "a disabled stage is skipped without writing edges: {auto:?}"
        );
    }
    assert_eq!(
        only_event(&seen, a, LifecycleStage::TemporalEdges).count,
        0,
        "A has no predecessor"
    );
    assert_eq!(
        only_event(&seen, b, LifecycleStage::TemporalEdges).count,
        1,
        "the enabled stage still links"
    );
    drop(svc);
    server.stop().await;

    let target = brain_metadata::MetadataDb::open(active_records(data_dir.path(), TARGET, None).1)
        .expect("open target records");
    assert!(edges_from(&target, a, EdgeKind::SimilarTo).is_empty());
    assert!(edges_from(&target, b, EdgeKind::SimilarTo).is_empty());
    assert_eq!(edges_from(&target, a, EdgeKind::FollowedBy), [b]);
    assert_eq!(link_queue_len(&target), 0);
}

fn dev_toml() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("config")
        .join("dev.toml")
}

fn load_with_top_k(top_k: &str) -> Result<config::Config, config::ConfigError> {
    let env = HashMap::from([
        ("BRAIN__ADMIN__TOKEN".to_owned(), "fixture-token".to_owned()),
        (
            "BRAIN__WORKERS__AUTO_EDGE__TOP_K".to_owned(),
            top_k.to_owned(),
        ),
    ]);
    config::Config::load_with_env(dev_toml(), &env).map(|(cfg, _)| cfg)
}

#[test]
fn boot_refuses_an_auto_edge_top_k_above_the_link_cap() {
    let cap = brain_metadata::MAX_SIMILAR_PER_SOURCE;
    let accepted = load_with_top_k(&cap.to_string()).expect("the cap itself loads");
    assert_eq!(
        accepted
            .workers
            .space_link_policy()
            .expect("a policy")
            .auto()
            .map(|auto| auto.top_k()),
        Some(cap)
    );

    let refused = load_with_top_k(&(cap + 1).to_string())
        .expect_err("a top_k past the cap is refused at load")
        .to_string();
    assert!(refused.contains("workers.auto_edge"), "{refused}");

    let mut cfg = config::Config::for_tests();
    cfg.workers.auto_edge.top_k = cap + 1;
    let deps = brain_server::shard::ShardDeps::new(
        support_harness::stub_dispatcher(),
        Arc::new(brain_embed::CueCache::disabled()),
        None,
        None,
        None,
        brain_server::shard::ShardClassifier::default(),
    );
    let refused = match brain_server::shard::ShardSpawnConfig::from_config(&cfg, deps) {
        Ok(_) => panic!("a shard is never spawned with a top_k past the cap"),
        Err(error) => error.to_string(),
    };
    assert!(refused.contains("workers.auto_edge"), "{refused}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn derived_writes_sharing_one_background_seat_lose_no_work() {
    const MEMORIES: usize = 24;
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let provider = support_compose::composer().await;
    let server = support_compose::start(
        data_dir.path(),
        NAMESPACE,
        &provider,
        keyword_dispatcher(),
        |spawn| spawn,
    )
    .await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    svc.create_space(TARGET, SUBJECT).await;
    declare_extraction(&server, TARGET).await;
    let mut events = Subscription::open(&server, TARGET).await;

    // Each memory queues a link, an extraction that names a person, and so
    // an entity vector: three kinds of background write on one space's
    // single background seat.
    let mut memories = Vec::with_capacity(MEMORIES);
    for n in 0..MEMORIES {
        let initial = char::from(b'A' + n as u8);
        let text = format!(
            "{initial}. Contender reviewed the invoice on 2024-05-{:02}.",
            n + 1
        );
        memories.push(svc.encode(TARGET, SUBJECT, &text).await.memory_id);
    }
    let seen = events.link_events(&memories).await;
    assert_eq!(seen.len(), 2 * memories.len(), "{seen:?}");
    for memory in &memories {
        only_event(&seen, *memory, LifecycleStage::AutoEdges);
        only_event(&seen, *memory, LifecycleStage::TemporalEdges);
    }

    let records = active_records(data_dir.path(), TARGET, Some(scratch.path())).1;
    let started = Instant::now();
    loop {
        server.checkpoint().await;
        let drained = open_copy(&records, scratch.path()).is_some_and(|copy| {
            link_queue_len(&copy) == 0
                && embed_queue_len(&copy) == 0
                && extraction_queue_len(&copy) == 0
        });
        if drained {
            break;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the space's derived queues never drained"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    drop(svc);
    server.stop().await;

    let target = brain_metadata::MetadataDb::open(&records).expect("open target records");
    assert_eq!(link_queue_len(&target), 0);
    assert_eq!(embed_queue_len(&target), 0);
    assert!(
        support_derived::entity_vectors(&target) >= MEMORIES as u64,
        "every named person holds a vector"
    );
}
