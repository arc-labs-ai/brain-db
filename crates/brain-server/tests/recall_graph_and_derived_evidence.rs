#![cfg(target_os = "linux")]

use brain_protocol::ops::memory::RecallResponseFrame;
use brain_protocol::{EdgeKindWire, LinkRequest, RecallRequest, RequestBody, ResponseBody};

use brain_server::config;

#[allow(dead_code, unused_imports)]
mod support_extraction_provider;

mod support_compose;
mod support_derived;
mod support_exchange;
mod support_harness;

use support_derived::{Client, Space, POLL_DEADLINE, POLL_INTERVAL};
use support_harness::{KeywordDispatcher, Server};

const SPACE: Space = Space::new("tenant_recall_evidence", "evidence");
const SIBLING: Space = Space::new("tenant_recall_evidence", "sibling");
const SUBJECT: &str = "reader";
const CUE: &str = "quasar";

async fn boot(path: &std::path::Path) -> (Server, Client, std::sync::Arc<KeywordDispatcher>) {
    support_harness::install_multi_namespace_bounds();
    let embed = KeywordDispatcher::new(&[("nebula", 0), ("observatory", 0)], [0x34; 16]);
    embed.fail_texts(&[CUE]);
    let server = support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
        path,
        embed.clone(),
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    (server, client, embed)
}

fn request(space: Space, max_results: u32, graph: bool) -> RecallRequest {
    RecallRequest {
        act_as: space.act_as(SUBJECT),
        include_graph: graph,
        trace: true,
        ..support_exchange::request(CUE, max_results)
    }
}

async fn recall(client: &mut Client, request: RecallRequest) -> RecallResponseFrame {
    let (_, response) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(answer) = response else {
        panic!("RECALL failed: {response:?}");
    };
    assert!(answer.is_final);
    answer
}

fn ids(answer: &RecallResponseFrame) -> Vec<u128> {
    answer.memories.iter().map(|hit| hit.memory_id).collect()
}

async fn direct_corpus(client: &mut Client, size: usize) -> Vec<u128> {
    for n in 0..size {
        client
            .encode(SPACE, SUBJECT, &format!("quasar catalogue record {n}"))
            .await;
    }
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let direct = ids(&recall(client, request(SPACE, size as u32, false)).await);
            if direct.len() == size {
                return direct;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("the lexical index publishes all direct candidates")
}

async fn link(client: &mut Client, source: u128, target: u128) {
    let (_, response) = client
        .call(RequestBody::Link(LinkRequest {
            source,
            target,
            kind: EdgeKindWire::Supports,
            weight: 1.0,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(response, ResponseBody::Link(_)), "{response:?}");
}

#[tokio::test]
async fn graph_recall_promotes_direct_candidates_and_scores_graph_only_peers() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (server, mut client, _) = boot(data.path()).await;
    let strong = client
        .encode(SPACE, SUBJECT, "museum ticket")
        .await
        .memory_id;
    let weak = client
        .encode(SPACE, SUBJECT, "bakery order")
        .await
        .memory_id;
    let direct = direct_corpus(&mut client, 15).await;
    let promoted = direct[10];
    link(&mut client, direct[0], promoted).await;
    link(&mut client, direct[0], strong).await;
    link(&mut client, direct[2], weak).await;

    let baseline = recall(&mut client, request(SPACE, 10, false)).await;
    assert!(!ids(&baseline).contains(&promoted));
    let answer = recall(&mut client, request(SPACE, 10, true)).await;
    assert!(
        ids(&answer).contains(&promoted),
        "rank 11 must enter the top ten"
    );
    let trace = answer.trace.expect("requested trace");
    assert_eq!(trace.diagnostics.graph_seed_ids, direct[..3]);
    let score = |id| {
        trace
            .diagnostics
            .scores
            .iter()
            .find(|score| score.memory_id == id)
            .expect("sampled fused score")
            .before_weight
    };
    assert_eq!(score(strong), score(direct[0]) / 2.0);
    assert_eq!(score(weak), score(direct[2]) / 2.0);
    assert!(trace.assembly.graph_only.contains(&strong));
    assert!(trace.assembly.graph_only.contains(&weak));
    let peer_order = trace.diagnostics.graph_peer_ids;
    let position = |id| {
        peer_order
            .iter()
            .position(|peer| *peer == id)
            .expect("scored graph peer")
    };
    assert!(position(strong) < position(weak));
    assert!(!direct.contains(&strong) && !direct.contains(&weak));

    let repeated = recall(&mut client, request(SPACE, 10, true)).await;
    assert_eq!(
        repeated
            .trace
            .expect("requested trace")
            .diagnostics
            .graph_peer_ids,
        peer_order
    );
    server.stop().await;
}

#[tokio::test]
async fn graph_recall_reports_deterministic_truncation() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (server, mut client, _) = boot(data.path()).await;
    let seed = direct_corpus(&mut client, 1).await[0];
    for n in 0..=brain_planner::query::GRAPH_FANOUT {
        let peer = client
            .encode(SPACE, SUBJECT, &format!("museum catalogue entry {n}"))
            .await
            .memory_id;
        link(&mut client, seed, peer).await;
    }
    let response = recall(&mut client, request(SPACE, 10, true)).await;
    let trace = response.trace.expect("requested trace");
    let graph = trace
        .retrievers
        .iter()
        .find(|lane| lane.name == brain_protocol::RetrieverNameWire::Graph)
        .expect("graph lane");
    assert!(graph.candidate_count as usize <= brain_planner::query::GRAPH_FANOUT);
    let trace = trace.diagnostics;
    assert_eq!(trace.graph_seed_ids, [seed]);
    assert_eq!(
        trace.graph_truncations, 1,
        "one seed has unread incident edges"
    );
    assert!(trace.graph_peer_ids.len() <= 64);
    assert!(trace.scores.len() <= 64);
    assert!(!trace.graph_peer_ids.is_empty());
    let repeated = recall(&mut client, request(SPACE, 10, true)).await;
    let repeated_trace = repeated.trace.expect("requested trace").diagnostics;
    assert_eq!(trace.graph_peer_ids, repeated_trace.graph_peer_ids);
    assert_eq!(trace.graph_truncations, repeated_trace.graph_truncations);
    server.stop().await;
}

#[tokio::test]
async fn recall_trace_is_opt_in_and_scoped_to_the_requested_space() {
    let data = tempfile::tempdir().expect("isolated storage");
    let (server, mut client, _) = boot(data.path()).await;
    client.create_space(SIBLING, SUBJECT).await;
    let sibling = client
        .encode(SIBLING, SUBJECT, "quasar sibling")
        .await
        .memory_id;
    let direct = direct_corpus(&mut client, 5).await;
    let traced = recall(&mut client, request(SPACE, 5, true)).await;
    let diagnostics = &traced.trace.as_ref().expect("requested trace").diagnostics;
    assert_eq!(diagnostics.lexical_terms, [CUE]);
    assert_eq!(diagnostics.graph_seed_ids, direct[..3]);
    assert!(!diagnostics.scores.is_empty());
    assert!(diagnostics
        .scores
        .iter()
        .all(|score| direct.contains(&score.memory_id)));
    assert!(!ids(&traced).contains(&sibling));
    let mut untraced = request(SPACE, 5, true);
    untraced.trace = false;
    let answer = recall(&mut client, untraced).await;
    assert!(answer.trace.is_none());
    assert_eq!(ids(&answer), ids(&traced));
    server.stop().await;
}

/// A turn whose composed fact names two people and the declared predicate.
const TURN: &str = "A. Alder catalogued cobalt with B. Birch at the observatory.";
/// The composed fact's subject.
const SUBJECT_NAME: &str = "A. Alder";
/// A cue the turn's statement answers through its subject's name.
const CLAIM_CUE: &str = "Alder";
/// A cue the turn's statement answers through its object's name.
const OBJECT_CUE: &str = "Birch";
/// A cue the turn's derived search document and passage answer.
const DOCUMENT_CUE: &str = "cobalt";

/// Boot with the extraction fixtures answering through `provider`.
async fn boot_provider(
    path: &std::path::Path,
    provider: &support_extraction_provider::Provider,
) -> (Server, Client, std::sync::Arc<KeywordDispatcher>) {
    support_harness::install_multi_namespace_bounds();
    let embed = KeywordDispatcher::new(&[("nebula", 0), ("observatory", 0)], [0x34; 16]);
    embed.fail_texts(&[CUE, CLAIM_CUE, DOCUMENT_CUE]);
    let server = support_compose::start(path, SPACE.namespace, provider, embed.clone(), |spawn| {
        spawn
    })
    .await;
    let token = server.mint_with_may_act(
        "svc",
        SPACE.id(),
        brain_metadata::api_keys::bits::ACT_AS | support_compose::GRANT,
        vec![SPACE.namespace.into()],
    );
    let client = Client::connect_with_token(&server, &token).await;
    (server, client, embed)
}

/// Create the space and declare the extraction schema, whose predicate makes
/// each composed fact a statement.
async fn create_extracting_space(client: &mut Client) {
    client.create_space(SPACE, SUBJECT).await;
    let (_, declared) = client
        .call(support_compose::declare(
            SPACE.namespace,
            SPACE.act_as(SUBJECT),
        ))
        .await;
    support_compose::assert_declared(&declared);
}

async fn write_organized(server: &Server, client: &mut Client) -> u128 {
    let mut events = support_derived::Subscription::open(server, SPACE).await;
    let id = client.encode(SPACE, SUBJECT, TURN).await.memory_id;
    events.wait_for_extraction(&[id]).await;
    id
}

fn evidence_request(cue: &str) -> RecallRequest {
    RecallRequest {
        cue_text: cue.into(),
        ..request(SPACE, 10, false)
    }
}

/// Whether the statement lane surfaced `source` for the answer's cue.
fn statement_sourced(answer: &RecallResponseFrame, source: u128) -> bool {
    answer.memories.iter().any(|hit| {
        hit.memory_id == source
            && hit
                .contributing_retrievers
                .contains(&brain_protocol::RetrieverNameWire::Statement)
    })
}

async fn expect_statement_recall(client: &mut Client, source: u128) {
    let started = std::time::Instant::now();
    loop {
        let answer = recall(client, evidence_request(CLAIM_CUE)).await;
        if statement_sourced(&answer, source) {
            break;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the statement never surfaced source {source}: {answer:?}"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// The space's id for the entity type named `name`.
async fn entity_type_id(client: &mut Client, name: &str) -> u32 {
    let (_, listed) = client
        .call(RequestBody::EntityTypeList(
            brain_protocol::EntityTypeListRequest {
                act_as: SPACE.act_as(SUBJECT),
            },
        ))
        .await;
    let ResponseBody::EntityTypeList(listed) = listed else {
        panic!("ENTITY_TYPE_LIST failed: {listed:?}");
    };
    let qname = format!("{}:{name}", SPACE.namespace);
    listed
        .items
        .iter()
        .find(|item| item.type_qname == qname)
        .unwrap_or_else(|| panic!("{qname} is not declared: {listed:?}"))
        .entity_type_id
}

/// The identity the space holds for [`SUBJECT_NAME`] under its declared
/// `Person` type.
async fn subject_identity(client: &mut Client) -> [u8; 16] {
    let entity_type_id = entity_type_id(client, "Person").await;
    let (_, response) = client
        .call(RequestBody::EntityList(brain_protocol::EntityListRequest {
            entity_type_id,
            name_prefix: SUBJECT_NAME.into(),
            kind: String::new(),
            mention_count_min: 0,
            include_tombstoned: false,
            include_merged: false,
            limit: 10,
            cursor: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::EntityList(frame) = response else {
        panic!("ENTITY_LIST failed: {response:?}");
    };
    assert!(frame.is_final);
    let [item] = frame.items.as_slice() else {
        panic!("one {SUBJECT_NAME} under type {entity_type_id}: {frame:?}");
    };
    item.entity.entity_id
}

/// The ids of the source-linked search documents the stopped generation
/// holds for `id`; each id derives from the assertion it restates.
fn source_documents(path: &std::path::Path, id: u128) -> Vec<brain_core::StatementId> {
    let (_, records) = support_derived::active_records(path, SPACE, None);
    let db = brain_metadata::MetadataDb::open(records).expect("open stopped generation");
    let txn = db.read_txn().expect("begin generation read");
    let memory = brain_core::MemoryId::from_raw(id);
    let scope = brain_metadata::RowScope::from_bytes(memory.namespace().raw(), SPACE.id());
    brain_metadata::read_space_search_documents(&txn, scope, memory)
        .expect("read source-linked documents")
}

#[tokio::test]
async fn recall_uses_published_evidence_without_model_calls() {
    let data = tempfile::tempdir().expect("isolated storage");
    let provider = support_compose::composer().await;
    let (server, mut client, embed) = boot_provider(data.path(), &provider).await;
    create_extracting_space(&mut client).await;
    let mut events = support_derived::Subscription::open(&server, SPACE).await;
    let memory = client
        .encode(
            SPACE,
            SUBJECT,
            "A. Alder scheduled the observatory visit for the afternoon.",
        )
        .await
        .memory_id;
    events.wait_for_extraction(&[memory]).await;
    let calls_before = provider.calls();
    assert!(
        calls_before > 0,
        "the fixture completed a write-side model call"
    );
    let before = embed.calls_matching(|_| true);
    let answer = recall(
        &mut client,
        RecallRequest {
            cue_text: "nebula".into(),
            ..request(SPACE, 1, true)
        },
    )
    .await;
    let hit = support_exchange::hit(&answer.memories, memory);
    assert!(hit
        .contributing_retrievers
        .contains(&brain_protocol::RetrieverNameWire::Semantic));
    assert_eq!(
        embed.calls_matching(|_| true) - before,
        1,
        "only text-cue preparation calls the embedder"
    );
    assert_eq!(
        provider.calls(),
        calls_before,
        "RECALL made no chat completions"
    );
    server.stop().await;
}

#[tokio::test]
async fn forget_excludes_all_derived_evidence_from_recall() {
    let data = tempfile::tempdir().expect("isolated storage");
    let provider = support_compose::composer().await;
    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    create_extracting_space(&mut client).await;
    let source = write_organized(&server, &mut client).await;
    expect_statement_recall(&mut client, source).await;
    let seed = client
        .encode(SPACE, SUBJECT, "quasar catalogue")
        .await
        .memory_id;
    drop(client);
    server.stop().await;
    assert!(
        !source_documents(data.path(), source).is_empty(),
        "the turn derived search documents"
    );

    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    expect_statement_recall(&mut client, source).await;
    let (_, forgotten) = client
        .call(RequestBody::Forget(brain_protocol::ForgetRequest {
            memory_id: source,
            mode: brain_protocol::ForgetMode::Hard,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(
        matches!(forgotten, ResponseBody::Forget(_)),
        "hard FORGET failed: {forgotten:?}"
    );
    for cue in [CLAIM_CUE, OBJECT_CUE, DOCUMENT_CUE] {
        let answer = recall(&mut client, evidence_request(cue)).await;
        assert!(
            !ids(&answer).contains(&source),
            "{cue:?} served a forgotten memory"
        );
    }
    let answer = recall(&mut client, request(SPACE, 10, true)).await;
    assert!(ids(&answer).contains(&seed));
    assert!(!ids(&answer).contains(&source));
    assert!(!answer
        .trace
        .expect("requested trace")
        .diagnostics
        .graph_peer_ids
        .contains(&source));
    drop(client);
    server.stop().await;
    assert!(
        source_documents(data.path(), source).is_empty(),
        "the turn's search documents must be erased"
    );
}

#[tokio::test]
async fn replay_rebuilds_identical_derived_recall_evidence() {
    let data = tempfile::tempdir().expect("isolated storage");
    let provider = support_compose::composer().await;
    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    create_extracting_space(&mut client).await;
    drop(client);
    server.stop().await;

    let (_, records) = support_derived::active_records(data.path(), SPACE, None);
    let checkpoint = data.path().join("before-derivation.redb");
    std::fs::copy(&records, &checkpoint).expect("snapshot empty generation");

    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    let source = write_organized(&server, &mut client).await;
    expect_statement_recall(&mut client, source).await;
    let identity = subject_identity(&mut client).await;
    let completions = provider.completions();
    drop(client);
    server.stop().await;
    let documents = source_documents(data.path(), source);
    assert!(!documents.is_empty(), "the turn derived search documents");

    std::fs::copy(&checkpoint, &records).expect("restore empty generation before replay");
    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    assert_eq!(subject_identity(&mut client).await, identity);
    expect_statement_recall(&mut client, source).await;
    assert_eq!(
        provider.completions(),
        completions,
        "replay must not extract again"
    );
    drop(client);
    server.stop().await;
    assert_eq!(source_documents(data.path(), source), documents);
}

#[tokio::test]
async fn malformed_assertion_candidate_leaves_the_encoded_turn_recallable() {
    let data = tempfile::tempdir().expect("isolated storage");
    // The composed fact cites a participant the turn never names.
    let provider = support_extraction_provider::Provider::scripted(|request| {
        let mut facts = support_compose::facts(TURN, &["A. Alder", "B. Birch"]);
        let fact = facts.first_mut()?;
        fact["roles"][1]["quote"] = serde_json::json!("C. Cedar");
        request
            .to_string()
            .contains(TURN)
            .then(|| serde_json::json!({"assertions": facts}))
    })
    .await;
    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    create_extracting_space(&mut client).await;
    let source = write_organized(&server, &mut client).await;
    assert!(provider.completions() >= 1, "the turn reached the provider");

    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, evidence_request(DOCUMENT_CUE)).await;
            if let Some(hit) = answer.memories.iter().find(|hit| hit.memory_id == source) {
                assert_eq!(hit.text, TURN);
                assert!(hit.matched_statements.is_empty());
                return;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("the original ENCODE remains recallable");
    let answer = recall(&mut client, evidence_request(CLAIM_CUE)).await;
    assert!(
        !statement_sourced(&answer, source),
        "a refused candidate adds no statement: {answer:?}"
    );
    server.stop().await;
}
