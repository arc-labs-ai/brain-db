#![cfg(target_os = "linux")]

use brain_protocol::ops::memory::RecallResponseFrame;
use brain_protocol::{EdgeKindWire, LinkRequest, RecallRequest, RequestBody, ResponseBody};

use brain_server::config;

mod support_304;

mod support_derived;
mod support_exchange;
mod support_harness;

use support_derived::{Client, Space, POLL_DEADLINE, POLL_INTERVAL};
use support_harness::{KeywordDispatcher, Server};

const SPACE: Space = Space::new("tenant_recall_304", "evidence");
const SIBLING: Space = Space::new("tenant_recall_304", "sibling");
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
async fn graph_304_promotes_direct_candidate_and_scores_graph_only_peers() {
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
async fn graph_304_counts_deterministic_truncation() {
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
async fn trace_304_is_opt_in_and_scoped_to_the_requested_space() {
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

#[tokio::test]
async fn recall_304_makes_no_model_calls() {
    let data = tempfile::tempdir().expect("isolated storage");
    let provider = support_304::Provider::start(false, false).await;
    let (server, mut client, embed) = boot_provider(data.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = support_derived::Subscription::open(&server, SPACE).await;
    let memory = client
        .encode(
            SPACE,
            SUBJECT,
            "The observatory visit was scheduled for the afternoon.",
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

const CLAIM_CUE: &str = "cobalt";
const RELATION_CUE: &str = "related";
const EVIDENCE_QUERIES: [(&str, &str); 3] = [
    ("claim:", CLAIM_CUE),
    ("question:", support_304::QUESTION),
    ("relationship:", RELATION_CUE),
];

async fn boot_provider(
    path: &std::path::Path,
    provider: &support_304::Provider,
) -> (Server, Client, std::sync::Arc<KeywordDispatcher>) {
    support_harness::install_multi_namespace_bounds();
    let embed = KeywordDispatcher::new(&[("nebula", 0), ("observatory", 0)], [0x34; 16]);
    embed.fail_texts(&[CUE, CLAIM_CUE, RELATION_CUE, support_304::QUESTION]);
    let server = support_harness::start_with_real_keystore_and_provider(
        path,
        embed.clone(),
        support_harness::ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-304",
        },
    )
    .await;
    let client = Client::connect(&server, &[SPACE.namespace]).await;
    (server, client, embed)
}

async fn write_organized(server: &Server, client: &mut Client) -> u128 {
    let mut events = support_derived::Subscription::open(server, SPACE).await;
    let id = client
        .encode(SPACE, SUBJECT, support_304::TURN)
        .await
        .memory_id;
    events.wait_for_extraction(&[id]).await;
    id
}

fn evidence_request(cue: &str) -> RecallRequest {
    RecallRequest {
        cue_text: cue.into(),
        ..request(SPACE, 10, false)
    }
}

fn votes(answer: &RecallResponseFrame, family: &str, source: u128) -> bool {
    answer
        .trace
        .as_ref()
        .expect("requested trace")
        .diagnostics
        .scorer_promotions
        .iter()
        .any(|scorer| scorer.scorer.starts_with(family) && scorer.memory_ids.contains(&source))
}

async fn expect_votes(client: &mut Client, source: u128) {
    for (family, cue) in EVIDENCE_QUERIES {
        let started = std::time::Instant::now();
        loop {
            let answer = recall(client, evidence_request(cue)).await;
            if votes(&answer, family, source) {
                let hit = support_exchange::hit(&answer.memories, source);
                assert!(hit
                    .contributing_retrievers
                    .contains(&brain_protocol::RetrieverNameWire::Statement));
                break;
            }
            assert!(
                started.elapsed() < POLL_DEADLINE,
                "{family} failed to vote for source {source}: {answer:?}"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }
}

async fn family_ids(client: &mut Client) -> [[u8; 16]; 2] {
    let mut ids = [[0; 16]; 2];
    for (at, entity_type_id) in [6, 2].into_iter().enumerate() {
        let (_, response) = client
            .call(RequestBody::EntityList(brain_protocol::EntityListRequest {
                entity_type_id,
                name_prefix: "family".into(),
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
        assert_eq!(frame.items.len(), 1, "type {entity_type_id}: {frame:?}");
        ids[at] = frame.items[0].entity.entity_id;
    }
    assert_eq!(ids[0], ids[1], "one identity under both types");
    ids
}

#[derive(Debug, PartialEq, Eq)]
struct SourceDocument {
    id: brain_core::StatementId,
    predicate: u32,
    object: Vec<u8>,
}

fn source_documents(path: &std::path::Path, id: u128) -> Vec<SourceDocument> {
    use brain_metadata::space_stats::OpenStatementRows;
    use redb::ReadableTable;
    let (_, records) = support_derived::active_records(path, SPACE, None);
    let db = brain_metadata::MetadataDb::open(records).expect("open stopped generation");
    let txn = db.read_txn().expect("begin generation read");
    let memory = brain_core::MemoryId::from_raw(id);
    let scope = brain_metadata::RowScope::from_bytes(memory.namespace().raw(), SPACE.id());
    let ids = brain_metadata::read_space_search_documents(&txn, scope, memory)
        .expect("read source-linked documents");
    let rows = txn.open_statement_rows().expect("open statement rows");
    ids.into_iter()
        .map(|id| {
            let row = rows
                .get(id.to_bytes())
                .expect("read document row")
                .expect("source document exists")
                .value();
            assert_eq!(row.subject_entity_bytes, memory.to_be_bytes());
            assert_eq!(row.evidence_inline.len(), 1);
            assert_eq!(row.evidence_inline[0].memory_id_bytes, memory.to_be_bytes());
            SourceDocument {
                id,
                predicate: row.predicate_id,
                object: row.object_blob,
            }
        })
        .collect()
}

#[derive(Debug)]
struct FixtureLexicalDirs {
    memory: std::path::PathBuf,
    statements: std::path::PathBuf,
}

impl brain_index::LexicalDirs for FixtureLexicalDirs {
    fn dir(
        &self,
        _: brain_index::SpaceAddress,
        scope: brain_index::LexicalScope,
    ) -> Result<std::path::PathBuf, brain_index::LexicalOpenError> {
        Ok(match scope {
            brain_index::LexicalScope::MemoryText => self.memory.clone(),
            brain_index::LexicalScope::StatementText => self.statements.clone(),
        })
    }
}

fn indexed_documents(
    path: &std::path::Path,
    scratch: Option<&std::path::Path>,
    source: u128,
) -> [usize; 2] {
    use brain_index::{
        LexicalIndexes, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
        TantivyLexicalRetriever, WriterPermits,
    };
    use std::sync::Arc;

    let memory = brain_core::MemoryId::from_raw(source);
    let space = brain_core::SpaceId::from(SPACE.id());
    let paths = support_derived::namespace_paths(path, SPACE.namespace, scratch).space(space);
    let dirs = FixtureLexicalDirs {
        memory: paths.memory_text_tantivy(),
        statements: paths.statements_tantivy(),
    };
    let indexes = Arc::new(LexicalIndexes::new(
        Arc::new(dirs),
        1,
        WriterPermits::new(1),
    ));
    let reader = TantivyLexicalRetriever::new(indexes);
    [support_304::QUESTION, RELATION_CUE].map(|cue| {
        reader
            .retrieve(
                memory.namespace(),
                &[space],
                &LexicalQuery {
                    terms: brain_index::tantivy_shard::tokenizer::lexical_query_terms(cue),
                    ..Default::default()
                },
                LexicalScope::StatementText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("search statement documents directly")
            .len()
    })
}

#[tokio::test]
async fn forget_304_excludes_all_derived_evidence() {
    let data = tempfile::tempdir().expect("isolated storage");
    let provider = support_304::Provider::start(false, true).await;
    let (server, mut client, embed) = boot_provider(data.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    let source = write_organized(&server, &mut client).await;
    assert_eq!(
        provider.completions(),
        1,
        "the organized turn reached the provider"
    );
    expect_votes(&mut client, source).await;
    println!(
        "extraction completions=1, embedding calls carrying the turn={}",
        embed.calls_matching(|text| text == support_304::TURN)
    );

    let seed = client
        .encode(SPACE, SUBJECT, "quasar catalogue")
        .await
        .memory_id;
    link(&mut client, seed, source).await;
    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, request(SPACE, 10, true)).await;
            if answer
                .trace
                .as_ref()
                .expect("requested trace")
                .assembly
                .graph_only
                .contains(&source)
            {
                assert!(ids(&answer).contains(&source));
                return;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("graph-only source is served");

    let scratch = tempfile::tempdir().expect("fixture store copies");
    assert_eq!(
        indexed_documents(data.path(), Some(scratch.path()), source),
        [1, 1]
    );
    client.forget(SPACE, SUBJECT, source).await;
    for (family, cue) in EVIDENCE_QUERIES {
        let answer = recall(&mut client, evidence_request(cue)).await;
        assert!(
            !votes(&answer, family, source),
            "{family} still votes after FORGET"
        );
        assert!(
            !ids(&answer).contains(&source),
            "{family} served a forgotten memory"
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
    server.stop().await;
    assert_eq!(
        indexed_documents(data.path(), None, source),
        [0, 0],
        "question and relationship documents must leave Tantivy"
    );
}

#[tokio::test]
async fn replay_304_rebuilds_identical_derived_evidence() {
    let data = tempfile::tempdir().expect("isolated storage");
    let provider = support_304::Provider::start(false, true).await;
    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    server.stop().await;

    let (_, records) = support_derived::active_records(data.path(), SPACE, None);
    let checkpoint = data.path().join("before-derivation.redb");
    std::fs::copy(&records, &checkpoint).expect("snapshot empty generation");

    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    let source = write_organized(&server, &mut client).await;
    expect_votes(&mut client, source).await;
    let identities = family_ids(&mut client).await;
    server.stop().await;
    let documents = source_documents(data.path(), source);
    assert_eq!(documents.len(), 2);

    std::fs::copy(&checkpoint, &records).expect("restore empty generation before replay");
    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    assert_eq!(family_ids(&mut client).await, identities);
    expect_votes(&mut client, source).await;
    assert_eq!(provider.completions(), 1, "replay must not extract again");
    server.stop().await;
    assert_eq!(source_documents(data.path(), source), documents);
}

#[tokio::test]
async fn malformed_304_candidate_leaves_the_encoded_turn_recallable() {
    let data = tempfile::tempdir().expect("isolated storage");
    let provider = support_304::Provider::start(true, true).await;
    let (server, mut client, _) = boot_provider(data.path(), &provider).await;
    client.create_space(SPACE, SUBJECT).await;
    let source = write_organized(&server, &mut client).await;
    assert_eq!(provider.completions(), 1);

    tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let answer = recall(&mut client, evidence_request(CLAIM_CUE)).await;
            if let Some(hit) = answer.memories.iter().find(|hit| hit.memory_id == source) {
                assert_eq!(hit.text, support_304::TURN);
                assert!(!votes(&answer, "claim:", source));
                assert!(hit.matched_statements.is_empty());
                return;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("the original ENCODE remains recallable");
    server.stop().await;
}
