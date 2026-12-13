#![cfg(target_os = "linux")]

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_protocol::envelope::request::{TxnBeginRequest, TxnCommitRequest};
use brain_protocol::{EncodeRequest, RequestBody, ResponseBody, WaitMode};
use brain_server::config;

mod support_304;
mod support_derived;
mod support_exchange;
mod support_harness;

use support_304::{Provider, INPUT_TOKENS, OUTPUT_TOKENS, QUESTION, TURN};
use support_derived::{Client, Space, Subscription, POLL_DEADLINE, POLL_INTERVAL};
use support_harness::{KeywordDispatcher, ProviderKey};

const SPACE: Space = Space::new("tenant_measure_304", "recall");
const SUBJECT: &str = "reader";
const ROWS: usize = 10_000;
const SAMPLES: usize = 1_000;
const CUES: [&str; 3] = ["quasar", QUESTION, "related"];

async fn seed(client: &mut Client) {
    for start in (1..ROWS).step_by(50) {
        let txn_id = *uuid::Uuid::now_v7().as_bytes();
        let (_, began) = client
            .call(RequestBody::TxnBegin(TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        assert!(matches!(began, ResponseBody::TxnBegin(_)), "{began:?}");
        let end = (start + 50).min(ROWS);
        for index in start..end {
            let term = if index % 101 == 1 {
                "quasar"
            } else {
                "catalogue"
            };
            let (_, encoded) = client
                .call(RequestBody::Encode(EncodeRequest {
                    speaker: None,
                    text: format!("{term} record {index}"),
                    session_id: 0,
                    txn_id: Some(txn_id),
                    occurred_at_unix_nanos: None,
                    act_as: SPACE.act_as(SUBJECT),
                    wait: WaitMode::Ack,
                    allow_duplicates: false,
                }))
                .await;
            assert!(matches!(encoded, ResponseBody::Encode(_)), "{encoded:?}");
        }
        let (_, committed) = client
            .call(RequestBody::TxnCommit(TxnCommitRequest { txn_id }))
            .await;
        let ResponseBody::TxnCommit(committed) = committed else {
            panic!("benchmark TXN_COMMIT failed: {committed:?}");
        };
        assert_eq!(committed.operations_applied as usize, end - start);
    }
}

async fn measure(graph_and_documents: bool) -> (Duration, usize) {
    let data = tempfile::tempdir().expect("isolated benchmark corpus");
    let provider = Provider::start(false, graph_and_documents).await;
    let embedder = KeywordDispatcher::new(&[("cobalt", 1), ("affiliation", 2)], [0x34; 16]);
    let machine = brain_core::bounds::active();
    let defaults = config::Config::for_tests();
    let deployment =
        config::StatementVectorDeployment::resolve(&defaults.statement_vectors, machine);
    let server = support_harness::start_with_configured_provider(
        data.path(),
        embedder.clone(),
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-304",
        },
        |spawn| {
            let max_resident = brain_core::bounds::space_registry_bounds(
                machine,
                brain_server::shard::requests_in_flight_for(&spawn),
            )
            .max_resident();
            spawn.with_statement_vector_deployment(
                &deployment,
                vec![Arc::new(
                    brain_metadata::statement::SubjectPostingsMaintainer,
                )],
                Vec::new(),
                defaults.hnsw.pending_capacity.get(),
                max_resident,
            )
        },
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let source = client.encode(SPACE, SUBJECT, TURN).await.memory_id;
    events.wait_for_extraction(&[source]).await;
    assert_eq!(provider.completions(), 1);
    assert_eq!(provider.calls(), 1);
    let scratch = tempfile::tempdir().expect("fixture store copies");
    for work in [
        brain_metadata::SpaceWork::EntityVectors,
        brain_metadata::SpaceWork::StatementVectors,
    ] {
        support_derived::wait_hint_cleared(
            data.path(),
            SPACE.namespace,
            SPACE.id(),
            work,
            scratch.path(),
        )
        .await;
    }
    assert_eq!(
        embedder
            .embedded()
            .iter()
            .filter(|text| *text == QUESTION)
            .count(),
        usize::from(graph_and_documents)
    );
    let write_embedding_calls = embedder.calls_matching(|_| true);
    println!("graph={graph_and_documents} completions=1 embeddings={write_embedding_calls} input_tokens={INPUT_TOKENS} output_tokens={OUTPUT_TOKENS}");
    server.stop().await;

    embedder.fail_texts(&CUES);
    let server = support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
        data.path(),
        embedder,
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    seed(&mut client).await;
    println!("graph={graph_and_documents} encoded {ROWS} turns");
    let requests = CUES.map(|cue| brain_protocol::RecallRequest {
        include_graph: graph_and_documents,
        act_as: SPACE.act_as(SUBJECT),
        ..support_exchange::request(cue, 10)
    });
    let seed = tokio::time::timeout(POLL_DEADLINE, async {
        let request = brain_protocol::RecallRequest {
            include_graph: false,
            ..requests[0].clone()
        };
        loop {
            let hits = support_exchange::recall(&mut client, request.clone()).await;
            if hits.len() == 10 {
                return hits[0].memory_id;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("benchmark index serves ten hits");
    let (_, linked) = client
        .call(RequestBody::Link(brain_protocol::LinkRequest {
            source: seed,
            target: source,
            kind: brain_protocol::EdgeKindWire::Supports,
            weight: 1.0,
            txn_id: None,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert!(matches!(linked, ResponseBody::Link(_)), "{linked:?}");

    for (request, family) in requests[1..].iter().zip(["question:", "relationship:"]) {
        let (_, response) = client
            .call(RequestBody::Recall(brain_protocol::RecallRequest {
                trace: true,
                ..request.clone()
            }))
            .await;
        let ResponseBody::Recall(answer) = response else {
            panic!("benchmark RECALL failed: {response:?}");
        };
        let trace = answer.trace.expect("benchmark preflight trace");
        assert_eq!(
            trace.diagnostics.scorer_promotions.iter().any(|entry| {
                entry.scorer.starts_with(family) && entry.memory_ids.contains(&source)
            }),
            graph_and_documents,
            "benchmark corpus evidence for {family}"
        );
    }
    for _ in 0..50 {
        for request in &requests {
            std::hint::black_box(support_exchange::recall(&mut client, request.clone()).await);
        }
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for index in 0..SAMPLES {
        let request = requests[index % requests.len()].clone();
        let started = Instant::now();
        std::hint::black_box(support_exchange::recall(&mut client, request).await);
        samples.push(started.elapsed());
    }
    samples.sort_unstable();
    server.stop().await;
    (samples[SAMPLES * 99 / 100 - 1], write_embedding_calls)
}

#[ignore = "warm release measurement over two 10k corpora"]
#[tokio::test]
async fn warm_10k_p99_and_write_tokens() {
    support_harness::install_multi_namespace_bounds();
    let (before, before_embedding) = measure(false).await;
    let (after, after_embedding) = measure(true).await;
    println!(
        "10k p99 before={before:?} after={after:?}; per-turn fixture accounting: \
         completions before=1 after=1, embeddings before={before_embedding} after={after_embedding}, \
         input_tokens={INPUT_TOKENS} output_tokens={OUTPUT_TOKENS}"
    );
    assert!(after.saturating_sub(before) <= Duration::from_millis(1));
}
