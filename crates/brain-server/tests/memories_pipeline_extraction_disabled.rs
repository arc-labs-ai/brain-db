#![cfg(target_os = "linux")]

mod support_derived;
mod support_harness;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brain_http::{body::full, router::Router, server::HttpServer};
use brain_protocol::{
    ExtractionMode, Known, MemoryGetRequest, MemoryPipelineStageStateWire as State,
    MemoryPipelineStageWire as Stage, RequestBody, ResponseBody, SpaceCreateRequest,
};
use brain_server::{
    config,
    shard::{keys, ShardClassifier, ShardDeps, ShardSpawnConfig},
};
use http::{Response, StatusCode};
use http_body_util::BodyExt;
use support_derived::{Client, Space};
use support_harness::{ProviderKey, Server};
use tracing::Instrument;

const DISABLED: Space = Space::new("tenant_extraction_mode", "disabled");
const ENABLED: Space = Space::new(DISABLED.namespace, "enabled");
const SUBJECT: &str = "archivist";
const ENABLED_TEXTS: [&str; 2] = [
    "The cedar archive opens every Monday.",
    "The maple library closes at noon.",
];

async fn start_engine(data: &Path, base_url: &str) -> Server {
    // The fixture provider listens on plain HTTP at the loopback, which only
    // the development egress policy reaches.
    brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
    let dispatcher = support_harness::stub_dispatcher();
    support_harness::start_with_configured_provider(
        data,
        dispatcher.clone(),
        ProviderKey {
            namespace: DISABLED.namespace,
            provider: "openai",
            base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-extraction-mode",
        },
        |_| {
            let mut config = config::Config::for_tests();
            config.storage.data_dir = data.to_path_buf();
            config.rerank.enabled = false;
            config.workers.extractor.interval_ms = 50;

            let keystore = config::KeystoreConfig {
                dir: Some(data.join("keystore")),
                replica_dir: Some(data.join("destruction-log")),
                signing_seed: None,
            };
            let custody = Arc::new(keys::open(&keystore, data, None).expect("open test keystore"));
            let ring = Arc::new(brain_crypto::load_or_create(data).expect("load test sealing key"));
            let credentials =
                Arc::new(brain_server::shard::credential_resolver::ShardCredentials::new(ring));
            let deps = ShardDeps::new(
                dispatcher.clone(),
                Arc::new(brain_embed::CueCache::disabled()),
                None,
                Some(credentials),
                Some(custody.clone()),
                ShardClassifier::default(),
            );
            ShardSpawnConfig::from_config(&config, deps)
                .expect("resolve test shard config")
                .with_generation_custody(Some(custody))
        },
    )
    .await
}

async fn assert_settled(client: &mut Client, space: Space, ids: &[u128], expected: State) {
    tokio::time::timeout(Duration::from_secs(30), async {
        for &memory_id in ids {
            loop {
                let (_, response) = client
                    .call(RequestBody::MemoryGet(MemoryGetRequest {
                        memory_id,
                        act_as: space.act_as(SUBJECT),
                    }))
                    .await;
                let ResponseBody::MemoryGet(detail) = response else {
                    panic!("MEMORY_GET for {memory_id} failed: {response:?}");
                };
                assert_eq!(detail.memory.memory_id, memory_id);
                if let Known::Exact { value } = detail.pipeline {
                    let extraction = value
                        .stages
                        .iter()
                        .find(|record| record.stage == Stage::Extraction)
                        .expect("extraction stage");
                    match extraction.state {
                        State::Completed | State::Skipped => {
                            assert_eq!(extraction.state, expected, "memory {memory_id}");
                        }
                        State::Failed { .. } => {
                            panic!("extraction failed for {memory_id}: {value:?}")
                        }
                        _ => {}
                    }
                    if value.settled {
                        assert_eq!(extraction.state, expected, "memory {memory_id}");
                        if expected == State::Skipped {
                            assert_eq!(value.stages.len(), 8, "memory {memory_id}");
                            for (stage, skipped) in [
                                (Stage::Embedding, false),
                                (Stage::EntityResolution, true),
                                (Stage::StatementIndexing, true),
                                (Stage::LexicalPublication, true),
                                (Stage::StatementVectors, true),
                                (Stage::AutoEdges, false),
                                (Stage::TemporalEdges, false),
                            ] {
                                let state = &value
                                    .stages
                                    .iter()
                                    .find(|record| record.stage == stage)
                                    .unwrap_or_else(|| {
                                        panic!("memory {memory_id} missing {stage:?}")
                                    })
                                    .state;
                                assert!(
                                    *state == State::Skipped
                                        || (!skipped && *state == State::Completed),
                                    "memory {memory_id} stage {stage:?} has state {state:?}"
                                );
                            }
                        }
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{space:?} writes did not settle with extraction {expected:?}"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_pipeline_extraction_disabled_shows_skipped() {
    let calls = Arc::new(Mutex::new([0; ENABLED_TEXTS.len() + 1]));
    let provider_calls = calls.clone();
    let router =
        Router::<hyper::body::Incoming>::new().post("/v1/chat/completions", move |request| {
            let calls = provider_calls.clone();
            async move {
                let body = request
                    .into_body()
                    .collect()
                    .await
                    .expect("provider request")
                    .to_bytes();
                let body = std::str::from_utf8(&body).expect("provider request is UTF-8");
                let index = ENABLED_TEXTS
                    .iter()
                    .position(|text| body.contains(text))
                    .unwrap_or(ENABLED_TEXTS.len());
                calls.lock().expect("provider call counts")[index] += 1;

                // A compose answer that finds no fact.
                let content = serde_json::json!({ "assertions": [] });
                let response = serde_json::json!({
                    "model": "fixture-chat",
                    "choices": [{
                        "message": {"role": "assistant", "content": content.to_string()},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 12}
                });
                // Each answer closes its connection, so shutting the provider down
                // waits on no idle keep-alive connection.
                Ok(Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/json")
                    .header("connection", "close")
                    .body(full(response.to_string()))
                    .expect("build provider response"))
            }
        });
    let provider = HttpServer::bind("127.0.0.1:0".parse().expect("loopback address"))
        .router(router)
        .listen()
        .await
        .expect("bind counting provider");
    let base_url = format!(
        "http://{}/v1",
        provider.local_addr().expect("provider address")
    );
    let (shutdown, run) = provider.into_runner();
    let provider_task = tokio::spawn(run.in_current_span());

    let data = tempfile::tempdir().expect("isolated memory storage");
    let server = start_engine(data.path(), &base_url).await;
    let mut client = Client::connect(&server, &[DISABLED.namespace]).await;
    let (_, response) = client
        .call(RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: DISABLED.act_as(SUBJECT),
            extraction: ExtractionMode::Disabled,
        }))
        .await;
    let ResponseBody::SpaceCreate(created) = response else {
        panic!("SPACE_CREATE for disabled space failed: {response:?}");
    };
    assert!(created.created);
    client.create_space(ENABLED, SUBJECT).await;

    let mut disabled_ids = Vec::with_capacity(10);
    for n in 0..10 {
        let id = client
            .encode(DISABLED, SUBJECT, &format!("Disabled archive entry {n}."))
            .await
            .memory_id;
        assert!(!disabled_ids.contains(&id), "duplicate memory id {id}");
        disabled_ids.push(id);
    }
    let mut enabled_ids = Vec::with_capacity(ENABLED_TEXTS.len());
    for text in ENABLED_TEXTS {
        enabled_ids.push(client.encode(ENABLED, SUBJECT, text).await.memory_id);
    }

    assert_settled(&mut client, DISABLED, &disabled_ids, State::Skipped).await;
    assert_settled(&mut client, ENABLED, &enabled_ids, State::Completed).await;
    drop(client);
    server.stop().await;
    assert_eq!(*calls.lock().expect("provider call counts"), [1, 1, 0]);

    let server = start_engine(data.path(), &base_url).await;
    let mut client = Client::connect(&server, &[DISABLED.namespace]).await;
    assert_settled(&mut client, DISABLED, &disabled_ids, State::Skipped).await;
    // Give the reopened worker several polling intervals to dispatch any pending extraction.
    tokio::time::sleep(Duration::from_millis(500)).await;
    drop(client);
    server.stop().await;

    shutdown.shutdown();
    provider_task
        .await
        .expect("provider task")
        .expect("provider shutdown");
    assert_eq!(*calls.lock().expect("provider call counts"), [1, 1, 0]);
}
