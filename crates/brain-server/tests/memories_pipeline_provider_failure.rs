#![cfg(target_os = "linux")]

mod support_derived;
mod support_harness;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brain_http::{body::full, router::Router, server::HttpServer};
use brain_protocol::ops::memory::MemoryPipelineDetailWire;
use brain_protocol::{
    ExtractionMode, Known, MemoryGetRequest, MemoryPipelineCauseWire as Cause,
    MemoryPipelineStageStateWire as State, MemoryPipelineStageWire as Stage, RequestBody,
    ResponseBody, SpaceCreateRequest,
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

const SPACE: Space = Space::new("tenant_provider_failure", "archive");
const CONTROL: Space = Space::new(SPACE.namespace, "control");
const SUBJECT: &str = "archivist";
const FIXTURE_SIZE: usize = 10;

async fn start_engine(data: &Path, base_url: &str, retries: u32) -> Server {
    // The fixture provider listens on plain HTTP at the loopback, which only
    // the development egress policy reaches.
    brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
    let dispatcher = support_harness::stub_dispatcher();
    support_harness::start_with_configured_provider(
        data,
        dispatcher.clone(),
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-provider-failure",
        },
        |_| {
            let mut config = config::Config::for_tests();
            config.storage.data_dir = data.to_path_buf();
            config.rerank.enabled = false;
            config.workers.extractor.interval_ms = 50;
            config.workers.extractor.max_apply_attempts_per_memory = retries + 1;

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

async fn wait_for_failure(client: &mut Client, memory_id: u128) -> MemoryPipelineDetailWire {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let (_, response) = client
                .call(RequestBody::MemoryGet(MemoryGetRequest {
                    memory_id,
                    act_as: SPACE.act_as(SUBJECT),
                }))
                .await;
            let ResponseBody::MemoryGet(detail) = response else {
                panic!("MEMORY_GET for {memory_id} failed: {response:?}");
            };
            assert_eq!(detail.memory.memory_id, memory_id);
            if let Known::Exact { value } = detail.pipeline {
                match stage_state(&value, Stage::Extraction) {
                    Some(State::Failed { .. }) => return value,
                    Some(State::Completed | State::Skipped) => {
                        panic!("expected failed extraction for {memory_id}: {value:?}");
                    }
                    _ => {}
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("extraction failed state not observed for {memory_id}"))
}

fn stage_state(pipeline: &MemoryPipelineDetailWire, stage: Stage) -> Option<State> {
    pipeline
        .stages
        .iter()
        .find(|record| record.stage == stage)
        .map(|record| record.state)
}

async fn exercise_failure(
    status: StatusCode,
    texts: &'static [&'static str],
    retries: u32,
    expected_calls: usize,
) -> Vec<MemoryPipelineDetailWire> {
    let calls = Arc::new(Mutex::new(vec![0; texts.len() + 1]));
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
                let index = texts
                    .iter()
                    .position(|text| body.contains(text))
                    .unwrap_or(texts.len());
                calls.lock().expect("provider call counts")[index] += 1;
                // Each answer closes its connection, so shutting the provider down
                // waits on no idle keep-alive connection.
                Ok(Response::builder()
                    .status(status)
                    .header("content-type", "application/json")
                    .header("connection", "close")
                    .body(full(
                        r#"{"error":{"message":"fixture extraction failure"}}"#,
                    ))
                    .expect("build provider failure response"))
            }
        });
    let provider = HttpServer::bind("127.0.0.1:0".parse().expect("loopback address"))
        .router(router)
        .listen()
        .await
        .expect("bind failure provider");
    let base_url = format!(
        "http://{}/v1",
        provider.local_addr().expect("provider address")
    );
    let (shutdown, run) = provider.into_runner();
    let provider_task = tokio::spawn(run.in_current_span());

    let data = tempfile::tempdir().expect("isolated memory storage");
    let server = start_engine(data.path(), &base_url, retries).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    // The control space never extracts, so its writes reach no provider.
    let (_, created) = client
        .call(RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: CONTROL.act_as(SUBJECT),
            extraction: ExtractionMode::Disabled,
        }))
        .await;
    let ResponseBody::SpaceCreate(created) = created else {
        panic!("SPACE_CREATE for the control space failed: {created:?}");
    };
    assert!(created.created);

    let mut ids = Vec::with_capacity(texts.len());
    for text in texts {
        let id = client.encode(SPACE, SUBJECT, text).await.memory_id;
        assert!(!ids.contains(&id), "duplicate memory id {id}");
        ids.push(id);
    }
    for n in texts.len()..FIXTURE_SIZE {
        client
            .encode(CONTROL, SUBJECT, &format!("Control archive entry {n}."))
            .await;
    }

    let mut pipelines = Vec::with_capacity(ids.len());
    for id in ids {
        pipelines.push(wait_for_failure(&mut client, id).await);
    }
    drop(client);
    server.stop().await;
    shutdown.shutdown();
    provider_task
        .await
        .expect("provider task")
        .expect("provider shutdown");

    let calls = calls.lock().expect("provider call counts");
    assert_eq!(calls[texts.len()], 0, "unattributed provider calls");
    assert_eq!(
        calls[..texts.len()],
        vec![expected_calls; texts.len()],
        "provider attempts per memory for HTTP {status}",
    );
    pipelines
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_pipeline_permanent_provider_failure_shows_failed() {
    let pipelines = exercise_failure(
        StatusCode::UNAUTHORIZED,
        &[
            "The cedar archive opens every Monday.",
            "The maple library closes at noon.",
            "The oak museum opens on Friday.",
        ],
        1,
        1,
    )
    .await;

    for pipeline in pipelines {
        assert_eq!(
            stage_state(&pipeline, Stage::Extraction),
            Some(State::Failed {
                cause: Cause::PermanentProviderFailure
            }),
            "{pipeline:?}",
        );
        for stage in [
            Stage::EntityResolution,
            Stage::StatementIndexing,
            Stage::LexicalPublication,
            Stage::StatementVectors,
        ] {
            assert_eq!(
                stage_state(&pipeline, stage),
                Some(State::Skipped),
                "{pipeline:?}"
            );
        }
        assert!(!pipeline.settled, "{pipeline:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_pipeline_retry_exhausted_shows_failed() {
    const RETRY_BUDGET: u32 = 1;
    let pipelines = exercise_failure(
        StatusCode::SERVICE_UNAVAILABLE,
        &[
            "The silver observatory opens at dusk.",
            "The copper gallery closes in winter.",
        ],
        RETRY_BUDGET,
        RETRY_BUDGET as usize + 1,
    )
    .await;

    for pipeline in pipelines {
        assert_eq!(
            stage_state(&pipeline, Stage::Extraction),
            Some(State::Failed {
                cause: Cause::RetryExhausted
            }),
            "{pipeline:?}",
        );
    }
}
