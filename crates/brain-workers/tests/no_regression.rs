//! Foreground native ENCODE and RECALL latency while maintenance workers run.

#![cfg(target_os = "linux")]

use std::time::{Duration, Instant};

use brain_server::{
    config,
    shard::{ShardHandle, WorkerAction},
};
use brain_workers::WorkerKind;

#[path = "../../brain-server/tests/support_derived/mod.rs"]
mod support_derived;
#[allow(unexpected_cfgs)]
#[path = "../../brain-server/tests/support_harness/mod.rs"]
mod support_harness;
mod support_native_workload;

use support_derived::{Client, Space};
use support_harness::{KeywordDispatcher, Server};
use support_native_workload::{recall, SUBJECT};

const SPACE: Space = Space::new("latency", "workload");
const WORKERS: [WorkerKind; 11] = [
    WorkerKind::Decay,
    WorkerKind::AccessBoost,
    WorkerKind::HnswMaintenance,
    WorkerKind::IdempotencyCleanup,
    WorkerKind::SlotReclamation,
    WorkerKind::WalRetention,
    WorkerKind::EdgeScrub,
    WorkerKind::CounterReconcile,
    WorkerKind::EmbedderCacheEvict,
    WorkerKind::Snapshot,
    WorkerKind::Checkpoint,
];

async fn fixture(data: &std::path::Path) -> (Server, Client) {
    let dispatcher = KeywordDispatcher::new(&[("workload", 0), ("seed", 1)], [0xCD; 16]);
    let server = support_harness::start_with_real_keystore_with_dispatcher(data, dispatcher).await;
    let shard = &server.handles[0];
    for name in shard.registered_worker_names().await.unwrap() {
        assert!(shard
            .worker_control(name.into(), WorkerAction::Pause)
            .await
            .unwrap());
    }
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    (server, client)
}

async fn measure_latencies(client: &mut Client, n: usize, rid_base: u32) -> Vec<Duration> {
    let mut samples = Vec::with_capacity(n * 2);
    for i in 0..n {
        let text = format!("workload-{}", rid_base + i as u32);
        let start = Instant::now();
        client.encode(SPACE, SUBJECT, &text).await;
        samples.push(start.elapsed());
        let start = Instant::now();
        recall(client, SPACE, &text).await;
        samples.push(start.elapsed());
    }
    samples
}

fn median(samples: &[Duration]) -> Duration {
    let mut sorted = samples.to_vec();
    sorted.sort();
    sorted[sorted.len() / 2]
}

async fn control_maintenance(shard: &ShardHandle, action: WorkerAction) {
    for kind in WORKERS {
        assert!(shard
            .worker_control(kind.name().into(), action)
            .await
            .unwrap());
    }
}

#[tokio::test]
async fn workers_active_do_not_catastrophically_degrade_foreground_latency() {
    let tempdir = tempfile::tempdir().unwrap();
    let (server, mut client) = fixture(tempdir.path()).await;
    for slot in 1..=30u32 {
        client.encode(SPACE, SUBJECT, &format!("seed-{slot}")).await;
    }
    let baseline_median = median(&measure_latencies(&mut client, 100, 10_000).await);

    let shard = &server.handles[0];
    let before = shard.scheduler_snapshot().await.unwrap();
    control_maintenance(shard, WorkerAction::Resume).await;
    tokio::time::sleep(Duration::from_millis(40)).await;
    let workload = measure_latencies(&mut client, 100, 20_000);
    tokio::pin!(workload);
    let mut cadence = tokio::time::interval(Duration::from_millis(20));
    let with_workers = loop {
        tokio::select! {
            samples = &mut workload => break samples,
            _ = cadence.tick() => control_maintenance(shard, WorkerAction::RunNow).await,
        }
    };
    let after = shard.scheduler_snapshot().await.unwrap();
    assert!(
        after.iter().any(|(name, kind, metric)| {
            WORKERS.contains(kind)
                && before.iter().any(|(prior_name, _, prior)| {
                    prior_name == name && metric.cycles_total > prior.cycles_total
                })
        }),
        "expected at least one maintenance worker cycle"
    );

    let with_workers_median = median(&with_workers);
    let max_allowed = (baseline_median * 5).max(Duration::from_millis(5));
    assert!(
        with_workers_median <= max_allowed,
        "regression: baseline median {baseline_median:?}, with workers {with_workers_median:?} (allowed up to {max_allowed:?})",
    );
    server.stop().await;
}

#[tokio::test]
async fn measure_latencies_returns_sample_count() {
    let tempdir = tempfile::tempdir().unwrap();
    let (server, mut client) = fixture(tempdir.path()).await;
    let samples = measure_latencies(&mut client, 5, 1).await;
    assert_eq!(samples.len(), 10, "5 (encode+recall) pairs → 10 samples");
    server.stop().await;
}

#[tokio::test]
async fn baseline_runs_in_reasonable_time() {
    let tempdir = tempfile::tempdir().unwrap();
    let (server, mut client) = fixture(tempdir.path()).await;
    let start = Instant::now();
    measure_latencies(&mut client, 100, 1).await;
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(30),
        "baseline 100-op workload took {elapsed:?}, exceeded 30s sanity bound"
    );
    server.stop().await;
}
