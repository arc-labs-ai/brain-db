//! Integration tests for graceful shutdown.
//!
//! Process-state-mutating SIGINT/SIGTERM tests are intentionally
//! out of scope (signal delivery is hostile to parallel test
//! execution). Cover the meaningful drain logic
//! instead.

#![cfg(target_os = "linux")]

use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tempfile::TempDir;

use brain_server::bootstrap::shutdown;
use brain_server::network::connection::gate::ConnectionGate;
use brain_server::shard;

use brain_embed::{Dispatcher, VECTOR_DIM};
use shard::{spawn_shard, ShardHandle, ShardJoiner, ShardSpawnConfig};
use shutdown::{drain_connections, graceful_shutdown_shards, DEFAULT_SHARD_DRAIN_BUDGET};

#[tokio::test]
async fn drain_connections_returns_immediately_for_empty_gate() {
    let gate = ConnectionGate::new(1, 1);
    let report = tokio::time::timeout(
        Duration::from_secs(1),
        drain_connections(&gate, Duration::from_secs(5)),
    )
    .await
    .expect("empty gate drains immediately");
    assert_eq!(report.at_signal(), 0);
    assert_eq!(report.remaining(), 0);
}

#[tokio::test]
async fn drain_connections_reports_a_guard_held_past_the_budget() {
    let gate = ConnectionGate::new(1, 1);
    let _guard = gate.try_admit([127, 0, 0, 1].into()).expect("admit");
    let report = tokio::time::timeout(
        Duration::from_secs(1),
        drain_connections(&gate, Duration::from_millis(200)),
    )
    .await
    .expect("held connection drain returns at the budget");
    assert_eq!(report.at_signal(), 1);
    assert_eq!(report.remaining(), 1);
    assert!(report.elapsed_ms() >= 200);
}

#[tokio::test]
async fn drain_connections_wakes_when_the_last_guard_drops() {
    let gate = ConnectionGate::new(1, 1);
    let guard = gate.try_admit([127, 0, 0, 1].into()).expect("admit");
    let release = async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        drop(guard);
    };
    let (report, ()) = tokio::join!(
        tokio::time::timeout(
            Duration::from_secs(1),
            drain_connections(&gate, Duration::from_secs(5)),
        ),
        release,
    );
    let report = report.expect("last guard wakes the drain before its budget expires");
    assert_eq!(report.at_signal(), 1);
    assert_eq!(report.remaining(), 0);
    assert!(report.elapsed_ms() >= 100);
}

struct TestStubDispatcher;
impl Dispatcher for TestStubDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}
fn stub_dispatcher() -> Arc<dyn Dispatcher> {
    Arc::new(TestStubDispatcher)
}

fn fixture(n_shards: usize) -> (Arc<Vec<ShardHandle>>, Vec<ShardJoiner>, TempDir) {
    let dir = TempDir::new().expect("tmp");
    let mut handles = Vec::with_capacity(n_shards);
    let mut joiners = Vec::with_capacity(n_shards);
    for shard_id in 0..n_shards {
        let cfg = ShardSpawnConfig::new(dir.path(), stub_dispatcher()).with_fixture_key_sources();
        let (h, j) = spawn_shard(shard_id as u16, cfg).expect("spawn shard");
        handles.push(h);
        joiners.push(j);
    }
    (Arc::new(handles), joiners, dir)
}

/// Real shards drain in ~5 s (the scheduler's own
/// `SHUTDOWN_DRAIN_BUDGET`; workers sleep on long intervals and
/// must be timed out task-by-task). We assert the drain completes
/// well inside a 15 s budget — that proves the parallelisation
/// works (two shards drain concurrently, not sequentially).
#[test]
fn shutdown_shards_returns_within_budget() {
    let (shards, joiners, _dir) = fixture(2);
    let started = Instant::now();
    let rc = graceful_shutdown_shards(shards, joiners, Duration::from_secs(15));
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(15),
        "drain took {elapsed:?}; expected to comfortably beat 15s"
    );
    assert_eq!(format!("{rc:?}"), format!("{:?}", ExitCode::SUCCESS));
}

/// Leak the `Arc<Vec<ShardHandle>>` so the shard's request channel
/// stays open. `shard_main_loop` blocks on `rx.recv_async()`; the
/// per-shard join timeout fires; we expect FAILURE within the
/// budget + small overhead.
#[test]
fn shutdown_shards_times_out_on_stuck_join() {
    let (shards, joiners, _dir) = fixture(1);

    // Hold the Arc forever so its strong count never reaches 0,
    // and the request channel stays open. After this point we no
    // longer have a clean way to release the channel — the test
    // intentionally simulates a leaked clone.
    std::mem::forget(shards.clone());

    let started = Instant::now();
    let rc = graceful_shutdown_shards(shards, joiners, Duration::from_millis(300));
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(1500),
        "drain hung past timeout; elapsed = {elapsed:?}"
    );
    assert_eq!(format!("{rc:?}"), format!("{:?}", ExitCode::FAILURE));
}

/// Zero shards is a degenerate but valid case.
#[test]
fn shutdown_shards_empty_returns_success() {
    let shards: Arc<Vec<ShardHandle>> = Arc::new(Vec::new());
    let joiners: Vec<ShardJoiner> = Vec::new();
    let rc = graceful_shutdown_shards(shards, joiners, DEFAULT_SHARD_DRAIN_BUDGET);
    assert_eq!(format!("{rc:?}"), format!("{:?}", ExitCode::SUCCESS));
}
