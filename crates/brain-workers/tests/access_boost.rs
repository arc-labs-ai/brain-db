//! Access-boost worker integration tests.
//!
//! Guards the recall-to-salience feedback loop: RECALL records each
//! returned memory in a fixed-capacity `AccessBuffer`, and a worker
//! cycle drains the buffer to bump each memory's salience by the boost
//! factor (capped at `MAX_SALIENCE`). Covers buffer dedup/overflow,
//! per-cycle caps, requeue-on-undersized-batch, and the missing-memory
//! skip. The Glommio executor is required because OpsContext is `!Send`.

use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_ops::{AccessBuffer, OpsContext};
use brain_planner::SharedMetadataDb;
use brain_workers::{
    boosted_salience, AccessBoostWorker, Worker, WorkerConfig, WorkerContext, WorkerKind,
    DEFAULT_BOOST_FACTOR, MAX_SALIENCE,
};
use redb::ReadableTable;
use uuid::Uuid;

use brain_server::config;

#[path = "../../brain-server/tests/support_derived/mod.rs"]
mod support_derived;
#[allow(unexpected_cfgs)]
#[path = "../../brain-server/tests/support_harness/mod.rs"]
mod support_harness;
mod support_native_workload;

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

struct NopDispatcher;
impl Dispatcher for NopDispatcher {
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

struct Fixture {
    ctx: Rc<OpsContext>,
    metadata: SharedMetadataDb,
    _tempdir: tempfile::TempDir,
}

fn build_fixture_with_buffer(buffer: Arc<AccessBuffer>) -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let fx = brain_workers::test_support::shard_fixture(
        tempdir.path(),
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
    );
    // The store the sweep reaches, not the shard store.
    let metadata = fx.tenant.clone();
    let ctx = brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor)
        .with_access_buffer(buffer);
    Fixture {
        ctx: Rc::new(ctx),
        metadata,
        _tempdir: tempdir,
    }
}

fn build_fixture() -> Fixture {
    build_fixture_with_buffer(Arc::new(AccessBuffer::default()))
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

fn make_id(slot: u64) -> MemoryId {
    let mut b = [0u8; 16];
    b[8..16].copy_from_slice(&slot.to_be_bytes());
    MemoryId::from_be_bytes(b)
}

fn seed_memory(metadata: &SharedMetadataDb, slot: u64, salience: f32) -> MemoryId {
    let id = make_id(slot);
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let meta = MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::SYSTEM,
            SpaceId(Uuid::nil()),
            SessionId(1),
            slot,
            1,
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            salience,
            16,
            now_unix_nanos(),
        );
        table.insert(id.to_be_bytes(), meta).unwrap();
    }
    wtxn.commit().unwrap();
    id
}

fn read_meta(metadata: &SharedMetadataDb, id: MemoryId) -> Option<MemoryMetadata> {
    let rtxn = metadata.read_txn().unwrap();
    let table = rtxn.open_table(MEMORIES_TABLE).unwrap();
    table.get(id.to_be_bytes()).unwrap().map(|a| a.value())
}

async fn run_cycle(
    worker: &AccessBoostWorker,
    ops: Rc<OpsContext>,
) -> Result<usize, brain_workers::WorkerError> {
    let shutdown_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let wctx = WorkerContext {
        ops,
        shutdown: shutdown_flag.clone(),
    };
    worker.run_cycle(&wctx).await
}

// ===========================================================================
// Pure-function (3).
// ===========================================================================

#[test]
fn boosted_salience_adds_factor_and_clamps_at_max() {
    // Default factor is 10 %.
    assert!((DEFAULT_BOOST_FACTOR - 0.10).abs() < 1e-6);
    // 0.5 → 0.55.
    assert!((boosted_salience(0.5, 0.10) - 0.55).abs() < 1e-6);
    // Caps at 1.0.
    let r = boosted_salience(0.95, 0.10);
    assert!(r <= MAX_SALIENCE && (r - MAX_SALIENCE).abs() < 1e-6);
    assert_eq!(boosted_salience(1.0, 0.10), 1.0);
    // Zero stays zero.
    assert_eq!(boosted_salience(0.0, 0.10), 0.0);
}

// ===========================================================================
// Buffer (3).
// ===========================================================================

#[test]
fn buffer_dedups_records() {
    let buf = AccessBuffer::new(100);
    let id = make_id(1);
    buf.record(id);
    buf.record(id);
    buf.record(id);
    assert_eq!(buf.len(), 1);
    let drained = buf.drain();
    assert_eq!(drained.len(), 1);
}

#[test]
fn buffer_overflow_drops_and_increments_counter() {
    let buf = AccessBuffer::new(4);
    for i in 1..=10 {
        buf.record(make_id(i));
    }
    assert!(buf.len() <= 4);
    assert!(buf.overflowed_count() > 0);
}

#[test]
fn drain_empties_buffer() {
    let buf = AccessBuffer::new(100);
    buf.record(make_id(1));
    buf.record(make_id(2));
    let first = buf.drain();
    assert_eq!(first.len(), 2);
    assert_eq!(buf.len(), 0);
    let second = buf.drain();
    assert!(second.is_empty());
}

// ===========================================================================
// Cycle (5).
// ===========================================================================

#[test]
fn cycle_boosts_one_recorded_memory() {
    glommio_run(|| async {
        let fix = build_fixture();
        let id = seed_memory(&fix.metadata, 1, 0.5);
        fix.ctx.access_buffer.record(id);

        let worker = AccessBoostWorker::new();
        let processed = run_cycle(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 1);
        let m = read_meta(&fix.metadata, id).unwrap();
        assert!(
            (m.salience - 0.55).abs() < 1e-3,
            "expected ~0.55, got {}",
            m.salience
        );
    });
}

#[test]
fn cycle_caps_at_one() {
    glommio_run(|| async {
        let fix = build_fixture();
        let id = seed_memory(&fix.metadata, 1, 0.95);
        fix.ctx.access_buffer.record(id);

        let worker = AccessBoostWorker::new();
        let processed = run_cycle(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 1);
        let m = read_meta(&fix.metadata, id).unwrap();
        assert!((m.salience - 1.0).abs() < 1e-6, "got {}", m.salience);
    });
}

#[test]
fn cycle_skips_missing_memory() {
    glommio_run(|| async {
        let fix = build_fixture();
        fix.ctx.access_buffer.record(make_id(9999));

        let worker = AccessBoostWorker::new();
        let processed = run_cycle(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0, "missing memory must be silently skipped");
    });
}

#[test]
fn cycle_increments_access_count() {
    glommio_run(|| async {
        let fix = build_fixture();
        let id = seed_memory(&fix.metadata, 1, 0.5);

        fix.ctx.access_buffer.record(id);
        let worker = AccessBoostWorker::new();
        run_cycle(&worker, fix.ctx.clone()).await.unwrap();
        let m1 = read_meta(&fix.metadata, id).unwrap();
        assert_eq!(m1.access_count, 1);

        fix.ctx.access_buffer.record(id);
        run_cycle(&worker, fix.ctx).await.unwrap();
        let m2 = read_meta(&fix.metadata, id).unwrap();
        assert_eq!(m2.access_count, 2);
    });
}

#[test]
fn cycle_requeues_overflow_when_batch_too_small() {
    glommio_run(|| async {
        let fix = build_fixture();
        // 15 memories seeded; we record all of them.
        for slot in 1..=15 {
            seed_memory(&fix.metadata, slot, 0.5);
            fix.ctx.access_buffer.record(make_id(slot));
        }
        assert_eq!(fix.ctx.access_buffer.len(), 15);

        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(1),
            batch_size: 10,
            max_runtime: Duration::from_secs(60),
        };
        let worker = AccessBoostWorker::new().with_config(cfg);
        let processed = run_cycle(&worker, fix.ctx.clone()).await.unwrap();
        assert_eq!(processed, 10, "first cycle boosts 10 of 15");
        assert_eq!(
            fix.ctx.access_buffer.len(),
            5,
            "remaining 5 must be re-queued"
        );
    });
}

#[test]
fn empty_buffer_cycle_is_noop() {
    glommio_run(|| async {
        let fix = build_fixture();
        let worker = AccessBoostWorker::new();
        let processed = run_cycle(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0);
    });
}

// ===========================================================================
// Cross-handler integration: RECALL fills buffer, boost worker applies.
// ===========================================================================

#[tokio::test]
async fn recall_fills_buffer_then_boost_worker_applies() {
    use brain_server::shard::WorkerAction;
    use support_derived::{active_records, open_copy, Client, Space};
    use support_native_workload::{recall, SUBJECT};

    let tempdir = tempfile::tempdir().unwrap();
    let dispatcher =
        support_harness::KeywordDispatcher::new(&[("alpha", 0), ("beta", 1)], [0xAB; 16]);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(tempdir.path(), dispatcher).await;
    let shard = &server.handles[0];
    let worker = WorkerKind::AccessBoost.name();
    assert!(shard
        .worker_control(worker.into(), WorkerAction::Pause)
        .await
        .unwrap());

    let space = Space::new("boost", "first");
    let sibling = Space::new("boost", "second");
    let mut client = Client::connect(&server, &[space.namespace]).await;
    client.create_space(space, SUBJECT).await;
    client.create_space(sibling, SUBJECT).await;
    client.encode(space, SUBJECT, "alpha").await;
    let untouched = client.encode(sibling, SUBJECT, "alpha").await;
    client.encode(space, SUBJECT, "beta").await;

    let snapshots = tempfile::tempdir().unwrap();
    let snapshot = |space| {
        let (_, records) = active_records(tempdir.path(), space, Some(snapshots.path()));
        open_copy(&records, snapshots.path()).expect("open live generation copy")
    };
    let recalled = |db: &brain_metadata::MetadataDb, space: Space, id| {
        let memory = MemoryId::from_raw(id);
        let scope = brain_metadata::RowScope::new(memory.namespace(), SpaceId::from(space.id()));
        let txn = db.read_txn().expect("read generation records");
        brain_metadata::space_usage::usage_of(&txn, scope, memory)
            .expect("read memory usage")
            .map_or(0, |usage| usage.recalled)
    };

    let first = recall(&mut client, space, "alpha").await;
    assert!(!first.memories.is_empty());
    server.checkpoint().await;
    let before = snapshot(space);
    for hit in &first.memories {
        assert_eq!(
            recalled(&before, space, hit.memory_id),
            0,
            "before worker for {}",
            hit.memory_id
        );
    }
    assert!(shard
        .worker_control(worker.into(), WorkerAction::Resume)
        .await
        .unwrap());
    tokio::time::timeout(Duration::from_millis(500), async {
        loop {
            let snapshot = shard.scheduler_snapshot().await.unwrap();
            if snapshot.iter().any(|(name, _, metric)| {
                *name == worker && metric.processed_total >= first.memories.len() as u64
            }) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("worker applied every returned memory");
    assert!(shard
        .worker_control(worker.into(), WorkerAction::Pause)
        .await
        .unwrap());

    let second = recall(&mut client, space, "alpha").await;
    server.checkpoint().await;
    let after = snapshot(space);
    for hit in &first.memories {
        assert!(second
            .memories
            .iter()
            .any(|row| row.memory_id == hit.memory_id));
        assert_eq!(
            recalled(&after, space, hit.memory_id),
            1,
            "after worker for {}",
            hit.memory_id
        );
    }
    let sibling_response = recall(&mut client, sibling, "alpha").await;
    assert!(sibling_response
        .memories
        .iter()
        .any(|row| row.memory_id == untouched.memory_id));
    server.checkpoint().await;
    let sibling_rows = snapshot(sibling);
    assert_eq!(
        recalled(&sibling_rows, sibling, untouched.memory_id),
        0,
        "untouched sibling memory"
    );
    drop(client);
    server.stop().await;
}

fn glommio_run<F, Fut, T>(f: F) -> T
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = T> + 'static,
    T: Send + 'static,
{
    glommio::LocalExecutorBuilder::default()
        .name("worker-test")
        .spawn(move || async move { f().await })
        .expect("spawn glommio test executor")
        .join()
        .expect("test executor join")
}
