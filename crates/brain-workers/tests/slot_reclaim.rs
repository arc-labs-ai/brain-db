//! Slot reclamation worker tests.
//!
//! Guards the tombstone-grace contract: a memory tombstoned past the
//! grace window is reclaimed (row + adjacent edges purged), one still
//! within grace or still active is left alone. Pins the FORGET path's
//! `tombstoned_at` stamp (and that replay doesn't overwrite it), per-cycle
//! batch caps, custom grace, and that opposite-direction dangling edges
//! are left for the edge-scrub worker rather than purged here.

#![cfg(target_os = "linux")]

use std::future::{ready, Future};
use std::num::NonZeroUsize;
use std::path::Path;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use brain_core::{EdgeKind, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::edge::{
    derived_by, list_memory_edges_from, list_memory_edges_to, origin, zero_disambiguator, EdgeData,
    EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_ops::OpsContext;
use brain_planner::SharedMetadataDb;
use brain_server::config;
use brain_workers::slot_reclaim::SpaceReclaimOwner;
use brain_workers::{SlotReclamationWorker, Worker, WorkerConfig, WorkerContext, WorkerError};
use redb::ReadableTable;
use uuid::Uuid;

#[path = "../../brain-server/tests/support_derived/mod.rs"]
mod support_derived;
#[allow(unexpected_cfgs)]
#[path = "../../brain-server/tests/support_harness/mod.rs"]
mod support_harness;

use support_derived::{active_records, open_copy, Client, Space};
use support_harness::Server;

const DAY_NS: u64 = 24 * 60 * 60 * 1_000_000_000;

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

struct MockDispatcher;
impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, b) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*b) / 255.0;
            }
            Ok(v)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xCD; 16]
    }
}

struct NoSpaceReclaims;

impl SpaceReclaimOwner for NoSpaceReclaims {
    fn reclaim_expired(
        &self,
        _: NamespaceId,
        _: SpaceId,
        _: u64,
        _: NonZeroUsize,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + '_>> {
        Box::pin(ready(Ok(0)))
    }
}

struct Fixture {
    writer: Arc<brain_ops::RealWriterHandle>,
    ctx: Rc<OpsContext>,
    metadata: SharedMetadataDb,
    _tempdir: tempfile::TempDir,
}

impl Fixture {
    fn worker(&self) -> SlotReclamationWorker {
        SlotReclamationWorker::new(
            self.writer.clone(),
            Rc::new(NoSpaceReclaims),
            Rc::new(brain_workers::SystemWorkerClock),
        )
    }
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();

    build_fixture_at(tempdir, None)
}

fn build_fixture_at(
    tempdir: tempfile::TempDir,
    sink: Option<Arc<dyn brain_ops::writer::WalSink>>,
) -> Fixture {
    let parts = brain_workers::test_support::shard_parts(tempdir.path());
    let mut writer = brain_ops::RealWriterHandle::new(parts.stores.clone(), parts.hnsw_writer);
    if let Some(sink) = sink {
        writer = writer.with_wal_sink(sink);
    }
    let writer = Arc::new(writer);
    let executor = brain_workers::test_support::executor_over(
        &parts.stores,
        parts.index,
        Arc::new(MockDispatcher),
        writer.clone(),
    );
    let metadata = brain_workers::test_support::tenant_store(&executor);

    Fixture {
        writer,
        ctx: Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
        metadata,
        _tempdir: tempdir,
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

fn make_id(slot: u64) -> MemoryId {
    MemoryId::pack(brain_core::NamespaceId::SYSTEM.raw(), slot, 1)
}

fn seed_memory(
    metadata: &SharedMetadataDb,
    slot: u64,
    tombstoned_at_unix_nanos: Option<u64>,
) -> MemoryId {
    let id = make_id(slot);
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let mut meta = MemoryMetadata::new_active(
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
            0.5,
            16,
            now_unix_nanos(),
        );
        meta.tombstoned_at_unix_nanos = tombstoned_at_unix_nanos;
        table.insert(id.to_be_bytes(), meta).unwrap();
    }
    wtxn.commit().unwrap();
    id
}

fn seed_edge(metadata: &SharedMetadataDb, src: MemoryId, kind: EdgeKind, tgt: MemoryId) {
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut out = wtxn.open_table(EDGES_TABLE).unwrap();
        let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        let data = EdgeData::new(1.0, origin::EXPLICIT, derived_by::CLIENT, now_unix_nanos());
        brain_metadata::tables::edge::link(
            &mut out,
            &mut rev,
            brain_core::NodeRef::Memory(src),
            brain_core::EdgeKindRef::Builtin(kind),
            brain_core::NodeRef::Memory(tgt),
            zero_disambiguator(),
            &data,
        )
        .unwrap();
    }
    wtxn.commit().unwrap();
}

const FIXTURE_REVISION: u64 = 1;

/// Aid vectors live in `aids.cache` (§2), a sibling file the namespace store
/// opens beside itself, so they are seeded and read through that handle and
/// never through the row store's transaction.
fn seed_hype_vectors(metadata: &SharedMetadataDb, id: MemoryId, n: u8) {
    let wtxn = metadata.aids().expect("aid cache").write_txn().unwrap();
    for i in 0..n {
        let mut v = [0.0f32; VECTOR_DIM];
        v[usize::from(i) % VECTOR_DIM] = 1.0;
        brain_metadata::hype_vector_put(&wtxn, id, FIXTURE_REVISION, i, &v).unwrap();
    }
    wtxn.commit().unwrap();
}

fn has_hype_vectors(metadata: &SharedMetadataDb, id: MemoryId) -> bool {
    let rtxn = metadata.aids().expect("aid cache").read_txn().unwrap();
    brain_metadata::hype_has_vectors(&rtxn, id, FIXTURE_REVISION).unwrap()
}

fn count_memories(metadata: &SharedMetadataDb) -> usize {
    let rtxn = metadata.read_txn().unwrap();
    let table = rtxn.open_table(MEMORIES_TABLE).unwrap();
    table.iter().unwrap().count()
}

fn memory_exists(metadata: &SharedMetadataDb, id: MemoryId) -> bool {
    let rtxn = metadata.read_txn().unwrap();
    let table = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let hit = table.get(id.to_be_bytes()).unwrap();
    hit.is_some()
}

fn edges_out_count(metadata: &SharedMetadataDb, src: MemoryId) -> usize {
    let rtxn = metadata.read_txn().unwrap();
    list_memory_edges_from(&rtxn, src, None, 0)
        .map(|p| p.rows.len())
        .unwrap_or(0)
}

fn edges_in_count(metadata: &SharedMetadataDb, tgt: MemoryId) -> usize {
    let rtxn = metadata.read_txn().unwrap();
    list_memory_edges_to(&rtxn, tgt, None, 0)
        .map(|p| p.rows.len())
        .unwrap_or(0)
}

async fn run_one(
    worker: &SlotReclamationWorker,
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
// Cycle behaviour (8).
// ===========================================================================

#[test]
fn memories_slot_reclaim_at_deadline() {
    glommio_run(|| async {
        let fix = build_fixture();
        let boundary = seed_memory(&fix.metadata, 1, Some(100));
        let overflow = seed_memory(&fix.metadata, 2, Some(u64::MAX - 1));
        let active = seed_memory(&fix.metadata, 3, None);
        let ctx = WorkerContext {
            ops: fix.ctx.clone(),
            shutdown: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        let worker = fix
            .worker()
            .with_forget_grace(ForgetGrace::new(Duration::from_nanos(20)).unwrap());

        assert_eq!(worker.run_cycle_at(&ctx, 119).await.unwrap(), 0);
        assert!(memory_exists(&fix.metadata, boundary));
        assert_eq!(worker.run_cycle_at(&ctx, 120).await.unwrap(), 1);
        assert!(!memory_exists(&fix.metadata, boundary));

        let zero_grace = seed_memory(&fix.metadata, 4, Some(120));
        let immediate = fix
            .worker()
            .with_forget_grace(ForgetGrace::new(Duration::ZERO).unwrap());
        assert_eq!(immediate.run_cycle_at(&ctx, 119).await.unwrap(), 0);
        assert_eq!(immediate.run_cycle_at(&ctx, 120).await.unwrap(), 1);
        assert!(!memory_exists(&fix.metadata, zero_grace));

        assert_eq!(worker.run_cycle_at(&ctx, u64::MAX - 1).await.unwrap(), 0);
        assert_eq!(worker.run_cycle_at(&ctx, u64::MAX).await.unwrap(), 1);
        assert!(!memory_exists(&fix.metadata, overflow));
        assert!(memory_exists(&fix.metadata, active));
    });
}

#[test]
fn tombstoned_past_grace_is_reclaimed() {
    glommio_run(|| async {
        let fix = build_fixture();
        let id = seed_memory(&fix.metadata, 1, Some(now_unix_nanos() - 8 * DAY_NS));
        let worker = fix.worker(); // 7-day default grace
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 1);
        assert!(!memory_exists(&fix.metadata, id));
    });
}

#[test]
fn worker_reclaim_survives_real_wal_recovery_over_an_older_snapshot() {
    glommio_run(|| async {
        use brain_core::NamespaceId;
        use brain_storage::recovery::{MetadataSink, RecoverySinks, SinkRouteError};
        use brain_storage::wal::payload::PhaseBodyRecord;
        use brain_storage::wal::wal::Wal;

        struct Snapshot(SharedMetadataDb);
        impl RecoverySinks for Snapshot {
            fn durable_lsn(&self) -> u64 {
                0
            }
            fn namespace_sink(
                &self,
                namespace: NamespaceId,
            ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
                assert_eq!(namespace, NamespaceId::SYSTEM);
                Ok(self.0.clone())
            }
            fn shard_sink(&self) -> Arc<dyn MetadataSink> {
                self.0.clone()
            }
            fn phase_body_namespace(
                &self,
                _: &PhaseBodyRecord,
            ) -> Result<NamespaceId, SinkRouteError> {
                panic!("reclaim test emits no opaque phase bodies")
            }
        }

        let tempdir = tempfile::tempdir().unwrap();
        let wal_dir = tempdir.path().join("wal");
        let uuid = [0xC3; 16];
        let wal = Wal::create(&wal_dir, uuid).await.unwrap();
        let (sink, drain) = brain_ops::writer::channel_wal_sink();
        let fix = build_fixture_at(tempdir, Some(sink));
        let ts = now_unix_nanos() - 8 * DAY_NS;
        let id = seed_memory(&fix.metadata, 17, Some(ts));

        // A checkpoint predating reclaim still holds the row and cache aids.
        let snapshot = build_fixture();
        assert_eq!(seed_memory(&snapshot.metadata, 17, Some(ts)), id);
        seed_hype_vectors(&snapshot.metadata, id, 1);
        let writer = fix
            .ctx
            .executor
            .writer
            .as_any()
            .downcast_ref::<brain_ops::RealWriterHandle>()
            .unwrap();
        let barrier = async {
            let msg = drain.recv_async().await.unwrap();
            assert!(memory_exists(&fix.metadata, id));
            assert_eq!(
                msg.records[0].kind,
                brain_storage::wal::kinds::WalRecordKind::Reclaim
            );
            let lsns = wal
                .enqueue_many(msg.records)
                .await
                .unwrap()
                .durable()
                .await
                .unwrap();
            let first = lsns[0].lsn().raw();
            writer.redb_committed_watermark().reserve(first, first);
            msg.reply.send(Ok(lsns)).unwrap();
        };
        let worker = fix.worker();
        let (processed, ()) =
            futures_lite::future::zip(run_one(&worker, fix.ctx.clone()), barrier).await;
        assert_eq!(processed.unwrap(), 1);
        assert!(!memory_exists(&fix.metadata, id));
        wal.shutdown().await.unwrap();

        let mut arena = brain_storage::arena::file::ArenaFile::open(
            snapshot._tempdir.path().join("arena.bin"),
            uuid,
            32,
        )
        .unwrap();
        let sinks = Snapshot(snapshot.metadata.clone());
        for _ in 0..2 {
            brain_storage::recovery::recover(&mut arena, &wal_dir, uuid, &sinks).unwrap();
            assert!(!memory_exists(&snapshot.metadata, id));
            assert!(!has_hype_vectors(&snapshot.metadata, id));
            assert_eq!(
                arena.slot(id.slot()).metadata.slot_version,
                id.version() + 1
            );
            assert!(!arena.slot(id.slot()).is_occupied());
            let txn = snapshot.metadata.read_txn().unwrap();
            assert_eq!(
                txn.open_table(brain_metadata::tables::slot_version::SLOT_VERSIONS_TABLE)
                    .unwrap()
                    .get(id.slot())
                    .unwrap()
                    .unwrap()
                    .value(),
                id.version() + 1
            );
        }
    });
}

#[test]
fn tombstoned_within_grace_is_kept() {
    glommio_run(|| async {
        let fix = build_fixture();
        let id = seed_memory(&fix.metadata, 1, Some(now_unix_nanos() - 3 * DAY_NS));
        let worker = fix.worker();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0);
        assert!(memory_exists(&fix.metadata, id));
    });
}

#[test]
fn active_memory_never_reclaimed() {
    glommio_run(|| async {
        let fix = build_fixture();
        let id = seed_memory(&fix.metadata, 1, None);
        let worker = fix.worker();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0);
        assert!(memory_exists(&fix.metadata, id));
    });
}

#[test]
fn multiple_eligible_rows_all_reclaimed_within_batch_size() {
    glommio_run(|| async {
        let fix = build_fixture();
        for slot in 1..=5u64 {
            seed_memory(&fix.metadata, slot, Some(now_unix_nanos() - 10 * DAY_NS));
        }
        assert_eq!(count_memories(&fix.metadata), 5);
        let worker = fix.worker();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 5);
        assert_eq!(count_memories(&fix.metadata), 0);
    });
}

#[test]
fn batch_size_caps_per_cycle() {
    glommio_run(|| async {
        let fix = build_fixture();
        for slot in 1..=50u64 {
            seed_memory(&fix.metadata, slot, Some(now_unix_nanos() - 10 * DAY_NS));
        }
        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(60),
            batch_size: 10,
            max_runtime: Duration::from_secs(60),
        };
        let worker = fix.worker().with_config(cfg);
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 10);
        assert_eq!(count_memories(&fix.metadata), 40);
    });
}

#[test]
fn adjacent_out_edges_purged() {
    glommio_run(|| async {
        let fix = build_fixture();
        let doomed = seed_memory(&fix.metadata, 1, Some(now_unix_nanos() - 10 * DAY_NS));
        let live = seed_memory(&fix.metadata, 2, None);
        seed_edge(&fix.metadata, doomed, EdgeKind::FollowedBy, live);
        assert_eq!(edges_out_count(&fix.metadata, doomed), 1);

        let worker = fix.worker();
        run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(
            edges_out_count(&fix.metadata, doomed),
            0,
            "EDGES_OUT for reclaimed source must be purged"
        );
    });
}

#[test]
fn adjacent_in_edges_purged() {
    glommio_run(|| async {
        let fix = build_fixture();
        let doomed = seed_memory(&fix.metadata, 1, Some(now_unix_nanos() - 10 * DAY_NS));
        let live = seed_memory(&fix.metadata, 2, None);
        // Edge from live → doomed. EDGES_IN[doomed][..][live] holds.
        seed_edge(&fix.metadata, live, EdgeKind::FollowedBy, doomed);
        assert_eq!(edges_in_count(&fix.metadata, doomed), 1);

        let worker = fix.worker();
        run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(
            edges_in_count(&fix.metadata, doomed),
            0,
            "EDGES_IN for reclaimed target must be purged"
        );
    });
}

#[test]
fn dangling_edges_other_direction_are_left_for_edge_scrub() {
    glommio_run(|| async {
        let fix = build_fixture();
        let doomed = seed_memory(&fix.metadata, 1, Some(now_unix_nanos() - 10 * DAY_NS));
        let live = seed_memory(&fix.metadata, 2, None);
        // Edge from live → doomed. After reclamation:
        //   - EDGES_OUT[live][..][doomed] (source = live) MUST survive
        //     leaves this for the edge-scrub worker.
        //   - EDGES_IN[doomed][..][live] is purged (verified in test 7).
        seed_edge(&fix.metadata, live, EdgeKind::FollowedBy, doomed);
        assert_eq!(edges_out_count(&fix.metadata, live), 1);

        let worker = fix.worker();
        run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(
            edges_out_count(&fix.metadata, live),
            1,
            "dangling EDGES_OUT survives slot reclamation (edge scrub's job)"
        );
    });
}

#[test]
fn reclaim_purges_hype_vectors() {
    glommio_run(|| async {
        let fix = build_fixture();
        let doomed = seed_memory(&fix.metadata, 1, Some(now_unix_nanos() - 10 * DAY_NS));
        seed_hype_vectors(&fix.metadata, doomed, 3);
        assert!(has_hype_vectors(&fix.metadata, doomed));

        let worker = fix.worker();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 1);
        assert!(!memory_exists(&fix.metadata, doomed));
        assert!(
            !has_hype_vectors(&fix.metadata, doomed),
            "reclaim must purge the memory's HyPE question-vectors"
        );
    });
}

#[test]
fn reclaim_hype_delete_is_noop_when_absent() {
    glommio_run(|| async {
        // A tombstoned memory that owns no HyPE vectors (the common case:
        // the HyPE table may not even exist yet) reclaims cleanly — the
        // idempotent backstop delete removes 0 rows and never errors.
        let fix = build_fixture();
        let doomed = seed_memory(&fix.metadata, 1, Some(now_unix_nanos() - 10 * DAY_NS));

        let worker = fix.worker();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 1);
        assert!(!memory_exists(&fix.metadata, doomed));
    });
}

// ===========================================================================
// FORGET stamping integration (2).
// ===========================================================================

const FORGET_SPACE: Space = Space::new("slot-reclaim", "forget");
const FORGET_SUBJECT: &str = "worker-test";

async fn build_forget_fixture(data: &Path) -> (Server, Client) {
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data, Arc::new(MockDispatcher))
            .await;
    let mut client = Client::connect(&server, &[FORGET_SPACE.namespace]).await;
    client.create_space(FORGET_SPACE, FORGET_SUBJECT).await;
    (server, client)
}

fn read_forget_row(data: &Path, live: Option<&Path>, memory_id: u128) -> MemoryMetadata {
    let (_, records) = active_records(data, FORGET_SPACE, live);
    let db = match live {
        Some(scratch) => open_copy(&records, scratch).expect("open live generation copy"),
        None => brain_metadata::MetadataDb::open(records).expect("open stopped generation"),
    };
    let txn = db.read_txn().unwrap();
    let table = txn.open_table(MEMORIES_TABLE).unwrap();
    let row = table.get(memory_id.to_be_bytes()).unwrap().unwrap();
    row.value()
}

#[tokio::test]
async fn forget_stamps_tombstoned_at_unix_nanos() {
    let data = tempfile::tempdir().unwrap();
    let (server, mut client) = build_forget_fixture(data.path()).await;
    let memory_id = client
        .encode(FORGET_SPACE, FORGET_SUBJECT, "doomed")
        .await
        .memory_id;
    client.forget(FORGET_SPACE, FORGET_SUBJECT, memory_id).await;
    drop(client);
    server.stop().await;

    let row = read_forget_row(data.path(), None, memory_id);
    assert!(
        row.tombstoned_at_unix_nanos.is_some(),
        "FORGET must stamp tombstoned_at"
    );
}

#[tokio::test]
async fn forget_replay_does_not_overwrite_stamp() {
    let data = tempfile::tempdir().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let (server, mut client) = build_forget_fixture(data.path()).await;
    let memory_id = client
        .encode(FORGET_SPACE, FORGET_SUBJECT, "doomed-twice")
        .await
        .memory_id;
    client.forget(FORGET_SPACE, FORGET_SUBJECT, memory_id).await;
    server.checkpoint().await;
    let row = read_forget_row(data.path(), Some(scratch.path()), memory_id);
    let stamp = row.tombstoned_at_unix_nanos.unwrap();

    tokio::time::sleep(Duration::from_millis(10)).await;
    client.forget(FORGET_SPACE, FORGET_SUBJECT, memory_id).await;
    drop(client);
    server.stop().await;
    let row2 = read_forget_row(data.path(), None, memory_id);
    assert_eq!(row2.tombstoned_at_unix_nanos, Some(stamp));
}

// ===========================================================================
// Worker integration (3).
// ===========================================================================

#[test]
fn custom_grace_period_honoured() {
    glommio_run(|| async {
        let fix = build_fixture();
        // 2-day-old tombstone — under default 7d grace, kept.
        let id = seed_memory(&fix.metadata, 1, Some(now_unix_nanos() - 2 * DAY_NS));
        let default = fix.worker();
        let processed = run_one(&default, fix.ctx.clone()).await.unwrap();
        assert_eq!(processed, 0);
        assert!(memory_exists(&fix.metadata, id));

        // Drop grace to 1 day; now eligible.
        let short = fix
            .worker()
            .with_forget_grace(ForgetGrace::new(Duration::from_secs(24 * 3600)).unwrap());
        let processed = run_one(&short, fix.ctx).await.unwrap();
        assert_eq!(processed, 1);
        assert!(!memory_exists(&fix.metadata, id));
    });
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
