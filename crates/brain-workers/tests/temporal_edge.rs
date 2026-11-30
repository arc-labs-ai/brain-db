//! TemporalEdgeWorker integration tests — verify the worker emits one
//! `Phase::Link` per derived `FollowedBy` edge via `submit(Write)`, with
//! WAL coverage + subscribe events.

use std::rc::Rc;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::tables::edge::{origin as edge_origin, EDGES_TABLE};
use brain_ops::writer::wal_sink::RecordingWalSink;
use brain_ops::{EventBus, OpsContext, RealWriterHandle};
use brain_planner::{SharedMetadataDb, WriterHandle};
use brain_storage::wal::kinds::WalRecordKind;
use brain_workers::{TemporalEdgeKnobs, TemporalEdgeWorker, Worker, WorkerContext};
use redb::ReadableTable;
use uuid::Uuid;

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
    writer: Arc<RealWriterHandle>,
    metadata: SharedMetadataDb,
    sink: Arc<RecordingWalSink>,
    bus: Arc<EventBus>,
    sender: flume::Sender<brain_ops::TemporalEdgeEnqueue>,
    receiver: flume::Receiver<brain_ops::TemporalEdgeEnqueue>,
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let parts = brain_workers::test_support::shard_parts(tempdir.path());

    let bus = Arc::new(EventBus::default());
    let sink = Arc::new(RecordingWalSink::new());
    let (tx, rx) = flume::bounded(64);

    let writer = Arc::new(
        RealWriterHandle::new(parts.stores.clone(), parts.hnsw_writer)
            .with_event_bus(bus.clone())
            .with_wal_sink(sink.clone()),
    );
    // The writer and the executor over the one resolver.
    let executor = brain_workers::test_support::executor_over(
        &parts.stores,
        parts.index,
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
        writer.clone() as Arc<dyn WriterHandle>,
    );
    // The store the sweep reaches, not the shard store.
    let metadata = brain_workers::test_support::tenant_store(&executor);

    let ctx = Rc::new(
        brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)
            .with_event_bus(bus.clone()),
    );
    Fixture {
        ctx,
        writer,
        metadata,
        sink,
        bus,
        sender: tx,
        receiver: rx,
        _tempdir: tempdir,
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

/// A memory id in `space`'s store: the id's low 16 bits are the space
/// ordinal the resolver routes it by, so a slot packed raw into those bits
/// names some other space.
fn make_id(fixture: &Fixture, slot: u64, space: SpaceId) -> MemoryId {
    let ns = brain_core::NamespaceId::SYSTEM;
    let ord = fixture
        .ctx
        .executor
        .stores
        .space_ord(ns, space)
        .expect("space ordinal");
    MemoryId::pack_in(ns.raw(), ord, slot, 0)
}

async fn seed_memory(
    fixture: &Fixture,
    slot: u64,
    space: SpaceId,
    session_id: SessionId,
    created_at: u64,
) -> MemoryId {
    seed_memory_with_vec(
        fixture,
        slot,
        space,
        session_id,
        created_at,
        [0.0; VECTOR_DIM],
    )
    .await
}

async fn seed_memory_with_vec(
    fixture: &Fixture,
    slot: u64,
    space: SpaceId,
    session_id: SessionId,
    created_at: u64,
    vec: [f32; VECTOR_DIM],
) -> MemoryId {
    use brain_core::Salience;
    use brain_ops::{Phase, Write, WriteId};
    let id = make_id(fixture, slot, space);
    let phase = Phase::UpsertMemory {
        id,
        text: format!("seed-{slot}"),
        vector: Box::new(vec),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        session_id,
        created_at_unix_nanos: created_at,
        occurred_at_unix_nanos: None,
        arena_slot: slot,
        embedding_model_fp: [0; 16],
        content_hash: None,
        deduplicate: false,
        subject: None,
        tier: brain_core::TrustTier::Observed,
    };
    let mut write = Write::single(WriteId::new(), space, phase);
    write.space_id = space;
    fixture.writer.submit(write).await.expect("seed submit");
    id
}

fn glommio_run<F, Fut>(body: F)
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + 'static,
{
    glommio::LocalExecutorBuilder::default()
        .make()
        .unwrap()
        .run(async move { body().await });
}

#[test]
fn cycle_writes_followed_by_link_through_unified_path() {
    glommio_run(|| async {
        let fix = build_fixture();
        let space = SpaceId(Uuid::nil());
        let session_id = SessionId(1);

        // Two memories on the same space + context, 1 second apart.
        let t0 = now_unix_nanos();
        let t1 = t0 + 1_000_000_000; // +1 s
        let m0 = seed_memory(&fix, 1, space, session_id, t0).await;
        let m1 = seed_memory(&fix, 2, space, session_id, t1).await;

        let mut rx = fix.bus.receiver();

        // Enqueue the SECOND memory — the worker walks the timeline back
        // to m0 and writes m0 → m1. Zero vector deliberately: the
        // topical gate skips when no usable embedding signal is
        // present, so this fixture exercises the same logical path it
        // did before the gate was added.
        fix.sender
            .try_send((m1, space, session_id, t1, [0.0_f32; VECTOR_DIM]))
            .expect("enqueue");

        let worker = TemporalEdgeWorker::new(fix.receiver.clone()).with_knobs(TemporalEdgeKnobs {
            window_seconds: 300,
            weight_min: 0.1,
            cross_session: false,
            topical_threshold: 0.4,
        });
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wctx = WorkerContext {
            ops: fix.ctx.clone(),
            shutdown,
        };
        let processed = worker.run_cycle(&wctx).await.unwrap();
        assert!(processed > 0, "worker drained the enqueue");

        // 1. WAL sink saw at least one Link record (the derived FollowedBy).
        let appended = fix.sink.appended();
        let link_count = appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::Link)
            .count();
        assert!(
            link_count >= 1,
            "expected at least one Link WAL record, got {link_count}",
        );

        // 2. Bus saw the EdgeAdded(AUTO_DERIVED) envelope for the FollowedBy.
        let mut saw_followed_by_auto_derived = false;
        while let Ok(env) = rx.try_recv() {
            if env.event_type == brain_protocol::EventType::EdgeAdded {
                let ep = env.edge_payload.as_ref().expect("edge payload");
                if ep.origin == edge_origin::AUTO_DERIVED {
                    saw_followed_by_auto_derived = true;
                }
            }
        }
        assert!(
            saw_followed_by_auto_derived,
            "bus must publish EdgeAdded(AUTO_DERIVED) for the derived FollowedBy edge"
        );

        // 3. redb has exactly one auto-derived FollowedBy row (asymmetric,
        //    no mirror).
        let rtxn = fix.metadata.read_txn().unwrap();
        let t = rtxn.open_table(EDGES_TABLE).unwrap();
        let mut found = 0;
        for entry in t.iter().unwrap() {
            let (_, v) = entry.unwrap();
            let data = v.value();
            if data.origin == edge_origin::AUTO_DERIVED {
                found += 1;
            }
        }
        assert_eq!(
            found, 1,
            "FollowedBy is asymmetric — exactly one auto-derived row"
        );

        let _ = m0;
    });
}

/// Regression: the edge write must carry the memories' real space. The
/// write used to be stamped `SpaceId::default()`, and `apply_link`'s tenant
/// wall drops a Memory endpoint outside `write.space_id` — silently — so every
/// FollowedBy edge for a real tenant vanished (PLAN then found no path over a
/// session chain). The test above uses the nil space, which IS the default,
/// which is how this went unnoticed.
#[test]
fn cycle_persists_followed_by_edge_for_a_real_tenant_space() {
    glommio_run(|| async {
        let fix = build_fixture();
        let space = SpaceId::new();
        assert_ne!(space, SpaceId::default());
        let session_id = SessionId(1);

        let t0 = now_unix_nanos();
        let t1 = t0 + 1_000_000_000;
        let _m0 = seed_memory(&fix, 1, space, session_id, t0).await;
        let m1 = seed_memory(&fix, 2, space, session_id, t1).await;
        fix.sender
            .try_send((m1, space, session_id, t1, [0.0_f32; VECTOR_DIM]))
            .expect("enqueue");

        let worker = TemporalEdgeWorker::new(fix.receiver.clone()).with_knobs(TemporalEdgeKnobs {
            window_seconds: 300,
            weight_min: 0.1,
            cross_session: false,
            topical_threshold: 0.4,
        });
        let wctx = WorkerContext {
            ops: fix.ctx.clone(),
            shutdown: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        worker.run_cycle(&wctx).await.unwrap();

        // The edge commits in its memories' own space store, not the nil
        // space's that `fix.metadata` is.
        let space_store = fix
            .ctx
            .executor
            .stores
            .space(brain_core::NamespaceId::SYSTEM, space)
            .unwrap();
        let rtxn = space_store.read_txn().unwrap();
        let t = rtxn.open_table(EDGES_TABLE).unwrap();
        let persisted = t
            .iter()
            .unwrap()
            .filter(|e| e.as_ref().unwrap().1.value().origin == edge_origin::AUTO_DERIVED)
            .count();
        assert_eq!(
            persisted, 1,
            "the FollowedBy edge must survive the tenant wall for a non-default space"
        );
    });
}

/// The `StageCompleted{TemporalEdge}` envelope carries the enqueue's real
/// owning `space_id` — not `SpaceId::default()` — so an space-scoped
/// SUBSCRIBE filter (`filter.spaces: [space]`) actually matches the
/// event. Regression coverage for the bug where the publish site stamped
/// the nil space unconditionally, even when the enqueue payload already
/// carried the real space through `TemporalEdgeEnqueue`.
#[test]
fn cycle_publishes_stage_completed_with_real_owning_space_id() {
    glommio_run(|| async {
        let fix = build_fixture();
        let space = SpaceId::new();
        let session_id = SessionId(1);

        let t0 = now_unix_nanos();
        let t1 = t0 + 1_000_000_000;
        let _m0 = seed_memory(&fix, 1, space, session_id, t0).await;
        let m1 = seed_memory(&fix, 2, space, session_id, t1).await;

        let mut rx = fix.bus.receiver();
        fix.sender
            .try_send((m1, space, session_id, t1, [0.0_f32; VECTOR_DIM]))
            .expect("enqueue");

        let worker = TemporalEdgeWorker::new(fix.receiver.clone()).with_knobs(TemporalEdgeKnobs {
            window_seconds: 300,
            weight_min: 0.1,
            cross_session: false,
            topical_threshold: 0.4,
        });
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wctx = WorkerContext {
            ops: fix.ctx.clone(),
            shutdown,
        };
        let processed = worker.run_cycle(&wctx).await.unwrap();
        assert!(processed > 0);

        let mut found = false;
        while let Ok(env) = rx.try_recv() {
            if env.event_type == brain_protocol::EventType::StageCompleted && env.memory_id == m1 {
                assert_eq!(
                    env.space_id, space,
                    "StageCompleted{{TemporalEdge}} must carry the enqueue's real \
                     owning space_id, not SpaceId::default()",
                );
                assert_ne!(env.space_id, SpaceId::default());
                found = true;
            }
        }
        assert!(found, "expected a StageCompleted{{TemporalEdge}} for m1");
    });
}

/// Two memories whose embeddings sit at cosine ≈ 0 (orthogonal). The
/// topical gate must refuse the `FollowedBy` derivation: same space +
/// same context + in-window, but the content has no overlap.
#[test]
fn temporal_edge_drops_candidate_below_topical_threshold() {
    glommio_run(|| async {
        let fix = build_fixture();
        let space = SpaceId(Uuid::nil());
        let session_id = SessionId(1);

        // Orthogonal vectors (cosine = 0): m0 is "one in slot 0", m1
        // is "one in slot 1". HNSW's similarity for the pair is 0 —
        // well below the 0.4 default topical threshold.
        let mut v0 = [0.0_f32; VECTOR_DIM];
        let mut v1 = [0.0_f32; VECTOR_DIM];
        v0[0] = 1.0;
        v1[1] = 1.0;

        let t0 = now_unix_nanos();
        let t1 = t0 + 1_000_000_000; // +1 s — well inside the window
        let _m0 = seed_memory_with_vec(&fix, 1, space, session_id, t0, v0).await;
        let m1 = seed_memory_with_vec(&fix, 2, space, session_id, t1, v1).await;

        fix.sender
            .try_send((m1, space, session_id, t1, v1))
            .expect("enqueue");

        let worker = TemporalEdgeWorker::new(fix.receiver.clone()).with_knobs(TemporalEdgeKnobs {
            window_seconds: 300,
            weight_min: 0.1,
            cross_session: false,
            topical_threshold: 0.4,
        });
        let metrics = worker.metrics();
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wctx = WorkerContext {
            ops: fix.ctx.clone(),
            shutdown,
        };
        let processed = worker.run_cycle(&wctx).await.unwrap();
        assert_eq!(processed, 1, "worker drained the enqueue");

        // No Link record because the topical gate dropped the edge —
        // the only WAL writes are the two seed Encodes.
        let appended = fix.sink.appended();
        let link_count = appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::Link)
            .count();
        assert_eq!(
            link_count, 0,
            "below-topical predecessor must NOT produce a FollowedBy WAL record"
        );

        // redb has zero auto-derived rows for the same reason.
        let rtxn = fix.metadata.read_txn().unwrap();
        let t = rtxn.open_table(EDGES_TABLE).unwrap();
        let mut found = 0;
        for entry in t.iter().unwrap() {
            let (_, v) = entry.unwrap();
            if v.value().origin == edge_origin::AUTO_DERIVED {
                found += 1;
            }
        }
        assert_eq!(found, 0, "no auto-derived edges expected");

        // The skip counter records the drop reason — operators reading
        // metrics can distinguish "no predecessor" from "below topical".
        let snap = metrics.snapshot();
        assert_eq!(
            snap.skipped_below_topical, 1,
            "expected the BelowTopical counter to bump exactly once"
        );
        assert_eq!(snap.edges_written_total, 0);
    });
}

/// Same fixture shape as above but with two nearly-identical vectors
/// (cosine ≈ 1). The gate must let the edge through.
#[test]
fn temporal_edge_keeps_candidate_above_topical_threshold() {
    glommio_run(|| async {
        let fix = build_fixture();
        let space = SpaceId(Uuid::nil());
        let session_id = SessionId(1);

        let mut v = [0.0_f32; VECTOR_DIM];
        v[0] = 1.0;

        let t0 = now_unix_nanos();
        let t1 = t0 + 1_000_000_000;
        let _m0 = seed_memory_with_vec(&fix, 1, space, session_id, t0, v).await;
        let m1 = seed_memory_with_vec(&fix, 2, space, session_id, t1, v).await;

        fix.sender
            .try_send((m1, space, session_id, t1, v))
            .expect("enqueue");

        let worker = TemporalEdgeWorker::new(fix.receiver.clone()).with_knobs(TemporalEdgeKnobs {
            window_seconds: 300,
            weight_min: 0.1,
            cross_session: false,
            topical_threshold: 0.4,
        });
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wctx = WorkerContext {
            ops: fix.ctx.clone(),
            shutdown,
        };
        worker.run_cycle(&wctx).await.unwrap();

        let appended = fix.sink.appended();
        let link_count = appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::Link)
            .count();
        assert!(link_count >= 1, "above-topical predecessor must link");
    });
}

/// The cycle must merge the real derived-edge detail (predecessor memory id
/// and real decay weight) into the successor's durable write-artifact
/// bundle — not just bump a count — so `MEMORY_INSPECT` can show which
/// specific memory preceded it and how strongly. Regression coverage for
/// the gap where `temporal_edge` never called into `brain_ops::memory_artifact`.
#[test]
fn cycle_merges_real_predecessor_and_weight_into_artifact_bundle() {
    glommio_run(|| async {
        let fix = build_fixture();
        let space = SpaceId(Uuid::nil());
        let session_id = SessionId(1);

        let mut v = [0.0_f32; VECTOR_DIM];
        v[0] = 1.0;

        let t0 = now_unix_nanos();
        let t1 = t0 + 1_000_000_000;
        let m0 = seed_memory_with_vec(&fix, 1, space, session_id, t0, v).await;
        let m1 = seed_memory_with_vec(&fix, 2, space, session_id, t1, v).await;

        fix.sender
            .try_send((m1, space, session_id, t1, v))
            .expect("enqueue");

        let worker = TemporalEdgeWorker::new(fix.receiver.clone()).with_knobs(TemporalEdgeKnobs {
            window_seconds: 300,
            weight_min: 0.1,
            cross_session: false,
            topical_threshold: 0.4,
        });
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wctx = WorkerContext {
            ops: fix.ctx.clone(),
            shutdown,
        };
        let processed = worker.run_cycle(&wctx).await.unwrap();
        assert!(processed > 0);

        let bundle = brain_ops::memory_artifact::read_memory_artifact(
            &fix.metadata,
            brain_metadata::RowScope::new(
                fix.ctx.executor.caller_namespace,
                fix.ctx.executor.caller_space,
            ),
            m1,
        )
        .unwrap()
        .expect("artifact read must succeed");
        let graph = bundle
            .graph
            .expect("temporal_edge must merge a graph fragment into m1's bundle");

        let edge = graph
            .edges
            .iter()
            .find(|e| e.kind == "followed_by")
            .expect("bundle must carry a followed_by edge, not just a count");
        assert_eq!(
            edge.source,
            m0.to_be_bytes(),
            "bundle must name the real predecessor memory"
        );
        assert_eq!(edge.target, m1.to_be_bytes());
        assert!(
            edge.confidence > 0.0 && edge.confidence <= 1.0,
            "bundle must carry the real decay weight, got {}",
            edge.confidence
        );

        assert!(
            graph.nodes.iter().any(|n| n.id == m0.to_be_bytes()),
            "predecessor memory must appear as a node"
        );
    });
}
