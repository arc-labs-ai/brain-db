//! CausalEdgeWorker integration test — drives the worker through the
//! `StatementObject::Memory` short-circuit branch (one causal statement
//! whose object directly references a cause memory). Verifies the
//! worker emits a `Phase::Link` per derived edge via `submit(Write)`
//! with WAL coverage + bus events.

use brain_metadata::DeclScope;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::{
    EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, NodeRef, Polarity, Statement,
    StatementKind, StatementObject, SubjectRef,
};
use brain_core::{MemoryId, MemoryKind, SessionId, StatementId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::entity::types::entity_type_intern;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::statement_create;
use brain_metadata::tables::edge::{origin as edge_origin, EDGES_TABLE};
use brain_ops::writer::wal_sink::RecordingWalSink;
use brain_ops::{EventBus, OpsContext, RealWriterHandle};
use brain_planner::{SharedMetadataDb, WriterHandle};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::WalPayload;
use brain_workers::{CausalEdgeKnobs, CausalEdgeWorker, Worker};
use redb::ReadableTable;
use smallvec::SmallVec;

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
    sender: flume::Sender<brain_ops::CausalEdgeEnqueue>,
    receiver: flume::Receiver<brain_ops::CausalEdgeEnqueue>,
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

fn make_id(slot: u64) -> MemoryId {
    MemoryId::pack(brain_core::NamespaceId::SYSTEM.raw(), slot, 1)
}

async fn seed_memory(fixture: &Fixture, slot: u64) -> MemoryId {
    use brain_core::Salience;
    use brain_ops::{Phase, Write, WriteId};

    let id = make_id(slot);
    let phase = Phase::UpsertMemory {
        source_context: None,
        id,
        text: format!("mem-{slot}"),
        vector: Box::new([0.0_f32; VECTOR_DIM]),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        session_id: SessionId(1),
        created_at_unix_nanos: now_unix_nanos(),
        arena_slot: slot,
        embedding_model_fp: [0; 16],
        content_hash: None,
        deduplicate: false,
        subject: None,
        tier: brain_core::TrustTier::Observed,
    };
    let write = Write::single(WriteId::new(), __ts().space(), phase);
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

/// Seed the typed-graph state needed for the worker's
/// `StatementObject::Memory` short-circuit branch: an entity-type +
/// entity (subject), the `brain:caused_by` predicate, and a causal
/// statement whose object names `cause_mem` directly. The worker walks
/// `statement.evidence` for effect-side memories.
fn seed_causal_statement(
    fixture: &Fixture,
    effect_mem: MemoryId,
    cause_mem: MemoryId,
    confidence: f32,
) -> StatementId {
    let wtxn = fixture.metadata.statement_write_txn().unwrap();
    let now = now_unix_nanos();
    // 1. Entity type for the subject (any type works; the resolver only
    //    requires existence).
    let entity_type: EntityTypeId = entity_type_intern(
        &wtxn,
        brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
        "Thing",
        Vec::new(),
        now,
    )
    .expect("entity_type_intern");
    // 2. Subject entity (the statement asserts something about it).
    let subject_entity = EntityId::new();
    let entity = brain_core::Entity::new_active(
        subject_entity,
        entity_type,
        "Outage".into(),
        "outage".into(),
        now,
    );
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        __ts(),
        &entity,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        brain_core::SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .expect("entity_put");
    // 3. Predicate `brain:caused_by` — matches the default whitelist.
    let predicate = predicate_intern_or_get(&wtxn, DeclScope::base("brain"), "caused_by", 1, now)
        .expect("predicate_intern");
    // 4. Statement: subject=outage_entity, predicate=caused_by,
    //    object=Memory(cause_mem), evidence=[effect_mem]. The worker's
    //    short-circuit emits one Phase::Link(cause_mem → effect_mem).
    let sid = StatementId::new();
    let mut entries: SmallVec<[EvidenceEntry; 8]> = SmallVec::new();
    entries.push(EvidenceEntry::from_parts(
        effect_mem,
        brain_core::SourceGroup::from_group_id(1),
        confidence,
        now,
        ExtractorId(0),
    ));
    let statement = Statement::new_root(
        sid,
        StatementKind::Fact,
        SubjectRef::Entity(subject_entity),
        predicate,
        StatementObject::Memory(cause_mem),
        Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        confidence,
        EvidenceRef::inline(entries),
        ExtractorId(0),
        now,
        1,
    );
    statement_create(
        &wtxn,
        __ts(),
        brain_core::SessionId::DEFAULT,
        &statement,
        now,
    )
    .expect("statement_create");
    drop(statement);
    wtxn.commit().unwrap();
    sid
}

#[test]
fn cycle_writes_caused_link_through_unified_path() {
    glommio_run(|| async {
        let fix = build_fixture();
        // Seed the two memories (cause + effect).
        let cause_mem = seed_memory(&fix, 1).await;
        let effect_mem = seed_memory(&fix, 2).await;
        // Drain any seed-time events so the assertion checks only the
        // worker's bus output.
        let mut rx = fix.bus.receiver();
        while rx.try_recv().is_ok() {}

        // Record the WAL sink length before the worker runs — we want
        // to count Link records produced by the worker, not the seeds.
        let pre_link_count = fix
            .sink
            .appended()
            .iter()
            .filter(|r| r.kind == WalRecordKind::Link)
            .count();

        let sid = seed_causal_statement(&fix, effect_mem, cause_mem, 0.9);
        let worker = CausalEdgeWorker::new(fix.receiver.clone()).with_knobs(CausalEdgeKnobs {
            whitelist_qnames: vec![("brain".to_string(), "caused_by".to_string())],
            min_confidence: 0.5,
            max_effect_memories_per_statement: 3,
            max_cause_memories_per_statement: 3,
            max_related_statements_per_entity: 5,
        });
        let mut scheduler = brain_workers::WorkerScheduler::new();
        let name = worker.name();
        scheduler
            .register(std::rc::Rc::new(worker), fix.ctx.clone())
            .expect("register worker");
        let metrics = scheduler.metrics(name).expect("worker metrics");
        glommio::executor().yield_now().await;
        fix.sender.try_send(sid).expect("enqueue");
        glommio::timer::timeout(std::time::Duration::from_millis(200), async {
            while metrics.snapshot().processed_total == 0 {
                glommio::timer::sleep(std::time::Duration::from_millis(1)).await;
            }
            Ok(())
        })
        .await
        .expect("worker drains its input within the cycle interval");
        assert!(scheduler.shutdown().await.expect("stop worker"));

        // 1. WAL sink has one new Link record (the derived Caused edge
        //    cause_mem → effect_mem). Causal edges are asymmetric — no
        //    mirror.
        let appended = fix.sink.appended();
        let new_links: Vec<_> = appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::Link)
            .skip(pre_link_count)
            .collect();
        assert_eq!(
            new_links.len(),
            1,
            "expected exactly one new Link WAL record from the worker"
        );
        let record = new_links[0];
        let WalPayload::Link(link) = WalPayload::decode(record.kind, &record.payload).unwrap()
        else {
            panic!("expected a Link WAL payload");
        };
        assert_eq!(link.source, NodeRef::Memory(cause_mem));
        assert_eq!(link.target, NodeRef::Memory(effect_mem));

        // 2. Bus published EdgeAdded(AUTO_DERIVED) for the derived edge.
        let mut saw_auto_derived = false;
        while let Ok(env) = rx.try_recv() {
            if env.event_type == brain_protocol::EventType::EdgeAdded {
                let ep = env.edge_payload.as_ref().expect("edge payload");
                if ep.origin == edge_origin::AUTO_DERIVED {
                    saw_auto_derived = true;
                }
            }
        }
        assert!(
            saw_auto_derived,
            "bus must publish EdgeAdded(AUTO_DERIVED) for the derived Caused edge"
        );

        // 3. redb has the derived Caused row(s). Causal is asymmetric
        //    (no mirror); expect exactly one auto-derived row.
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
            "Caused is asymmetric — exactly one auto-derived row, got {found}"
        );
    });
}

fn __ts() -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
}
