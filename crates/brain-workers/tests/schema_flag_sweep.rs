//! End-to-end test for the SCHEMA_UPLOAD → flag-sweep pipeline.
//!
//! Verifies that `Phase::UpsertSchema` submitted through the unified
//! write path enqueues a `SchemaFlagSweepJob`, and that the
//! SchemaMigrationWorker's drive_one_batch drains it and re-aligns the
//! `OUTSIDE_ACTIVE_SCHEMA` flag bit across the namespace's statements.
//!
//! Contract: the upload's wtxn no longer carries the sweep — the worker
//! is the only place flag-bit maintenance happens. A pre-existing
//! statement against an open-vocabulary predicate stays clean
//! immediately after upload commit, and gains the bit only after the
//! worker drains the post-commit enqueue.

use brain_metadata::DeclScope;
use redb::ReadableTable;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use brain_core::{
    Entity, EntityType, EvidenceEntry, EvidenceRef, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef,
};
use brain_core::{EntityId, ExtractorId, MemoryId, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::entity::ops::normalize_name;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::statement_create;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::statement::{statement_flags, OpenStatementRows};
use brain_ops::{
    Phase, RealWriterHandle, SchemaFlagSweepJob, SchemaMigrationMetrics, Write, WriteId,
};
use brain_planner::{SharedMetadataDb, WriterHandle};
use brain_workers::workers::schema_migration::SchemaMigrationWorker;
use brain_workers::WorkerContext;
use tempfile::TempDir;

const NOW: u64 = 1_700_000_000_000_000_000;

struct MockDispatcher;
impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0f32; VECTOR_DIM]) })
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
        [0xAB; 16]
    }
}

struct Fixture {
    writer: Arc<RealWriterHandle>,
    metadata: SharedMetadataDb,
    worker: SchemaMigrationWorker,
    ctx: WorkerContext,
    _tempdir: TempDir,
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let parts = brain_workers::test_support::shard_parts(tempdir.path());
    let mut writer_raw = RealWriterHandle::new(parts.stores.clone(), parts.hnsw_writer);

    let (tx, rx) = flume::unbounded::<SchemaFlagSweepJob>();
    writer_raw.set_schema_flag_sweep_sender(tx);
    let metrics = Arc::new(SchemaMigrationMetrics::new());
    writer_raw.set_schema_flag_sweep_metrics(metrics.clone());
    let writer = Arc::new(writer_raw);

    let worker = SchemaMigrationWorker::new(rx).with_metrics(metrics);

    // The writer and the executor over the one resolver.
    let executor = brain_workers::test_support::executor_over(
        &parts.stores,
        parts.index,
        Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
        writer.clone() as Arc<dyn WriterHandle>,
    );
    // The store the sweep reaches, not the shard store.
    let metadata = brain_workers::test_support::tenant_store(&executor);

    let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
    let ctx = WorkerContext {
        ops,
        shutdown: Arc::new(AtomicBool::new(false)),
    };
    Fixture {
        writer,
        metadata,
        worker,
        ctx,
        _tempdir: tempdir,
    }
}

fn put_subject(metadata: &SharedMetadataDb) -> EntityId {
    let id = EntityId::new();
    let wtxn = metadata.write_txn().unwrap();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        __ts(),
        &Entity::new_active(
            id,
            EntityType::PERSON_ID,
            "anchor".into(),
            normalize_name("anchor"),
            NOW,
        ),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        brain_core::SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

/// Evidence is stored in the namespace and space that own the statement.
fn seed_evidence_memory(wtxn: &redb::WriteTransaction) -> MemoryId {
    let id = MemoryId::pack(1, SessionId::DEFAULT.into(), 0);
    let scope = __ts();
    let row = MemoryMetadata::new_active(
        id,
        scope.namespace(),
        scope.space(),
        SessionId::DEFAULT,
        id.slot(),
        id.version(),
        None,
        brain_core::TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        16,
        NOW,
    );
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        memories.insert(&id.to_be_bytes(), row).unwrap();
    }
    memory_scope_index_put(
        wtxn,
        scope.namespace_id,
        scope.space_id_bytes,
        id.to_be_bytes(),
    )
    .unwrap();
    id
}

fn write_statement(
    metadata: &SharedMetadataDb,
    subject: EntityId,
    namespace: &str,
    predicate_name: &str,
) -> StatementId {
    let wtxn = metadata.statement_write_txn().unwrap();
    let pid =
        predicate_intern_or_get(&wtxn, DeclScope::base(namespace), predicate_name, 0, NOW).unwrap();
    let evidence_entry = EvidenceEntry::from_parts(
        seed_evidence_memory(&wtxn),
        brain_core::SourceGroup::from_group_id(1),
        1.0,
        0,
        ExtractorId::default(),
    );
    let stmt = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        pid,
        StatementObject::Value(StatementValue::Text("v".into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[evidence_entry]),
        ExtractorId::default(),
        NOW,
        1,
    );
    let sid = stmt.id;
    statement_create(&wtxn, __ts(), brain_core::SessionId::DEFAULT, &stmt, NOW).unwrap();
    wtxn.commit().unwrap();
    sid
}

fn statement_has_outside_flag(metadata: &SharedMetadataDb, sid: StatementId) -> bool {
    let rtxn = metadata.read_txn().unwrap();
    let t = rtxn.open_statement_rows().unwrap();
    let row = t.get(&sid.to_bytes()).unwrap().unwrap().value();
    row.has_flag(statement_flags::OUTSIDE_ACTIVE_SCHEMA)
}

fn submit_upload(writer: &RealWriterHandle, source: &str) {
    let phase = Phase::UpsertSchema {
        namespace: "acme".into(),
        version: 1,
        space: brain_metadata::tables::scope::SPACE_BASE,
        blob: source.as_bytes().to_vec(),
        declared_predicates: Vec::new(),
        declared_relation_types: Vec::new(),
        declared_entity_types: Vec::new(),
        created_at_unix_nanos: NOW,
        replace_all: false,
        drops: Vec::new(),
    };
    let write = Write::single(WriteId::new(), SpaceId::default(), phase);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(writer.submit(write)).unwrap();
}

fn drive_worker_once(worker: &SchemaMigrationWorker, ctx: &WorkerContext) -> usize {
    use brain_workers::Worker as WorkerTrait;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(WorkerTrait::run_cycle(worker, ctx)).unwrap()
}

#[test]
fn schema_upload_enqueues_post_commit_and_worker_drains_to_flag_outside_rows() {
    let fx = build_fixture();
    let subject = put_subject(&fx.metadata);
    // Pre-upload schemaless writes against `acme:ghost` (open-vocab).
    let sid_ghost = write_statement(&fx.metadata, subject, "acme", "ghost");

    // Schema upload via the unified write path. Declares only
    // `prefers` — `ghost` falls outside.
    let source = r#"
namespace acme

define entity_type Person {}

define predicate prefers {
    kind: Fact
    object: Value<text>
}
"#;
    submit_upload(&fx.writer, source);

    // Immediately after upload commit, the storage layer must NOT have
    // flagged anything — the sweep is post-commit work the worker
    // owns.
    assert!(
        !statement_has_outside_flag(&fx.metadata, sid_ghost),
        "upload wtxn must not run an inline flag-sweep",
    );

    // The writer's post-commit fan-out should have enqueued exactly
    // one job.
    assert_eq!(
        fx.worker.queue_depth(),
        1,
        "submit must enqueue exactly one flag-sweep job"
    );

    let processed = drive_worker_once(&fx.worker, &fx.ctx);
    assert_eq!(processed, 1);
    assert_eq!(fx.worker.queue_depth(), 0);

    // After the worker drains, the ghost row carries the flag.
    assert!(
        statement_has_outside_flag(&fx.metadata, sid_ghost),
        "post-sweep: ghost-predicate row must carry OUTSIDE_ACTIVE_SCHEMA",
    );

    let s = fx.worker.metrics().snapshot();
    assert_eq!(s.sweeps_completed_total, 1);
    assert_eq!(s.rows_flagged_total, 1);
    assert_eq!(s.rows_cleared_total, 0);
    assert_eq!(s.errors_total, 0);
}

fn __ts() -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
}
