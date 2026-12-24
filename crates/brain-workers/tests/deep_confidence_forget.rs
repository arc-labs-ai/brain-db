//! FORGET freezes the prior evidence aggregate at the forget instant when
//! the last confidence-carrying entry is removed and wire citations survive.
//! The same evidence age at FORGET yields the same score regardless of a prior
//! sweep. Later sweeps skip the surviving metadata-free citations.

use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, LazyLock};

use brain_core::{
    Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, SessionId,
    Statement, StatementId, StatementKind, StatementObject, SubjectRef,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::cascade::cascade_forget_to_statements;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::statement_create;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::statement::{OpenStatementRows, StatementMetadata};
use brain_metadata::MetadataDb;
use brain_workers::{ConfidenceSweepKnobs, ConfidenceSweepWorker, WorkerContext};
use redb::ReadableTable;

const NS_PER_DAY: u64 = 86_400 * 1_000_000_000;
const FACT_TAU_NS: u64 = 365 * NS_PER_DAY;
static EXTRACTED_AT: LazyLock<u64> = LazyLock::new(|| now_unix_nanos() - 180 * NS_PER_DAY);
/// The statement-level confidence the caller wrote.
const CALLER_CONFIDENCE: f32 = 0.7;
/// The extractor entry's own confidence.
const ENTRY_CONFIDENCE: f32 = 0.9;
/// One cascade batch covers the single dependent statement.
const BATCH: usize = 256;

struct NoopDispatcher;
impl Dispatcher for NoopDispatcher {
    fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0_f32; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0_f32; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0u8; 16]
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    metadata: Arc<MetadataDb>,
    stores: brain_planner::executor::context::NamespaceStores,
    ctx: WorkerContext,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let dispatcher: Arc<dyn Dispatcher> = Arc::new(NoopDispatcher);
    let fx = brain_workers::test_support::shard_fixture(dir.path(), dispatcher);
    let metadata = fx.tenant.clone();
    let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor));
    let stores = ops.executor.stores.clone();
    Fixture {
        _dir: dir,
        metadata,
        stores,
        ctx: WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        },
    }
}

fn scope() -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
}

fn now_unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

/// A sweep that applies the full recomputed target in one tick and accepts
/// rows of any age.
fn unclamped_sweep(fx: &Fixture) -> ConfidenceSweepWorker {
    ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
        max_per_tick: 64,
        min_age_seconds: 0,
        min_drift_for_write: 0.001,
        max_change_per_tick: 0.0,
    })
}

fn tick(worker: &ConfidenceSweepWorker, fx: &Fixture) -> usize {
    futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap()
}

fn seed_memory(wtxn: &redb::WriteTransaction, id: MemoryId, created_at: u64) -> MemoryId {
    let scope = scope();
    let row = MemoryMetadata::new_active(
        id,
        scope.namespace(),
        scope.space(),
        SessionId::NONE,
        id.slot(),
        id.version(),
        None,
        brain_core::TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        16,
        created_at,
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

fn put_person(wtxn: &redb::WriteTransaction, id: EntityId, name: &str, at: u64) {
    brain_metadata::entity::ops::entity_put_named(
        wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            name.to_lowercase(),
            at,
        ),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        1,
    )
    .unwrap();
}

fn wire_entry(memory_id: MemoryId) -> EvidenceEntry {
    EvidenceEntry {
        memory_id,
        source_group: brain_core::SourceGroup::from_group_id(1),
        confidence_milli: 0,
        timestamp_unix_nanos: 0,
        extractor_id: ExtractorId::from(0),
    }
}

/// The seeded statement and the memory carrying its only confidence.
struct MixedFact {
    statement: StatementId,
    extractor_memory: MemoryId,
}

/// A Fact citing one extractor entry (confidence [`ENTRY_CONFIDENCE`],
/// timestamp `extracted_at`) and two wire entries, written with
/// statement-level confidence [`CALLER_CONFIDENCE`]. The write aggregates at
/// `extracted_at`, so the extractor entry is seen at age zero.
fn seed_mixed_fact(metadata: &Arc<MetadataDb>, extracted_at: u64) -> MixedFact {
    let wtxn = metadata.statement_write_txn().unwrap();
    let subject = EntityId::new();
    let object = EntityId::new();
    put_person(&wtxn, subject, "Subject", extracted_at);
    put_person(&wtxn, object, "Object", extracted_at);
    let predicate = predicate_intern_or_get(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "forgotten_extractor_evidence",
        0,
        extracted_at,
    )
    .unwrap();

    let extractor_memory = seed_memory(
        &wtxn,
        MemoryId::pack(11, SessionId::NONE.into(), 0),
        extracted_at,
    );
    let wire_a = seed_memory(
        &wtxn,
        MemoryId::pack(12, SessionId::NONE.into(), 0),
        extracted_at,
    );
    let wire_b = seed_memory(
        &wtxn,
        MemoryId::pack(13, SessionId::NONE.into(), 0),
        extracted_at,
    );
    let evidence = EvidenceRef::inline_from_slice(&[
        EvidenceEntry::from_parts(
            extractor_memory,
            brain_core::SourceGroup::from_group_id(1),
            ENTRY_CONFIDENCE,
            extracted_at,
            ExtractorId::from(0),
        ),
        wire_entry(wire_a),
        wire_entry(wire_b),
    ]);
    let s = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Entity(object),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        CALLER_CONFIDENCE,
        evidence,
        ExtractorId::from(0),
        extracted_at,
        1,
    );
    let statement = statement_create(&wtxn, scope(), SessionId::NONE, &s, extracted_at).unwrap();
    wtxn.commit().unwrap();
    MixedFact {
        statement,
        extractor_memory,
    }
}

fn statement_row(metadata: &Arc<MetadataDb>, id: StatementId) -> StatementMetadata {
    let rtxn = metadata.read_txn().unwrap();
    let rows = rtxn.open_statement_rows().unwrap();
    let row = rows.get(&id.to_bytes()).unwrap().expect("statement row");
    row.value()
}

/// FORGET of `memory` through the statement cascade, hard (no undo record).
fn forget(metadata: &Arc<MetadataDb>, memory: MemoryId, at: u64, expect: StatementId) {
    let wtxn = metadata.statement_write_txn().unwrap();
    let summary = cascade_forget_to_statements(&wtxn, memory, BATCH, at, None).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(
        summary.evidence_dropped,
        vec![expect],
        "the cascade drops the forgotten entry from exactly the seeded statement",
    );
    assert!(
        summary.tombstoned_statement_ids.is_empty(),
        "two wire entries survive, so the statement must stand",
    );
}

/// The surviving evidence is exactly the two wire entries, none carrying
/// confidence.
fn assert_only_wire_entries_survive(row: &StatementMetadata, forgotten: MemoryId) {
    assert_eq!(row.evidence_overflow_id_bytes, None);
    assert_eq!(row.evidence_inline.len(), 2, "two wire entries survive");
    assert!(row
        .evidence_inline
        .iter()
        .all(|e| e.confidence_milli == 0 && e.memory_id_bytes != forgotten.to_be_bytes()));
    assert!(!row.is_tombstoned());
    assert_eq!(row.is_current, 1);
}

fn assert_aged_at_forget(confidence: f32) {
    let expected = ENTRY_CONFIDENCE * (-1.0_f32).exp();
    assert!(
        (confidence - expected).abs() < 1e-6,
        "one Fact time constant at FORGET takes 0.9 to ~{expected}, got {confidence}",
    );
}

#[test]
fn forgetting_after_a_sweep_freezes_the_aggregate_aged_to_forget() {
    let fx = fixture();
    let extracted_at = *EXTRACTED_AT;
    let forget_at = extracted_at + FACT_TAU_NS;
    let fact = seed_mixed_fact(&fx.metadata, extracted_at);

    let written = statement_row(&fx.metadata, fact.statement).confidence;
    assert!(
        (written - ENTRY_CONFIDENCE).abs() < 1e-6,
        "the write path aggregates mixed evidence over the extractor entry at age zero \
         (stored {written}, caller wrote {CALLER_CONFIDENCE})",
    );

    assert_eq!(
        tick(&unclamped_sweep(&fx), &fx),
        1,
        "the mixed row is swept"
    );
    let aged = statement_row(&fx.metadata, fact.statement).confidence;
    let expected_swept = ENTRY_CONFIDENCE * (-180.0_f32 / 365.0).exp();
    assert!(
        (aged - expected_swept).abs() < 5e-3,
        "the prior sweep ages the score to ~{expected_swept}, got {aged}",
    );

    forget(
        &fx.metadata,
        fact.extractor_memory,
        forget_at,
        fact.statement,
    );
    let row = statement_row(&fx.metadata, fact.statement);
    assert_only_wire_entries_survive(&row, fact.extractor_memory);
    assert_aged_at_forget(row.confidence);
    assert!(row.confidence < aged, "FORGET ages past the prior sweep");

    // A fresh worker starts its scan at the first row.
    let sweep = unclamped_sweep(&fx);
    assert_eq!(
        tick(&sweep, &fx),
        0,
        "the sweep skips a row whose surviving evidence carries no confidence",
    );
    for _ in 0..10 {
        tick(&sweep, &fx);
    }
    let frozen = statement_row(&fx.metadata, fact.statement).confidence;
    assert_eq!(
        frozen, row.confidence,
        "later sweeps leave the score frozen"
    );
    assert!(
        (frozen - CALLER_CONFIDENCE).abs() > 0.1,
        "the frozen score differs from the caller's original (got {frozen})",
    );
}

#[test]
fn forgetting_without_a_prior_sweep_freezes_the_aggregate_aged_to_forget() {
    let fx = fixture();
    let extracted_at = *EXTRACTED_AT;
    let forget_at = extracted_at + FACT_TAU_NS;
    let fact = seed_mixed_fact(&fx.metadata, extracted_at);
    let written = statement_row(&fx.metadata, fact.statement).confidence;
    assert!((written - ENTRY_CONFIDENCE).abs() < 1e-6);

    forget(
        &fx.metadata,
        fact.extractor_memory,
        forget_at,
        fact.statement,
    );
    let row = statement_row(&fx.metadata, fact.statement);
    assert_only_wire_entries_survive(&row, fact.extractor_memory);
    assert_aged_at_forget(row.confidence);

    let sweep = unclamped_sweep(&fx);
    assert_eq!(tick(&sweep, &fx), 0, "the sweep skips the wire-only row");
    for _ in 0..10 {
        tick(&sweep, &fx);
    }
    assert_eq!(
        statement_row(&fx.metadata, fact.statement).confidence,
        row.confidence,
        "later sweeps leave the score frozen",
    );
}
