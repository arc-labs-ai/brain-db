//! The confidence sweep must not recompute a statement whose evidence
//! carries no per-entry metadata.
//!
//! A statement asserted over the wire (`POST /v1/statements`,
//! `STATEMENT_CREATE`) cites its evidence by memory id only: the wire
//! encoding has no per-entry confidence or timestamp, so
//! `evidence_ref_from_wire` fills every entry with `confidence_milli = 0`
//! and `timestamp_unix_nanos = 0`. The write path recognises that shape
//! and keeps the caller's statement-level confidence instead of
//! aggregating. The sweep recomputes the same rows unconditionally, and
//! noisy-OR over zero-confidence evidence is `0`, so the sweep walks
//! every wire-written statement's confidence to the floor.

use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use brain_core::{
    Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, SessionId,
    Statement, StatementId, StatementKind, StatementObject, SubjectRef,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::{statement_create, statement_get};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_workers::{ConfidenceSweepKnobs, ConfidenceSweepWorker, WorkerContext};

const NS_PER_DAY: u64 = 86_400 * 1_000_000_000;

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
    /// The resolver the worker is constructed over — the same one the
    /// context carries, so the sweep reaches `metadata`.
    stores: brain_planner::executor::context::NamespaceStores,
    ctx: WorkerContext,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();

    let dispatcher: Arc<dyn Dispatcher> = Arc::new(NoopDispatcher);

    let fx = brain_workers::test_support::shard_fixture(dir.path(), dispatcher);
    // The store the sweep reaches, not the shard store.
    let metadata = fx.tenant.clone();
    let executor = fx.executor;

    let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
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

/// Evidence memories reside in the statement's namespace and space.
fn seed_evidence_memory(wtxn: &redb::WriteTransaction, id: MemoryId, created_at: u64) -> MemoryId {
    let scope = scope();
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

/// Seed a Fact whose inline evidence is exactly what
/// `brain_protocol::evidence_ref_from_wire` produces for
/// `EvidenceRefWire::Inline([memory_id])`: one entry, no per-entry
/// metadata. `caller_confidence` is the statement-level value the wire
/// request carried.
fn seed_wire_written_fact(
    metadata: &Arc<MetadataDb>,
    extracted_at: u64,
    caller_confidence: f32,
) -> StatementId {
    let wtxn = metadata.statement_write_txn().unwrap();
    let subj = EntityId::new();
    let obj = EntityId::new();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            subj,
            EntityType::PERSON_ID,
            "Subject".into(),
            "subject".into(),
            extracted_at,
        ),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            obj,
            EntityType::PERSON_ID,
            "Object".into(),
            "object".into(),
            extracted_at,
        ),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    let pred = predicate_intern_or_get(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "asserted_over_http",
        0,
        extracted_at,
    )
    .unwrap();

    // The wire shape: a memory id and nothing else.
    let evidence = EvidenceRef::inline_from_slice(&[EvidenceEntry {
        memory_id: seed_evidence_memory(
            &wtxn,
            MemoryId::pack(1, SessionId::DEFAULT.into(), 0),
            extracted_at,
        ),
        source_group: brain_core::SourceGroup::from_group_id(1),
        confidence_milli: 0,
        timestamp_unix_nanos: 0,
        extractor_id: ExtractorId::from(0),
    }]);
    let s = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subj),
        pred,
        StatementObject::Entity(obj),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        caller_confidence,
        evidence,
        ExtractorId::from(0),
        extracted_at,
        1,
    );
    let id = statement_create(&wtxn, scope(), SessionId::DEFAULT, &s, extracted_at).unwrap();
    wtxn.commit().unwrap();
    id
}

fn read_confidence(metadata: &Arc<MetadataDb>, id: StatementId) -> f32 {
    let rtxn = metadata.read_txn().unwrap();
    statement_get(&rtxn, id).unwrap().unwrap().confidence
}

fn now_unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

/// The write path's guard, restated: a wire-shaped citation leaves the
/// caller's confidence alone.
#[test]
fn the_write_path_keeps_the_callers_confidence() {
    let fx = fixture();
    let extracted_at = now_unix_nanos().saturating_sub(2 * NS_PER_DAY);
    let id = seed_wire_written_fact(&fx.metadata, extracted_at, 0.9);
    assert!(
        (read_confidence(&fx.metadata, id) - 0.9).abs() < 1e-6,
        "write path aggregated metadata-free evidence",
    );
}

/// One sweep tick must leave a wire-written statement's confidence where
/// the caller put it. The sweep's own target for such a row is
/// `1 - (1 - 0) = 0`, so without the write path's guard it moves the row
/// by `max_change_per_tick`.
#[test]
fn one_tick_does_not_move_a_wire_written_statement() {
    let fx = fixture();
    let extracted_at = now_unix_nanos().saturating_sub(2 * NS_PER_DAY);
    let id = seed_wire_written_fact(&fx.metadata, extracted_at, 0.9);

    let worker = ConfidenceSweepWorker::new(fx.stores.clone());
    let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
    let after = read_confidence(&fx.metadata, id);
    assert_eq!(
        updated, 0,
        "sweep recomputed a statement whose evidence carries no per-entry metadata \
         (confidence 0.9 -> {after})",
    );
    assert!(
        (after - 0.9).abs() < 1e-6,
        "sweep moved a wire-written statement's confidence to {after}",
    );
}

/// The blast radius: repeated ticks drive the row to the floor, which is
/// loss of the only confidence value the row ever had.
#[test]
fn repeated_ticks_do_not_drive_a_wire_written_statement_to_zero() {
    let fx = fixture();
    let extracted_at = now_unix_nanos().saturating_sub(2 * NS_PER_DAY);
    let id = seed_wire_written_fact(&fx.metadata, extracted_at, 0.9);

    let worker =
        ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs::default());
    for _ in 0..60 {
        let _ = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
    }
    let after = read_confidence(&fx.metadata, id);
    assert!(
        after > 0.5,
        "60 sweep ticks took a wire-written statement from 0.9 to {after}",
    );
}

/// Seed a Fact citing two memories: one carrying real per-entry
/// metadata, one in the metadata-free wire shape. `extracted_at` is
/// both the statement's extraction time and the metadata-carrying
/// entry's timestamp, so the write path's aggregation at creation
/// sees that entry at age zero.
fn seed_mixed_evidence_fact(
    metadata: &Arc<MetadataDb>,
    extracted_at: u64,
    entry_confidence: f32,
) -> StatementId {
    let wtxn = metadata.statement_write_txn().unwrap();
    let subj = EntityId::new();
    let obj = EntityId::new();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            subj,
            EntityType::PERSON_ID,
            "Subject".into(),
            "subject".into(),
            extracted_at,
        ),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            obj,
            EntityType::PERSON_ID,
            "Object".into(),
            "object".into(),
            extracted_at,
        ),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    let pred = predicate_intern_or_get(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "asserted_with_mixed_evidence",
        0,
        extracted_at,
    )
    .unwrap();

    let evidence = EvidenceRef::inline_from_slice(&[
        EvidenceEntry::from_parts(
            seed_evidence_memory(
                &wtxn,
                MemoryId::pack(2, SessionId::DEFAULT.into(), 0),
                extracted_at,
            ),
            brain_core::SourceGroup::from_group_id(1),
            entry_confidence,
            extracted_at,
            ExtractorId::from(0),
        ),
        EvidenceEntry {
            memory_id: seed_evidence_memory(
                &wtxn,
                MemoryId::pack(3, SessionId::DEFAULT.into(), 0),
                extracted_at,
            ),
            source_group: brain_core::SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: 0,
            extractor_id: ExtractorId::from(0),
        },
    ]);
    let s = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subj),
        pred,
        StatementObject::Entity(obj),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        entry_confidence,
        evidence,
        ExtractorId::from(0),
        extracted_at,
        1,
    );
    let id = statement_create(&wtxn, scope(), SessionId::DEFAULT, &s, extracted_at).unwrap();
    wtxn.commit().unwrap();
    id
}

/// Mixed evidence is still swept. A zero-confidence entry contributes
/// a noisy-OR factor of one, so it neither blocks the recomputation
/// its metadata-carrying sibling needs nor drags the result to zero.
#[test]
fn mixed_evidence_is_still_recomputed_and_does_not_collapse() {
    let fx = fixture();
    let extracted_at = now_unix_nanos().saturating_sub(365 * NS_PER_DAY);
    let id = seed_mixed_evidence_fact(&fx.metadata, extracted_at, 0.9);
    let before = read_confidence(&fx.metadata, id);
    assert!(
        (before - 0.9).abs() < 1e-6,
        "write path mis-aggregated mixed evidence",
    );

    let worker = ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
        max_per_tick: 64,
        min_age_seconds: 0,
        min_drift_for_write: 0.001,
        max_change_per_tick: 0.0,
    });
    let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
    assert_eq!(
        updated, 1,
        "sweep skipped a row whose evidence is only partly metadata-carrying",
    );
    let after = read_confidence(&fx.metadata, id);
    let expected = 0.9 * (-1.0_f32).exp();
    assert!(
        (after - expected).abs() < 5e-3,
        "mixed evidence recomputed to {after}, expected ~{expected}",
    );
    assert!(
        after > 0.3,
        "the zero-confidence entry dragged the aggregate to {after}",
    );
}
