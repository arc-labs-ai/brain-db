//! The FORGET cascade must not recompute a statement whose surviving
//! evidence carries no per-entry metadata.
//!
//! A statement asserted over the wire (`POST /v1/statements`,
//! `STATEMENT_CREATE`) cites its evidence by memory id only: the wire
//! encoding has no per-entry confidence or timestamp, so every entry
//! lands with `confidence_milli = 0` and `timestamp_unix_nanos = 0`.
//! The write path recognises that shape and keeps the caller's
//! statement-level confidence instead of aggregating.
//!
//! Reverse-index rows (`STATEMENTS_BY_EVIDENCE_TABLE`) are written for
//! such a citation like any other, so the cascade reaches these rows.
//! Forgetting one of two cited memories leaves a non-empty evidence
//! list whose every entry reports zero confidence; noisy-OR over that
//! list is `0`, applied in full and at once — there is no minimum row
//! age and no per-tick ceiling on this path. The revert leg recomputes
//! the same way after re-attaching the dropped entry.

use brain_core::{
    Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, PredicateId,
    SessionId, Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
};
use brain_metadata::cascade::{cascade_forget_to_statements, cascade_revert_forget, UndoWriteCtx};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::statement::{OpenStatementRows, StatementMetadata};
use brain_metadata::DeclScope;
use brain_metadata::{
    entity_put_named, normalize_name, predicate_intern, statement_create, MetadataDb, RowScope,
};
use redb::ReadableTable;

/// One wall-clock for create, forget and revert, so per-entry decay is
/// identical in all three phases.
const NOW: u64 = 1_700_000_000_000_000_000;
/// Statement-level confidence the wire caller asserted.
const CALLER_CONFIDENCE: f32 = 0.9;
/// Confidence floor below which a statement that loses its last piece
/// of evidence is tombstoned.
const THRESHOLD: f32 = 0.2;
const BATCH: usize = 256;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let md = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, md)
}

fn put_entity(db: &MetadataDb, name: &str) -> EntityId {
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            NOW,
        ),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn intern_fact_pred(db: &MetadataDb, name: &str) -> PredicateId {
    let wtxn = db.write_txn().unwrap();
    let id = predicate_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        Some(StatementKind::Fact),
        /* object: Value */ 2u8,
        /* schema_version */ 1,
        "",
        /* stateful */ false,
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn memory_ids(db: &MetadataDb, n: usize) -> Vec<MemoryId> {
    let ids: Vec<_> = (0..n)
        .map(|i| MemoryId::pack((i as u16 + 1).into(), SessionId::DEFAULT.into(), 0))
        .collect();
    let wtxn = db.write_txn().unwrap();
    for memory in &ids {
        let row = MemoryMetadata::new_active(
            *memory,
            scope().namespace(),
            scope().space(),
            SessionId::DEFAULT,
            memory.slot(),
            memory.version(),
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            NOW,
        );
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&memory.to_be_bytes(), &row).unwrap();
        }
        memory_scope_index_put(
            &wtxn,
            scope().namespace_id,
            scope().space_id_bytes,
            memory.to_be_bytes(),
        )
        .unwrap();
    }
    wtxn.commit().unwrap();
    ids
}

/// Inline evidence in exactly the shape `evidence_ref_from_wire`
/// produces: a memory id and nothing else.
fn wire_evidence(ids: &[MemoryId]) -> EvidenceRef {
    let entries: Vec<EvidenceEntry> = ids
        .iter()
        .map(|m| EvidenceEntry {
            memory_id: *m,
            source_group: brain_core::SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: 0,
            extractor_id: ExtractorId::from(0),
        })
        .collect();
    EvidenceRef::inline_from_slice(&entries)
}

/// Create a Fact citing `ids` with the wire shape, carrying the
/// caller's statement-level confidence.
fn create_wire_written_fact(db: &MetadataDb, ids: &[MemoryId]) -> StatementId {
    let subject = put_entity(db, &format!("ada-{}", ids.len()));
    let pred = intern_fact_pred(db, &format!("knows_wire_{}", ids.len()));
    let wtxn = db.statement_write_txn().unwrap();
    let s = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        pred,
        StatementObject::Value(StatementValue::Text("asserted over http".into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        CALLER_CONFIDENCE,
        wire_evidence(ids),
        ExtractorId::from(0),
        NOW,
        1,
    );
    let id = statement_create(&wtxn, scope(), SessionId::DEFAULT, &s, NOW).unwrap();
    wtxn.commit().unwrap();
    id
}

fn statement_row(db: &MetadataDb, id: StatementId) -> StatementMetadata {
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_statement_rows().unwrap();
    let guard = t.get(&id.to_bytes()).unwrap().unwrap();
    guard.value()
}

fn soft_undo() -> Option<UndoWriteCtx> {
    Some(UndoWriteCtx {
        grace_expiry_unix_nanos: NOW + 3_600_000_000_000,
    })
}

/// The write path's guard, restated for a two-memory citation: a
/// wire-shaped citation leaves the caller's confidence alone.
#[test]
fn the_write_path_keeps_the_callers_confidence_over_two_citations() {
    let (_dir, db) = open_db();
    let mems = memory_ids(&db, 2);
    let stmt = create_wire_written_fact(&db, &mems);
    let conf = statement_row(&db, stmt).confidence;
    assert!(
        (conf - CALLER_CONFIDENCE).abs() < 1e-6,
        "write path aggregated metadata-free evidence (confidence {conf})",
    );
}

/// Forgetting one of two wire-shaped citations leaves one surviving
/// entry. The cascade's own target for that list is `1 - (1 - 0) = 0`,
/// so without the write path's guard the row loses the only confidence
/// value it ever had, in one step.
#[test]
fn forgetting_one_of_two_wire_citations_keeps_the_callers_confidence() {
    let (_dir, db) = open_db();
    let mems = memory_ids(&db, 2);
    let stmt = create_wire_written_fact(&db, &mems);

    let wtxn = db.statement_write_txn().unwrap();
    let summary =
        cascade_forget_to_statements(&wtxn, mems[0], THRESHOLD, BATCH, NOW + 1, None).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(summary.evidence_dropped.len(), 1);
    assert_eq!(summary.tombstoned_statement_ids.len(), 0);

    let row = statement_row(&db, stmt);
    assert_eq!(row.evidence_inline.len(), 1);
    assert!(
        (row.confidence - CALLER_CONFIDENCE).abs() < 1e-6,
        "cascade recomputed a statement whose surviving evidence carries no \
         per-entry metadata (confidence {CALLER_CONFIDENCE} -> {})",
        row.confidence,
    );
}

/// Reverting the soft FORGET re-attaches the dropped entry and
/// recomputes over the restored list — still metadata-free, so the
/// caller's confidence must survive the round trip.
#[test]
fn reverting_a_forgotten_wire_citation_keeps_the_callers_confidence() {
    let (_dir, db) = open_db();
    let mems = memory_ids(&db, 2);
    let stmt = create_wire_written_fact(&db, &mems);

    let wtxn = db.statement_write_txn().unwrap();
    let summary =
        cascade_forget_to_statements(&wtxn, mems[0], THRESHOLD, BATCH, NOW + 1, soft_undo())
            .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(summary.evidence_dropped.len(), 1);

    let wtxn = db.statement_write_txn().unwrap();
    let rsummary = cascade_revert_forget(&wtxn, scope(), mems[0], NOW + 2, BATCH).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(rsummary.statements_reverted, 1);

    let row = statement_row(&db, stmt);
    assert_eq!(row.evidence_inline.len(), 2);
    assert!(
        (row.confidence - CALLER_CONFIDENCE).abs() < 1e-6,
        "revert recomputed a statement whose restored evidence carries no \
         per-entry metadata (confidence {CALLER_CONFIDENCE} -> {})",
        row.confidence,
    );
}

/// Losing the last citation is evidence exhaustion, not a missing
/// aggregate: the row drops to zero and tombstones regardless of the
/// citation's shape.
#[test]
fn forgetting_the_sole_wire_citation_still_tombstones() {
    let (_dir, db) = open_db();
    let mems = memory_ids(&db, 1);
    let stmt = create_wire_written_fact(&db, &mems);

    let wtxn = db.statement_write_txn().unwrap();
    let summary =
        cascade_forget_to_statements(&wtxn, mems[0], THRESHOLD, BATCH, NOW + 1, None).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(summary.tombstoned_statement_ids.len(), 1);

    let row = statement_row(&db, stmt);
    assert!(row.is_tombstoned());
    assert!(row.evidence_inline.is_empty());
}

/// Create a Fact citing three memories: `ids[0]` carrying real per-entry metadata
/// timestamped at `NOW`, the rest in the metadata-free wire shape. The write path
/// aggregates such a list, and at `NOW` the metadata-carrying entry is unaged, so
/// the row lands at the caller's confidence.
fn create_mixed_evidence_fact(db: &MetadataDb, ids: &[MemoryId]) -> StatementId {
    let subject = put_entity(db, &format!("grace-{}", ids.len()));
    let pred = intern_fact_pred(db, &format!("knows_mixed_{}", ids.len()));
    let entries: Vec<EvidenceEntry> = ids
        .iter()
        .enumerate()
        .map(|(i, m)| {
            if i == 0 {
                EvidenceEntry::from_parts(
                    *m,
                    brain_core::SourceGroup::from_group_id(1),
                    CALLER_CONFIDENCE,
                    NOW,
                    ExtractorId::from(0),
                )
            } else {
                EvidenceEntry {
                    memory_id: *m,
                    source_group: brain_core::SourceGroup::from_group_id(1),
                    confidence_milli: 0,
                    timestamp_unix_nanos: 0,
                    extractor_id: ExtractorId::from(0),
                }
            }
        })
        .collect();
    let wtxn = db.statement_write_txn().unwrap();
    let s = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        pred,
        StatementObject::Value(StatementValue::Text("asserted over http".into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        CALLER_CONFIDENCE,
        EvidenceRef::inline_from_slice(&entries),
        ExtractorId::from(0),
        NOW,
        1,
    );
    let id = statement_create(&wtxn, scope(), SessionId::DEFAULT, &s, NOW).unwrap();
    wtxn.commit().unwrap();
    id
}

/// A mixed surviving list is still recomputed. The metadata-carrying entry ages,
/// and the metadata-free entries contribute a noisy-OR factor of one rather than
/// dragging the aggregate to zero.
#[test]
fn forgetting_one_of_three_mixed_citations_recomputes_over_the_survivors() {
    let (_dir, db) = open_db();
    let mems = memory_ids(&db, 3);
    let stmt = create_mixed_evidence_fact(&db, &mems);
    assert!(
        (statement_row(&db, stmt).confidence - CALLER_CONFIDENCE).abs() < 1e-6,
        "write path mis-aggregated mixed evidence (confidence {})",
        statement_row(&db, stmt).confidence,
    );

    let one_fact_tau_ns: u64 = 365 * 86_400 * 1_000_000_000;
    let forget_at = NOW + one_fact_tau_ns;
    let wtxn = db.statement_write_txn().unwrap();
    let summary =
        cascade_forget_to_statements(&wtxn, mems[2], THRESHOLD, BATCH, forget_at, None).unwrap();
    wtxn.commit().unwrap();

    assert_eq!(summary.evidence_dropped.len(), 1);
    assert_eq!(summary.tombstoned_statement_ids.len(), 0);
    let row = statement_row(&db, stmt);
    assert_eq!(row.evidence_inline.len(), 2);
    let expected = CALLER_CONFIDENCE * (-1.0_f32).exp();
    assert!(
        (row.confidence - expected).abs() < 5e-3,
        "cascade skipped a mixed surviving list (confidence {}, expected ~{expected})",
        row.confidence,
    );
    assert!(
        row.confidence > 0.3,
        "a metadata-free survivor dragged the aggregate to {}",
        row.confidence,
    );
}

// ---------------------------------------------------------------------------
// Entity fixtures.
//
// An entity is created BY a mention: the identity row carries only the
// name tag, and the spelling is sealed under the writing subject's data
// key. A fixture therefore needs a key source and a contributing
// subject, even when all it wants is for an entity to exist.
