//! Predicate-index coverage for restored source contributors.

use brain_core::{
    aggregate_confidence, ConfidenceConfig, Entity, EntityId, EntityType, EvidenceEntry,
    EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity, SessionId, SourceGroup, Statement,
    StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
    WriterChannel,
};
use brain_metadata::cascade::{
    cascade_forget_to_cited_statements, cascade_revert_forget, UndoWriteCtx,
};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::evidence::SourceEvidence;
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::tables::statement::{
    confidence_bucket, OpenStatementRows, STATEMENTS_BY_PREDICATE_TABLE,
};
use brain_metadata::{entity_put_named, statement_create, test_support, DeclScope, RowScope};
use redb::ReadableTable;

#[test]
fn restoring_scored_source_contributors_rekeys_the_predicate_bucket() {
    const NOW: u64 = 1_700_000_000_000_000_000;
    let dir = tempfile::tempdir().unwrap();
    let db = test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        test_support::FIXTURE_TYPE_NAMESPACE,
    );
    let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
    let source = MemoryId::pack(NamespaceId::SYSTEM.raw(), 1, 0);
    let remaining = MemoryId::pack(NamespaceId::SYSTEM.raw(), 2, 0);
    let subject = EntityId::new();
    let txn = db.write_txn().unwrap();
    for memory in [source, remaining] {
        test_support::write_memory(&txn, scope, memory).unwrap();
        test_support::write_memory_text(&txn, memory, "ada works at acme");
    }
    entity_put_named(
        &txn,
        &fixture_entity_keys(),
        scope,
        &Entity::new_active(
            subject,
            EntityType::PERSON_ID,
            "ada".into(),
            "ada".into(),
            NOW,
        ),
        Some(FIXTURE_SUBJECT),
        SessionId::NONE,
        source,
        NOW,
    )
    .unwrap();
    let predicate =
        predicate_intern_or_get(&txn, DeclScope::base("test"), "works_at", 0, NOW).unwrap();
    txn.commit().unwrap();

    let scored = |memory, group, confidence| {
        EvidenceEntry::from_parts(
            memory,
            SourceGroup::from_group_id(group),
            confidence,
            NOW,
            ExtractorId::default(),
        )
    };
    let entries = [
        scored(source, 1, 0.37),
        scored(source, 2, 0.71),
        scored(remaining, 3, 0.22),
    ];
    let kind = StatementKind::Fact;
    let expected = aggregate_confidence(&entries, NOW, kind, &ConfidenceConfig::standard());
    let statement = Statement::new_root(
        StatementId::new(),
        kind,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text("acme".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        expected,
        EvidenceRef::inline_from_slice(&entries),
        ExtractorId::default(),
        NOW,
        1,
    );
    let txn = db.statement_write_txn().unwrap();
    let citations = txn
        .authored_citations(scope, &statement, Some(&fixture_entity_keys()))
        .unwrap();
    let id = statement_create(&txn, scope, SessionId::NONE, &statement, NOW).unwrap();
    txn.attach_authored_citations(scope, id, &citations)
        .unwrap();
    let id = id.to_bytes();
    txn.commit().unwrap();

    let indexed_state = || {
        let read = db.read_txn().unwrap();
        let rows = read.open_statement_rows().unwrap();
        let row = rows.get(&id).unwrap().unwrap().value();
        let index = read.open_table(STATEMENTS_BY_PREDICATE_TABLE).unwrap();
        let key = |bucket, id| {
            (
                scope.namespace_id,
                scope.space_id_bytes,
                predicate.0,
                row.kind,
                bucket,
                id,
            )
        };
        let buckets: Vec<_> = index
            .range(key(0, [0; 16])..=key(u8::MAX, [u8::MAX; 16]))
            .unwrap()
            .filter_map(|entry| {
                let (key, posting) = entry.unwrap();
                (posting.value() == id).then(|| key.value().4)
            })
            .collect();
        (row.confidence, buckets)
    };
    let restored_bucket = confidence_bucket(expected);
    assert_eq!(indexed_state().1, vec![restored_bucket]);

    let txn = db.statement_write_txn().unwrap();
    SourceEvidence::withdraw(&txn, scope, source, false, NOW).unwrap();
    cascade_forget_to_cited_statements(
        &txn,
        scope,
        source,
        NOW,
        Some(UndoWriteCtx {
            grace_expiry_unix_nanos: NOW + 60_000_000_000,
        }),
    )
    .unwrap();
    txn.commit().unwrap();

    let (withdrawn, buckets) = indexed_state();
    let withdrawn_bucket = confidence_bucket(withdrawn);
    assert!(withdrawn < expected);
    assert_ne!(withdrawn_bucket, restored_bucket);
    assert_eq!(buckets, vec![withdrawn_bucket]);

    // Statement undo restores one contributor. Source restore restores the rest.
    let txn = db.statement_write_txn().unwrap();
    cascade_revert_forget(&txn, scope, source, NOW, 16).unwrap();
    txn.commit().unwrap();
    let (partial, buckets) = indexed_state();
    let partial_bucket = confidence_bucket(partial);
    assert!(withdrawn < partial && partial < expected);
    assert_ne!(partial_bucket, restored_bucket);
    assert_eq!(buckets, vec![partial_bucket]);

    let txn = db.statement_write_txn().unwrap();
    SourceEvidence::restore(&txn, scope, source, NOW).unwrap();
    txn.commit().unwrap();

    let (restored, buckets) = indexed_state();
    assert!((restored - expected).abs() < 1e-6);
    assert_eq!(buckets, vec![restored_bucket]);
}
