use brain_core::nodes::statement::EvidenceSpan;
use brain_core::{
    EvidenceEntry, EvidenceRef, ExtractorId, Polarity, PredicateId, SourceGroup, Statement,
    StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};

use super::list::statement_has_live_citation;
use crate::statement::resolve::currency_byte;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::statement::StatementMetadata;
use crate::tables::statement::{metadata_from_statement, subject_kind_byte};
use crate::{MetadataDb, RowScope};
use brain_core::{EntityId, MemoryId, MemoryKind, SessionId, StatementId};

const NAMESPACE: u32 = 7;
const SPACE: [u8; 16] = [3; 16];
const EXTRACTED_AT: u64 = 100;

fn entity_statement_row() -> (StatementMetadata, MemoryId) {
    let subject = EntityId::new();
    let statement_id = StatementId::new();
    let source = MemoryId::pack(NAMESPACE, 11, 0);
    let statement = Statement::new_root(
        statement_id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        PredicateId::from(1u32),
        StatementObject::Value(StatementValue::Text("coffee".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry {
            memory_id: source,
            source_group: SourceGroup::from_group_id(1),
            confidence_milli: 900,
            timestamp_unix_nanos: EXTRACTED_AT,
            extractor_id: ExtractorId::default(),
        }]),
        ExtractorId::default(),
        EXTRACTED_AT,
        1,
    );
    let mut row = metadata_from_statement(&statement, RowScope::from_bytes(NAMESPACE, SPACE));
    row.extend_canonical_citations(&[EvidenceSpan::whole(source, "citation").unwrap()]);
    (row, source)
}

fn eligible(row: &StatementMetadata, source: MemoryId, as_of: Option<u64>) -> bool {
    let root = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(root.path().join("records.redb")).unwrap();
    let txn = db.write_txn().unwrap();
    let scope = row.scope();
    let witness = MemoryMetadata::new_active(
        source,
        source.namespace(),
        scope.space(),
        SessionId::DEFAULT,
        1,
        1,
        None,
        TrustTier::Observed,
        MemoryKind::Episodic,
        [0; 16],
        0.5,
        8,
        1,
    );
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(source.to_be_bytes(), &witness)
        .unwrap();
    txn.commit().unwrap();
    let txn = db.read_txn().unwrap();
    let memories = txn.open_table(MEMORIES_TABLE).unwrap();
    let current = match as_of {
        Some(at) => super::StatementEligibility::at(row, scope, at).is_some(),
        None => super::has_no_withdrawal(row),
    };
    current && statement_has_live_citation(row, scope, &memories).unwrap()
}

type WithdrawalCase = (&'static str, fn(&mut StatementMetadata));

fn withdrawal_cases() -> [WithdrawalCase; 3] {
    [
        ("tombstoned", |row| row.tombstoned = 1),
        ("superseded", |row| {
            row.superseded_by_bytes = Some(StatementId::new().to_bytes());
        }),
        ("retracted", |row| row.currency = currency_byte::RETRACTED),
    ]
}

#[test]
fn projects_entity_with_one_local_citation() {
    let (row, expected) = entity_statement_row();
    assert!(eligible(&row, expected, None));
}

#[test]
fn rejects_withdrawn_rows_without_invalidation_time() {
    for (case, withdraw) in withdrawal_cases() {
        let (mut row, source) = entity_statement_row();
        withdraw(&mut row);
        row.record_invalidated_at_unix_nanos = None;
        assert!(!eligible(&row, source, None), "{case}");
    }
}

#[test]
fn rejects_withdrawn_rows_with_invalidation_time() {
    for (case, withdraw) in withdrawal_cases() {
        let (mut row, source) = entity_statement_row();
        withdraw(&mut row);
        row.record_invalidated_at_unix_nanos = Some(EXTRACTED_AT + 1);
        assert!(!eligible(&row, source, None), "{case}");
    }
}

#[test]
fn projects_checked_citation_with_contributor_overflow() {
    let (mut row, expected) = entity_statement_row();
    row.evidence_inline.clear();
    row.evidence_overflow_id_bytes = Some([4; 16]);
    assert!(eligible(&row, expected, None));
}

#[test]
fn projects_first_checked_source_with_two_contributors() {
    let (mut row, expected) = entity_statement_row();
    let mut second = row.evidence_inline[0].clone();
    second.memory_id_bytes = MemoryId::pack(NAMESPACE, 12, 0).to_be_bytes();
    row.evidence_inline.push(second);
    assert!(eligible(&row, expected, None));
}

#[test]
fn rejects_cross_namespace_citation() {
    let (row, _) = entity_statement_row();
    assert!(!eligible(&row, MemoryId::pack(NAMESPACE + 1, 11, 0), None));
}

#[test]
fn rejects_non_entity_subject() {
    let (mut row, source) = entity_statement_row();
    row.subject_kind = subject_kind_byte::MEMORY;
    row.subject_entity_bytes = source.to_be_bytes();
    assert!(!eligible(&row, source, None));
}
