use brain_core::{EntityId, MemoryId, StatementId};
use redb::{
    ReadOnlyTable, ReadTransaction, ReadableTable, StorageError, TableDefinition, TableError,
    WriteTransaction,
};

use crate::space_stats::{StatementChange, StatementIndexMaintainer};
use crate::tables::{
    scope::RowScope,
    statement::{subject_kind_byte, StatementMetadata},
};

use super::live::has_no_withdrawal;

pub type SubjectPostingKey = (u32, [u8; 16], [u8; 16], u64, [u8; 16]);

pub const SUBJECT_POSTINGS_TABLE: TableDefinition<'static, SubjectPostingKey, [u8; 16]> =
    TableDefinition::new("subject_postings");

pub struct SubjectPosting {
    statement: StatementId,
    source: MemoryId,
    extracted_at: u64,
}

impl SubjectPosting {
    pub fn statement(&self) -> StatementId {
        self.statement
    }

    pub fn source(&self) -> MemoryId {
        self.source
    }

    pub fn extracted_at(&self) -> u64 {
        self.extracted_at
    }
}

pub struct SubjectPostings {
    table: ReadOnlyTable<SubjectPostingKey, [u8; 16]>,
}

impl SubjectPostings {
    pub fn open(rtxn: &ReadTransaction) -> Result<Self, TableError> {
        Ok(Self {
            table: rtxn.open_table(SUBJECT_POSTINGS_TABLE)?,
        })
    }

    pub fn newest_first(
        &self,
        scope: RowScope,
        subject: EntityId,
    ) -> Result<impl Iterator<Item = Result<SubjectPosting, StorageError>> + '_, StorageError> {
        let ns = scope.namespace_id;
        let space = scope.space_id_bytes;
        let subject = subject.to_bytes();
        let start = (ns, space, subject, 0, [0; 16]);
        let end = (ns, space, subject, u64::MAX, [0xFF; 16]);
        Ok(self.table.range(start..=end)?.rev().map(|entry| {
            let (key, source) = entry?;
            let (_, _, _, extracted_at, statement) = key.value();
            Ok(SubjectPosting {
                statement: StatementId::from_bytes(statement),
                source: MemoryId::from_be_bytes(source.value()),
                extracted_at,
            })
        }))
    }
}

pub struct SubjectPostingsMaintainer;

impl StatementIndexMaintainer for SubjectPostingsMaintainer {
    fn maintain(
        &self,
        txn: &WriteTransaction,
        change: &StatementChange,
    ) -> Result<(), StorageError> {
        let before = change.before().and_then(project);
        let after = change.after().and_then(project);
        if before == after {
            return Ok(());
        }

        let mut table = txn
            .open_table(SUBJECT_POSTINGS_TABLE)
            .map_err(|error| StorageError::Io(std::io::Error::other(error)))?;
        if let Some((key, _)) = before {
            if after.map(|(new_key, _)| new_key) != Some(key) {
                table.remove(key)?;
            }
        }
        if let Some((key, source)) = after {
            table.insert(key, source)?;
        }
        Ok(())
    }
}

fn project(row: &StatementMetadata) -> Option<(SubjectPostingKey, [u8; 16])> {
    if row.subject_kind != subject_kind_byte::ENTITY
        || (row.record_invalidated_at_unix_nanos.is_none() && !has_no_withdrawal(row))
    {
        return None;
    }
    let source = single_inline_source(row)?;
    let key = (
        row.namespace_id,
        row.space_id_bytes,
        row.subject_entity_bytes,
        row.extracted_at_unix_nanos,
        row.statement_id_bytes,
    );
    Some((key, source.to_be_bytes()))
}

fn single_inline_source(row: &StatementMetadata) -> Option<MemoryId> {
    if row.evidence_overflow_id_bytes.is_some() {
        return None;
    }
    let [source] = row.evidence_inline.as_slice() else {
        return None;
    };
    let source = MemoryId::from_be_bytes(source.memory_id_bytes);
    (source.namespace().raw() == row.namespace_id).then_some(source)
}

#[cfg(test)]
mod tests {
    use brain_core::{
        EvidenceEntry, EvidenceRef, ExtractorId, Polarity, PredicateId, SourceGroup, Statement,
        StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
    };

    use super::*;
    use crate::statement::resolve::currency_byte;
    use crate::tables::statement::metadata_from_statement;

    const NAMESPACE: u32 = 7;
    const SPACE: [u8; 16] = [3; 16];
    const EXTRACTED_AT: u64 = 100;

    fn entity_statement_row() -> (StatementMetadata, (SubjectPostingKey, [u8; 16])) {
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
        let row = metadata_from_statement(&statement, RowScope::from_bytes(NAMESPACE, SPACE));
        let key = (
            NAMESPACE,
            SPACE,
            subject.to_bytes(),
            EXTRACTED_AT,
            statement_id.to_bytes(),
        );
        (row, (key, source.to_be_bytes()))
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
        assert_eq!(project(&row), Some(expected));
    }

    #[test]
    fn rejects_withdrawn_rows_without_invalidation_time() {
        for (case, withdraw) in withdrawal_cases() {
            let (mut row, _) = entity_statement_row();
            withdraw(&mut row);
            row.record_invalidated_at_unix_nanos = None;
            assert_eq!(project(&row), None, "{case}");
        }
    }

    #[test]
    fn retains_withdrawn_rows_with_invalidation_time() {
        for (case, withdraw) in withdrawal_cases() {
            let (mut row, expected) = entity_statement_row();
            withdraw(&mut row);
            row.record_invalidated_at_unix_nanos = Some(EXTRACTED_AT + 1);
            assert_eq!(project(&row), Some(expected), "{case}");
        }
    }

    #[test]
    fn rejects_evidence_overflow() {
        let (mut row, _) = entity_statement_row();
        row.evidence_overflow_id_bytes = Some([4; 16]);
        assert_eq!(project(&row), None);
    }

    #[test]
    fn rejects_two_inline_citations() {
        let (mut row, _) = entity_statement_row();
        let mut second = row.evidence_inline[0].clone();
        second.memory_id_bytes = MemoryId::pack(NAMESPACE, 12, 0).to_be_bytes();
        row.evidence_inline.push(second);
        assert_eq!(project(&row), None);
    }

    #[test]
    fn rejects_cross_namespace_citation() {
        let (mut row, _) = entity_statement_row();
        row.evidence_inline[0].memory_id_bytes = MemoryId::pack(NAMESPACE + 1, 11, 0).to_be_bytes();
        assert_eq!(project(&row), None);
    }

    #[test]
    fn rejects_non_entity_subject() {
        let (mut row, (_, source)) = entity_statement_row();
        row.subject_kind = subject_kind_byte::MEMORY;
        row.subject_entity_bytes = source;
        assert_eq!(project(&row), None);
    }
}
