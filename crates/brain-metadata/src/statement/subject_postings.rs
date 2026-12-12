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

use super::StatementEligibility;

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
    if row.subject_kind != subject_kind_byte::ENTITY {
        return None;
    }
    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let eligible = StatementEligibility::of(row, scope)?;
    let key = (
        row.namespace_id,
        row.space_id_bytes,
        row.subject_entity_bytes,
        row.extracted_at_unix_nanos,
        row.statement_id_bytes,
    );
    Some((key, eligible.source().to_be_bytes()))
}
