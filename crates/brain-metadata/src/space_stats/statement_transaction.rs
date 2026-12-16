use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashSet};
use std::ops::Deref;
use std::sync::Arc;

use redb::{
    AccessGuard, CommitError, Database, ReadOnlyTable, ReadTransaction, ReadableTable,
    StorageError, Table, TableDefinition, TableError, TransactionError, WriteTransaction,
};

use super::{maintain_put, maintain_remove, records_identity};

use brain_core::MemoryId;
use brain_storage::SpaceIdentity;

use crate::tables::{
    apply_memory_count_delta,
    scope::RowScope,
    space::{space_key, SPACES_TABLE},
    statement::{
        evidence_overflow_key, set_statement_evidence_interval, statement_evidence_key,
        StatementEvidenceInterval, StatementMetadata, EVIDENCE_OVERFLOW_TABLE,
        STATEMENTS_BY_EVIDENCE_TABLE,
    },
    MemoryCountDelta,
};
use crate::HistoryRetention;

/// The row images for a single statement write, in transaction write order.
pub struct StatementChange {
    before: Option<StatementMetadata>,
    after: Option<StatementMetadata>,
}

impl StatementChange {
    pub fn before(&self) -> Option<&StatementMetadata> {
        self.before.as_ref()
    }

    pub fn after(&self) -> Option<&StatementMetadata> {
        self.after.as_ref()
    }
}

pub trait StatementIndexMaintainer: Send + Sync {
    /// Apply the transition in the supplied transaction. Repeated puts during
    /// replay must leave the same index entries. Readers check full liveness
    /// even when the index uses row-only eligibility.
    fn maintain(
        &self,
        txn: &WriteTransaction,
        change: &StatementChange,
    ) -> Result<(), StorageError>;
}

pub trait ResidentStatementIndexMaintainer: Send + Sync {
    /// Apply a committed batch, in write order, or invalidate the indicated
    /// resident state so future reads rebuild it from durable rows.
    fn committed(&self, changes: &ResidentStatementChanges);
}

/// A transaction's resident work. Overflow can invalidate every resident
/// scope when the distinct affected scopes themselves exceed the bound.
pub enum ResidentStatementChanges {
    Changes(Vec<StatementChange>),
    InvalidateScopes(HashSet<RowScope>),
    InvalidateAll,
}

pub struct StatementMaintainers {
    transactional: Vec<Arc<dyn StatementIndexMaintainer>>,
    resident: Vec<Arc<dyn ResidentStatementIndexMaintainer>>,
    change_limit: usize,
}

impl std::fmt::Debug for StatementMaintainers {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.debug_struct("StatementMaintainers")
            .field("transactional_count", &self.transactional.len())
            .field("resident_count", &self.resident.len())
            .field("change_limit", &self.change_limit)
            .finish()
    }
}

impl StatementMaintainers {
    pub fn new(
        transactional: Vec<Arc<dyn StatementIndexMaintainer>>,
        resident: Vec<Arc<dyn ResidentStatementIndexMaintainer>>,
        change_limit: usize,
    ) -> Self {
        Self {
            transactional,
            resident,
            change_limit,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.transactional.is_empty() && self.resident.is_empty()
    }
}

#[derive(Debug, thiserror::Error)]
enum StatementCountError {
    #[error("statement {:032x} evidence overflow is missing", u128::from_be_bytes(*statement))]
    MissingOverflow { statement: [u8; 16] },
    #[error("statement scope does not match the registered records owner")]
    Scope,
}

pub struct StatementWriteTransaction {
    txn: WriteTransaction,
    history_retention: HistoryRetention,
    maintainers: Option<Arc<StatementMaintainers>>,
    resident: RefCell<Option<ResidentStatementChanges>>,
    failed: Cell<bool>,
}

impl StatementWriteTransaction {
    pub fn begin(
        db: &Database,
        maintainers: Option<&Arc<StatementMaintainers>>,
    ) -> Result<Self, TransactionError> {
        Self::begin_with_history_retention(db, maintainers, HistoryRetention::default())
    }

    pub fn begin_with_history_retention(
        db: &Database,
        maintainers: Option<&Arc<StatementMaintainers>>,
        history_retention: HistoryRetention,
    ) -> Result<Self, TransactionError> {
        Ok(Self {
            txn: db.begin_write()?,
            history_retention,
            maintainers: maintainers.cloned(),
            resident: RefCell::new(None),
            failed: Cell::new(false),
        })
    }

    #[must_use]
    pub fn history_retention(&self) -> HistoryRetention {
        self.history_retention
    }

    pub fn commit(self) -> Result<(), CommitError> {
        if self.failed.get() {
            return Err(CommitError::TransactionPoisoned);
        }
        self.txn.commit()?;
        if let (Some(maintainers), Some(changes)) = (self.maintainers, self.resident.into_inner()) {
            for maintainer in &maintainers.resident {
                maintainer.committed(&changes);
            }
        }
        Ok(())
    }

    pub fn abort(self) -> Result<(), StorageError> {
        self.txn.abort()
    }

    /// Set a posting using the statement's readability at the time of the edit.
    ///
    /// `row` must be the statement row currently stored in this transaction.
    /// For posting cleanup after physical removal, supply its key fields in
    /// an unreadable row image.
    pub fn set_statement_evidence(
        &self,
        row: &StatementMetadata,
        memory: [u8; 16],
        present: bool,
    ) -> Result<(), StorageError> {
        let result = (|| {
            let mut index = self
                .txn
                .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                .map_err(storage_error)?;
            let key = statement_evidence_key(row, memory);
            if index.get(key)?.is_some() == present {
                return Ok(());
            }
            if row.is_readable() {
                if let Some(identity) = self.count_identity(row.scope())? {
                    self.adjust_statement_count(
                        row.scope(),
                        identity,
                        memory,
                        if present { 1 } else { -1 },
                    )?;
                }
            }
            let interval = present
                .then(|| StatementEvidenceInterval::for_row(row))
                .flatten();
            set_statement_evidence_interval(&self.txn, key, interval).map_err(storage_error)?;
            if present {
                index.insert(key, ())?;
            } else {
                index.remove(key)?;
            }
            Ok(())
        })();
        result.inspect_err(|_| self.failed.set(true))
    }

    fn count_identity(&self, scope: RowScope) -> Result<Option<SpaceIdentity>, StorageError> {
        let Some(identity) = records_identity(&self.txn)? else {
            return Ok(None);
        };
        let spaces = self.txn.open_table(SPACES_TABLE).map_err(storage_error)?;
        if identity.space() != scope.space()
            || spaces
                .get(space_key(scope.namespace_id, scope.space_id_bytes))?
                .is_none()
        {
            return Err(storage_error(StatementCountError::Scope));
        }
        Ok(Some(identity))
    }

    fn adjust_statement_count(
        &self,
        scope: RowScope,
        identity: SpaceIdentity,
        memory: [u8; 16],
        delta: i64,
    ) -> Result<(), StorageError> {
        apply_memory_count_delta(
            &self.txn,
            scope,
            identity,
            MemoryId::from_be_bytes(memory),
            MemoryCountDelta::new(delta, 0, 0, 0, 0),
        )
        .map_err(storage_error)
    }

    // Posting edits precede the row's readability transition.
    fn maintain_evidence(
        &self,
        before: Option<&StatementMetadata>,
        after: Option<&StatementMetadata>,
    ) -> Result<(), StorageError> {
        let was_readable = before.is_some_and(StatementMetadata::is_readable);
        let is_readable = after.is_some_and(StatementMetadata::is_readable);
        let old_interval = before.and_then(StatementEvidenceInterval::for_row);
        let new_interval = after.and_then(StatementEvidenceInterval::for_row);
        let update_timeline = before.is_some() && old_interval != new_interval;
        let update_counts = was_readable != is_readable;
        if !update_timeline && !update_counts {
            return Ok(());
        }
        let Some(row) = after.or(before) else {
            return Ok(());
        };
        if row.evidence_inline.is_empty() && row.evidence_overflow_id_bytes.is_none() {
            return Ok(());
        }
        let count_identity = if update_counts {
            self.count_identity(row.scope())?
        } else {
            None
        };
        if !update_timeline && count_identity.is_none() {
            return Ok(());
        }
        let memories: BTreeSet<_> = if let Some(id) = row.evidence_overflow_id_bytes {
            let overflow = self
                .txn
                .open_table(EVIDENCE_OVERFLOW_TABLE)
                .map_err(storage_error)?;
            let entry = overflow
                .get(evidence_overflow_key(row.scope(), id))?
                .ok_or_else(|| {
                    storage_error(StatementCountError::MissingOverflow {
                        statement: row.statement_id_bytes,
                    })
                })?;
            entry.value().memory_ids.into_iter().collect()
        } else {
            row.evidence_inline
                .iter()
                .map(|entry| entry.memory_id_bytes)
                .collect()
        };
        let index = self
            .txn
            .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
            .map_err(storage_error)?;
        for memory in memories {
            if index.get(statement_evidence_key(row, memory))?.is_none() {
                continue;
            }
            if let Some(identity) = count_identity {
                self.adjust_statement_count(
                    row.scope(),
                    identity,
                    memory,
                    if is_readable { 1 } else { -1 },
                )?;
            }
            if update_timeline {
                set_statement_evidence_interval(
                    &self.txn,
                    statement_evidence_key(row, memory),
                    new_interval,
                )
                .map_err(storage_error)?;
            }
        }
        Ok(())
    }

    fn maintain(
        &self,
        before: Option<StatementMetadata>,
        after: Option<&StatementMetadata>,
    ) -> Result<(), StorageError> {
        let Some(maintainers) = &self.maintainers else {
            return Ok(());
        };
        let change = StatementChange {
            before,
            after: after.cloned(),
        };
        for maintainer in &maintainers.transactional {
            maintainer.maintain(&self.txn, &change)?;
        }
        if !maintainers.resident.is_empty() {
            let mut pending = self.resident.borrow_mut();
            pending
                .get_or_insert_with(|| ResidentStatementChanges::Changes(Vec::new()))
                .push(change, maintainers.change_limit);
        }
        Ok(())
    }
}

fn storage_error(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> StorageError {
    StorageError::Io(std::io::Error::other(error))
}

impl Deref for StatementWriteTransaction {
    type Target = WriteTransaction;

    fn deref(&self) -> &Self::Target {
        &self.txn
    }
}

impl ResidentStatementChanges {
    fn push(&mut self, change: StatementChange, limit: usize) {
        if let Self::Changes(changes) = self {
            if changes.len() < limit {
                changes.push(change);
                return;
            }
            let changes = std::mem::take(changes);
            *self = Self::InvalidateScopes(HashSet::new());
            for prior in &changes {
                self.add_scopes(prior, limit);
            }
        }
        self.add_scopes(&change, limit);
    }

    fn add_scopes(&mut self, change: &StatementChange, limit: usize) {
        let Self::InvalidateScopes(scopes) = self else {
            return;
        };
        for row in [change.before(), change.after()].into_iter().flatten() {
            let scope = row.scope();
            if !scopes.contains(&scope) {
                if scopes.len() == limit.max(1) {
                    *self = Self::InvalidateAll;
                    return;
                }
                scopes.insert(scope);
            }
        }
    }
}

const STATEMENTS_TABLE: TableDefinition<'static, [u8; 16], StatementMetadata> =
    TableDefinition::new("statements");

pub fn statement_snapshot(
    txn: &ReadTransaction,
) -> Result<ReadOnlyTable<[u8; 16], StatementMetadata>, TableError> {
    txn.open_table(STATEMENTS_TABLE)
}

pub trait OpenStatementRows {
    fn open_statement_rows(
        &self,
    ) -> Result<impl ReadableTable<[u8; 16], StatementMetadata>, TableError>;
}

impl OpenStatementRows for ReadTransaction {
    fn open_statement_rows(
        &self,
    ) -> Result<impl ReadableTable<[u8; 16], StatementMetadata>, TableError> {
        statement_snapshot(self)
    }
}

impl OpenStatementRows for WriteTransaction {
    fn open_statement_rows(
        &self,
    ) -> Result<impl ReadableTable<[u8; 16], StatementMetadata>, TableError> {
        self.open_table(STATEMENTS_TABLE)
    }
}

pub fn materialize_statement_rows(txn: &WriteTransaction) -> Result<(), TableError> {
    txn.open_table(STATEMENTS_TABLE).map(drop)
}

pub struct StatementRowWriter<'txn> {
    txn: &'txn StatementWriteTransaction,
    rows: Table<'txn, [u8; 16], StatementMetadata>,
}

impl StatementWriteTransaction {
    pub fn open_statement_rows_mut(&self) -> Result<StatementRowWriter<'_>, TableError> {
        Ok(StatementRowWriter {
            txn: self,
            rows: self.open_table(STATEMENTS_TABLE)?,
        })
    }
}

impl StatementRowWriter<'_> {
    pub fn get(
        &self,
        key: impl std::borrow::Borrow<[u8; 16]>,
    ) -> Result<Option<AccessGuard<'_, StatementMetadata>>, StorageError> {
        self.rows.get(key)
    }

    pub fn put_graph_row(
        &mut self,
        key: &[u8; 16],
        row: &StatementMetadata,
    ) -> Result<(), StorageError> {
        let result = (|| {
            let before = self.rows.insert(key, row)?.map(|previous| previous.value());
            self.txn.maintain_evidence(before.as_ref(), Some(row))?;
            maintain_put(self.txn, before.as_ref(), row)?;
            self.txn.maintain(before, Some(row))
        })();
        result.inspect_err(|_| self.txn.failed.set(true))
    }

    pub fn remove_graph_row(&mut self, key: &[u8; 16]) -> Result<(), StorageError> {
        let result = (|| {
            let before = self.rows.get(key)?.map(|previous| previous.value());
            if let Some(before) = before {
                self.txn.maintain_evidence(Some(&before), None)?;
                self.rows.remove(key)?;
                maintain_remove(self.txn, Some(&before))?;
                self.txn.maintain(Some(before), None)?;
            }
            Ok(())
        })();
        result.inspect_err(|_| self.txn.failed.set(true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::statement::metadata_from_statement;
    use crate::MetadataDb;
    use brain_core::{
        EvidenceRef, ExtractorId, MemoryId, Polarity, PredicateId, Statement, StatementId,
        StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
    };
    use redb::ReadableTableMetadata;
    use std::sync::Mutex;

    const POSTINGS: TableDefinition<'static, [u8; 16], u32> =
        TableDefinition::new("statement_maintenance_test_postings");

    const REFUSED_PREDICATE: u32 = 2;

    struct Postings;

    impl StatementIndexMaintainer for Postings {
        fn maintain(
            &self,
            txn: &WriteTransaction,
            change: &StatementChange,
        ) -> Result<(), StorageError> {
            let mut postings = txn
                .open_table(POSTINGS)
                .map_err(|error| StorageError::Io(std::io::Error::other(error)))?;
            if let Some(before) = change.before() {
                postings.remove(before.statement_id_bytes)?;
            }
            if let Some(after) = change.after() {
                postings.insert(after.statement_id_bytes, after.predicate_id)?;
                if after.predicate_id == REFUSED_PREDICATE {
                    return Err(StorageError::Io(std::io::Error::other("posting refused")));
                }
            }
            Ok(())
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Publication {
        Rows(Vec<[u8; 16]>),
        Invalidated(HashSet<RowScope>),
        InvalidatedAll,
    }

    struct ObserveCommit {
        db: std::sync::Weak<MetadataDb>,
        publications: Arc<Mutex<Vec<Publication>>>,
    }

    impl ResidentStatementIndexMaintainer for ObserveCommit {
        fn committed(&self, changes: &ResidentStatementChanges) {
            let db = self.db.upgrade().unwrap();
            let snapshot = db.read_txn().unwrap();
            let postings = snapshot.open_table(POSTINGS).unwrap();
            let publication = match changes {
                ResidentStatementChanges::Changes(changes) => Publication::Rows(
                    changes
                        .iter()
                        .map(|change| {
                            let row = change.after().unwrap();
                            assert_eq!(
                                postings
                                    .get(row.statement_id_bytes)
                                    .unwrap()
                                    .unwrap()
                                    .value(),
                                row.predicate_id
                            );
                            row.statement_id_bytes
                        })
                        .collect(),
                ),
                ResidentStatementChanges::InvalidateScopes(scopes) => {
                    assert!(!postings.is_empty().unwrap());
                    Publication::Invalidated(scopes.clone())
                }
                ResidentStatementChanges::InvalidateAll => Publication::InvalidatedAll,
            };
            self.publications.lock().unwrap().push(publication);
        }
    }

    fn fixture(
        limit: usize,
    ) -> (
        tempfile::TempDir,
        Arc<MetadataDb>,
        Arc<Mutex<Vec<Publication>>>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let publications = Arc::new(Mutex::new(Vec::new()));
        let db = Arc::new_cyclic(|db_ref| {
            db.with_statement_maintainers(Arc::new(StatementMaintainers::new(
                vec![Arc::new(Postings)],
                vec![Arc::new(ObserveCommit {
                    db: db_ref.clone(),
                    publications: publications.clone(),
                })],
                limit,
            )))
        });
        (dir, db, publications)
    }

    fn row() -> StatementMetadata {
        let row = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Memory(MemoryId::from_raw(1)),
            PredicateId::from(1),
            StatementObject::Value(StatementValue::Text("claim".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1,
            1,
        );
        metadata_from_statement(&row, RowScope::from_bytes(0, [2; 16]))
    }

    fn put(txn: &StatementWriteTransaction, row: &StatementMetadata) {
        txn.open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&row.statement_id_bytes, row)
            .unwrap();
    }

    #[test]
    fn memories_statement_asof_index_bounded() {
        use crate::statement::StatementEligibility;
        use crate::tables::statement::{memory_statement_ids_as_of_with, EvidenceEntryRow};

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let target = MemoryId::from_raw(1);
        let scope = row().scope();
        let make_row = |memory: MemoryId, recorded_at| {
            let mut row = row();
            row.extracted_at_unix_nanos = recorded_at;
            row.evidence_inline.push(EvidenceEntryRow {
                memory_id_bytes: memory.to_be_bytes(),
                source_group_id: 1,
                confidence_milli: 900,
                timestamp_unix_nanos: recorded_at,
                extractor_id: 0,
            });
            row
        };
        let insert = |txn: &StatementWriteTransaction, row: &StatementMetadata| {
            put(txn, row);
            txn.set_statement_evidence(row, row.evidence_inline[0].memory_id_bytes, true)
                .unwrap();
        };
        let check = |as_of, limit| {
            let txn = db.read_txn().unwrap();
            let rows = txn.open_statement_rows().unwrap();
            let mut expected: Vec<_> = rows
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().1.value())
                .filter(|row| {
                    StatementEligibility::at(row, scope, as_of).is_some()
                        && row
                            .evidence_inline
                            .iter()
                            .any(|entry| entry.memory_id_bytes == target.to_be_bytes())
                })
                .map(|row| (row.extracted_at_unix_nanos, row.statement_id_bytes))
                .collect();
            expected.sort_unstable_by(|left, right| right.cmp(left));
            let expected: Vec<_> = expected
                .into_iter()
                .take(limit)
                .map(|(_, id)| StatementId::from_bytes(id))
                .collect();
            let mut visited = 0;
            let actual =
                memory_statement_ids_as_of_with(&txn, scope, target, as_of, limit, || visited += 1)
                    .unwrap();
            assert_eq!(actual, expected, "as_of={as_of}, limit={limit}");
            (actual, visited)
        };

        let txn = db.statement_write_txn().unwrap();
        for memory in 2..=10 {
            insert(&txn, &make_row(MemoryId::from_raw(memory), 35));
        }
        let mut original = make_row(target, 10);
        let survivor = make_row(target, 11);
        let replacement = make_row(target, 40);
        insert(&txn, &original);
        insert(&txn, &survivor);
        txn.commit().unwrap();

        for (start, fan_out) in [(2, 5), (5, 20)] {
            let mut added = Vec::new();
            let txn = db.statement_write_txn().unwrap();
            for ordinal in start..fan_out {
                let row = make_row(target, 12 + ordinal);
                insert(&txn, &row);
                added.push(row);
            }
            txn.commit().unwrap();
            assert_eq!(check(37, 100).0.len(), fan_out as usize);
            assert_eq!(check(39, 2).1, 2);

            let txn = db.statement_write_txn().unwrap();
            for mut row in added {
                row.record_invalidated_at_unix_nanos = Some(38);
                put(&txn, &row);
            }
            txn.commit().unwrap();
            assert_eq!(check(39, 2).1, 2);
        }

        let txn = db.statement_write_txn().unwrap();
        original.record_invalidated_at_unix_nanos = Some(40);
        original.superseded_by_bytes = Some(replacement.statement_id_bytes);
        put(&txn, &original);
        insert(&txn, &replacement);
        txn.commit().unwrap();
        assert_eq!(check(39, 2).0[1].to_bytes(), original.statement_id_bytes);
        assert_eq!(check(40, 2).0[0].to_bytes(), replacement.statement_id_bytes);
        assert_eq!(check(40, 2).0.len(), 2);
        assert_eq!(check(40, 0).1, 0);

        let txn = db.statement_write_txn().unwrap();
        txn.set_statement_evidence(&survivor, target.to_be_bytes(), false)
            .unwrap();
        txn.open_statement_rows_mut()
            .unwrap()
            .remove_graph_row(&survivor.statement_id_bytes)
            .unwrap();
        txn.open_statement_rows_mut()
            .unwrap()
            .remove_graph_row(&replacement.statement_id_bytes)
            .unwrap();
        txn.commit().unwrap();
        assert_eq!(check(39, 20).0[0].to_bytes(), original.statement_id_bytes);
        assert!(check(40, 20).0.is_empty());
    }

    #[test]
    fn memories_statement_asof_count() {
        use crate::tables::statement::{
            memory_statement_ids_as_of, memory_statements_as_of, purge_statement_evidence_as_of,
            statement_evidence_as_of_row_counts, EvidenceEntryRow,
        };

        for fan_out in [5, 20] {
            let (_dir, db, _) = fixture(fan_out);
            let target = MemoryId::from_raw(1);
            let scope = row().scope();
            let snapshot = db.read_txn().unwrap();
            assert_eq!(
                memory_statements_as_of(&snapshot, scope, target, 0, 2)
                    .unwrap()
                    .total(),
                0
            );
            drop(snapshot);

            let txn = db.statement_write_txn().unwrap();
            let mut statements = Vec::new();
            for ordinal in 0..fan_out {
                let start = match ordinal {
                    1 => 41,
                    ordinal if ordinal == fan_out - 1 => u64::MAX,
                    ordinal => 10 + ordinal as u64,
                };
                let mut statement = row();
                statement.extracted_at_unix_nanos = start;
                statement.evidence_inline.push(EvidenceEntryRow {
                    memory_id_bytes: target.to_be_bytes(),
                    source_group_id: 1,
                    confidence_milli: 900,
                    timestamp_unix_nanos: start,
                    extractor_id: 0,
                });
                put(&txn, &statement);
                txn.set_statement_evidence(&statement, target.to_be_bytes(), true)
                    .unwrap();
                statements.push(statement);
            }
            txn.commit().unwrap();

            let txn = db.statement_write_txn().unwrap();
            statements[0].record_invalidated_at_unix_nanos = Some(40);
            let successor = statements[1].statement_id_bytes;
            statements[0].superseded_by_bytes = Some(successor);
            put(&txn, &statements[0]);
            let empty_start = statements[2].extracted_at_unix_nanos;
            statements[2].record_invalidated_at_unix_nanos = Some(empty_start);
            put(&txn, &statements[2]);
            txn.commit().unwrap();

            let snapshot = db.read_txn().unwrap();
            let original = StatementId::from_bytes(statements[0].statement_id_bytes);
            let replacement = StatementId::from_bytes(successor);
            let instants = [0, 9, empty_start - 1, 39, 40, 41, u64::MAX - 1]
                .into_iter()
                .chain(statements.iter().map(|row| row.extracted_at_unix_nanos));
            for as_of in instants {
                let full = memory_statement_ids_as_of(&snapshot, scope, target, as_of, usize::MAX)
                    .unwrap();
                for limit in [0, 2, fan_out] {
                    let page =
                        memory_statements_as_of(&snapshot, scope, target, as_of, limit).unwrap();
                    assert_eq!(
                        page.total(),
                        full.len() as u64,
                        "fan_out={fan_out}, as_of={as_of}"
                    );
                    assert_eq!(page.ids(), &full[..full.len().min(limit)]);
                }
                if as_of == 39 || as_of == 40 {
                    let expected = if as_of == 39 {
                        fan_out - 3
                    } else {
                        fan_out - 4
                    };
                    assert_eq!(full.len(), expected);
                    assert_eq!(full.contains(&original), as_of == 39);
                    assert!(!full.contains(&replacement));
                }
                if as_of == 41 {
                    assert!(full.contains(&replacement));
                }
            }
            let counts = statement_evidence_as_of_row_counts(&snapshot).unwrap();
            assert!(counts.iter().any(|&(table, count)| {
                table == "statement_evidence_as_of_counts" && count > 0
            }));
            drop(snapshot);

            let txn = db.write_txn().unwrap();
            purge_statement_evidence_as_of(&txn, scope).unwrap();
            txn.commit().unwrap();
            let snapshot = db.read_txn().unwrap();
            for (table, count) in statement_evidence_as_of_row_counts(&snapshot).unwrap() {
                assert_eq!(count, 0, "{table} still holds rows for the purged scope");
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn memories_count_statements_missing_overflow_refuses() {
        use crate::cascade::statement_cascade_overflow_tests::{
            assert_statement_counts, count_fixture, statement_row,
        };
        use crate::statement::{statement_retract, StatementOpError};
        use brain_core::TombstoneReason;

        let (_dir, db, identity, memories, id) = count_fixture(12);
        let row = statement_row(&db, id);
        let overflow = row.evidence_overflow_id_bytes.unwrap();
        assert_statement_counts(&db, identity, &memories, |_| 1);

        let txn = db.write_txn().unwrap();
        assert!(txn
            .open_table(EVIDENCE_OVERFLOW_TABLE)
            .unwrap()
            .remove(evidence_overflow_key(row.scope(), overflow))
            .unwrap()
            .is_some());
        txn.commit().unwrap();

        let txn = db.statement_write_txn().unwrap();
        let error = statement_retract(&txn, id, TombstoneReason::Retract, 2).unwrap_err();
        let StatementOpError::Storage(StorageError::Io(cause)) = error else {
            panic!("expected storage I/O error, got {error:?}");
        };
        assert!(matches!(
            cause.get_ref().and_then(|source| source.downcast_ref::<StatementCountError>()),
            Some(StatementCountError::MissingOverflow { statement }) if *statement == id.to_bytes()
        ));
        assert!(matches!(
            txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));
        assert!(statement_row(&db, id).is_readable());
        assert_statement_counts(&db, identity, &memories, |_| 1);
    }

    #[test]
    fn resident_statement_changes_follow_commit_not_abort() {
        let (_dir, db, publications) = fixture(2);
        let first = row();
        let second = row();
        let txn = db.statement_write_txn().unwrap();
        put(&txn, &first);
        put(&txn, &second);
        assert!(publications.lock().unwrap().is_empty());
        txn.commit().unwrap();
        let aborted = row();
        let txn = db.statement_write_txn().unwrap();
        put(&txn, &aborted);
        txn.abort().unwrap();

        let mut refused = row();
        refused.predicate_id = REFUSED_PREDICATE;
        let txn = db.statement_write_txn().unwrap();
        assert!(txn
            .open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&refused.statement_id_bytes, &refused)
            .is_err());
        assert!(matches!(
            txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));

        assert_eq!(
            *publications.lock().unwrap(),
            [Publication::Rows(vec![
                first.statement_id_bytes,
                second.statement_id_bytes
            ])]
        );
        let snapshot = db.read_txn().unwrap();
        let postings = snapshot.open_table(POSTINGS).unwrap();
        assert!(postings.get(aborted.statement_id_bytes).unwrap().is_none());
        assert!(postings.get(refused.statement_id_bytes).unwrap().is_none());
        let rows = statement_snapshot(&snapshot).unwrap();
        assert!(rows.get(refused.statement_id_bytes).unwrap().is_none());
    }

    #[test]
    fn oversized_statement_change_set_invalidates_instead_of_refusing() {
        for size in [2, 8] {
            let (_dir, db, publications) = fixture(1);
            let inserted: Vec<_> = (0..size).map(|_| row()).collect();
            let txn = db.statement_write_txn().unwrap();
            for row in &inserted {
                put(&txn, row);
            }
            txn.commit().unwrap();

            assert_eq!(
                *publications.lock().unwrap(),
                [Publication::Invalidated(HashSet::from([
                    inserted[0].scope()
                ]))]
            );
            let snapshot = db.read_txn().unwrap();
            let rows = statement_snapshot(&snapshot).unwrap();
            for row in &inserted {
                assert!(rows.get(row.statement_id_bytes).unwrap().is_some());
            }
        }
    }
}
