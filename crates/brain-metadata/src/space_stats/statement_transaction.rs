use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::ops::Deref;
use std::sync::Arc;

use redb::{
    AccessGuard, CommitError, Database, ReadOnlyTable, ReadTransaction, ReadableTable,
    StorageError, Table, TableDefinition, TableError, TransactionError, WriteTransaction,
};

use super::{maintain_put, maintain_remove};

use crate::tables::{scope::RowScope, statement::StatementMetadata};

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

pub struct StatementWriteTransaction {
    txn: WriteTransaction,
    maintainers: Option<Arc<StatementMaintainers>>,
    resident: RefCell<Option<ResidentStatementChanges>>,
    failed: Cell<bool>,
}

impl StatementWriteTransaction {
    pub fn begin(
        db: &Database,
        maintainers: Option<&Arc<StatementMaintainers>>,
    ) -> Result<Self, TransactionError> {
        Ok(Self {
            txn: db.begin_write()?,
            maintainers: maintainers.cloned(),
            resident: RefCell::new(None),
            failed: Cell::new(false),
        })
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
            maintain_put(self.txn, before.as_ref(), row)?;
            self.txn.maintain(before, Some(row))
        })();
        result.inspect_err(|_| self.txn.failed.set(true))
    }

    pub fn remove_graph_row(&mut self, key: &[u8; 16]) -> Result<(), StorageError> {
        let result = (|| {
            if let Some(before) = self.rows.remove(key)?.map(|previous| previous.value()) {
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
