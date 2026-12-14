use brain_core::{nodes::relation::GenericRelation, EntityId};
use redb::{ReadTransaction, StorageError, Table, Value, WriteTransaction};

use super::{record_graph_transition, GraphCensus, SpaceStatsError};
use crate::relation::ops::{GenericGraphRead, RelationOpError, SpaceRelation, DEFAULT_LIST_LIMIT};
use crate::tables::{
    entity::EntityMetadata, relation::RelationMetadata, scope::RowScope,
    statement::StatementMetadata,
};

trait GraphRow: for<'a> Value<SelfType<'a> = Self> + Sized + 'static {
    fn projection(&self) -> (RowScope, GraphCensus);
}

impl GraphRow for EntityMetadata {
    fn projection(&self) -> (RowScope, GraphCensus) {
        (self.scope(), GraphCensus::entity(self))
    }
}

impl GraphRow for RelationMetadata {
    fn projection(&self) -> (RowScope, GraphCensus) {
        (self.scope(), GraphCensus::relation(self))
    }
}

impl GraphRow for StatementMetadata {
    fn projection(&self) -> (RowScope, GraphCensus) {
        (self.scope(), GraphCensus::statement(self))
    }
}

trait RawGraphRow: GraphRow {}

impl RawGraphRow for EntityMetadata {}
impl RawGraphRow for RelationMetadata {}

impl SpaceRelation {
    /// Return directed, sense-labelled edges in the requested exact-space read scope.
    pub fn generic_graph_rows(
        &self,
        txn: &ReadTransaction,
        entity: EntityId,
        outgoing: bool,
        read: GenericGraphRead,
        limit: usize,
    ) -> Result<Vec<GenericRelation>, RelationOpError> {
        let cap = limit.min(DEFAULT_LIST_LIMIT);
        let mut rows = Vec::new();
        if cap == 0 {
            return Ok(rows);
        }
        self.visit_generic(txn, entity, outgoing, |row| {
            if read == GenericGraphRead::Graph || row.qualification.is_default_traversable() {
                rows.push(row);
            }
            rows.len() < cap
        })?;
        Ok(rows)
    }
}

pub trait GraphRowTable<Row> {
    fn put_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
        row: &Row,
    ) -> Result<(), StorageError>;

    fn remove_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
    ) -> Result<(), StorageError>;
}

impl<Row: RawGraphRow> GraphRowTable<Row> for Table<'_, [u8; 16], Row> {
    fn put_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
        row: &Row,
    ) -> Result<(), StorageError> {
        let before = self.insert(key, row)?.map(|previous| previous.value());
        maintain_put(txn, before.as_ref(), row)
    }

    fn remove_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
    ) -> Result<(), StorageError> {
        maintain_remove(txn, self.remove(key)?.map(|row| row.value()).as_ref())
    }
}

fn maintain_put<Row: GraphRow>(
    txn: &WriteTransaction,
    before: Option<&Row>,
    row: &Row,
) -> Result<(), StorageError> {
    let (scope, after) = row.projection();
    let before = match before.map(GraphRow::projection) {
        Some((previous_scope, before)) if previous_scope == scope => before,
        Some((previous_scope, before)) => {
            update(txn, previous_scope, before, GraphCensus::default())?;
            GraphCensus::default()
        }
        None => GraphCensus::default(),
    };
    update(txn, scope, before, after)
}

fn maintain_remove<Row: GraphRow>(
    txn: &WriteTransaction,
    previous: Option<&Row>,
) -> Result<(), StorageError> {
    if let Some(previous) = previous {
        let (scope, before) = previous.projection();
        update(txn, scope, before, GraphCensus::default())?;
    }
    Ok(())
}

fn update(
    txn: &WriteTransaction,
    scope: RowScope,
    before: GraphCensus,
    after: GraphCensus,
) -> Result<(), StorageError> {
    record_graph_transition(txn, scope, before, after).map_err(stats_storage_error)
}

pub fn stats_storage_error(error: SpaceStatsError) -> StorageError {
    match error {
        SpaceStatsError::Storage(error)
        | SpaceStatsError::Table(redb::TableError::Storage(error)) => error,
        error => StorageError::Io(std::io::Error::other(error)),
    }
}

#[path = "statement_transaction.rs"]
mod statement_transaction;

pub use statement_transaction::{
    materialize_statement_rows, statement_snapshot, OpenStatementRows, ResidentStatementChanges,
    ResidentStatementIndexMaintainer, StatementChange, StatementIndexMaintainer,
    StatementMaintainers, StatementRowWriter, StatementWriteTransaction,
};
