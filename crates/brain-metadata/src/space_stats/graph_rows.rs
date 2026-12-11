use redb::{StorageError, Table, Value, WriteTransaction};

use super::{record_graph_transition, GraphCensus, SpaceStatsError};
use crate::tables::{
    entity::EntityMetadata, relation::RelationMetadata, scope::RowScope,
    statement::StatementMetadata,
};

pub trait GraphRow: for<'a> Value<SelfType<'a> = Self> + Sized + 'static {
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

impl<Row: GraphRow> GraphRowTable<Row> for Table<'_, [u8; 16], Row> {
    fn put_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
        row: &Row,
    ) -> Result<(), StorageError> {
        let before = self.insert(key, row)?.map(|previous| previous.value());
        let (scope, after) = row.projection();
        let before = match before.as_ref().map(GraphRow::projection) {
            Some((previous_scope, before)) if previous_scope == scope => before,
            Some((previous_scope, before)) => {
                update(txn, previous_scope, before, GraphCensus::default())?;
                GraphCensus::default()
            }
            None => GraphCensus::default(),
        };
        update(txn, scope, before, after)
    }

    fn remove_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
    ) -> Result<(), StorageError> {
        if let Some(previous) = self.remove(key)? {
            let (scope, before) = previous.value().projection();
            update(txn, scope, before, GraphCensus::default())?;
        }
        Ok(())
    }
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
