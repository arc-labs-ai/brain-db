//! Bounded memory-change positions for resident planning summaries.

use brain_core::{EntityId, MemoryId};
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableError, WriteTransaction};

use super::header::{SpaceStatsError, JOURNAL_MAX_ENTRIES};
use crate::RowScope;

type Scope = (u32, [u8; 16]);
type ChangeKey = (u32, [u8; 16], u32);

const HEADS: TableDefinition<Scope, u64> = TableDefinition::new("memory_facet_change_heads");
const CHANGES: TableDefinition<ChangeKey, (u64, bool, [u8; 16])> =
    TableDefinition::new("memory_facet_changes");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacetChange {
    Memory(MemoryId),
    Entity(EntityId),
}

impl FacetChange {
    fn encode(self, position: u64) -> (u64, bool, [u8; 16]) {
        match self {
            Self::Memory(id) => (position, false, id.to_be_bytes()),
            Self::Entity(id) => (position, true, id.to_bytes()),
        }
    }

    fn decode(is_entity: bool, id: [u8; 16]) -> Self {
        if is_entity {
            Self::Entity(EntityId::from_bytes(id))
        } else {
            Self::Memory(MemoryId::from_be_bytes(id))
        }
    }
}

fn key(scope: RowScope, position: u64) -> ChangeKey {
    // Retain the same number of changes as a stats rebuild can catch up.
    let slot = (position % u64::from(JOURNAL_MAX_ENTRIES)) as u32;
    (scope.namespace_id, scope.space_id_bytes, slot)
}

/// Mark a memory's facet membership dirty in the same transaction as its change.
pub fn record_facet_change(
    txn: &WriteTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Result<(), SpaceStatsError> {
    record(txn, scope, FacetChange::Memory(id))
}

/// Mark an entity's distinct citing-memory total dirty in the citation transaction.
pub fn record_entity_facet_change(
    txn: &WriteTransaction,
    scope: RowScope,
    id: EntityId,
    inserted: bool,
) -> Result<(), SpaceStatsError> {
    super::PrefixWriter::open(txn)?.change(
        scope,
        super::IndexPrefix::CitingMemory(Some(id)),
        inserted,
    )?;
    record(txn, scope, FacetChange::Entity(id))
}

fn record(
    txn: &WriteTransaction,
    scope: RowScope,
    change: FacetChange,
) -> Result<(), SpaceStatsError> {
    let mut heads = txn.open_table(HEADS)?;
    let scope_key = (scope.namespace_id, scope.space_id_bytes);
    let next = heads
        .get(scope_key)?
        .map_or(0, |head| head.value())
        .checked_add(1)
        .ok_or(SpaceStatsError::CorruptJournal)?;
    txn.open_table(CHANGES)?
        .insert(key(scope, next), change.encode(next))?;
    heads.insert(scope_key, next)?;
    Ok(())
}

pub fn purge(txn: &WriteTransaction, scope: RowScope) -> Result<(), SpaceStatsError> {
    // A resident reader must be able to distinguish a purge from an idle log.
    let mut heads = txn.open_table(HEADS)?;
    let scope_key = (scope.namespace_id, scope.space_id_bytes);
    let head = heads.get(scope_key)?.map(|head| head.value());
    if let Some(head) = head {
        let next = head.checked_add(1).ok_or(SpaceStatsError::CorruptJournal)?;
        heads.insert(scope_key, next)?;
        let mut changes = txn.open_table(CHANGES)?;
        let lo = (scope_key.0, scope_key.1, 0);
        let hi = (scope_key.0, scope_key.1, u32::MAX);
        for entry in changes.extract_if(lo..=hi, |_, _| true)? {
            entry?;
        }
    }
    Ok(())
}

/// The last facet change committed in this snapshot.
pub fn facet_change_position(
    txn: &ReadTransaction,
    scope: RowScope,
) -> Result<u64, SpaceStatsError> {
    let heads = match txn.open_table(HEADS) {
        Ok(heads) => heads,
        Err(TableError::TableDoesNotExist(_)) => return Ok(0),
        Err(error) => return Err(error.into()),
    };
    let head = heads.get((scope.namespace_id, scope.space_id_bytes))?;
    Ok(head.map_or(0, |head| head.value()))
}

/// Visit every facet change since `from`. A missing position requires a fresh snapshot build.
pub fn visit_facet_changes(
    txn: &ReadTransaction,
    scope: RowScope,
    from: u64,
    to: u64,
    mut visit: impl FnMut(FacetChange),
) -> Result<bool, SpaceStatsError> {
    if from == to {
        return Ok(true);
    }
    if !matches!(to.checked_sub(from), Some(gap) if gap <= u64::from(JOURNAL_MAX_ENTRIES)) {
        return Ok(false);
    }
    let changes = match txn.open_table(CHANGES) {
        Ok(changes) => changes,
        Err(TableError::TableDoesNotExist(_)) => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    for position in from + 1..=to {
        let Some(record) = changes.get(key(scope, position))? else {
            return Ok(false);
        };
        let (stored, is_entity, id) = record.value();
        if stored != position {
            return Ok(false);
        }
        visit(FacetChange::decode(is_entity, id));
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use brain_core::{NamespaceId, SpaceId};
    use redb::{Database, ReadableDatabase};

    use super::*;

    #[test]
    fn facet_changes_are_snapshot_consistent_and_a_purged_range_cannot_replay() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("records.redb")).unwrap();
        let scope = RowScope::new(NamespaceId::from(1), SpaceId::from([2; 16]));
        let id = MemoryId::pack(1, 3, 1);
        let entity = EntityId::from_bytes(id.to_be_bytes());
        let before = db.begin_read().unwrap();
        let write = db.begin_write().unwrap();
        record_facet_change(&write, scope, id).unwrap();
        record_entity_facet_change(&write, scope, entity, true).unwrap();
        write.abort().unwrap();
        assert_eq!(
            facet_change_position(&db.begin_read().unwrap(), scope).unwrap(),
            0
        );
        let write = db.begin_write().unwrap();
        record_facet_change(&write, scope, id).unwrap();
        record_entity_facet_change(&write, scope, entity, true).unwrap();
        write.commit().unwrap();
        assert_eq!(facet_change_position(&before, scope).unwrap(), 0);
        let snapshot = db.begin_read().unwrap();
        let head = facet_change_position(&snapshot, scope).unwrap();
        let mut changes = Vec::new();
        assert!(
            visit_facet_changes(&snapshot, scope, 0, head, |change| changes.push(change)).unwrap()
        );
        assert_eq!(
            changes,
            [FacetChange::Memory(id), FacetChange::Entity(entity)]
        );

        changes.clear();
        assert!(
            visit_facet_changes(&snapshot, scope, head - 1, head, |change| {
                changes.push(change);
            })
            .unwrap()
        );
        assert_eq!(changes, [FacetChange::Entity(entity)]);

        let write = db.begin_write().unwrap();
        purge(&write, scope).unwrap();
        write.commit().unwrap();
        let after = db.begin_read().unwrap();
        assert!(!visit_facet_changes(
            &after,
            scope,
            head,
            facet_change_position(&after, scope).unwrap(),
            |_| {}
        )
        .unwrap());
    }
}
