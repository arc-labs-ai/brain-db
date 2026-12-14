//! Resident memory fixtures shared by metadata unit and integration tests.

use crate::space_stats::{record_transition, SpaceStatsError, StatsBudget, StatsImage};
use crate::tables::memory::{
    memory_scope_index_put, MemoryMetadata, MemoryScopeIndexError, MEMORIES_TABLE,
};
use crate::RowScope;
use brain_core::{MemoryId, MemoryKind, SessionId, TrustTier};
use redb::{ReadableTable, WriteTransaction};

#[derive(Debug, thiserror::Error)]
pub enum ResidentMemoryError {
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    ScopeIndex(#[from] MemoryScopeIndexError),
    #[error(transparent)]
    Stats(#[from] SpaceStatsError),
    #[error("memory {id:?} is resident in {resident:?}, requested {requested:?}")]
    ScopeMismatch {
        id: MemoryId,
        resident: RowScope,
        requested: RowScope,
    },
}

/// Establish a memory row, its space stats and its scope membership in the
/// caller's transaction.
/// Repeated citations preserve the resident row; another scope is refused.
pub fn write_memory(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Result<MemoryId, ResidentMemoryError> {
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE)?;
        let resident = memories.get(&id.to_be_bytes())?.map(|row| row.value());
        if let Some(row) = resident {
            let resident = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
            if resident != scope {
                return Err(ResidentMemoryError::ScopeMismatch {
                    id,
                    resident,
                    requested: scope,
                });
            }
        } else {
            let row = MemoryMetadata::new_active(
                id,
                scope.namespace(),
                scope.space(),
                SessionId::DEFAULT,
                id.slot(),
                id.version(),
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                1_700_000_000_000_000_000,
            );
            let image = StatsImage::of(&row);
            memories.insert(&id.to_be_bytes(), row)?;
            drop(memories);
            let _work = record_transition(wtxn, &StatsBudget::PER_SPACE, None, Some(image))?;
        }
    }
    memory_scope_index_put(
        wtxn,
        scope.namespace_id,
        scope.space_id_bytes,
        id.to_be_bytes(),
    )?;
    Ok(id)
}

/// Register a fixture's own entity declaration in its test namespace.
pub fn fixture_entity_type(
    txn: &redb::WriteTransaction,
    namespace: u32,
    name: &str,
) -> brain_core::EntityTypeId {
    crate::entity_type_intern(txn, crate::TypeScope::base(namespace), name, Vec::new(), 0)
        .expect("register fixture entity type")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::memory::MEMORIES_BY_SCOPE_TABLE;

    #[test]
    fn repeated_citations_preserve_the_row_and_commit_its_membership() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let scope = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let id = MemoryId::pack(1, 7, 3);
        let wtxn = db.write_txn().unwrap();
        assert_eq!(write_memory(&wtxn, scope, id).unwrap(), id);
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories.get(&id.to_be_bytes()).unwrap().unwrap().value();
            row.access_count = 9;
            memories.insert(&id.to_be_bytes(), row).unwrap();
        }
        assert_eq!(write_memory(&wtxn, scope, id).unwrap(), id);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.memory_id_bytes, id.to_be_bytes());
        assert_eq!(row.namespace_id, scope.namespace_id);
        assert_eq!(row.space_id_bytes, scope.space_id_bytes);
        assert_eq!(row.slot_id, 7);
        assert_eq!(row.slot_version, 3);
        assert_eq!(row.access_count, 9);
        let membership = rtxn.open_table(MEMORIES_BY_SCOPE_TABLE).unwrap();
        assert_eq!(
            membership
                .get(&(scope.namespace_id, scope.space_id_bytes, id.to_be_bytes()))
                .unwrap()
                .map(|entry| entry.value()),
            Some(())
        );
        assert_eq!(membership.iter().unwrap().count(), 1);
    }

    #[test]
    fn another_scope_cannot_rehome_a_cited_memory() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let scope = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let id = MemoryId::pack(1, 7, 0);
        let wtxn = db.write_txn().unwrap();
        write_memory(&wtxn, scope, id).unwrap();
        for requested in [
            RowScope::from_bytes(1, scope.space_id_bytes),
            RowScope::from_bytes(scope.namespace_id, [0xCD; 16]),
        ] {
            match write_memory(&wtxn, requested, id).unwrap_err() {
                ResidentMemoryError::ScopeMismatch {
                    id: refused,
                    resident,
                    requested: refused_scope,
                } => {
                    assert_eq!(refused, id);
                    assert_eq!(resident, scope);
                    assert_eq!(refused_scope, requested);
                }
                other => panic!("expected scope refusal, got {other:?}"),
            }
            let membership = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE).unwrap();
            assert!(membership
                .get(&(
                    requested.namespace_id,
                    requested.space_id_bytes,
                    id.to_be_bytes(),
                ))
                .unwrap()
                .is_none());
        }
        let memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.namespace_id, scope.namespace_id);
        assert_eq!(row.space_id_bytes, scope.space_id_bytes);
    }
}
