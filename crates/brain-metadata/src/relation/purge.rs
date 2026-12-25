use brain_core::{EdgeKindRef, NodeRef, RelationId, RelationTypeId};
use redb::{ReadableTable, TableHandle, WriteTransaction};

use crate::entity::ops::EntityOpError;
use crate::space_stats::GraphRowTable;
use crate::tables::edge::{self, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::entity_mention::RELATIONS_BY_SUBJECT_TABLE;
use crate::tables::relation::{
    RelationMetadata, RELATIONS_BY_SESSION_TABLE, RELATION_BY_EVIDENCE_TABLE,
    RELATION_METADATA_TABLE,
};
use crate::tables::scope::RowScope;

/// Remove a relation and its edges, attribution, and lookup entries in one transaction.
/// Returns false when the relation is absent from the requested scope.
/// The caller must abort the transaction on error.
pub fn purge_relation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    relation_id: RelationId,
) -> Result<bool, EntityOpError> {
    if !wtxn
        .list_tables()?
        .any(|table| table.name() == RELATION_METADATA_TABLE.name())
    {
        return Ok(false);
    }

    let row: Option<RelationMetadata> = {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        let found = t.get(&relation_id.to_bytes())?.map(|g| g.value());
        found
    };
    let Some(m) = row else {
        return Ok(false);
    };

    if m.namespace_id != scope.namespace_id || m.space_id_bytes != scope.space_id_bytes {
        return Ok(false);
    }

    // Typed entity edges have no memory link count contribution.
    if let Some((from, to)) = m.entity_endpoints() {
        let mut edges = wtxn.open_table(EDGES_TABLE)?;
        let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;
        let kind = EdgeKindRef::Typed(RelationTypeId::from(m.relation_type_id));
        edge::unlink(
            &mut edges,
            &mut reverse,
            NodeRef::Entity(from),
            kind,
            NodeRef::Entity(to),
            relation_id.to_bytes(),
        )
        .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?;
        if m.is_symmetric() && from != to {
            edge::unlink(
                &mut edges,
                &mut reverse,
                NodeRef::Entity(to),
                kind,
                NodeRef::Entity(from),
                relation_id.to_bytes(),
            )
            .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?;
        }
    }
    {
        let mut t = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
        for mem in &m.evidence_inline {
            t.remove(&(
                scope.namespace_id,
                scope.space_id_bytes,
                *mem,
                relation_id.to_bytes(),
            ))?;
        }
    }
    {
        let mut t = wtxn.open_table(RELATIONS_BY_SESSION_TABLE)?;
        t.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            m.session_id,
            relation_id.to_bytes(),
        ))?;
    }
    {
        let mut subjects = wtxn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
        let first = (scope.namespace_id, scope.space_id_bytes, [0; 16], [0; 16]);
        let last = (
            scope.namespace_id,
            scope.space_id_bytes,
            [u8::MAX; 16],
            [u8::MAX; 16],
        );
        for entry in subjects.extract_if(first..=last, |key, _| key.3 == relation_id.to_bytes())? {
            entry?;
        }
    }
    {
        let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        t.remove_graph_row(wtxn, &relation_id.to_bytes())?;
    }
    Ok(true)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{
        EntityId, ExtractorId, MemoryId, MemoryKind, NamespaceId, Relation, SessionId, TrustTier,
    };
    use redb::{Database, ReadableDatabase, ReadableTableMetadata};

    use crate::db::SPACE_RECORDS_OWNER_TABLE;
    use crate::tables::edge::{derived_by, origin, EdgeData};
    use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use crate::tables::relation::{
        metadata_from_relation, RelationAttribution, CURRENT_RELATIONS_BY_MEMORY,
    };
    use crate::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};

    const SCOPE: RowScope = RowScope {
        namespace_id: 7,
        space_id_bytes: [1; 16],
    };

    fn relation_fixture() -> (tempfile::TempDir, Database, RelationId) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("records.redb")).unwrap();
        let txn = db.begin_write().unwrap();
        let mut owner = [4; 64];
        owner[16..32].copy_from_slice(&SCOPE.space_id_bytes);
        txn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        txn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(SCOPE.namespace_id, SCOPE.space_id_bytes),
                SpaceMetadata::new(1, String::new(), None),
            )
            .unwrap();

        let memory = MemoryId::from_raw(41);
        let session = SessionId::NONE;
        let mem = MemoryMetadata::new_active(
            memory,
            NamespaceId::from(SCOPE.namespace_id),
            SCOPE.space(),
            session,
            1,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            1,
        );
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(memory.to_be_bytes(), mem)
            .unwrap();

        let id = RelationId::from([9; 16]);
        let from = EntityId::from_bytes([5; 16]);
        let to = EntityId::from_bytes([6; 16]);
        let ty = RelationTypeId::from(1);
        let relation = Relation::new_root(
            id,
            ty,
            from,
            to,
            1.0,
            vec![memory],
            ExtractorId::from(0),
            1,
            true,
        );
        let row =
            metadata_from_relation(&relation, SCOPE, &RelationAttribution::Unattributed).unwrap();
        txn.open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .put_graph_row(&txn, &id.to_bytes(), &row)
            .unwrap();
        let evidence = (
            SCOPE.namespace_id,
            SCOPE.space_id_bytes,
            memory.to_be_bytes(),
            id.to_bytes(),
        );
        txn.open_table(RELATION_BY_EVIDENCE_TABLE)
            .unwrap()
            .insert(evidence, ())
            .unwrap();
        assert!(txn
            .open_table(CURRENT_RELATIONS_BY_MEMORY)
            .unwrap()
            .get(evidence)
            .unwrap()
            .is_some());
        txn.open_table(RELATIONS_BY_SESSION_TABLE)
            .unwrap()
            .insert(
                (
                    SCOPE.namespace_id,
                    SCOPE.space_id_bytes,
                    session.raw(),
                    id.to_bytes(),
                ),
                (),
            )
            .unwrap();
        for subject in [[7; 16], [8; 16]] {
            txn.open_table(RELATIONS_BY_SUBJECT_TABLE)
                .unwrap()
                .insert(
                    (
                        SCOPE.namespace_id,
                        SCOPE.space_id_bytes,
                        subject,
                        id.to_bytes(),
                    ),
                    (),
                )
                .unwrap();
        }
        {
            let mut edges = txn.open_table(EDGES_TABLE).unwrap();
            let mut reverse = txn.open_table(EDGES_REVERSE_TABLE).unwrap();
            let data = EdgeData::new(1.0, origin::AUTO_DERIVED, derived_by::CLIENT, 1);
            for (from, to) in [(from, to), (to, from)] {
                edge::link(
                    &mut edges,
                    &mut reverse,
                    NodeRef::Entity(from),
                    EdgeKindRef::Typed(ty),
                    NodeRef::Entity(to),
                    id.to_bytes(),
                    &data,
                )
                .unwrap();
            }
        }
        txn.commit().unwrap();
        (dir, db, id)
    }

    #[test]
    fn purge_leaves_no_relation_table_entry() {
        let (_dir, db, id) = relation_fixture();
        let txn = db.begin_write().unwrap();
        assert!(purge_relation(&txn, SCOPE, id).unwrap());
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        assert!(read
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        assert!(read.open_table(EDGES_TABLE).unwrap().is_empty().unwrap());
        assert!(read
            .open_table(EDGES_REVERSE_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        assert!(read
            .open_table(RELATION_BY_EVIDENCE_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        assert!(read
            .open_table(RELATIONS_BY_SESSION_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        assert!(read
            .open_table(RELATIONS_BY_SUBJECT_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        assert!(read
            .open_table(CURRENT_RELATIONS_BY_MEMORY)
            .unwrap()
            .is_empty()
            .unwrap());
    }

    #[test]
    fn purge_relation_in_another_scope_is_noop() {
        let (_dir, db, id) = relation_fixture();
        let other_scope = RowScope {
            space_id_bytes: [2; 16],
            ..SCOPE
        };
        let txn = db.begin_write().unwrap();
        assert!(!purge_relation(&txn, other_scope, id).unwrap());
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        assert!(read
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(id.to_bytes())
            .unwrap()
            .is_some());
        assert_eq!(read.open_table(EDGES_TABLE).unwrap().len().unwrap(), 2);
        assert_eq!(
            read.open_table(EDGES_REVERSE_TABLE).unwrap().len().unwrap(),
            2
        );
        assert_eq!(
            read.open_table(RELATION_BY_EVIDENCE_TABLE)
                .unwrap()
                .len()
                .unwrap(),
            1
        );
        assert_eq!(
            read.open_table(RELATIONS_BY_SESSION_TABLE)
                .unwrap()
                .len()
                .unwrap(),
            1
        );
        assert_eq!(
            read.open_table(RELATIONS_BY_SUBJECT_TABLE)
                .unwrap()
                .len()
                .unwrap(),
            2
        );
        assert_eq!(
            read.open_table(CURRENT_RELATIONS_BY_MEMORY)
                .unwrap()
                .len()
                .unwrap(),
            1
        );
    }

    #[test]
    fn purge_absent_relation_is_noop() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("records.redb")).unwrap();
        let txn = db.begin_write().unwrap();
        assert!(!purge_relation(&txn, SCOPE, RelationId::from([9; 16])).unwrap());
        txn.commit().unwrap();
        assert!(db
            .begin_read()
            .unwrap()
            .list_tables()
            .unwrap()
            .next()
            .is_none());
    }
}
