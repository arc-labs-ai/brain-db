use brain_core::{EdgeKindRef, NodeRef, RelationId, RelationTypeId};
use redb::{ReadableTable, TableHandle, WriteTransaction};

use crate::entity::ops::EntityOpError;
use crate::space_stats::GraphRowTable;
use crate::tables::edge::{self, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::entity_mention::{
    open_relation_attribution_indexes, subjects_of_relation_bounds,
};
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

    {
        let (mut subjects, mut relations) = open_relation_attribution_indexes(wtxn)?;
        let (lo, hi) = subjects_of_relation_bounds(scope, relation_id);
        for entry in relations.extract_if(lo..=hi, |_, _| true)? {
            let (key, _) = entry?;
            let (ns, space, relation, subject) = key.value();
            subjects.remove((ns, space, subject, relation))?;
        }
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
        let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        t.remove_graph_row(wtxn, &relation_id.to_bytes())?;
    }
    crate::snapshot::purge_row_versions(wtxn, scope, crate::VersionRow::Relation(relation_id))
        .map_err(crate::snapshot::version_storage_error)?;
    Ok(true)
}

#[cfg(all(test, not(miri)))]
mod tests {
    mod purge_idempotence;
    use super::*;
    use crate::tables::entity_mention::{RELATIONS_BY_SUBJECT_TABLE, SUBJECTS_BY_RELATION_TABLE};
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
            crate::relation_attribute_to_subject(
                &txn,
                SCOPE,
                id,
                crate::SubjectId::from_bytes(subject),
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
    fn purge_refuses_a_populated_forward_only_index() {
        for existing_empty_reverse in [false, true] {
            let (_dir, db, id) = relation_fixture();
            let txn = db.begin_write().unwrap();
            assert!(txn.delete_table(SUBJECTS_BY_RELATION_TABLE).unwrap());
            if existing_empty_reverse {
                txn.open_table(SUBJECTS_BY_RELATION_TABLE).unwrap();
            }
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            for result in [
                purge_relation(&txn, SCOPE, id).map(|_| ()),
                crate::relation_attribute_to_subject(
                    &txn,
                    SCOPE,
                    id,
                    crate::SubjectId::from_bytes([3; 16]),
                ),
            ] {
                assert!(matches!(
                    result,
                    Err(EntityOpError::Table(redb::TableError::TableDoesNotExist(name)))
                        if name == SUBJECTS_BY_RELATION_TABLE.name()
                ));
            }
            assert_relation_intact(&txn, id);
            txn.abort().unwrap();

            let read = db.begin_read().unwrap();
            match read.open_table(SUBJECTS_BY_RELATION_TABLE) {
                Ok(reverse) => {
                    assert!(existing_empty_reverse);
                    assert!(reverse.is_empty().unwrap());
                }
                Err(redb::TableError::TableDoesNotExist(_)) => assert!(!existing_empty_reverse),
                Err(error) => panic!("opening reverse attribution index: {error}"),
            }
            let forward = read.open_table(RELATIONS_BY_SUBJECT_TABLE).unwrap();
            for subject in [[7; 16], [8; 16]] {
                assert!(forward
                    .get((
                        SCOPE.namespace_id,
                        SCOPE.space_id_bytes,
                        subject,
                        id.to_bytes()
                    ))
                    .unwrap()
                    .is_some());
            }
            assert!(read
                .open_table(RELATION_METADATA_TABLE)
                .unwrap()
                .get(id.to_bytes())
                .unwrap()
                .is_some());
        }
    }

    #[test]
    fn purge_failure_aborts_attribution_changes() {
        let (_dir, db, id) = relation_fixture();
        let txn = db.begin_write().unwrap();
        let reverse = txn.open_table(SUBJECTS_BY_RELATION_TABLE).unwrap();
        let subject = crate::SubjectId::from_bytes([3; 16]);
        assert!(matches!(
            crate::relation_attribute_to_subject(&txn, SCOPE, id, subject),
            Err(EntityOpError::Table(redb::TableError::TableAlreadyOpen(..)))
        ));
        drop(reverse);
        assert_relation_intact(&txn, id);
        txn.abort().unwrap();

        let txn = db.begin_write().unwrap();
        let edges = txn.open_table(EDGES_TABLE).unwrap();
        assert!(matches!(
            purge_relation(&txn, SCOPE, id),
            Err(EntityOpError::Table(redb::TableError::TableAlreadyOpen(..)))
        ));
        drop(edges);
        assert!(txn
            .open_table(RELATIONS_BY_SUBJECT_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        assert!(txn
            .open_table(SUBJECTS_BY_RELATION_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        txn.abort().unwrap();

        let txn = db.begin_write().unwrap();
        assert_relation_intact(&txn, id);
        assert_eq!(
            txn.open_table(SUBJECTS_BY_RELATION_TABLE)
                .unwrap()
                .len()
                .unwrap(),
            2
        );
        txn.abort().unwrap();
    }

    fn assert_relation_intact(txn: &WriteTransaction, id: RelationId) {
        assert!(txn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(id.to_bytes())
            .unwrap()
            .is_some());
        assert_eq!(txn.open_table(EDGES_TABLE).unwrap().len().unwrap(), 2);
        assert_eq!(
            txn.open_table(EDGES_REVERSE_TABLE).unwrap().len().unwrap(),
            2
        );
        assert_eq!(
            txn.open_table(RELATIONS_BY_SUBJECT_TABLE)
                .unwrap()
                .len()
                .unwrap(),
            2
        );
    }

    #[test]
    fn purge_attribution_range_is_independent_of_unrelated_rows() {
        for size in [0u128, 1000] {
            let (_dir, db, id) = relation_fixture();
            let txn = db.begin_write().unwrap();
            let sibling = RowScope {
                space_id_bytes: [2; 16],
                ..SCOPE
            };
            let subject = crate::SubjectId::from_bytes([7; 16]);
            crate::relation_attribute_to_subject(&txn, sibling, id, subject).unwrap();
            for slot in 0..size {
                crate::relation_attribute_to_subject(
                    &txn,
                    SCOPE,
                    RelationId::from([3; 16]),
                    crate::SubjectId::from_bytes(slot.to_be_bytes()),
                )
                .unwrap();
            }
            let (lo, hi) = subjects_of_relation_bounds(SCOPE, id);
            {
                let reverse = txn.open_table(SUBJECTS_BY_RELATION_TABLE).unwrap();
                let entries = reverse
                    .range(lo..=hi)
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                assert_eq!(entries.len(), 2);
            }
            assert!(purge_relation(&txn, SCOPE, id).unwrap());
            let forward = txn.open_table(RELATIONS_BY_SUBJECT_TABLE).unwrap();
            let reverse = txn.open_table(SUBJECTS_BY_RELATION_TABLE).unwrap();
            assert_eq!(forward.len().unwrap(), size as u64 + 1);
            assert_eq!(reverse.len().unwrap(), size as u64 + 1);
            assert!(forward
                .get((
                    sibling.namespace_id,
                    sibling.space_id_bytes,
                    subject.to_bytes(),
                    id.to_bytes()
                ))
                .unwrap()
                .is_some());
            assert!(reverse
                .get((
                    sibling.namespace_id,
                    sibling.space_id_bytes,
                    id.to_bytes(),
                    subject.to_bytes()
                ))
                .unwrap()
                .is_some());
        }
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
            .open_table(SUBJECTS_BY_RELATION_TABLE)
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
