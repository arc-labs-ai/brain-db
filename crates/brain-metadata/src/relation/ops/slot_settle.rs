use brain_core::RelationId;
use redb::{ReadableTable, WriteTransaction};

use super::{
    find_cardinality_conflicts, lookup_type, relation_from_metadata, GraphRowTable,
    RelationMetadata, RelationOpError, RowScope, RELATION_METADATA_TABLE,
};
use crate::tables::merge::RelationSettlement;

/// Move a current relation off its slot and record the diff for unmerge.
pub fn relation_settle_in_place(
    wtxn: &WriteTransaction,
    scope: RowScope,
    loser: RelationId,
    holder: RelationId,
    closed_at: Option<u64>,
) -> Result<RelationSettlement, RelationOpError> {
    if holder == loser {
        return Err(RelationOpError::InvalidArgument(
            "a relation cannot hold its own slot",
        ));
    }
    let mut row = scoped_row(wtxn, scope, loser)?.ok_or(RelationOpError::NotFound(loser))?;
    if row.is_tombstoned() {
        return Err(RelationOpError::AlreadyTombstoned(loser));
    }
    if let Some(successor) = row.superseded_by_bytes {
        return Err(RelationOpError::AlreadySuperseded(loser, successor.into()));
    }
    if !row.is_current() {
        return Err(RelationOpError::InvalidArgument("relation is not current"));
    }

    if row.entity_endpoints().is_none() {
        return Err(RelationOpError::EndpointMismatch);
    }

    let valid_to_after = row.valid_to_unix_nanos.or(closed_at);
    let settlement = RelationSettlement::new(
        loser.to_bytes(),
        holder.to_bytes(),
        row.superseded_by_bytes,
        row.valid_to_unix_nanos,
        valid_to_after,
    );
    row.is_current = 0;
    row.superseded_by_bytes = Some(holder.to_bytes());
    row.valid_to_unix_nanos = valid_to_after;
    wtxn.open_table(RELATION_METADATA_TABLE)?
        .put_graph_row(wtxn, &loser.to_bytes(), &row)?;
    Ok(settlement)
}

/// Restore a settlement whose row is untouched and whose present slot is free.
pub fn relation_settlement_restore(
    wtxn: &WriteTransaction,
    scope: RowScope,
    settlement: &RelationSettlement,
) -> Result<bool, RelationOpError> {
    let id = RelationId::from(settlement.relation_id_bytes());
    let Some(mut row) = scoped_row(wtxn, scope, id)? else {
        return Ok(false);
    };
    if row.is_current()
        || row.is_tombstoned()
        || row.superseded_by_bytes != Some(settlement.holder_bytes())
        || row.valid_to_unix_nanos != settlement.valid_to_after()
    {
        return Ok(false);
    }
    if row.entity_endpoints().is_none() {
        return Err(RelationOpError::EndpointMismatch);
    }
    let relation = relation_from_metadata(id, &row);
    let cardinality = lookup_type(wtxn, relation.relation_type)?.cardinality;
    if !find_cardinality_conflicts(wtxn, scope, &relation, cardinality)?.is_empty() {
        return Ok(false);
    }

    row.is_current = 1;
    row.superseded_by_bytes = settlement.superseded_by_before();
    row.valid_to_unix_nanos = settlement.valid_to_before();
    wtxn.open_table(RELATION_METADATA_TABLE)?
        .put_graph_row(wtxn, &id.to_bytes(), &row)?;
    Ok(true)
}

fn scoped_row(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: RelationId,
) -> Result<Option<RelationMetadata>, RelationOpError> {
    let rows = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let row = rows.get(&id.to_bytes())?.map(|entry| entry.value());
    Ok(row.filter(|row| row.scope() == scope))
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::relation::ops::{insert_relation_row, relation_tombstone};
    use crate::relation::types::relation_type_intern;
    use crate::tables::fresh_db;
    use crate::tables::relation::{metadata_from_relation, RelationAttribution};
    use crate::tables::scope::DeclScope;
    use brain_core::{Cardinality, EntityId, ExtractorId, NamespaceId, Relation, RelationTypeId};

    fn scope() -> RowScope {
        RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [7; 16])
    }

    fn relation_type(txn: &WriteTransaction) -> RelationTypeId {
        relation_type_intern(
            txn,
            DeclScope::base("test"),
            "works_at",
            None,
            None,
            Cardinality::ManyToOne,
            false,
            1,
            "",
            1,
        )
        .unwrap()
    }

    fn insert(
        txn: &WriteTransaction,
        relation_type: RelationTypeId,
        from: EntityId,
        valid_to: Option<u64>,
    ) -> RelationId {
        let mut relation = Relation::new_root(
            RelationId::new(),
            relation_type,
            from,
            EntityId::new(),
            0.9,
            vec![],
            ExtractorId::from(0),
            1,
            false,
        );
        relation.valid_to_unix_nanos = valid_to;
        let row =
            metadata_from_relation(&relation, scope(), &RelationAttribution::Unattributed).unwrap();
        insert_relation_row(txn, scope(), relation.id, &row, 1).unwrap();
        relation.id
    }

    fn row(txn: &WriteTransaction, id: RelationId) -> RelationMetadata {
        scoped_row(txn, scope(), id).unwrap().unwrap()
    }

    #[test]
    fn settle_then_restore() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let txn = db.begin_write().unwrap();
        let relation_type = relation_type(&txn);
        let holder = insert(&txn, relation_type, EntityId::new(), None);

        for (before, closed_at) in [(None, Some(20)), (Some(10), Some(20)), (None, None)] {
            let loser = insert(&txn, relation_type, EntityId::new(), before);
            let original = row(&txn, loser);
            let settlement =
                relation_settle_in_place(&txn, scope(), loser, holder, closed_at).unwrap();
            let settled = row(&txn, loser);
            assert!(!settled.is_current());
            assert_eq!(settled.superseded_by_bytes, Some(holder.to_bytes()));
            assert_eq!(settled.valid_to_unix_nanos, before.or(closed_at));
            assert_eq!(settlement.relation_id_bytes(), loser.to_bytes());
            assert_eq!(settlement.holder_bytes(), holder.to_bytes());
            assert_eq!(settlement.superseded_by_before(), None);
            assert_eq!(settlement.valid_to_before(), before);
            assert_eq!(settlement.valid_to_after(), before.or(closed_at));

            assert!(relation_settlement_restore(&txn, scope(), &settlement).unwrap());
            assert_eq!(row(&txn, loser), original);
        }
    }

    #[test]
    fn tombstone_blocks_restore() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let txn = db.begin_write().unwrap();
        let relation_type = relation_type(&txn);
        let loser = insert(&txn, relation_type, EntityId::new(), None);
        let holder = insert(&txn, relation_type, EntityId::new(), None);
        let settlement = relation_settle_in_place(&txn, scope(), loser, holder, Some(20)).unwrap();
        relation_tombstone(&txn, loser, 30).unwrap();

        let before = row(&txn, loser);
        assert!(!relation_settlement_restore(&txn, scope(), &settlement).unwrap());
        assert_eq!(row(&txn, loser), before);
    }

    #[test]
    fn occupied_slot_blocks_restore() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let txn = db.begin_write().unwrap();
        let relation_type = relation_type(&txn);
        let from = EntityId::new();
        let loser = insert(&txn, relation_type, from, None);
        let holder = insert(&txn, relation_type, EntityId::new(), None);
        let settlement = relation_settle_in_place(&txn, scope(), loser, holder, Some(20)).unwrap();
        let replacement = insert(&txn, relation_type, from, None);

        let before = row(&txn, loser);
        let current = row(&txn, replacement);
        assert!(current.is_current());
        assert!(!relation_settlement_restore(&txn, scope(), &settlement).unwrap());
        assert_eq!(row(&txn, loser), before);
        assert_eq!(row(&txn, replacement), current);
    }

    #[test]
    fn refused_settlements_leave_rows_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let txn = db.begin_write().unwrap();
        let relation_type = relation_type(&txn);
        let loser = insert(&txn, relation_type, EntityId::new(), None);
        let holder = insert(&txn, relation_type, EntityId::new(), None);
        let other_scope = RowScope::from_bytes(scope().namespace_id, [8; 16]);

        let before = row(&txn, loser);
        assert!(matches!(
            relation_settle_in_place(&txn, scope(), loser, loser, Some(20)),
            Err(RelationOpError::InvalidArgument(
                "a relation cannot hold its own slot"
            ))
        ));
        assert_eq!(row(&txn, loser), before);

        assert!(matches!(
            relation_settle_in_place(&txn, other_scope, loser, holder, Some(20)),
            Err(RelationOpError::NotFound(id)) if id == loser
        ));
        assert_eq!(row(&txn, loser), before);

        relation_settle_in_place(&txn, scope(), loser, holder, Some(20)).unwrap();
        let settled = row(&txn, loser);
        assert!(matches!(
            relation_settle_in_place(&txn, scope(), loser, RelationId::new(), Some(30)),
            Err(RelationOpError::AlreadySuperseded(id, successor)) if id == loser && successor == holder
        ));
        assert_eq!(row(&txn, loser), settled);

        relation_tombstone(&txn, loser, 30).unwrap();
        let tombstoned = row(&txn, loser);
        assert!(matches!(
            relation_settle_in_place(&txn, scope(), loser, holder, Some(40)),
            Err(RelationOpError::AlreadyTombstoned(id)) if id == loser
        ));
        assert_eq!(row(&txn, loser), tombstoned);
    }
}
