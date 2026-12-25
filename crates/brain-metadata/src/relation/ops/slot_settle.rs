use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use brain_core::nodes::relation::ValidityInterval;
use brain_core::RelationId;
use redb::{ReadableTable, WriteTransaction};

use super::{
    find_cardinality_conflicts, lookup_type, relation_from_metadata, GraphRowTable,
    RelationMetadata, RelationOpError, RowScope, RELATION_METADATA_TABLE,
};
use crate::tables::merge::RelationSettlement;

/// Move a current relation off its slot and record the diff for unmerge.
/// With `closed_at`, the holder's start, an open window closes by
/// [`ValidityInterval::closed_by`], so it never ends before its own start.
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

    let valid_to_after = match (row.valid_to_unix_nanos, closed_at) {
        (None, Some(holder_start)) => ValidityInterval::open_from(row.valid_from_unix_nanos)
            .closed_by(holder_start)
            .to(),
        (valid_to, _) => valid_to,
    };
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

/// Consider each single-valued slot holding a current relation the merge rerouted.
/// Relations in force at `at_unix_nanos` outrank dated plans, then later starts
/// (`valid_from` or `extracted_at`), later extraction times, and greater ID bytes
/// take precedence, in that order. Settle each losing member against the highest-ranked
/// kept member sharing a slot, closing an open `valid_to` at the later of the holder's
/// start and the member's own start unless both name the same target.
pub fn relation_settle_merged_slots(
    wtxn: &WriteTransaction,
    scope: RowScope,
    rerouted: &[RelationId],
    at_unix_nanos: u64,
) -> Result<Vec<RelationSettlement>, RelationOpError> {
    let mut candidates = BTreeSet::new();
    for &id in rerouted {
        let row = scoped_row(wtxn, scope, id)?.ok_or(RelationOpError::NotFound(id))?;
        if !row.is_current() {
            continue;
        }
        let relation = relation_from_metadata(id, &row);
        let cardinality = lookup_type(wtxn, relation.relation_type)?.cardinality;
        let conflicts = find_cardinality_conflicts(wtxn, scope, &relation, cardinality)?;
        if !conflicts.is_empty() {
            candidates.insert(id.to_bytes());
            candidates.extend(conflicts.into_iter().map(|id| id.to_bytes()));
        }
    }

    let mut ranked = Vec::with_capacity(candidates.len());
    for bytes in candidates {
        let id = RelationId::from(bytes);
        let row = scoped_row(wtxn, scope, id)?.ok_or(RelationOpError::NotFound(id))?;
        let start = row
            .valid_from_unix_nanos
            .unwrap_or(row.extracted_at_unix_nanos);
        let in_force = ValidityInterval::stored(row.valid_from_unix_nanos, row.valid_to_unix_nanos)
            .holds_at(at_unix_nanos);
        ranked.push(((in_force, start, row.extracted_at_unix_nanos, bytes), row));
    }
    ranked.sort_unstable_by_key(|(rank, _)| Reverse(*rank));

    let mut kept = BTreeMap::new();
    let mut settlements = Vec::new();
    for (position, ((_, start, _, bytes), row)) in ranked.into_iter().enumerate() {
        let id = RelationId::from(bytes);
        let relation = relation_from_metadata(id, &row);
        let cardinality = lookup_type(wtxn, relation.relation_type)?.cardinality;
        let conflicts = find_cardinality_conflicts(wtxn, scope, &relation, cardinality)?;
        let endpoints = (row.from_bytes, row.to_bytes);
        if let Some((_, holder, holder_start, holder_endpoints)) = conflicts
            .iter()
            .filter_map(|id| kept.get(&id.to_bytes()))
            .min_by_key(|(position, _, _, _)| *position)
            .copied()
        {
            let closed_at = (endpoints != holder_endpoints).then_some(holder_start);
            settlements.push(relation_settle_in_place(
                wtxn, scope, id, holder, closed_at,
            )?);
        } else {
            kept.insert(bytes, (position, id, start, endpoints));
        }
    }
    Ok(settlements)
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

    fn relation_type(txn: &WriteTransaction, cardinality: Cardinality) -> RelationTypeId {
        relation_type_intern(
            txn,
            DeclScope::base("test"),
            "works_at",
            None,
            None,
            cardinality,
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
        insert_root(txn, &relation)
    }

    fn insert_root(txn: &WriteTransaction, relation: &Relation) -> RelationId {
        let row =
            metadata_from_relation(relation, scope(), &RelationAttribution::Unattributed).unwrap();
        insert_relation_row(txn, scope(), relation.id, &row, 1).unwrap();
        relation.id
    }

    fn row(txn: &WriteTransaction, id: RelationId) -> RelationMetadata {
        scoped_row(txn, scope(), id).unwrap().unwrap()
    }

    struct MergedSlot {
        txn: WriteTransaction,
        relation_type: RelationTypeId,
        _dir: tempfile::TempDir,
    }

    impl MergedSlot {
        fn new(cardinality: Cardinality) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = fresh_db(&dir);
            let txn = db.begin_write().unwrap();
            let relation_type = relation_type(&txn, cardinality);
            Self {
                txn,
                relation_type,
                _dir: dir,
            }
        }

        fn insert(
            &self,
            id: RelationId,
            from: EntityId,
            to: EntityId,
            start: u64,
            extracted_at: u64,
        ) -> RelationId {
            let mut relation = Relation::new_root(
                id,
                self.relation_type,
                from,
                to,
                0.9,
                vec![],
                ExtractorId::from(0),
                extracted_at,
                false,
            );
            relation.valid_from_unix_nanos = Some(start);
            insert_root(&self.txn, &relation)
        }

        fn settle(&self, rerouted: &[RelationId]) -> Vec<RelationSettlement> {
            relation_settle_merged_slots(&self.txn, scope(), rerouted, 100).unwrap()
        }

        fn assert_settled(
            &self,
            settlement: &RelationSettlement,
            loser: RelationId,
            holder: RelationId,
            valid_to: Option<u64>,
        ) {
            assert!(
                row(&self.txn, holder).is_current(),
                "expected {holder:?} to hold the slot"
            );
            let settled = row(&self.txn, loser);
            assert!(!settled.is_current());
            assert_eq!(settled.superseded_by_bytes, Some(holder.to_bytes()));
            assert_eq!(settled.valid_to_unix_nanos, valid_to);
            assert_eq!(settlement.relation_id_bytes(), loser.to_bytes());
            assert_eq!(settlement.holder_bytes(), holder.to_bytes());
            assert_eq!(settlement.superseded_by_before(), None);
            assert_eq!(settlement.valid_to_before(), None);
            assert_eq!(settlement.valid_to_after(), valid_to);
        }
    }

    #[test]
    fn merged_slot_in_force_outranks_dated_plan() {
        let slot = MergedSlot::new(Cardinality::ManyToOne);
        let from = EntityId::new();
        let holder = slot.insert(RelationId::new(), from, EntityId::new(), 90, 1);
        let plan = slot.insert(RelationId::new(), from, EntityId::new(), 110, 2);

        let settlements = slot.settle(&[plan]);
        assert_eq!(settlements.len(), 1);
        slot.assert_settled(&settlements[0], plan, holder, Some(110));
    }

    #[test]
    fn merged_slot_loser_starting_before_holder_ends_at_holder_start() {
        let slot = MergedSlot::new(Cardinality::ManyToOne);
        let from = EntityId::new();
        let loser = slot.insert(RelationId::new(), from, EntityId::new(), 80, 1);
        let holder = slot.insert(RelationId::new(), from, EntityId::new(), 90, 2);

        let settlements = slot.settle(&[loser]);
        assert_eq!(settlements.len(), 1);
        slot.assert_settled(&settlements[0], loser, holder, Some(90));
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(48))]

        #[test]
        fn merged_slot_loser_never_ends_before_it_starts(
            starts in proptest::array::uniform2(0u64..200),
            extracted in proptest::array::uniform2(1u64..4),
        ) {
            let slot = MergedSlot::new(Cardinality::ManyToOne);
            let from = EntityId::new();
            let ids = [
                slot.insert(RelationId::new(), from, EntityId::new(), starts[0], extracted[0]),
                slot.insert(RelationId::new(), from, EntityId::new(), starts[1], extracted[1]),
            ];
            let settlements = slot.settle(&ids);
            proptest::prop_assert_eq!(settlements.len(), 1);
            let loser = RelationId::from(settlements[0].relation_id_bytes());
            let holder = RelationId::from(settlements[0].holder_bytes());
            let (loser_row, holder_row) = (row(&slot.txn, loser), row(&slot.txn, holder));
            let (own_start, holder_start) =
                (loser_row.valid_from_unix_nanos.unwrap(), holder_row.valid_from_unix_nanos.unwrap());
            proptest::prop_assert_eq!(
                loser_row.valid_to_unix_nanos,
                Some(own_start.max(holder_start))
            );
        }
    }

    #[test]
    fn merged_slot_later_extraction_breaks_start_tie() {
        let slot = MergedSlot::new(Cardinality::ManyToOne);
        let from = EntityId::new();
        let mut ids = [RelationId::new(), RelationId::new()];
        ids.sort_by_key(|id| id.to_bytes());
        let holder = slot.insert(ids[0], from, EntityId::new(), 90, 2);
        let loser = slot.insert(ids[1], from, EntityId::new(), 90, 1);

        let settlements = slot.settle(&[loser]);
        assert_eq!(settlements.len(), 1);
        slot.assert_settled(&settlements[0], loser, holder, Some(90));
    }

    #[test]
    fn merged_slot_greater_id_breaks_timestamp_tie() {
        let slot = MergedSlot::new(Cardinality::ManyToOne);
        let from = EntityId::new();
        let mut ids = [RelationId::new(), RelationId::new()];
        ids.sort_by_key(|id| id.to_bytes());
        let loser = slot.insert(ids[0], from, EntityId::new(), 90, 1);
        let holder = slot.insert(ids[1], from, EntityId::new(), 90, 1);

        let settlements = slot.settle(&[loser]);
        assert_eq!(settlements.len(), 1);
        slot.assert_settled(&settlements[0], loser, holder, Some(90));
    }

    #[test]
    fn merged_slot_same_target_fold_leaves_valid_to_open() {
        let slot = MergedSlot::new(Cardinality::ManyToOne);
        let from = EntityId::new();
        let to = EntityId::new();
        let loser = slot.insert(RelationId::new(), from, to, 80, 1);
        let holder = slot.insert(RelationId::new(), from, to, 90, 1);

        let settlements = slot.settle(&[loser]);
        assert_eq!(settlements.len(), 1);
        slot.assert_settled(&settlements[0], loser, holder, None);
    }

    #[test]
    fn merged_one_to_many_slot_settles_shared_to() {
        let slot = MergedSlot::new(Cardinality::OneToMany);
        let to = EntityId::new();
        let loser = slot.insert(RelationId::new(), EntityId::new(), to, 80, 1);
        let holder = slot.insert(RelationId::new(), EntityId::new(), to, 90, 1);

        let settlements = slot.settle(&[loser]);
        assert_eq!(settlements.len(), 1);
        slot.assert_settled(&settlements[0], loser, holder, Some(90));
    }

    #[test]
    fn merged_one_to_one_holder_settles_both_slots() {
        let slot = MergedSlot::new(Cardinality::OneToOne);
        let from = EntityId::new();
        let to = EntityId::new();
        let holder = slot.insert(RelationId::new(), from, to, 90, 1);
        let from_conflict = slot.insert(RelationId::new(), from, EntityId::new(), 80, 1);
        let to_conflict = slot.insert(RelationId::new(), EntityId::new(), to, 70, 1);

        let settlements = slot.settle(&[holder]);
        assert_eq!(settlements.len(), 2);
        slot.assert_settled(&settlements[0], from_conflict, holder, Some(90));
        slot.assert_settled(&settlements[1], to_conflict, holder, Some(90));
    }

    #[test]
    fn merged_one_to_one_loser_leaves_other_slot_free() {
        let slot = MergedSlot::new(Cardinality::OneToOne);
        let from = EntityId::new();
        let to = EntityId::new();
        let holder = slot.insert(RelationId::new(), from, EntityId::new(), 90, 1);
        let loser = slot.insert(RelationId::new(), from, to, 80, 1);
        let other_holder = slot.insert(RelationId::new(), EntityId::new(), to, 70, 1);

        let settlements = slot.settle(&[holder, loser]);
        assert_eq!(settlements.len(), 1);
        slot.assert_settled(&settlements[0], loser, holder, Some(90));
        assert!(row(&slot.txn, other_holder).is_current());
    }

    #[test]
    fn settle_then_restore() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let txn = db.begin_write().unwrap();
        let relation_type = relation_type(&txn, Cardinality::ManyToOne);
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
        let relation_type = relation_type(&txn, Cardinality::ManyToOne);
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
        let relation_type = relation_type(&txn, Cardinality::ManyToOne);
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
        let relation_type = relation_type(&txn, Cardinality::ManyToOne);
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

#[cfg(all(test, not(miri)))]
mod holder_choice_tests;
