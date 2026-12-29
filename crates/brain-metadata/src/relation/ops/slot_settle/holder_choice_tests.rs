use super::*;
use crate::relation::ops::insert_relation_row;
use crate::relation::types::relation_type_intern;
use crate::tables::fresh_db;
use crate::tables::relation::{metadata_from_relation, RelationAttribution};
use crate::tables::scope::DeclScope;
use brain_core::{Cardinality, EntityId, ExtractorId, NamespaceId, Relation};

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [7; 16])
}

/// A merged member that doubles both slots of a one-to-one relation type, each
/// held by a different higher-ranked member, is settled against the
/// highest-ranked of those holders and closes at that holder's start; the
/// other holder keeps its slot.
#[test]
fn a_loser_sharing_slots_with_two_holders_settles_against_the_higher_ranked_one() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    let txn = db.begin_write().unwrap();
    let relation_type = relation_type_intern(
        &txn,
        DeclScope::base("test"),
        "married_to",
        None,
        None,
        Cardinality::OneToOne,
        false,
        1,
        "",
        1,
    )
    .unwrap();
    let insert = |from: EntityId, to: EntityId, start: u64| {
        let mut relation = Relation::new_root(
            RelationId::new(),
            relation_type,
            from,
            to,
            0.9,
            vec![],
            ExtractorId::from(0),
            1,
            false,
        );
        relation.valid_from_unix_nanos = Some(start);
        let row =
            metadata_from_relation(&relation, scope(), &RelationAttribution::Unattributed).unwrap();
        insert_relation_row(&txn, scope(), relation.id, &row, 1).unwrap();
        relation.id
    };
    let (from, to) = (EntityId::new(), EntityId::new());
    let higher = insert(from, EntityId::new(), 90);
    let lower = insert(EntityId::new(), to, 85);
    let loser = insert(from, to, 80);

    let settlements = relation_settle_merged_slots(&txn, scope(), &[loser], 100).unwrap();

    assert_eq!(settlements.len(), 1);
    assert_eq!(settlements[0].relation_id_bytes(), loser.to_bytes());
    assert_eq!(settlements[0].holder_bytes(), higher.to_bytes());
    assert_eq!(settlements[0].valid_to_after(), Some(90));
    let settled = scoped_row(&txn, scope(), loser).unwrap().unwrap();
    assert_eq!(settled.superseded_by_bytes, Some(higher.to_bytes()));
    assert_eq!(settled.valid_to_unix_nanos, Some(90));
    for holder in [higher, lower] {
        assert!(scoped_row(&txn, scope(), holder)
            .unwrap()
            .unwrap()
            .is_current());
    }
}
