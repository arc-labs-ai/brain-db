use super::*;

#[test]
fn repeated_purge_preserves_another_relations_attribution() {
    let (_dir, db, id) = relation_fixture();
    let other_id = RelationId::from([10; 16]);
    let subject = crate::SubjectId::from_bytes([7; 16]);
    let txn = db.begin_write().unwrap();
    crate::relation_attribute_to_subject(&txn, SCOPE, other_id, subject).unwrap();
    txn.commit().unwrap();

    let ns = SCOPE.namespace_id;
    let space = SCOPE.space_id_bytes;
    let subject = subject.to_bytes();
    let other = other_id.to_bytes();
    for expected_removed in [true, false] {
        let txn = db.begin_write().unwrap();
        assert_eq!(purge_relation(&txn, SCOPE, id).unwrap(), expected_removed);
        txn.commit().unwrap();

        let read = db.begin_read().unwrap();
        for (table, survivor) in [
            (RELATIONS_BY_SUBJECT_TABLE, (ns, space, subject, other)),
            (SUBJECTS_BY_RELATION_TABLE, (ns, space, other, subject)),
        ] {
            let rows = read.open_table(table).unwrap();
            assert!(
                rows.get(survivor).unwrap().is_some(),
                "the other relation must retain its attribution in {}",
                table.name()
            );
            assert_eq!(
                rows.len().unwrap(),
                1,
                "the other relation must have the only row in {}",
                table.name()
            );
        }
    }
}
