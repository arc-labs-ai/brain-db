//! A reclaim member retires a row only when the row belongs to the
//! transaction's own namespace and space; a row naming another namespace is
//! left exactly as it was, and the slot version does not move.

use super::*;

#[test]
fn a_reclaim_member_leaves_a_row_of_another_namespace() {
    use crate::tables::slot_version::SLOT_VERSIONS_TABLE;

    let (_root, db, pin, active) = open_records(1);
    let identity = pin.identity();
    let id = memory(1);
    let forget = fingerprint_test_forget(id, NAMESPACE, identity.space(), 30, ForgetMode::Soft);
    let tombstoned_at = forget.timestamp_ns();
    let forget = fingerprint_test_transaction(identity, vec![forget]);
    pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(41), &forget)
        .unwrap();

    let write = db.statement_write_txn().unwrap();
    let expected_row = {
        let mut rows = write.open_table(MEMORIES_TABLE).unwrap();
        let mut row = rows.get(id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.tombstoned_at_unix_nanos, Some(tombstoned_at));
        record_transition(
            &write,
            &StatsBudget::PER_SPACE,
            Some(StatsImage::of(&row)),
            None,
        )
        .unwrap();
        row.namespace_id = NAMESPACE.raw() + 1;
        record_transition(
            &write,
            &StatsBudget::PER_SPACE,
            None,
            Some(StatsImage::of(&row)),
        )
        .unwrap();
        rows.insert(id.to_be_bytes(), &row).unwrap();
        row
    };
    write.commit().unwrap();
    let slot_version = || {
        db.read_txn()
            .unwrap()
            .open_table(SLOT_VERSIONS_TABLE)
            .unwrap()
            .get(id.slot())
            .unwrap()
            .map(|version| version.value())
    };
    let expected_slot_version = slot_version();

    let record = reclaim_group(identity, &[(id, tombstoned_at)]);
    pin.commit_space_transaction_without_keys(&db, NAMESPACE, active, Lsn(42), &record)
        .unwrap();

    let read = db.read_txn().unwrap();
    let rows = read.open_table(MEMORIES_TABLE).unwrap();
    assert_eq!(
        rows.get(id.to_be_bytes()).unwrap().map(|row| row.value()),
        Some(expected_row),
        "reclaim must preserve the row from another namespace"
    );
    assert_eq!(slot_version(), expected_slot_version);
}
