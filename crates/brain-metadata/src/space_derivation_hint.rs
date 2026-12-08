//! The namespace control store's record of spaces whose generation holds
//! memories still waiting for derivation.

use brain_core::SpaceId;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

const PENDING: TableDefinition<[u8; 16], u64> = TableDefinition::new("__space_derivation_pending");

#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationHintError {
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// Marks `space` as holding pending derivations. Returns `true` only when the
/// mark is new; an existing mark keeps its original instant.
pub fn derivation_pending_mark(
    txn: &WriteTransaction,
    space: SpaceId,
    at_unix_nanos: u64,
) -> Result<bool, SpaceDerivationHintError> {
    let key: [u8; 16] = space.into();
    let mut table = txn.open_table(PENDING)?;
    if table.get(key)?.is_some() {
        return Ok(false);
    }
    table.insert(key, at_unix_nanos)?;
    Ok(true)
}

/// Removes the mark for `space`. Clearing an unmarked space is a no-op.
pub fn derivation_pending_clear(
    txn: &WriteTransaction,
    space: SpaceId,
) -> Result<(), SpaceDerivationHintError> {
    let key: [u8; 16] = space.into();
    txn.open_table(PENDING)?.remove(key)?;
    Ok(())
}

/// At most `limit` marked spaces with the instant each was marked, in space-id
/// order. A store that never marked a space lists none.
pub fn derivation_pending_list(
    txn: &ReadTransaction,
    limit: usize,
) -> Result<Vec<(SpaceId, u64)>, SpaceDerivationHintError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let table = match txn.open_table(PENDING) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut out = Vec::with_capacity(limit.min(64));
    for entry in table.iter()? {
        let (key, value) = entry?;
        out.push((SpaceId::from(key.value()), value.value()));
        if out.len() == limit {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("control.redb")).unwrap();
        (dir, db)
    }

    #[test]
    fn space_derivation_hint_marks_once_and_keeps_first_instant() {
        let (_dir, db) = db();
        let space = SpaceId::from([3; 16]);
        let txn = db.write_txn().unwrap();
        assert!(derivation_pending_mark(&txn, space, 10).unwrap());
        assert!(!derivation_pending_mark(&txn, space, 20).unwrap());
        txn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            derivation_pending_list(&rtxn, 8).unwrap(),
            vec![(space, 10)]
        );
    }

    #[test]
    fn space_derivation_hint_lists_bounded_and_clears() {
        let (_dir, db) = db();
        let rtxn = db.read_txn().unwrap();
        assert!(derivation_pending_list(&rtxn, 4).unwrap().is_empty());
        drop(rtxn);
        let spaces: Vec<SpaceId> = (1..=3u8).map(|b| SpaceId::from([b; 16])).collect();
        let txn = db.write_txn().unwrap();
        for (at, space) in spaces.iter().enumerate() {
            derivation_pending_mark(&txn, *space, at as u64 + 1).unwrap();
        }
        txn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(derivation_pending_list(&rtxn, 2).unwrap().len(), 2);
        assert!(derivation_pending_list(&rtxn, 0).unwrap().is_empty());
        drop(rtxn);
        let txn = db.write_txn().unwrap();
        derivation_pending_clear(&txn, spaces[0]).unwrap();
        derivation_pending_clear(&txn, SpaceId::from([9; 16])).unwrap();
        txn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            derivation_pending_list(&rtxn, 8).unwrap(),
            vec![(spaces[1], 2), (spaces[2], 3)]
        );
    }

    #[test]
    fn space_derivation_hint_mark_is_idempotent_across_transactions() {
        let (_dir, db) = db();
        let space = SpaceId::from([4; 16]);
        for (at, fresh) in [(10, true), (20, false), (30, false)] {
            let txn = db.write_txn().unwrap();
            assert_eq!(derivation_pending_mark(&txn, space, at).unwrap(), fresh);
            txn.commit().unwrap();
        }
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            derivation_pending_list(&rtxn, 8).unwrap(),
            vec![(space, 10)]
        );
        drop(rtxn);

        let txn = db.write_txn().unwrap();
        derivation_pending_clear(&txn, space).unwrap();
        assert!(derivation_pending_mark(&txn, space, 40).unwrap());
        txn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            derivation_pending_list(&rtxn, 8).unwrap(),
            vec![(space, 40)]
        );
    }

    #[test]
    fn space_derivation_hint_clear_of_absent_space_is_a_no_op() {
        let (_dir, db) = db();
        let txn = db.write_txn().unwrap();
        derivation_pending_clear(&txn, SpaceId::from([5; 16])).unwrap();
        derivation_pending_clear(&txn, SpaceId::from([5; 16])).unwrap();
        txn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert!(derivation_pending_list(&rtxn, 8).unwrap().is_empty());
        drop(rtxn);

        let kept = SpaceId::from([6; 16]);
        let txn = db.write_txn().unwrap();
        derivation_pending_mark(&txn, kept, 1).unwrap();
        derivation_pending_clear(&txn, SpaceId::from([7; 16])).unwrap();
        txn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(derivation_pending_list(&rtxn, 8).unwrap(), vec![(kept, 1)]);
    }

    #[test]
    fn space_derivation_hint_lists_in_space_byte_order_up_to_the_limit() {
        let (_dir, db) = db();
        let key = |first: u8, last: u8| {
            let mut b = [0x10; 16];
            b[0] = first;
            b[15] = last;
            SpaceId::from(b)
        };
        // Marked out of order; instants deliberately disagree with key order.
        let marks = [
            (key(0xF0, 0), 1u64),
            (key(0x01, 9), 2),
            (key(0x80, 0), 3),
            (key(0x01, 1), 4),
            (key(0x7F, 0xFF), 5),
        ];
        let txn = db.write_txn().unwrap();
        for (space, at) in marks {
            assert!(derivation_pending_mark(&txn, space, at).unwrap());
        }
        txn.commit().unwrap();
        let mut expected = marks.to_vec();
        expected.sort_by_key(|(space, _)| <[u8; 16]>::from(*space));
        let rtxn = db.read_txn().unwrap();
        for limit in 0..=marks.len() + 2 {
            let listed = derivation_pending_list(&rtxn, limit).unwrap();
            assert_eq!(listed, expected[..limit.min(marks.len())], "limit {limit}");
        }
        assert_eq!(
            derivation_pending_list(&rtxn, usize::MAX).unwrap(),
            expected
        );
    }
}
