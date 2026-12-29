//! Per-space index of soft and hard tombstones by tombstone instant.

use std::ops::RangeInclusive;

use brain_core::MemoryId;
use redb::{
    ReadTransaction, ReadableTable, StorageError, TableDefinition, TableError, WriteTransaction,
};

use super::{SpaceStatsError, StatsImage};
use crate::{tables::memory::restore_deadline, RowScope};

type ReclaimKey = (u32, [u8; 16], u64, [u8; 16]);

const RECLAIM_DUE: TableDefinition<ReclaimKey, ()> = TableDefinition::new("memory_reclaim_due");

fn key(scope: RowScope, tombstoned_at: u64, id: [u8; 16]) -> ReclaimKey {
    (scope.namespace_id, scope.space_id_bytes, tombstoned_at, id)
}

fn scope_keys(scope: RowScope) -> RangeInclusive<ReclaimKey> {
    key(scope, 0, [0; 16])..=key(scope, u64::MAX, [u8::MAX; 16])
}

pub fn record(
    txn: &WriteTransaction,
    before: Option<&StatsImage>,
    after: Option<&StatsImage>,
) -> Result<(), SpaceStatsError> {
    let image_key = |image: &StatsImage| {
        image
            .tombstoned_at()
            .map(|instant| key(image.scope(), instant, image.memory_id()))
    };
    let before = before.and_then(image_key);
    let after = after.and_then(image_key);
    if before == after {
        return Ok(());
    }

    let mut table = txn.open_table(RECLAIM_DUE)?;
    if let Some(before) = before {
        table.remove(before)?;
    }
    if let Some(after) = after {
        table.insert(after, ())?;
    }
    Ok(())
}

pub fn purge(txn: &WriteTransaction, scope: RowScope) -> Result<(), SpaceStatsError> {
    let mut table = txn.open_table(RECLAIM_DUE)?;
    for entry in table.extract_if(scope_keys(scope), |_, _| true)? {
        entry?;
    }
    Ok(())
}

/// Return up to `limit` expired tombstones in ascending tombstone order.
pub fn reclaim_due(
    txn: &ReadTransaction,
    scope: RowScope,
    now: u64,
    grace: u64,
    limit: usize,
) -> Result<Vec<(MemoryId, u64)>, SpaceStatsError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let table = match txn.open_table(RECLAIM_DUE) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let keys = table
        .range(scope_keys(scope))?
        .map(|entry| entry.map(|(key, _)| key.value()));
    collect_due(keys, now, grace, limit)
}

fn collect_due(
    keys: impl Iterator<Item = Result<ReclaimKey, StorageError>>,
    now: u64,
    grace: u64,
    limit: usize,
) -> Result<Vec<(MemoryId, u64)>, SpaceStatsError> {
    let mut due = Vec::new();
    for entry in keys.take(limit) {
        let (_, _, instant, id) = entry?;
        if restore_deadline(instant, grace) > now {
            break;
        }
        due.push((MemoryId::from_be_bytes(id), instant));
    }
    Ok(due)
}

/// Return the first tombstone instant in the space, if the space has any.
pub fn oldest_tombstone(
    txn: &ReadTransaction,
    scope: RowScope,
) -> Result<Option<u64>, SpaceStatsError> {
    let table = match txn.open_table(RECLAIM_DUE) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let first = table.range(scope_keys(scope))?.next().transpose()?;
    Ok(first.map(|(key, _)| key.value().2))
}

#[cfg(test)]
mod tests {
    use brain_storage::wal::payload::ReclaimPayload;
    use redb::ReadableTableMetadata;

    use super::*;
    use crate::db::MetadataDb;
    use crate::space_stats::{fixtures, purge_space_stats, record_transition, StatsBudget};
    use crate::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};

    fn transition(txn: &WriteTransaction, before: Option<&MemoryMetadata>, after: &MemoryMetadata) {
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(after.memory_id_bytes, after)
            .unwrap();
        record_transition(
            txn,
            &StatsBudget::PER_SPACE,
            before.map(StatsImage::of),
            Some(StatsImage::of(after)),
        )
        .unwrap();
    }

    fn assert_matches_rows(db: &MetadataDb) {
        let read = db.read_txn().unwrap();
        let mut expected: Vec<_> = read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .filter_map(|entry| {
                let (_, row) = entry.unwrap();
                let row = row.value();
                row.tombstoned_at_unix_nanos.map(|instant| {
                    (
                        row.namespace_id,
                        row.space_id_bytes,
                        instant,
                        row.memory_id_bytes,
                    )
                })
            })
            .collect();
        expected.sort_unstable();
        let indexed: Vec<_> = match read.open_table(RECLAIM_DUE) {
            Ok(table) => table
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value())
                .collect(),
            Err(TableError::TableDoesNotExist(_)) => Vec::new(),
            Err(error) => panic!("{error}"),
        };
        assert_eq!(indexed, expected);
    }

    #[test]
    fn index_tracks_tombstones_through_reclaim_and_purge() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let scope = RowScope::from_bytes(fixtures::NAMESPACE, fixtures::SPACE);
        let live = fixtures::row(1, 1, 1, 1, true);
        let id = live.memory_id();
        let mut soft = live.clone();
        soft.set_flag(flags::ACTIVE, false);
        soft.tombstoned_at_unix_nanos = Some(10);
        let mut hard = soft.clone();
        hard.set_flag(flags::HARD_FORGOTTEN, true);
        hard.tombstoned_at_unix_nanos = Some(30);
        let mut reforgotten = soft.clone();
        reforgotten.tombstoned_at_unix_nanos = Some(20);

        let snapshot = db.read_txn().unwrap();
        assert_eq!(oldest_tombstone(&snapshot, scope).unwrap(), None);
        assert!(reclaim_due(&snapshot, scope, u64::MAX, 0, 1)
            .unwrap()
            .is_empty());
        drop(snapshot);

        for (before, after, oldest) in [
            (None, &live, None),
            (Some(&live), &soft, Some(10)),
            (Some(&soft), &live, None),
            (Some(&live), &reforgotten, Some(20)),
            (Some(&reforgotten), &hard, Some(30)),
        ] {
            let write = db.write_txn().unwrap();
            transition(&write, before, after);
            write.commit().unwrap();
            assert_matches_rows(&db);
            assert_eq!(
                oldest_tombstone(&db.read_txn().unwrap(), scope).unwrap(),
                oldest
            );
        }

        // A hard-to-hard timestamp change has no bitmap or soft rank delta.
        let mut later = hard.clone();
        later.tombstoned_at_unix_nanos = Some(40);
        let write = db.write_txn().unwrap();
        transition(&write, Some(&hard), &later);
        write.commit().unwrap();
        assert_matches_rows(&db);

        db.apply_reclaim(
            1,
            &ReclaimPayload {
                slot_id: id.slot(),
                old_version: id.version(),
                new_version: id.version() + 1,
                memory_id: id,
                at_unix_nanos: 100,
            },
        )
        .unwrap();
        assert_matches_rows(&db);
        assert!(db
            .read_txn()
            .unwrap()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());

        let local = fixtures::row(2, 1, 1, 1, false);
        let mut sibling = fixtures::row(3, 1, 1, 1, false);
        sibling.space_id_bytes = [5; 16];
        let write = db.write_txn().unwrap();
        transition(&write, None, &local);
        transition(&write, None, &sibling);
        write.commit().unwrap();
        assert_matches_rows(&db);

        for commit in [false, true] {
            let write = db.write_txn().unwrap();
            write
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .remove(local.memory_id_bytes)
                .unwrap();
            purge_space_stats(&write, scope).unwrap();
            if commit {
                write.commit().unwrap();
            } else {
                write.abort().unwrap();
            }
            assert_matches_rows(&db);
            let read = db.read_txn().unwrap();
            assert_eq!(
                oldest_tombstone(&read, scope).unwrap(),
                if commit { None } else { Some(2) }
            );
            assert_eq!(
                oldest_tombstone(&read, StatsImage::of(&sibling).scope()).unwrap(),
                Some(2)
            );
        }
    }

    #[test]
    fn due_read_stops_at_deadline_or_limit() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let scope = RowScope::from_bytes(fixtures::NAMESPACE, fixtures::SPACE);
        let write = db.write_txn().unwrap();
        let mut table = write.open_table(RECLAIM_DUE).unwrap();
        let early = MemoryId::pack(fixtures::NAMESPACE, 2, 1);
        let late = MemoryId::pack(fixtures::NAMESPACE, 1, 1);
        for (instant, id) in [(20, late), (10, early), (u64::MAX - 1, late)] {
            table
                .insert(key(scope, instant, id.to_be_bytes()), ())
                .unwrap();
        }
        let sibling = RowScope::from_bytes(scope.namespace_id, [5; 16]);
        table
            .insert(key(sibling, 0, early.to_be_bytes()), ())
            .unwrap();
        drop(table);
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        assert_eq!(oldest_tombstone(&read, scope).unwrap(), Some(10));
        assert!(reclaim_due(&read, scope, 29, 20, 3).unwrap().is_empty());
        assert_eq!(reclaim_due(&read, scope, 30, 20, 3).unwrap(), [(early, 10)]);
        assert_eq!(
            reclaim_due(&read, scope, 40, 20, 3).unwrap(),
            [(early, 10), (late, 20)]
        );
        assert_eq!(reclaim_due(&read, scope, 40, 20, 1).unwrap(), [(early, 10)]);
        assert!(reclaim_due(&read, scope, u64::MAX, 0, 0)
            .unwrap()
            .is_empty());
        assert_eq!(
            reclaim_due(&read, scope, u64::MAX, 20, 4).unwrap(),
            [(early, 10), (late, 20), (late, u64::MAX - 1)]
        );

        for held in [3, 300] {
            for (limit, expected_reads) in [(1, 1), (10, 3)] {
                let mut reads = 0;
                let keys = (0..held).map(|instant| {
                    reads += 1;
                    Ok(key(scope, instant, early.to_be_bytes()))
                });
                collect_due(keys, 1, 0, limit).unwrap();
                assert_eq!(reads, expected_reads);
            }
        }
    }
}
