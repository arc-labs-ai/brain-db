//! Rebuilding a space's statistics from its memory rows.
//!
//! The index is derived from the rows it describes, so the rows decide: a
//! reconcile rebuilds the index from the space's memory rows and reports
//! whether the stored index already matched.

use brain_core::NamespaceId;
use brain_storage::recovery::MetadataSinkError;
use redb::{ReadableTable, WriteTransaction};

use super::header::{SpaceStatsError, StatsBudget};
use super::image::StatsImage;
use super::store::{apply_delta, purge_space_stats, scope_rows, SPACE_STATS_TABLE};
use crate::db::MetadataDb;
use crate::tables::memory::{MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::PublishedSpaceRecords;

const DIGEST_DOMAIN: &[u8] = b"brain.space_stats.rows.v1";

/// Whether a reconcile found the stored index equal to a recount.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsReconcile {
    /// The stored rows equal the recount; nothing needs committing.
    Exact,
    /// The stored rows differed and the transaction holds the recount.
    Rebuilt,
}

/// Replace one space's index with a recount of its memory rows inside
/// `wtxn`. A stored header that fails its checksum is replaced, not refused.
/// Costs one read of every memory row the space holds.
pub fn reconcile_space_stats(
    wtxn: &WriteTransaction,
    budget: &StatsBudget,
    scope: RowScope,
) -> Result<StatsReconcile, SpaceStatsError> {
    let stored = digest(wtxn, scope)?;
    rebuild_space_stats(wtxn, budget, scope)?;
    Ok(if digest(wtxn, scope)? == stored {
        StatsReconcile::Exact
    } else {
        StatsReconcile::Rebuilt
    })
}

/// Replace one space's index with a recount of the memory rows `wtxn` sees,
/// whatever the stored index holds. Costs one read of every memory row the
/// space holds. The caller must not hold the memory or membership tables
/// open across the call.
pub fn rebuild_space_stats(
    wtxn: &WriteTransaction,
    budget: &StatsBudget,
    scope: RowScope,
) -> Result<(), SpaceStatsError> {
    purge_space_stats(wtxn, scope)?;
    let members = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    let rows = wtxn.open_table(MEMORIES_TABLE)?;
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    for entry in members.range((ns, space, [0u8; 16])..=(ns, space, [0xFF; 16]))? {
        let (key, _) = entry?;
        let memory = key.value().2;
        if let Some(row) = rows.get(memory)? {
            let image = StatsImage::of(&row.value());
            if let Some(delta) = StatsImage::diff(None, Some(&image))? {
                apply_delta(wtxn, budget, &delta)?;
            }
        }
    }
    Ok(())
}

/// A digest of every index row of one space, in key order.
fn digest(wtxn: &WriteTransaction, scope: RowScope) -> Result<[u8; 32], SpaceStatsError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DIGEST_DOMAIN);
    let table = wtxn.open_table(SPACE_STATS_TABLE)?;
    let (lo, hi) = scope_rows(scope);
    for entry in table.range(lo..=hi)? {
        let (key, value) = entry?;
        let (_, _, tag, dimension, container) = key.value();
        let bytes = value.value();
        hasher.update(&[tag]);
        hasher.update(&dimension.to_be_bytes());
        hasher.update(&container.to_be_bytes());
        hasher.update(&(bytes.len() as u64).to_be_bytes());
        hasher.update(bytes);
    }
    Ok(*hasher.finalize().as_bytes())
}

impl PublishedSpaceRecords {
    /// Reconcile the pinned space's index with its memory rows and commit
    /// only a rebuild. `db` must be the engine opened with this pin.
    pub fn reconcile_space_stats(
        &self,
        db: &MetadataDb,
        namespace: NamespaceId,
    ) -> Result<StatsReconcile, MetadataSinkError> {
        if db.path() != self.generation().records_path() {
            return Err(MetadataSinkError::ScopeMismatch(
                "stats reconcile does not match the pinned space generation".into(),
            ));
        }
        let scope = RowScope::new(namespace, self.identity().space());
        let txn = db.write_txn().map_err(SpaceStatsError::from)?;
        let outcome = reconcile_space_stats(&txn, &StatsBudget::PER_SPACE, scope)?;
        match outcome {
            StatsReconcile::Exact => txn.abort().map_err(SpaceStatsError::from)?,
            StatsReconcile::Rebuilt => txn.commit().map_err(SpaceStatsError::from)?,
        }
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use redb::{Database, ReadableDatabase};

    use super::*;
    use crate::space_stats::fixtures::{row, NAMESPACE, SPACE};
    use crate::space_stats::{
        record_transition, RedbSpaceStats, StatsAnswer, StatsDimension, StatsProvider,
    };
    use crate::tables::memory::{memory_scope_index_put, MemoryMetadata};

    const DAY: u64 = 86_400 * 1_000_000_000;

    fn scope() -> RowScope {
        RowScope::from_bytes(NAMESPACE, SPACE)
    }

    fn database() -> Database {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let wtxn = db.begin_write().unwrap();
        crate::tables::materialize_all_tables(&wtxn).unwrap();
        wtxn.commit().unwrap();
        db
    }

    /// Commit memory rows and their membership, with or without the index.
    fn write_rows(db: &Database, rows: &[MemoryMetadata], with_stats: bool) {
        let wtxn = db.begin_write().unwrap();
        for row in rows {
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(&row.memory_id_bytes, row)
                .unwrap();
            memory_scope_index_put(
                &wtxn,
                row.namespace_id,
                row.space_id_bytes,
                row.memory_id_bytes,
            )
            .unwrap();
            if with_stats {
                record_transition(
                    &wtxn,
                    &StatsBudget::PER_SPACE,
                    None,
                    Some(StatsImage::of(row)),
                )
                .unwrap();
            }
        }
        wtxn.commit().unwrap();
    }

    fn reconcile(db: &Database) -> StatsReconcile {
        let wtxn = db.begin_write().unwrap();
        let outcome = reconcile_space_stats(&wtxn, &StatsBudget::PER_SPACE, scope()).unwrap();
        wtxn.commit().unwrap();
        outcome
    }

    fn kind_members(db: &Database, kind: u8) -> Vec<u64> {
        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, scope());
        let StatsAnswer::Exact(slots) = stats.members(StatsDimension::Kind(kind)).unwrap() else {
            panic!("kind is indexed");
        };
        slots.iter().collect()
    }

    fn rows() -> [MemoryMetadata; 3] {
        [
            row(1, 0, 9, DAY, true),
            row(80_000, 0, 9, 2 * DAY, true),
            row(2, 1, 10, DAY, false),
        ]
    }

    #[test]
    fn stats_rebuilt_after_lost_update_equals_recount() {
        let db = database();
        let [first, second, third] = rows();
        write_rows(&db, std::slice::from_ref(&first), true);
        // The second and third rows committed without their index entries.
        write_rows(&db, &[second, third], false);
        assert_eq!(kind_members(&db, 0), [1]);

        assert_eq!(reconcile(&db), StatsReconcile::Rebuilt);
        assert_eq!(kind_members(&db, 0), [1, 80_000]);
        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, scope());
        assert_eq!(
            stats.cardinality(StatsDimension::Tombstoned).unwrap(),
            StatsAnswer::Exact(1)
        );
        assert_eq!(
            stats.cardinality(StatsDimension::Session(9)).unwrap(),
            StatsAnswer::Exact(2)
        );
        drop(txn);

        // The recount equals an index maintained write by write.
        let maintained = database();
        write_rows(&maintained, &rows(), true);
        assert_eq!(reconcile(&maintained), StatsReconcile::Exact);
        assert_eq!(reconcile(&db), StatsReconcile::Exact);
    }

    #[test]
    fn reconcile_rebuilds_corrupt_header() {
        let db = database();
        write_rows(&db, &rows(), true);
        {
            let wtxn = db.begin_write().unwrap();
            let mut table = wtxn.open_table(SPACE_STATS_TABLE).unwrap();
            let key = (NAMESPACE, SPACE, 0xFF, 0, 0);
            let mut bytes = table.get(&key).unwrap().unwrap().value().to_vec();
            bytes[5] ^= 0x40;
            table.insert(&key, bytes.as_slice()).unwrap();
            drop(table);
            wtxn.commit().unwrap();
        }
        {
            let txn = db.begin_read().unwrap();
            assert!(matches!(
                RedbSpaceStats::new(&txn, scope()).bitmap_bytes(),
                Err(SpaceStatsError::CorruptHeader)
            ));
        }
        assert_eq!(reconcile(&db), StatsReconcile::Rebuilt);
        assert_eq!(reconcile(&db), StatsReconcile::Exact);
        assert_eq!(kind_members(&db, 0), [1, 80_000]);
    }

    /// Overwrite one stored index row of the fixture space.
    fn overwrite(db: &Database, key: super::super::store::StatsKey, bytes: &[u8]) {
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(SPACE_STATS_TABLE)
            .unwrap()
            .insert(&key, bytes)
            .unwrap();
        wtxn.commit().unwrap();
    }

    /// A damaged header, cardinality or container row never refuses a row
    /// write: the write rebuilds the space's index from its rows in its own
    /// transaction, and the index then equals a recount.
    #[test]
    fn corrupt_index_rows_are_rebuilt_by_the_next_write() {
        use super::super::store::{cardinality_key, container_key, header_key};
        let damage: [(&str, super::super::store::StatsKey, &[u8]); 3] = [
            ("header", header_key(scope()), &[1, 2, 3]),
            (
                "cardinality",
                cardinality_key(scope(), StatsDimension::Kind(0)),
                &[9; 3],
            ),
            (
                "container",
                container_key(scope(), StatsDimension::Kind(0), 0),
                &[0xFF; 12],
            ),
        ];
        for (name, key, bytes) in damage {
            let db = database();
            write_rows(&db, &rows(), true);
            overwrite(&db, key, bytes);

            let next = row(5, 0, 9, 3 * DAY, true);
            write_rows(&db, std::slice::from_ref(&next), true);
            assert_eq!(kind_members(&db, 0), [1, 5, 80_000], "{name}");

            let wtxn = db.begin_write().unwrap();
            let outcome = reconcile_space_stats(&wtxn, &StatsBudget::PER_SPACE, scope()).unwrap();
            wtxn.abort().unwrap();
            assert_eq!(
                outcome,
                StatsReconcile::Exact,
                "{name}: index equals a recount"
            );
        }
    }

    #[test]
    fn reconcile_drops_index_rows_of_deleted_memories() {
        let db = database();
        write_rows(&db, &rows(), true);
        {
            let wtxn = db.begin_write().unwrap();
            for row in rows() {
                wtxn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .remove(&row.memory_id_bytes)
                    .unwrap();
                wtxn.open_table(MEMORIES_BY_SCOPE_TABLE)
                    .unwrap()
                    .remove(&(row.namespace_id, row.space_id_bytes, row.memory_id_bytes))
                    .unwrap();
            }
            wtxn.commit().unwrap();
        }
        assert_eq!(reconcile(&db), StatsReconcile::Rebuilt);
        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, scope());
        assert_eq!(stats.bitmap_bytes().unwrap(), 0);
        assert_eq!(
            stats.cardinality(StatsDimension::Tombstoned).unwrap(),
            StatsAnswer::Exact(0)
        );
    }
}
