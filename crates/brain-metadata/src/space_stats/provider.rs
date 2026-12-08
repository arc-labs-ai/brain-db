//! The read port over a space's statistics.

use redb::{ReadTransaction, ReadableTable};
use roaring::{RoaringBitmap, RoaringTreemap};

use super::header::{SpaceStatsError, SpaceStatsHeader};
use super::image::StatsDimension;
use super::store::{
    cardinality_key, decode_cardinality, decode_header, dimension_containers, header_key,
    join_slot, SPACE_STATS_TABLE,
};
use crate::tables::scope::RowScope;
use crate::tables::space::{space_key, SPACES_TABLE};

/// A space's row counts, exact at the snapshot they were read in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpaceCounts {
    /// Memories that are live.
    pub live: u64,
    /// Forgotten memories that reclamation has not yet removed.
    pub tombstoned: u64,
    /// Sessions the space holds.
    pub sessions: u32,
}

/// An index answer: exact, or unavailable because the facet is saturated and
/// the caller must scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatsAnswer<T> {
    Exact(T),
    Unindexed,
}

/// Statistics of one space at one snapshot.
///
/// `counts` and `cardinality` are point reads; `members` reads the containers
/// of one dimension, one row per 65 536 slots. A dimension the space never
/// indexed answers `Exact` with nothing in it.
pub trait StatsProvider {
    fn counts(&self) -> Result<SpaceCounts, SpaceStatsError>;

    /// How many memories `dimension` holds.
    fn cardinality(&self, dimension: StatsDimension) -> Result<StatsAnswer<u64>, SpaceStatsError>;

    /// The slots of the memories `dimension` holds.
    fn members(
        &self,
        dimension: StatsDimension,
    ) -> Result<StatsAnswer<RoaringTreemap>, SpaceStatsError>;

    /// The key and value bytes the space's containers occupy.
    fn bitmap_bytes(&self) -> Result<u64, SpaceStatsError>;
}

/// [`StatsProvider`] over a redb read transaction of the store that holds
/// the space.
pub struct RedbSpaceStats<'txn> {
    txn: &'txn ReadTransaction,
    scope: RowScope,
}

impl<'txn> RedbSpaceStats<'txn> {
    #[must_use]
    pub const fn new(txn: &'txn ReadTransaction, scope: RowScope) -> Self {
        Self { txn, scope }
    }

    fn header(&self) -> Result<SpaceStatsHeader, SpaceStatsError> {
        let table = self.txn.open_table(SPACE_STATS_TABLE)?;
        let stored = table.get(&header_key(self.scope))?;
        decode_header(stored.as_ref().map(|row| row.value()))
    }

    fn indexed(&self, dimension: StatsDimension) -> Result<bool, SpaceStatsError> {
        Ok(!self.header()?.is_saturated(dimension.facet()))
    }
}

impl StatsProvider for RedbSpaceStats<'_> {
    fn counts(&self) -> Result<SpaceCounts, SpaceStatsError> {
        let spaces = self.txn.open_table(SPACES_TABLE)?;
        let key = space_key(self.scope.namespace_id, self.scope.space_id_bytes);
        let row = spaces.get(&key)?.map(|row| row.value());
        Ok(row.map_or(SpaceCounts::default(), |row| SpaceCounts {
            live: row.memory_count,
            tombstoned: row.tombstone_count,
            sessions: row.session_count,
        }))
    }

    fn cardinality(&self, dimension: StatsDimension) -> Result<StatsAnswer<u64>, SpaceStatsError> {
        if !self.indexed(dimension)? {
            return Ok(StatsAnswer::Unindexed);
        }
        let table = self.txn.open_table(SPACE_STATS_TABLE)?;
        let stored = table.get(&cardinality_key(self.scope, dimension))?;
        let members = decode_cardinality(stored.as_ref().map(|row| row.value()))?;
        Ok(StatsAnswer::Exact(members))
    }

    fn members(
        &self,
        dimension: StatsDimension,
    ) -> Result<StatsAnswer<RoaringTreemap>, SpaceStatsError> {
        if !self.indexed(dimension)? {
            return Ok(StatsAnswer::Unindexed);
        }
        let table = self.txn.open_table(SPACE_STATS_TABLE)?;
        let (lo, hi) = dimension_containers(self.scope, dimension);
        let mut slots = RoaringTreemap::new();
        for entry in table.range(lo..=hi)? {
            let (key, value) = entry?;
            let container = key.value().4;
            let bitmap = RoaringBitmap::deserialize_from(value.value())
                .map_err(SpaceStatsError::CorruptBitmap)?;
            for low in &bitmap {
                slots.insert(join_slot(container, low));
            }
        }
        Ok(StatsAnswer::Exact(slots))
    }

    fn bitmap_bytes(&self) -> Result<u64, SpaceStatsError> {
        Ok(self.header()?.bitmap_bytes())
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};

    use redb::{Database, ReadableDatabase};

    use super::*;
    use crate::space_stats::fixtures::{row, NAMESPACE, SPACE};
    use crate::space_stats::{record_transition, StatsBudget, StatsImage};

    const DAY: u64 = 86_400 * 1_000_000_000;

    fn database(rows: &[crate::tables::memory::MemoryMetadata], budget: &StatsBudget) -> Database {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let wtxn = db.begin_write().unwrap();
        crate::tables::materialize_all_tables(&wtxn).unwrap();
        let mut space = crate::tables::space::SpaceMetadata::new(0, "s".into(), None);
        space.memory_count = 2;
        space.tombstone_count = 1;
        space.session_count = 2;
        wtxn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(&space_key(NAMESPACE, SPACE), &space)
            .unwrap();
        for row in rows {
            record_transition(&wtxn, budget, None, Some(StatsImage::of(row))).unwrap();
        }
        wtxn.commit().unwrap();
        db
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(NAMESPACE, SPACE)
    }

    #[test]
    fn provider_reads_counts_cardinality_and_members() {
        let rows = [
            row(3, 1, 9, DAY, true),
            row(70_001, 1, 10, 2 * DAY, true),
            row(4, 2, 9, DAY, false),
        ];
        let db = database(&rows, &StatsBudget::PER_SPACE);
        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, scope());
        assert_eq!(
            stats.counts().unwrap(),
            SpaceCounts {
                live: 2,
                tombstoned: 1,
                sessions: 2
            }
        );
        assert_eq!(
            stats.cardinality(StatsDimension::Kind(1)).unwrap(),
            StatsAnswer::Exact(2)
        );
        assert_eq!(
            stats.cardinality(StatsDimension::Day(1)).unwrap(),
            StatsAnswer::Exact(1)
        );
        assert_eq!(
            stats.cardinality(StatsDimension::Kind(7)).unwrap(),
            StatsAnswer::Exact(0)
        );
        let StatsAnswer::Exact(kind) = stats.members(StatsDimension::Kind(1)).unwrap() else {
            panic!("kind is indexed");
        };
        assert_eq!(kind.iter().collect::<Vec<_>>(), [3, 70_001]);
        let StatsAnswer::Exact(gone) = stats.members(StatsDimension::Tombstoned).unwrap() else {
            panic!("tombstones are indexed");
        };
        assert_eq!(gone.iter().collect::<Vec<_>>(), [4]);
        assert!(stats.bitmap_bytes().unwrap() > 0);
    }

    #[test]
    fn saturated_dimension_reads_unindexed() {
        let budget = StatsBudget::new(
            NonZeroU64::new(1 << 20).unwrap(),
            NonZeroU32::new(1).unwrap(),
        );
        let rows = [row(3, 1, 9, DAY, true), row(4, 1, 10, DAY, true)];
        let db = database(&rows, &budget);
        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, scope());
        assert_eq!(
            stats.cardinality(StatsDimension::Session(9)).unwrap(),
            StatsAnswer::Unindexed
        );
        assert_eq!(
            stats.members(StatsDimension::Session(10)).unwrap(),
            StatsAnswer::Unindexed
        );
        assert_eq!(
            stats.cardinality(StatsDimension::Kind(1)).unwrap(),
            StatsAnswer::Exact(2)
        );
    }

    #[test]
    fn absent_space_reads_empty() {
        let db = database(&[], &StatsBudget::PER_SPACE);
        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, RowScope::from_bytes(NAMESPACE, [9; 16]));
        assert_eq!(stats.counts().unwrap(), SpaceCounts::default());
        assert_eq!(
            stats.cardinality(StatsDimension::Tombstoned).unwrap(),
            StatsAnswer::Exact(0)
        );
        assert_eq!(stats.bitmap_bytes().unwrap(), 0);
    }
}
