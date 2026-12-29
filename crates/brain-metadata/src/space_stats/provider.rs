//! The read port over a space's statistics.

use brain_core::MemoryKind;
use redb::{ReadTransaction, ReadableTable};
use roaring::RoaringTreemap;

use super::header::{SpaceStatsError, SpaceStatsHeader, StatsBank};
use super::image::{StatsDimension, StatsFacet};
use super::store::{
    bank_cardinality_key, decode_bitmap, decode_cardinality, decode_control, dimension_containers,
    header_key, join_slot, rank_suffix, read_derived_readiness, DerivedReadiness,
    DerivedReadinessError, SPACE_STATS_TABLE,
};
use crate::memory_kind_byte::memory_kind_to_u8;
use crate::tables::memory::restore_deadline;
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

/// An index answer: exact, or unknown because the index cannot answer it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatsAnswer<T> {
    Exact(T),
    Unindexed,
}

impl StatsDimension {
    /// The live-memory dimension for a durable kind.
    #[must_use]
    pub fn for_memory_kind(kind: MemoryKind) -> Self {
        Self::Kind(memory_kind_to_u8(kind))
    }
}

/// Statistics of one space at one snapshot.
///
/// `counts` and `cardinality` are point reads; `members` reads the containers
/// of one dimension, one row per 65 536 slots. An absent dimension is empty
/// only in a ready index.
pub trait StatsProvider {
    fn counts(&self) -> Result<SpaceCounts, SpaceStatsError>;

    /// How many memories `dimension` holds.
    fn cardinality(&self, dimension: StatsDimension) -> Result<StatsAnswer<u64>, SpaceStatsError>;

    /// The slots of the memories `dimension` holds.
    fn members(
        &self,
        dimension: StatsDimension,
    ) -> Result<StatsAnswer<RoaringTreemap>, SpaceStatsError>;

    /// Accounted key and value bytes of bitmap containers and rank rows.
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

    /// Read cardinalities from one header and one point read per indexed dimension.
    pub fn cardinalities<const N: usize>(
        &self,
        dimensions: [StatsDimension; N],
    ) -> Result<[StatsAnswer<u64>; N], SpaceStatsError> {
        let mut answers = [const { StatsAnswer::Unindexed }; N];
        let Some((header, bank)) = self.ready_index(None)? else {
            return Ok(answers);
        };
        let table = self.txn.open_table(SPACE_STATS_TABLE)?;
        for (dimension, answer) in dimensions.into_iter().zip(&mut answers) {
            if header.is_saturated(dimension.facet()) {
                continue;
            }
            let key = bank_cardinality_key(self.scope, bank, dimension);
            let stored = table.get(key)?;
            *answer = match decode_cardinality(&key, stored.as_ref().map(|row| row.value())) {
                Ok(members) => StatsAnswer::Exact(members),
                Err(SpaceStatsError::CorruptCardinality) => StatsAnswer::Unindexed,
                Err(error) => return Err(error),
            };
        }
        Ok(answers)
    }

    /// Live row count from the statistics census, independent of facet saturation.
    pub fn live_memory_rows(&self) -> Result<Option<u64>, SpaceStatsError> {
        Ok(self
            .ready_index(None)?
            .map(|(header, _)| header.memory_census().rows))
    }

    /// Read the publication marker for this exact scope and generation.
    pub fn derived_readiness(
        &self,
        generation: uuid::Uuid,
    ) -> Result<DerivedReadiness, DerivedReadinessError> {
        read_derived_readiness(self.txn, self.scope, generation)
    }

    /// Count soft tombstones whose restore deadline is strictly after now.
    pub fn restorable_forgotten(
        &self,
        now_unix_nanos: u64,
        grace_nanos: u64,
    ) -> Result<StatsAnswer<u64>, SpaceStatsError> {
        let Some((header, bank)) = self.ready_index(Some(StatsFacet::Restorable))? else {
            return Ok(StatsAnswer::Unindexed);
        };
        let table = self.txn.open_table(SPACE_STATS_TABLE)?;
        match rank_suffix(
            &table,
            self.scope,
            bank,
            header.ranked_tombstones(),
            |timestamp| restore_deadline(timestamp, grace_nanos) > now_unix_nanos,
        ) {
            Ok(count) => Ok(StatsAnswer::Exact(count)),
            Err(error) if error.is_corrupt_index() => Ok(StatsAnswer::Unindexed),
            Err(error) => Err(error),
        }
    }

    /// Count current, readable statements from the census header.
    pub fn statements(&self) -> Result<StatsAnswer<u64>, SpaceStatsError> {
        Ok(match self.ready_index(None)? {
            Some((header, _)) => StatsAnswer::Exact(header.graph_census().statements()),
            None => StatsAnswer::Unindexed,
        })
    }

    fn header(&self) -> Result<Option<SpaceStatsHeader>, SpaceStatsError> {
        let table = match self.txn.open_table(SPACE_STATS_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let key = header_key(self.scope);
        let stored = table.get(key)?;
        decode_control(&key, stored.as_ref().map(|row| row.value()))
    }

    fn ready_index(
        &self,
        facet: Option<StatsFacet>,
    ) -> Result<Option<(SpaceStatsHeader, StatsBank)>, SpaceStatsError> {
        match self.header() {
            Ok(Some(header)) if !facet.is_some_and(|facet| header.is_saturated(facet)) => {
                Ok(header.ready_bank().map(|bank| (header, bank)))
            }
            Ok(_) | Err(SpaceStatsError::CorruptHeader) => Ok(None),
            Err(error) => Err(error),
        }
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
        let [answer] = self.cardinalities([dimension])?;
        Ok(answer)
    }

    fn members(
        &self,
        dimension: StatsDimension,
    ) -> Result<StatsAnswer<RoaringTreemap>, SpaceStatsError> {
        let Some((_, bank)) = self.ready_index(Some(dimension.facet()))? else {
            return Ok(StatsAnswer::Unindexed);
        };
        let table = self.txn.open_table(SPACE_STATS_TABLE)?;
        let count_key = bank_cardinality_key(self.scope, bank, dimension);
        let count = table.get(count_key)?;
        let expected = match decode_cardinality(&count_key, count.as_ref().map(|row| row.value())) {
            Ok(count) => count,
            Err(SpaceStatsError::CorruptCardinality) => return Ok(StatsAnswer::Unindexed),
            Err(error) => return Err(error),
        };
        let (lo, hi) = dimension_containers(self.scope, bank, dimension);
        let mut slots = RoaringTreemap::new();
        for entry in table.range(lo..=hi)? {
            let (key, value) = entry?;
            let key = key.value();
            let bitmap = match decode_bitmap(&key, value.value()) {
                Ok(bitmap) => bitmap,
                Err(SpaceStatsError::CorruptBitmap(_)) => return Ok(StatsAnswer::Unindexed),
                Err(error) => return Err(error),
            };
            for low in &bitmap {
                slots.insert(join_slot(key.4, low));
            }
        }
        if slots.len() != expected {
            return Ok(StatsAnswer::Unindexed);
        }
        Ok(StatsAnswer::Exact(slots))
    }

    fn bitmap_bytes(&self) -> Result<u64, SpaceStatsError> {
        Ok(self.header()?.map_or(0, |header| header.bitmap_bytes()))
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
        let key = header_key(scope());
        wtxn.open_table(SPACE_STATS_TABLE)
            .unwrap()
            .insert(
                key,
                SpaceStatsHeader::ready(StatsBank::A)
                    .encode_for(&key)
                    .as_slice(),
            )
            .unwrap();
        for row in rows {
            let _work = record_transition(&wtxn, budget, None, Some(StatsImage::of(row))).unwrap();
        }
        wtxn.commit().unwrap();
        db
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(NAMESPACE, SPACE)
    }

    #[test]
    fn stats_availability_reads_ready_counts_and_members() {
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
    fn batched_cardinalities_preserve_each_dimensions_availability() {
        let budget = StatsBudget::new(NonZeroU64::new(1 << 20).unwrap(), NonZeroU32::MIN);
        let rows = [
            row(3, 1, 9, DAY, true),
            row(4, 1, 10, DAY, true),
            row(5, 2, 9, DAY, true),
            row(6, 2, 9, DAY, false),
        ];
        let db = database(&rows, &budget);
        let corrupt = StatsDimension::Kind(2);
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(SPACE_STATS_TABLE)
            .unwrap()
            .insert(
                bank_cardinality_key(scope(), StatsBank::A, corrupt),
                &[][..],
            )
            .unwrap();
        wtxn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, scope());
        assert_eq!(stats.live_memory_rows().unwrap(), Some(3));
        let dimensions = [
            StatsDimension::Tombstoned,
            StatsDimension::Session(9),
            StatsDimension::Kind(1),
            corrupt,
            StatsDimension::Kind(7),
        ];
        let answers = stats.cardinalities(dimensions).unwrap();
        assert_eq!(
            answers,
            [
                StatsAnswer::Exact(1),
                StatsAnswer::Unindexed,
                StatsAnswer::Exact(2),
                StatsAnswer::Unindexed,
                StatsAnswer::Exact(0),
            ]
        );
        assert_eq!(
            answers,
            dimensions.map(|dimension| stats.cardinality(dimension).unwrap())
        );
    }

    #[test]
    fn stats_availability_members_refuses_a_checksummed_count_mismatch() {
        use super::super::header::row_checksum;

        let db = database(&[row(3, 1, 9, DAY, true)], &StatsBudget::PER_SPACE);
        let kind = StatsDimension::Kind(1);
        let key = bank_cardinality_key(scope(), StatsBank::A, kind);
        let payload = 2_u64.to_be_bytes();
        let bytes = [payload, row_checksum(&key, &payload)].concat();
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(SPACE_STATS_TABLE)
            .unwrap()
            .insert(key, bytes.as_slice())
            .unwrap();
        wtxn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, scope());
        assert_eq!(stats.cardinality(kind).unwrap(), StatsAnswer::Exact(2));
        assert_eq!(stats.members(kind).unwrap(), StatsAnswer::Unindexed);
    }

    #[test]
    fn stats_availability_saturated_dimension_is_unknown() {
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
    fn stats_availability_reads_bank_from_same_snapshot() {
        let db = database(&[row(3, 1, 9, DAY, true)], &StatsBudget::PER_SPACE);
        let a_snapshot = db.begin_read().unwrap();
        let wtxn = db.begin_write().unwrap();
        let key = header_key(scope());
        wtxn.open_table(SPACE_STATS_TABLE)
            .unwrap()
            .insert(
                key,
                SpaceStatsHeader::ready(StatsBank::B)
                    .encode_for(&key)
                    .as_slice(),
            )
            .unwrap();
        let _work = record_transition(
            &wtxn,
            &StatsBudget::PER_SPACE,
            None,
            Some(StatsImage::of(&row(4, 1, 9, DAY, true))),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let b_snapshot = db.begin_read().unwrap();
        let kind = StatsDimension::Kind(1);
        for (txn, slot) in [(&a_snapshot, 3), (&b_snapshot, 4)] {
            let stats = RedbSpaceStats::new(txn, scope());
            assert_eq!(stats.cardinality(kind).unwrap(), StatsAnswer::Exact(1));
            let StatsAnswer::Exact(members) = stats.members(kind).unwrap() else {
                panic!("ready kind");
            };
            assert_eq!(members.iter().collect::<Vec<_>>(), [slot]);
        }
    }

    #[test]
    fn stats_availability_preindex_space_is_unknown() {
        let db = database(&[], &StatsBudget::PER_SPACE);
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(SPACE_STATS_TABLE)
            .unwrap()
            .remove(header_key(scope()))
            .unwrap();
        let _work = record_transition(
            &wtxn,
            &StatsBudget::PER_SPACE,
            None,
            Some(StatsImage::of(&row(5, 1, 9, DAY, true))),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let txn = db.begin_read().unwrap();
        let stats = RedbSpaceStats::new(&txn, scope());
        assert_eq!(stats.counts().unwrap().live, 2);
        assert_eq!(
            stats.cardinality(StatsDimension::Tombstoned).unwrap(),
            StatsAnswer::Unindexed
        );
        assert_eq!(
            stats.members(StatsDimension::Kind(1)).unwrap(),
            StatsAnswer::Unindexed
        );
        assert_eq!(stats.bitmap_bytes().unwrap(), 0);
    }
}
