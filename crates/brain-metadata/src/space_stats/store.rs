//! The table of the bitmap index and the point updates on it.
//!
//! One table, keyed `(namespace, space, tag, key, container)`, holds three
//! kinds of row, so a row write touches one B-tree:
//!
//! - container: tag = the dimension's tag, `container = slot >> 16`; value is
//!   a serialized roaring bitmap of the low 16 bits of each member slot.
//! - cardinality: tag = [`CARDINALITY`] | the dimension's tag, container 0;
//!   value is the dimension's member count, 8 bytes big-endian.
//! - header: tag [`HEADER`], key 0, container 0; value is the encoded
//!   [`SpaceStatsHeader`].
//!
//! The key leads with the scope, so one space is one contiguous range and a
//! purge never reads another space's rows.

use redb::{ReadableTable, Table, TableDefinition, WriteTransaction};
use roaring::RoaringBitmap;

use super::header::{SpaceStatsError, SpaceStatsHeader, StatsBudget, HEADER_LEN};
use super::image::{StatsDelta, StatsDimension, StatsFacet, StatsImage};
use crate::tables::scope::RowScope;

pub type StatsKey = (u32, [u8; 16], u8, u64, u32);

pub const SPACE_STATS_TABLE: TableDefinition<'static, StatsKey, &[u8]> =
    TableDefinition::new("space_stats");

/// Tag bit of a cardinality row.
pub const CARDINALITY: u8 = 0x40;
/// Tag of the header row.
pub const HEADER: u8 = 0xFF;

/// Key bytes of one container row, charged to the budget with its value.
pub const CONTAINER_KEY_BYTES: u64 = 4 + 16 + 1 + 8 + 4;

/// Create the table so read transactions can open it.
pub fn materialize(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    let _ = wtxn.open_table(SPACE_STATS_TABLE)?;
    Ok(())
}

#[must_use]
pub const fn header_key(scope: RowScope) -> StatsKey {
    (scope.namespace_id, scope.space_id_bytes, HEADER, 0, 0)
}

#[must_use]
pub const fn cardinality_key(scope: RowScope, dimension: StatsDimension) -> StatsKey {
    let (tag, key) = dimension.encode();
    (
        scope.namespace_id,
        scope.space_id_bytes,
        CARDINALITY | tag,
        key,
        0,
    )
}

#[must_use]
pub const fn container_key(scope: RowScope, dimension: StatsDimension, hi: u32) -> StatsKey {
    let (tag, key) = dimension.encode();
    (scope.namespace_id, scope.space_id_bytes, tag, key, hi)
}

/// Every row of one space.
#[must_use]
pub const fn scope_rows(scope: RowScope) -> (StatsKey, StatsKey) {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    (
        (ns, space, 0, 0, 0),
        (ns, space, u8::MAX, u64::MAX, u32::MAX),
    )
}

/// The containers of one dimension.
#[must_use]
pub const fn dimension_containers(
    scope: RowScope,
    dimension: StatsDimension,
) -> (StatsKey, StatsKey) {
    (
        container_key(scope, dimension, 0),
        container_key(scope, dimension, u32::MAX),
    )
}

/// Split a slot into its container and its value inside the container.
#[must_use]
pub const fn split_slot(slot: u64) -> (u32, u32) {
    ((slot >> 16) as u32, (slot & 0xFFFF) as u32)
}

/// Join a container and a value back into a slot.
#[must_use]
pub const fn join_slot(hi: u32, lo: u32) -> u64 {
    ((hi as u64) << 16) | lo as u64
}

/// Decode a stored header row; an absent row is an empty index.
pub fn decode_header(bytes: Option<&[u8]>) -> Result<SpaceStatsHeader, SpaceStatsError> {
    let Some(bytes) = bytes else {
        return Ok(SpaceStatsHeader::default());
    };
    let bytes: &[u8; HEADER_LEN] = bytes
        .try_into()
        .map_err(|_| SpaceStatsError::CorruptHeader)?;
    SpaceStatsHeader::decode(bytes)
}

/// Decode a stored cardinality row; an absent row is zero members.
pub fn decode_cardinality(bytes: Option<&[u8]>) -> Result<u64, SpaceStatsError> {
    let Some(bytes) = bytes else {
        return Ok(0);
    };
    let bytes: [u8; 8] = bytes
        .try_into()
        .map_err(|_| SpaceStatsError::CorruptCardinality)?;
    Ok(u64::from_be_bytes(bytes))
}

/// Move a memory's slot between bitmaps for one row change, inside the
/// row's own write transaction. `before` is the image of the row as it was
/// (`None` when the transaction creates it); `after` the image of the row as
/// written (`None` when the transaction deletes it). A change that leaves
/// every facet as it was writes nothing.
///
/// A space whose stored index is corrupt (header, cardinality or container)
/// is rebuilt from its memory rows inside `wtxn` and the change is applied to
/// the rebuilt index, so a damaged index never refuses a row write. The
/// caller must not hold the memory or membership tables open across the call.
pub fn record_transition(
    wtxn: &WriteTransaction,
    budget: &StatsBudget,
    before: Option<StatsImage>,
    after: Option<StatsImage>,
) -> Result<(), SpaceStatsError> {
    let Some(delta) = StatsImage::diff(before.as_ref(), after.as_ref())? else {
        return Ok(());
    };
    match apply_delta(wtxn, budget, &delta) {
        Err(error) if error.is_corrupt_index() => {
            tracing::warn!(
                target: "brain_metadata::space_stats",
                namespace = delta.scope.namespace_id,
                space = %uuid::Uuid::from_bytes(delta.scope.space_id_bytes),
                cause = %error,
                "space stats rebuilt from memory rows",
            );
            super::reconcile::rebuild_space_stats(wtxn, budget, delta.scope)?;
            apply_delta(wtxn, budget, &delta)
        }
        applied => applied,
    }
}

/// Apply one row change's point updates, refusing on a corrupt stored row.
pub fn apply_delta(
    wtxn: &WriteTransaction,
    budget: &StatsBudget,
    delta: &StatsDelta,
) -> Result<(), SpaceStatsError> {
    let mut store = StatsStore::open(wtxn, delta.scope)?;
    if let Some((slot, entries)) = delta.removed {
        for dimension in entries.iter() {
            store.remove(dimension, slot)?;
        }
    }
    if let Some((slot, entries)) = delta.added {
        for dimension in entries.iter() {
            store.insert(budget, dimension, slot)?;
        }
    }
    store.finish()
}

/// Delete every index row of one space.
pub fn purge_space_stats(wtxn: &WriteTransaction, scope: RowScope) -> Result<(), SpaceStatsError> {
    let mut table = wtxn.open_table(SPACE_STATS_TABLE)?;
    let (lo, hi) = scope_rows(scope);
    for entry in table.extract_if(lo..=hi, |_, _| true)? {
        entry?;
    }
    Ok(())
}

/// Serialized bytes of the largest array or bitset container one slot range
/// can hold: the portable format's 8-byte cookie and size, one 4-byte
/// descriptive header, one 4-byte offset and a full 8 KiB bitset.
pub const CONTAINER_VALUE_BYTES: usize = 8 + 4 + 4 + 8 * 1024;

/// The index of one space, open for point updates in one write transaction.
struct StatsStore<'txn> {
    scope: RowScope,
    stored_header: SpaceStatsHeader,
    header: SpaceStatsHeader,
    table: Table<'txn, StatsKey, &'static [u8]>,
    /// Serialization scratch for every container this store writes, sized
    /// once for the largest container.
    buffer: Vec<u8>,
}

impl<'txn> StatsStore<'txn> {
    fn open(wtxn: &'txn WriteTransaction, scope: RowScope) -> Result<Self, SpaceStatsError> {
        let table = wtxn.open_table(SPACE_STATS_TABLE)?;
        let header = {
            let stored = table.get(&header_key(scope))?;
            decode_header(stored.as_ref().map(|row| row.value()))?
        };
        Ok(Self {
            scope,
            stored_header: header,
            header,
            table,
            buffer: Vec::with_capacity(CONTAINER_VALUE_BYTES),
        })
    }

    /// The container at `key` and its accounted bytes, `0` when absent.
    fn load(&self, key: &StatsKey) -> Result<(RoaringBitmap, u64), SpaceStatsError> {
        match self.table.get(key)? {
            Some(row) => {
                let bytes = row.value();
                let bitmap = RoaringBitmap::deserialize_from(bytes)
                    .map_err(SpaceStatsError::CorruptBitmap)?;
                Ok((bitmap, CONTAINER_KEY_BYTES + bytes.len() as u64))
            }
            None => Ok((RoaringBitmap::new(), 0)),
        }
    }

    fn store(&mut self, key: &StatsKey, bitmap: &RoaringBitmap) -> Result<(), SpaceStatsError> {
        self.buffer.clear();
        bitmap
            .serialize_into(&mut self.buffer)
            .map_err(SpaceStatsError::CorruptBitmap)?;
        self.table.insert(key, self.buffer.as_slice())?;
        Ok(())
    }

    fn members(&self, dimension: StatsDimension) -> Result<u64, SpaceStatsError> {
        let stored = self.table.get(&cardinality_key(self.scope, dimension))?;
        decode_cardinality(stored.as_ref().map(|row| row.value()))
    }

    fn set_members(
        &mut self,
        dimension: StatsDimension,
        members: u64,
    ) -> Result<(), SpaceStatsError> {
        let key = cardinality_key(self.scope, dimension);
        if members == 0 {
            self.table.remove(&key)?;
        } else {
            self.table.insert(&key, members.to_be_bytes().as_slice())?;
        }
        Ok(())
    }

    fn insert(
        &mut self,
        budget: &StatsBudget,
        dimension: StatsDimension,
        slot: u64,
    ) -> Result<(), SpaceStatsError> {
        let facet = dimension.facet();
        if self.header.is_saturated(facet) {
            return Ok(());
        }
        let (hi, lo) = split_slot(slot);
        let container = container_key(self.scope, dimension, hi);
        let (mut bitmap, old_bytes) = self.load(&container)?;
        if bitmap.contains(lo) {
            return Ok(());
        }
        let members = self.members(dimension)?;
        let new_session = members == 0 && facet == StatsFacet::Session;
        if new_session && !self.header.admits_session_key(budget) {
            self.header.saturate(facet);
            return Ok(());
        }
        bitmap.insert(lo);
        let new_bytes = CONTAINER_KEY_BYTES + bitmap.serialized_size() as u64;
        if !self
            .header
            .admits_bytes(budget, new_bytes.saturating_sub(old_bytes))
        {
            self.header.saturate(facet);
            return Ok(());
        }
        self.store(&container, &bitmap)?;
        self.header.resize(old_bytes, new_bytes);
        self.set_members(dimension, members + 1)?;
        if new_session {
            self.header.add_session_key();
        }
        Ok(())
    }

    fn remove(&mut self, dimension: StatsDimension, slot: u64) -> Result<(), SpaceStatsError> {
        let (hi, lo) = split_slot(slot);
        let container = container_key(self.scope, dimension, hi);
        let (mut bitmap, old_bytes) = self.load(&container)?;
        if !bitmap.remove(lo) {
            return Ok(());
        }
        if bitmap.is_empty() {
            self.table.remove(&container)?;
            self.header.resize(old_bytes, 0);
        } else {
            self.store(&container, &bitmap)?;
            self.header
                .resize(old_bytes, CONTAINER_KEY_BYTES + self.buffer.len() as u64);
        }
        let members = self.members(dimension)?.saturating_sub(1);
        self.set_members(dimension, members)?;
        if members == 0 && dimension.facet() == StatsFacet::Session {
            self.header.remove_session_key();
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), SpaceStatsError> {
        if self.header == self.stored_header {
            return Ok(());
        }
        let key = header_key(self.scope);
        if self.header.is_empty() {
            self.table.remove(&key)?;
        } else {
            self.table.insert(&key, self.header.encode().as_slice())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};

    use redb::{Database, ReadableDatabase};

    use super::*;
    use crate::space_stats::fixtures::{row, NAMESPACE, SPACE};
    use crate::tables::memory::MemoryMetadata;

    const DAY: u64 = 86_400 * 1_000_000_000;

    fn scope() -> RowScope {
        RowScope::from_bytes(NAMESPACE, SPACE)
    }

    fn database() -> Database {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let wtxn = db.begin_write().unwrap();
        materialize(&wtxn).unwrap();
        wtxn.commit().unwrap();
        db
    }

    fn apply(
        db: &Database,
        budget: &StatsBudget,
        before: Option<&MemoryMetadata>,
        after: Option<&MemoryMetadata>,
    ) {
        let wtxn = db.begin_write().unwrap();
        record_transition(
            &wtxn,
            budget,
            before.map(StatsImage::of),
            after.map(StatsImage::of),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    fn members(db: &Database, scope: RowScope, dimension: StatsDimension) -> u64 {
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACE_STATS_TABLE).unwrap();
        let stored = table.get(&cardinality_key(scope, dimension)).unwrap();
        decode_cardinality(stored.as_ref().map(|row| row.value())).unwrap()
    }

    fn header(db: &Database, scope: RowScope) -> SpaceStatsHeader {
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACE_STATS_TABLE).unwrap();
        let stored = table.get(&header_key(scope)).unwrap();
        decode_header(stored.as_ref().map(|row| row.value())).unwrap()
    }

    /// Header, cardinality and container rows in the whole table.
    fn row_counts(db: &Database) -> (u64, u64, u64) {
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACE_STATS_TABLE).unwrap();
        let mut counts = (0, 0, 0);
        for entry in table.iter().unwrap() {
            match entry.unwrap().0.value().2 {
                HEADER => counts.0 += 1,
                tag if tag & CARDINALITY != 0 => counts.1 += 1,
                _ => counts.2 += 1,
            }
        }
        counts
    }

    fn container_bytes(db: &Database) -> u64 {
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACE_STATS_TABLE).unwrap();
        table
            .iter()
            .unwrap()
            .map(|entry| entry.unwrap())
            .filter(|(key, _)| key.value().2 & CARDINALITY == 0)
            .map(|(_, value)| CONTAINER_KEY_BYTES + value.value().len() as u64)
            .sum()
    }

    #[test]
    fn admit_forget_restore_drop_moves_the_slot() {
        let db = database();
        let budget = StatsBudget::PER_SPACE;
        let live = row(5, 1, 9, 3 * DAY, true);
        let gone = row(5, 1, 9, 3 * DAY, false);

        apply(&db, &budget, None, Some(&live));
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 1);
        assert_eq!(members(&db, scope(), StatsDimension::Session(9)), 1);
        assert_eq!(members(&db, scope(), StatsDimension::Day(3)), 1);
        assert_eq!(header(&db, scope()).session_keys(), 1);
        assert_eq!(header(&db, scope()).bitmap_bytes(), container_bytes(&db));

        apply(&db, &budget, Some(&live), Some(&gone));
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 0);
        assert_eq!(members(&db, scope(), StatsDimension::Session(9)), 0);
        assert_eq!(members(&db, scope(), StatsDimension::Tombstoned), 1);
        assert_eq!(header(&db, scope()).session_keys(), 0);
        assert_eq!(header(&db, scope()).bitmap_bytes(), container_bytes(&db));

        apply(&db, &budget, Some(&gone), Some(&live));
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 1);
        assert_eq!(members(&db, scope(), StatsDimension::Tombstoned), 0);

        apply(&db, &budget, Some(&live), Some(&gone));
        apply(&db, &budget, Some(&gone), None);
        assert_eq!(row_counts(&db), (0, 0, 0));
    }

    #[test]
    fn slots_in_different_containers_share_one_cardinality() {
        let db = database();
        let budget = StatsBudget::PER_SPACE;
        apply(&db, &budget, None, Some(&row(1, 0, 9, DAY, true)));
        apply(&db, &budget, None, Some(&row(70_000, 0, 9, DAY, true)));
        assert_eq!(members(&db, scope(), StatsDimension::Kind(0)), 2);
        // Kind, session and day each hold two containers.
        assert_eq!(row_counts(&db), (1, 3, 6));
        assert_eq!(header(&db, scope()).bitmap_bytes(), container_bytes(&db));
    }

    #[test]
    fn remove_absent_is_noop() {
        let db = database();
        let budget = StatsBudget::PER_SPACE;
        let gone = row(5, 1, 9, DAY, false);
        apply(&db, &budget, Some(&gone), None);
        apply(&db, &budget, Some(&row(5, 1, 9, DAY, true)), Some(&gone));
        assert_eq!(members(&db, scope(), StatsDimension::Tombstoned), 1);
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 0);
        let live = row(6, 1, 9, DAY, true);
        apply(&db, &budget, None, Some(&live));
        apply(&db, &budget, None, Some(&live));
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 1);
    }

    #[test]
    fn bitmap_byte_bound_saturates_dimension() {
        let db = database();
        let one_container = {
            let mut bitmap = RoaringBitmap::new();
            bitmap.insert(5);
            CONTAINER_KEY_BYTES + bitmap.serialized_size() as u64
        };
        let budget = StatsBudget::new(
            NonZeroU64::new(one_container + 1).unwrap(),
            NonZeroU32::new(16).unwrap(),
        );
        let live = row(5, 1, 9, DAY, true);
        apply(&db, &budget, None, Some(&live));
        let state = header(&db, scope());
        assert!(!state.is_saturated(StatsFacet::Kind));
        assert!(state.is_saturated(StatsFacet::Session));
        assert!(state.is_saturated(StatsFacet::Day));
        assert!(state.bitmap_bytes() <= budget.max_bitmap_bytes());
        assert_eq!(state.bitmap_bytes(), container_bytes(&db));
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 1);
        assert_eq!(members(&db, scope(), StatsDimension::Session(9)), 0);

        // A saturated facet takes no adds even when the budget has room again.
        let gone = row(5, 1, 9, DAY, false);
        apply(&db, &budget, Some(&live), Some(&gone));
        apply(&db, &budget, Some(&gone), None);
        apply(&db, &budget, None, Some(&row(6, 1, 9, DAY, true)));
        assert_eq!(members(&db, scope(), StatsDimension::Session(9)), 0);
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 1);
        assert!(header(&db, scope()).bitmap_bytes() <= budget.max_bitmap_bytes());
    }

    #[test]
    fn session_key_bound_saturates_sessions() {
        let db = database();
        let budget = StatsBudget::new(
            NonZeroU64::new(1 << 20).unwrap(),
            NonZeroU32::new(2).unwrap(),
        );
        for (slot, session) in [(1, 1), (2, 2), (3, 3), (4, 1)] {
            apply(&db, &budget, None, Some(&row(slot, 0, session, DAY, true)));
        }
        let state = header(&db, scope());
        assert!(state.is_saturated(StatsFacet::Session));
        assert!(!state.is_saturated(StatsFacet::Kind));
        assert_eq!(state.session_keys(), 2);
        assert_eq!(members(&db, scope(), StatsDimension::Session(3)), 0);
        assert_eq!(members(&db, scope(), StatsDimension::Session(1)), 1);
        assert_eq!(members(&db, scope(), StatsDimension::Kind(0)), 4);
    }

    #[test]
    fn purge_space_stats_leaves_sibling() {
        let db = database();
        let budget = StatsBudget::PER_SPACE;
        let mut sibling = row(5, 1, 9, DAY, true);
        sibling.space_id_bytes = [5; 16];
        apply(&db, &budget, None, Some(&row(5, 1, 9, DAY, true)));
        apply(&db, &budget, None, Some(&sibling));
        let wtxn = db.begin_write().unwrap();
        purge_space_stats(&wtxn, scope()).unwrap();
        wtxn.commit().unwrap();
        assert!(header(&db, scope()).is_empty());
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 0);
        let sibling_scope = RowScope::from_bytes(NAMESPACE, [5; 16]);
        assert_eq!(members(&db, sibling_scope, StatsDimension::Kind(1)), 1);
        assert_eq!(row_counts(&db), (1, 3, 3));
    }

    #[test]
    fn corrupt_header_does_not_refuse_the_write() {
        let db = database();
        {
            let wtxn = db.begin_write().unwrap();
            let mut bytes = SpaceStatsHeader::default().encode();
            bytes[3] ^= 1;
            wtxn.open_table(SPACE_STATS_TABLE)
                .unwrap()
                .insert(&header_key(scope()), bytes.as_slice())
                .unwrap();
            wtxn.commit().unwrap();
        }
        let live = row(5, 1, 9, DAY, true);
        {
            let wtxn = db.begin_write().unwrap();
            let delta = StatsImage::diff(None, Some(&StatsImage::of(&live)))
                .unwrap()
                .unwrap();
            assert!(matches!(
                apply_delta(&wtxn, &StatsBudget::PER_SPACE, &delta),
                Err(SpaceStatsError::CorruptHeader)
            ));
        }
        apply(&db, &StatsBudget::PER_SPACE, None, Some(&live));
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 1);
        assert_eq!(header(&db, scope()).bitmap_bytes(), container_bytes(&db));
    }
}
