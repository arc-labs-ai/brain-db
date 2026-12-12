//! Checksummed control, dimension and journal rows for each space.
//!
//! The scope leads every key. Dimension rows use a count flag and a bank
//! flag. Container keys hold the high 32 bits of a packed slot, and their
//! bitmaps hold the low 16 bits.

use redb::{ReadTransaction, ReadableTable, Table, TableDefinition, WriteTransaction};
use roaring::RoaringBitmap;

pub use super::header::StatsKey;
use super::header::{
    checked_payload, row_checksum, ControlState, SpaceStatsError, SpaceStatsHeader, StatsBank,
    StatsBudget, CHECKSUM_LEN, HEADER_LEN, JOURNAL_MAX_BYTES, JOURNAL_MAX_ENTRIES,
};
use super::image::{
    GraphCensus, JournalEntry, StatsDelta, StatsDimension, StatsFacet, StatsImage, MAX_PACKED_SLOT,
};
use crate::tables::scope::RowScope;

pub const SPACE_STATS_TABLE: TableDefinition<'static, StatsKey, &[u8]> =
    TableDefinition::new("space_stats");

/// Tag bit of a cardinality row.
pub const CARDINALITY: u8 = 0x40;
/// Tag of the header row.
pub const HEADER: u8 = 0xFF;

pub const JOURNAL: u8 = 0xFE;

pub const fn journal_key(scope: RowScope, attempt: u64, seq: u32) -> StatsKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        JOURNAL,
        attempt,
        seq,
    )
}

/// Key bytes of one container row, charged to the budget with its value.
pub const CONTAINER_KEY_BYTES: u64 = 4 + 16 + 1 + 8 + 4;

/// Create the table so read transactions can open it.
pub fn materialize(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    drop(wtxn.open_table(SPACE_STATS_TABLE)?);
    Ok(())
}

#[must_use]
pub const fn header_key(scope: RowScope) -> StatsKey {
    (scope.namespace_id, scope.space_id_bytes, HEADER, 0, 0)
}

#[must_use]
pub const fn bank_cardinality_key(
    scope: RowScope,
    bank: StatsBank,
    dimension: StatsDimension,
) -> StatsKey {
    let (tag, key) = dimension.encode();
    (
        scope.namespace_id,
        scope.space_id_bytes,
        CARDINALITY | bank.flag() | tag,
        key,
        0,
    )
}

#[must_use]
pub const fn bank_container_key(
    scope: RowScope,
    bank: StatsBank,
    dimension: StatsDimension,
    hi: u32,
) -> StatsKey {
    let (tag, key) = dimension.encode();
    (
        scope.namespace_id,
        scope.space_id_bytes,
        bank.flag() | tag,
        key,
        hi,
    )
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

#[cfg(test)]
pub const fn cardinality_key(scope: RowScope, dimension: StatsDimension) -> StatsKey {
    bank_cardinality_key(scope, StatsBank::A, dimension)
}

#[cfg(test)]
pub const fn container_key(scope: RowScope, dimension: StatsDimension, hi: u32) -> StatsKey {
    bank_container_key(scope, StatsBank::A, dimension, hi)
}

/// The containers of one dimension in the selected bank.
pub const fn dimension_containers(
    scope: RowScope,
    bank: StatsBank,
    dimension: StatsDimension,
) -> (StatsKey, StatsKey) {
    (
        bank_container_key(scope, bank, dimension, 0),
        bank_container_key(scope, bank, dimension, u32::MAX),
    )
}

/// Split a validated 48-bit slot into its container and in-container value.
pub const fn split_slot(slot: u64) -> Result<(u32, u32), SpaceStatsError> {
    if slot > MAX_PACKED_SLOT {
        return Err(SpaceStatsError::SlotOutOfRange(slot));
    }
    Ok(((slot >> 16) as u32, (slot & 0xffff) as u32))
}

/// Join a container and its low 16 bits back into a packed slot.
pub const fn join_slot(hi: u32, lo: u32) -> u64 {
    ((hi as u64) << 16) | lo as u64
}

fn header_bytes(bytes: &[u8]) -> Result<&[u8; HEADER_LEN], SpaceStatsError> {
    bytes.try_into().map_err(|_| SpaceStatsError::CorruptHeader)
}

pub fn decode_control(
    key: &StatsKey,
    bytes: Option<&[u8]>,
) -> Result<Option<SpaceStatsHeader>, SpaceStatsError> {
    bytes
        .map(|bytes| SpaceStatsHeader::decode_for(key, header_bytes(bytes)?))
        .transpose()
}

pub fn decode_cardinality(key: &StatsKey, bytes: Option<&[u8]>) -> Result<u64, SpaceStatsError> {
    let Some(bytes) = bytes else {
        return Ok(0);
    };
    if bytes.len() != 8 + CHECKSUM_LEN {
        return Err(SpaceStatsError::CorruptCardinality);
    }
    let payload = checked_payload(key, bytes).ok_or(SpaceStatsError::CorruptCardinality)?;
    let count = u64::from_be_bytes(
        payload
            .try_into()
            .map_err(|_| SpaceStatsError::CorruptCardinality)?,
    );
    if !(1..=MAX_PACKED_SLOT + 1).contains(&count) {
        return Err(SpaceStatsError::CorruptCardinality);
    }
    Ok(count)
}

pub fn decode_bitmap(key: &StatsKey, bytes: &[u8]) -> Result<RoaringBitmap, SpaceStatsError> {
    let invalid = || {
        SpaceStatsError::CorruptBitmap(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid stats bitmap row",
        ))
    };
    if bytes.len() > CONTAINER_VALUE_BYTES {
        return Err(invalid());
    }
    let mut payload = checked_payload(key, bytes).ok_or_else(invalid)?;
    let bitmap =
        RoaringBitmap::deserialize_from(&mut payload).map_err(SpaceStatsError::CorruptBitmap)?;
    if !payload.is_empty() || !matches!(bitmap.max(), Some(max) if max <= u16::MAX.into()) {
        return Err(invalid());
    }
    Ok(bitmap)
}

/// Counts bitmap and cardinality row operations during a stats transition.
#[derive(Default)]
pub struct StatsWork {
    bitmap_rows: usize,
    cardinality_rows: usize,
}

impl StatsWork {
    pub fn bitmap_rows(&self) -> usize {
        self.bitmap_rows
    }

    pub fn cardinality_rows(&self) -> usize {
        self.cardinality_rows
    }
}

/// Move a memory's slot between bitmaps for one row change, inside the
/// row's own write transaction. `before` is the image of the row as it was
/// (`None` when the transaction creates it); `after` the image of the row as
/// written (`None` when the transaction deletes it). A change that leaves
/// every facet as it was writes nothing. The returned counts include reads,
/// writes and deletes of bitmap and cardinality rows.
///
/// A damaged index is marked unavailable in the same transaction as the
/// records change. The caller aborts on storage failure.
pub fn record_transition(
    wtxn: &WriteTransaction,
    budget: &StatsBudget,
    before: Option<StatsImage>,
    after: Option<StatsImage>,
) -> Result<StatsWork, SpaceStatsError> {
    let mut work = StatsWork::default();
    let Some(delta) = StatsImage::diff(before.as_ref(), after.as_ref())? else {
        return Ok(work);
    };
    validate_slots(&delta)?;
    record_change(
        wtxn,
        delta.scope,
        |table, header, bank| maintain_index(table, budget, &delta, header, bank, &mut work),
        |key| JournalEntry::new(before, after)?.encode(key),
    )?;
    Ok(work)
}

/// Account for a graph row replacement in the same transaction as the row.
/// A missing or excluded row contributes the default census.
pub fn record_graph_transition(
    wtxn: &WriteTransaction,
    scope: RowScope,
    before: GraphCensus,
    after: GraphCensus,
) -> Result<(), SpaceStatsError> {
    if before == after {
        return Ok(());
    }
    record_change(
        wtxn,
        scope,
        |table, mut header, _| {
            header.apply_graph_transition(before, after)?;
            write_control(table, scope, header)
        },
        |key| Ok(encode_graph_transition(key, before, after)),
    )
}

/// Committed table cardinalities in one resident generation.
pub enum ResidentCardinality {
    Sessions(u64),
    MemoryVectors(u64),
    EntityVectors(u64),
}

/// Refresh an exact table count in the transaction that changes its cardinality.
pub fn record_resident_cardinality(
    txn: &WriteTransaction,
    scope: RowScope,
    cardinality: ResidentCardinality,
) -> Result<(), redb::StorageError> {
    let update = || -> Result<(), SpaceStatsError> {
        let mut table = txn.open_table(SPACE_STATS_TABLE)?;
        match load_control(&table, scope) {
            Ok(Some(mut header)) if matches!(header.control().1, ControlState::Ready { .. }) => {
                header.set_cardinality(cardinality);
                write_control(&mut table, scope, header)
            }
            Ok(_) => Ok(()),
            Err(error) if error.is_corrupt_index() => {
                write_control(&mut table, scope, SpaceStatsHeader::default())
            }
            Err(error) => Err(error),
        }
    };
    update().map_err(super::graph_rows::stats_storage_error)
}

fn record_change<Encoded: AsRef<[u8]>>(
    wtxn: &WriteTransaction,
    scope: RowScope,
    apply: impl FnOnce(
        &mut Table<'_, StatsKey, &'static [u8]>,
        SpaceStatsHeader,
        StatsBank,
    ) -> Result<(), SpaceStatsError>,
    encode: impl FnOnce(&StatsKey) -> Result<Encoded, SpaceStatsError>,
) -> Result<(), SpaceStatsError> {
    let mut table = wtxn.open_table(SPACE_STATS_TABLE)?;
    let result = match load_control(&table, scope) {
        Ok(Some(header)) => match header.control() {
            (bank, ControlState::Ready { .. }) => apply(&mut table, header, bank),
            (_, ControlState::Rebuilding { .. }) => {
                append_journal(&mut table, scope, header, encode)
            }
            (_, ControlState::Unavailable) => Ok(()),
        },
        Ok(None) => Ok(()),
        Err(error) => Err(error),
    };
    if let Err(error) = result {
        if !error.is_corrupt_index() {
            return Err(error);
        }
        write_control(&mut table, scope, SpaceStatsHeader::default())?;
    }
    Ok(())
}

fn validate_slots(delta: &StatsDelta) -> Result<(), SpaceStatsError> {
    for (slot, _) in delta.removed.iter().chain(delta.added.iter()) {
        split_slot(*slot)?;
    }
    Ok(())
}

pub fn load_control(
    table: &impl ReadableTable<StatsKey, &'static [u8]>,
    scope: RowScope,
) -> Result<Option<SpaceStatsHeader>, SpaceStatsError> {
    let key = header_key(scope);
    let row = table.get(key)?;
    decode_control(&key, row.as_ref().map(|row| row.value()))
}

impl SpaceStatsHeader {
    /// Read the checksummed control row from a committed snapshot.
    pub fn read_scoped(
        txn: &ReadTransaction,
        scope: RowScope,
    ) -> Result<Option<Self>, SpaceStatsError> {
        match txn.open_table(SPACE_STATS_TABLE) {
            Ok(table) => load_control(&table, scope),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn is_quarantined(&self) -> bool {
        matches!(self.control().1, ControlState::Unavailable)
    }
}

pub fn write_control(
    table: &mut Table<'_, StatsKey, &'static [u8]>,
    scope: RowScope,
    header: SpaceStatsHeader,
) -> Result<(), SpaceStatsError> {
    let key = header_key(scope);
    #[cfg(test)]
    if FAIL_CONTROL_WRITE.with(|fault| fault.replace(false)) {
        return Err(redb::StorageError::Io(std::io::Error::other("control insert fault")).into());
    }
    table.insert(key, header.encode_for(&key).as_slice())?;
    Ok(())
}

#[cfg(test)]
std::thread_local! {
    static FAIL_CONTROL_WRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn append_journal<Encoded: AsRef<[u8]>>(
    table: &mut Table<'_, StatsKey, &'static [u8]>,
    scope: RowScope,
    header: SpaceStatsHeader,
    encode: impl FnOnce(&StatsKey) -> Result<Encoded, SpaceStatsError>,
) -> Result<(), SpaceStatsError> {
    let (
        bank,
        ControlState::Rebuilding {
            attempt,
            next,
            bytes,
        },
    ) = header.control()
    else {
        return Err(SpaceStatsError::CorruptHeader);
    };
    if next == JOURNAL_MAX_ENTRIES {
        return write_control(table, scope, SpaceStatsHeader::default());
    }
    let key = journal_key(scope, attempt, next);
    let encoded = encode(&key)?;
    let value = encoded.as_ref();
    let bytes = bytes + value.len() as u32;
    if bytes > JOURNAL_MAX_BYTES {
        return write_control(table, scope, SpaceStatsHeader::default());
    }

    let header = header.with_control(
        bank,
        ControlState::Rebuilding {
            attempt,
            next: next + 1,
            bytes,
        },
    )?;
    table.insert(key, value)?;
    write_control(table, scope, header)
}

fn maintain_index(
    table: &mut Table<'_, StatsKey, &'static [u8]>,
    budget: &StatsBudget,
    delta: &StatsDelta,
    header: SpaceStatsHeader,
    bank: StatsBank,
    work: &mut StatsWork,
) -> Result<(), SpaceStatsError> {
    let updated = update_index(table, budget, delta, header, bank, work)?;
    if updated != header {
        write_control(table, delta.scope, updated)?;
    }
    Ok(())
}

pub fn apply_candidate_transition(
    table: &mut Table<'_, StatsKey, &'static [u8]>,
    budget: &StatsBudget,
    header: SpaceStatsHeader,
    before: Option<&StatsImage>,
    after: Option<&StatsImage>,
) -> Result<SpaceStatsHeader, SpaceStatsError> {
    let Some(delta) = StatsImage::diff(before, after)? else {
        return Ok(header);
    };
    validate_slots(&delta)?;
    let bank = header.ready_bank().ok_or(SpaceStatsError::CorruptHeader)?;
    update_index(
        table,
        budget,
        &delta,
        header,
        bank,
        &mut StatsWork::default(),
    )
}

// Memory journal entries start with an image-presence byte (0 or 1).
const GRAPH_TRANSITION: u8 = 2;
const GRAPH_JOURNAL_PAYLOAD: usize = 1 + 2 * 32;

fn encode_graph_transition(
    key: &StatsKey,
    before: GraphCensus,
    after: GraphCensus,
) -> [u8; GRAPH_JOURNAL_PAYLOAD + CHECKSUM_LEN] {
    let mut bytes = [0; GRAPH_JOURNAL_PAYLOAD + CHECKSUM_LEN];
    let (payload, checksum) = bytes.split_at_mut(GRAPH_JOURNAL_PAYLOAD);
    payload[0] = GRAPH_TRANSITION;
    payload[1..33].copy_from_slice(&before.encode());
    payload[33..].copy_from_slice(&after.encode());
    checksum.copy_from_slice(&row_checksum(key, payload));
    bytes
}

pub fn replay_journal(
    table: &mut Table<'_, StatsKey, &'static [u8]>,
    budget: &StatsBudget,
    mut header: SpaceStatsHeader,
    scope: RowScope,
    attempt: u64,
    entries: std::ops::Range<u32>,
) -> Result<SpaceStatsHeader, SpaceStatsError> {
    for seq in entries {
        let key = journal_key(scope, attempt, seq);
        let images = {
            let row = table.get(key)?.ok_or(SpaceStatsError::CorruptJournal)?;
            let bytes = row.value();
            if bytes.first() == Some(&GRAPH_TRANSITION) {
                let payload = checked_payload(&key, bytes)
                    .filter(|payload| payload.len() == GRAPH_JOURNAL_PAYLOAD)
                    .ok_or(SpaceStatsError::CorruptJournal)?;
                header.apply_graph_transition(
                    GraphCensus::decode(payload[1..33].try_into().unwrap()),
                    GraphCensus::decode(payload[33..].try_into().unwrap()),
                )?;
                continue;
            }
            JournalEntry::decode(&key, bytes)?.images()
        };
        header = apply_candidate_transition(
            table,
            budget,
            header,
            images.0.as_ref(),
            images.1.as_ref(),
        )?;
    }
    Ok(header)
}

fn update_index(
    table: &mut Table<'_, StatsKey, &'static [u8]>,
    budget: &StatsBudget,
    delta: &StatsDelta,
    header: SpaceStatsHeader,
    bank: StatsBank,
    work: &mut StatsWork,
) -> Result<SpaceStatsHeader, SpaceStatsError> {
    let mut header = header;
    header.apply_memory_transition(delta)?;
    if delta.removed.is_none() && delta.added.is_none() {
        return Ok(header);
    }
    let mut store = StatsStore {
        scope: delta.scope,
        bank,
        header,
        table,
        buffer: Vec::with_capacity(CONTAINER_VALUE_BYTES),
        work,
    };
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
    Ok(store.header)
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
pub const CONTAINER_VALUE_BYTES: usize = 8 + 4 + 4 + 8 * 1024 + CHECKSUM_LEN;

/// The index of one space, open for point updates in one write transaction.
struct StatsStore<'table, 'txn> {
    scope: RowScope,
    bank: StatsBank,
    header: SpaceStatsHeader,
    table: &'table mut Table<'txn, StatsKey, &'static [u8]>,
    /// Serialization scratch for every container this store writes, sized
    /// once for the largest container.
    buffer: Vec<u8>,
    work: &'table mut StatsWork,
}

impl StatsStore<'_, '_> {
    /// The container at `key` and its accounted bytes, `0` when absent.
    fn load(&mut self, key: &StatsKey) -> Result<(RoaringBitmap, u64), SpaceStatsError> {
        let stored = self.table.get(key)?;
        self.work.bitmap_rows += 1;
        match stored {
            Some(row) => {
                let bytes = row.value();
                let bitmap = decode_bitmap(key, bytes)?;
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
        let checksum = row_checksum(key, &self.buffer);
        self.buffer.extend_from_slice(&checksum);
        self.table.insert(key, self.buffer.as_slice())?;
        self.work.bitmap_rows += 1;
        Ok(())
    }

    fn members(&mut self, dimension: StatsDimension) -> Result<u64, SpaceStatsError> {
        let key = bank_cardinality_key(self.scope, self.bank, dimension);
        let stored = self.table.get(key)?;
        self.work.cardinality_rows += 1;
        decode_cardinality(&key, stored.as_ref().map(|row| row.value()))
    }

    fn set_members(
        &mut self,
        dimension: StatsDimension,
        members: u64,
    ) -> Result<(), SpaceStatsError> {
        let key = bank_cardinality_key(self.scope, self.bank, dimension);
        if members == 0 {
            self.table.remove(&key)?;
            self.work.cardinality_rows += 1;
        } else {
            let mut row = [0; 8 + CHECKSUM_LEN];
            let (payload, digest) = row.split_at_mut(8);
            payload.copy_from_slice(&members.to_be_bytes());
            digest.copy_from_slice(&row_checksum(&key, payload));
            self.table.insert(&key, row.as_slice())?;
            self.work.cardinality_rows += 1;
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
        let (hi, lo) = split_slot(slot)?;
        let container = bank_container_key(self.scope, self.bank, dimension, hi);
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
        let new_bytes = CONTAINER_KEY_BYTES + (bitmap.serialized_size() + CHECKSUM_LEN) as u64;
        if !self
            .header
            .admits_bytes(budget, new_bytes.saturating_sub(old_bytes))
        {
            self.header.saturate(facet);
            return Ok(());
        }
        self.store(&container, &bitmap)?;
        self.header.resize(old_bytes, new_bytes);
        if members > MAX_PACKED_SLOT {
            return Err(SpaceStatsError::CorruptCardinality);
        }
        self.set_members(dimension, members + 1)?;
        if new_session {
            self.header.add_session_key();
        }
        Ok(())
    }

    fn remove(&mut self, dimension: StatsDimension, slot: u64) -> Result<(), SpaceStatsError> {
        let (hi, lo) = split_slot(slot)?;
        let container = bank_container_key(self.scope, self.bank, dimension, hi);
        let (mut bitmap, old_bytes) = self.load(&container)?;
        if !bitmap.remove(lo) {
            return Ok(());
        }
        if bitmap.is_empty() {
            self.table.remove(&container)?;
            self.work.bitmap_rows += 1;
            self.header.resize(old_bytes, 0);
        } else {
            self.store(&container, &bitmap)?;
            self.header
                .resize(old_bytes, CONTAINER_KEY_BYTES + self.buffer.len() as u64);
        }
        let members = self
            .members(dimension)?
            .checked_sub(1)
            .ok_or(SpaceStatsError::CorruptCardinality)?;
        self.set_members(dimension, members)?;
        if members == 0 && dimension.facet() == StatsFacet::Session {
            self.header.remove_session_key();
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
    use crate::space_stats::{RedbSpaceStats, StatsAnswer, StatsProvider};
    use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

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
        seed_ready(&db, scope());
        db
    }

    fn seed_ready(db: &Database, scope: RowScope) {
        let wtxn = db.begin_write().unwrap();
        write_control(
            &mut wtxn.open_table(SPACE_STATS_TABLE).unwrap(),
            scope,
            SpaceStatsHeader::ready(StatsBank::A),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    fn apply(
        db: &Database,
        budget: &StatsBudget,
        before: Option<&MemoryMetadata>,
        after: Option<&MemoryMetadata>,
    ) {
        let wtxn = db.begin_write().unwrap();
        let _work = record_transition(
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
        let key = cardinality_key(scope, dimension);
        let stored = table.get(key).unwrap();
        decode_cardinality(&key, stored.as_ref().map(|row| row.value())).unwrap()
    }

    fn header(db: &Database, scope: RowScope) -> SpaceStatsHeader {
        stored_header(db, scope).unwrap()
    }

    fn stored_header(db: &Database, scope: RowScope) -> Option<SpaceStatsHeader> {
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACE_STATS_TABLE).unwrap();
        let key = header_key(scope);
        let stored = table.get(key).unwrap();
        decode_control(&key, stored.as_ref().map(|row| row.value())).unwrap()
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
    fn stats_availability_ready_survives_removing_last_slot() {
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
        assert_eq!(row_counts(&db), (1, 0, 0));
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
        let live = row(5, 1, 9, DAY, true);
        apply(&db, &budget, None, Some(&live));
        apply(&db, &budget, Some(&live), Some(&gone));
        assert_eq!(members(&db, scope(), StatsDimension::Tombstoned), 1);
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 0);
        let live = row(6, 1, 9, DAY, true);
        apply(&db, &budget, None, Some(&live));
        apply(&db, &budget, Some(&live), Some(&live));
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 1);
    }

    #[test]
    fn stats_availability_checksum_bytes_count_toward_budget() {
        let db = database();
        let one_container = {
            let mut bitmap = RoaringBitmap::new();
            bitmap.insert(5);
            CONTAINER_KEY_BYTES + (bitmap.serialized_size() + CHECKSUM_LEN) as u64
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
    fn stats_availability_purge_leaves_sibling() {
        let db = database();
        let budget = StatsBudget::PER_SPACE;
        let mut sibling = row(5, 1, 9, DAY, true);
        sibling.space_id_bytes = [5; 16];
        let sibling_scope = RowScope::from_bytes(NAMESPACE, [5; 16]);
        seed_ready(&db, sibling_scope);
        apply(&db, &budget, None, Some(&row(5, 1, 9, DAY, true)));
        apply(&db, &budget, None, Some(&sibling));
        let wtxn = db.begin_write().unwrap();
        purge_space_stats(&wtxn, scope()).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(stored_header(&db, scope()), None);
        assert_eq!(members(&db, scope(), StatsDimension::Kind(1)), 0);
        assert_eq!(members(&db, sibling_scope, StatsDimension::Kind(1)), 1);
        assert_eq!(row_counts(&db), (1, 3, 3));
    }

    fn damage_checksum(db: &Database, key: StatsKey) {
        let wtxn = db.begin_write().unwrap();
        let mut table = wtxn.open_table(SPACE_STATS_TABLE).unwrap();
        let mut bytes = table.get(key).unwrap().unwrap().value().to_vec();
        *bytes.last_mut().unwrap() ^= 1;
        table.insert(key, bytes.as_slice()).unwrap();
        drop(table);
        wtxn.commit().unwrap();
    }

    fn record_with_stats(db: &Database, row: &MemoryMetadata) -> Result<(), SpaceStatsError> {
        let wtxn = db.begin_write()?;
        wtxn.open_table(MEMORIES_TABLE)?
            .insert(&row.memory_id_bytes, row)?;
        let _work = record_transition(
            &wtxn,
            &StatsBudget::PER_SPACE,
            None,
            Some(StatsImage::of(row)),
        )?;
        wtxn.commit()?;
        Ok(())
    }

    #[test]
    fn stats_availability_bad_checksum_quarantines_index_and_commits_record() {
        let kind = StatsDimension::Kind(1);
        for key in [
            header_key(scope()),
            cardinality_key(scope(), kind),
            container_key(scope(), kind, 0),
        ] {
            let db = database();
            record_with_stats(&db, &row(5, 1, 9, DAY, true)).unwrap();
            damage_checksum(&db, key);
            {
                let txn = db.begin_read().unwrap();
                let stats = RedbSpaceStats::new(&txn, scope());
                assert_eq!(stats.members(kind).unwrap(), StatsAnswer::Unindexed);
                if key.2 != kind.encode().0 {
                    assert_eq!(stats.cardinality(kind).unwrap(), StatsAnswer::Unindexed);
                }
            }

            let next = row(6, 1, 9, DAY, true);
            record_with_stats(&db, &next).unwrap();
            assert_eq!(header(&db, scope()), SpaceStatsHeader::default());
            let txn = db.begin_read().unwrap();
            let records = txn.open_table(MEMORIES_TABLE).unwrap();
            assert!(records.get(next.memory_id_bytes).unwrap().is_some());
            assert_eq!(
                RedbSpaceStats::new(&txn, scope())
                    .cardinality(kind)
                    .unwrap(),
                StatsAnswer::Unindexed
            );
        }
    }

    #[test]
    fn stats_availability_relocated_rows_are_unindexed_and_quarantined() {
        let kind = StatsDimension::Kind(1);
        let other_kind = StatsDimension::Kind(2);
        let scope = scope();
        let count = cardinality_key(scope, kind);
        let bitmap = container_key(scope, kind, 0);
        for (source, target, bank, dimension, next) in [
            (
                count,
                cardinality_key(scope, other_kind),
                StatsBank::A,
                other_kind,
                row(6, 2, 9, DAY, true),
            ),
            (
                count,
                bank_cardinality_key(scope, StatsBank::B, kind),
                StatsBank::B,
                kind,
                row(6, 1, 9, DAY, true),
            ),
            (
                bitmap,
                container_key(scope, kind, 1),
                StatsBank::A,
                kind,
                row(65_536, 1, 9, DAY, true),
            ),
            (
                bitmap,
                container_key(scope, other_kind, 0),
                StatsBank::A,
                other_kind,
                row(6, 2, 9, DAY, true),
            ),
            (
                bitmap,
                bank_container_key(scope, StatsBank::B, kind, 0),
                StatsBank::B,
                kind,
                row(6, 1, 9, DAY, true),
            ),
        ] {
            let db = database();
            record_with_stats(&db, &row(5, 1, 9, DAY, true)).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut table = wtxn.open_table(SPACE_STATS_TABLE).unwrap();
                let bytes = table.get(source).unwrap().unwrap().value().to_vec();
                table.insert(target, bytes.as_slice()).unwrap();
                if bank == StatsBank::B {
                    write_control(&mut table, scope, SpaceStatsHeader::ready(bank)).unwrap();
                }
            }
            wtxn.commit().unwrap();

            {
                let txn = db.begin_read().unwrap();
                let stats = RedbSpaceStats::new(&txn, scope);
                if source == count {
                    assert_eq!(
                        stats.cardinality(dimension).unwrap(),
                        StatsAnswer::Unindexed,
                        "{target:?}"
                    );
                }
                assert_eq!(
                    stats.members(dimension).unwrap(),
                    StatsAnswer::Unindexed,
                    "{target:?}"
                );
            }
            record_with_stats(&db, &next).unwrap_or_else(|error| {
                panic!(
                    "failed to commit memory for relocated row {target:?} in {bank:?}: {error:?}"
                )
            });
            let txn = db.begin_read().unwrap();
            let table = txn.open_table(SPACE_STATS_TABLE).unwrap();
            let control = load_control(&table, scope).unwrap().unwrap();
            assert_eq!(control, SpaceStatsHeader::default(), "{target:?}");
            assert_eq!(control.ready_bank(), None, "{target:?}");
            let stats = RedbSpaceStats::new(&txn, scope);
            assert_eq!(
                stats.cardinality(dimension).unwrap(),
                StatsAnswer::Unindexed,
                "{target:?}"
            );
            assert_eq!(
                stats.members(dimension).unwrap(),
                StatsAnswer::Unindexed,
                "{target:?}"
            );
            assert!(txn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(next.memory_id_bytes)
                .unwrap()
                .is_some());
        }
    }

    #[test]
    fn stats_availability_control_write_failure_aborts_record() {
        let db = database();
        damage_checksum(&db, header_key(scope()));
        let next = row(6, 1, 9, DAY, true);
        FAIL_CONTROL_WRITE.with(|fault| fault.set(true));
        assert!(matches!(
            record_with_stats(&db, &next),
            Err(SpaceStatsError::Storage(_))
        ));
        let txn = db.begin_read().unwrap();
        assert!(txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(next.memory_id_bytes)
            .unwrap()
            .is_none());
        assert!(matches!(
            RedbSpaceStats::new(&txn, scope()).bitmap_bytes(),
            Err(SpaceStatsError::CorruptHeader)
        ));
    }

    #[test]
    fn stats_availability_packed_slot_endpoints() {
        let db = database();
        for slot in [0, MAX_PACKED_SLOT] {
            record_with_stats(&db, &row(slot, 1, 9, DAY, true)).unwrap();
        }
        let mut outside = row(7, 1, 9, DAY, true);
        outside.slot_id = MAX_PACKED_SLOT + 1;
        assert!(matches!(record_with_stats(&db, &outside),
            Err(SpaceStatsError::SlotOutOfRange(slot)) if slot == outside.slot_id));
        let txn = db.begin_read().unwrap();
        let StatsAnswer::Exact(slots) = RedbSpaceStats::new(&txn, scope())
            .members(StatsDimension::Kind(1))
            .unwrap()
        else {
            panic!("ready kind");
        };
        assert_eq!(slots.iter().collect::<Vec<_>>(), [0, MAX_PACKED_SLOT]);
    }
}
