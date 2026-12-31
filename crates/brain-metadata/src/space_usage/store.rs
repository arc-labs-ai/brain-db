//! `__space_memory_usage`: one row per memory a usage batch counted.
//!
//! Key: `(namespace u32, space [u8; 16], memory [u8; 16])`, so one space's
//! rows are one contiguous range in memory order. Value (41 bytes):
//! `SCHEMA | used u32 | not_used u32 | wrong u32 | recalled u32 |
//! last_used_at u64 | last_recalled_at u64 | applied_lsn u64`, big-endian.

use brain_core::MemoryId;
use redb::{ReadableTable, Table, TableDefinition};

use super::{SpaceMemoryUsage, SpaceUsageCorruption, SpaceUsageError};
use crate::tables::scope::RowScope;

pub const ROWS: TableDefinition<RowKey, Row> = TableDefinition::new("__space_memory_usage");

/// `(namespace, space, memory)`, big-endian ids.
pub type RowKey = (u32, [u8; 16], [u8; 16]);

/// One encoded usage row.
pub type Row = [u8; ROW_LEN];

/// The writable usage table inside one write transaction.
type RowTable<'txn> = Table<'txn, RowKey, Row>;

const SCHEMA: u8 = 1;
const ROW_LEN: usize = 1 + 4 * 4 + 3 * 8;

fn key(scope: RowScope, memory: MemoryId) -> RowKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    )
}

/// `memory`'s row in `scope`, decoded.
pub fn read<T>(
    table: &T,
    scope: RowScope,
    memory: MemoryId,
) -> Result<Option<SpaceMemoryUsage>, SpaceUsageError>
where
    T: ReadableTable<RowKey, Row>,
{
    table
        .get(&key(scope, memory))?
        .map(|row| decode(&row.value()))
        .transpose()
}

/// Up to `limit` rows of `scope` after `after`, in memory order.
pub fn page<T>(
    table: &T,
    scope: RowScope,
    after: Option<MemoryId>,
    limit: usize,
) -> Result<Vec<(MemoryId, SpaceMemoryUsage)>, SpaceUsageError>
where
    T: ReadableTable<RowKey, Row>,
{
    let start = match after {
        None => [0u8; 16],
        Some(after) => match after.raw().checked_add(1) {
            Some(next) => next.to_be_bytes(),
            None => return Ok(Vec::new()),
        },
    };
    let lo = (scope.namespace_id, scope.space_id_bytes, start);
    let hi = (scope.namespace_id, scope.space_id_bytes, [0xFF; 16]);
    let mut rows = Vec::with_capacity(limit);
    for row in table.range(lo..=hi)?.take(limit) {
        let (key, value) = row?;
        let memory = MemoryId::from_be_bytes(key.value().2);
        rows.push((memory, decode(&value.value())?));
    }
    Ok(rows)
}

/// Stores `usage` as `memory`'s row in `scope`.
pub fn write(
    table: &mut RowTable<'_>,
    scope: RowScope,
    memory: MemoryId,
    usage: &SpaceMemoryUsage,
) -> Result<(), SpaceUsageError> {
    table.insert(&key(scope, memory), &encode(usage))?;
    Ok(())
}

/// Removes `memory`'s row in `scope`; answers whether one was there.
pub fn remove(
    table: &mut RowTable<'_>,
    scope: RowScope,
    memory: MemoryId,
) -> Result<bool, SpaceUsageError> {
    Ok(table.remove(&key(scope, memory))?.is_some())
}

fn encode(usage: &SpaceMemoryUsage) -> [u8; ROW_LEN] {
    let mut row = [0u8; ROW_LEN];
    row[0] = SCHEMA;
    row[1..5].copy_from_slice(&usage.used.to_be_bytes());
    row[5..9].copy_from_slice(&usage.not_used.to_be_bytes());
    row[9..13].copy_from_slice(&usage.wrong.to_be_bytes());
    row[13..17].copy_from_slice(&usage.recalled.to_be_bytes());
    row[17..25].copy_from_slice(&usage.last_used_at_unix_nanos.to_be_bytes());
    row[25..33].copy_from_slice(&usage.last_recalled_at_unix_nanos.to_be_bytes());
    row[33..41].copy_from_slice(&usage.applied_lsn.to_be_bytes());
    row
}

/// A stored row always carries the schema byte and the nonzero LSN of the
/// record that last counted it.
fn decode(row: &[u8; ROW_LEN]) -> Result<SpaceMemoryUsage, SpaceUsageError> {
    let u32_at = |at: usize| u32::from_be_bytes(row[at..at + 4].try_into().expect("fixed row"));
    let u64_at = |at: usize| u64::from_be_bytes(row[at..at + 8].try_into().expect("fixed row"));
    let usage = SpaceMemoryUsage {
        used: u32_at(1),
        not_used: u32_at(5),
        wrong: u32_at(9),
        recalled: u32_at(13),
        last_used_at_unix_nanos: u64_at(17),
        last_recalled_at_unix_nanos: u64_at(25),
        applied_lsn: u64_at(33),
    };
    if row[0] != SCHEMA || usage.applied_lsn == 0 {
        return Err(SpaceUsageCorruption::RowEncoding.into());
    }
    Ok(usage)
}
