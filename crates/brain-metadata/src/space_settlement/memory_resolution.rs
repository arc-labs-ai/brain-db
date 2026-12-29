//! What each memory's current publication adds to the space's resolution
//! counts: the roles it keeps as their words, holding no key (its unkeyed
//! references), and the facts it refused. One row per memory. Publishing, forgetting, restoring
//! and discarding the memory move the counts by the difference from what the
//! row last counted, so every counted unkeyed reference or refusal has exactly one
//! matching withdrawal and a replayed publication moves nothing.

use brain_core::MemoryId;
use redb::{ReadableTable, TableDefinition, WriteTransaction};

use super::{ResolutionEvent, SettlementError, SpaceSettlement};
use crate::tables::scope::RowScope;

/// `(namespace_id, space_id_bytes, memory)`.
type MemoryResolutionKey = (u32, [u8; 16], [u8; 16]);

/// `(unkeyed references, refused facts, counted)`. A row not counted
/// belongs to a soft-forgotten memory a restore counts again.
type MemoryResolutionRow = (u32, u32, bool);

/// One row per memory that has published, holding what its publication
/// counts.
pub const MEMORY_RESOLUTION_TABLE: TableDefinition<
    'static,
    MemoryResolutionKey,
    MemoryResolutionRow,
> = TableDefinition::new("memory_resolution_counts");

/// What one publication of a memory counts.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryResolution {
    unkeyed_references: u32,
    refused_facts: u32,
}

/// The change moving the counts from one publication to the next: at most
/// one event per count, each with the size of its difference.
type Moves = [(ResolutionEvent, u64); 2];

impl MemoryResolution {
    /// `unkeyed_references` roles kept as their words, holding no key, and
    /// `refused_facts` facts refused when composed, or dropped at admission
    /// as stating nothing (`self_relation`).
    #[must_use]
    pub const fn new(unkeyed_references: u32, refused_facts: u32) -> Self {
        Self {
            unkeyed_references,
            refused_facts,
        }
    }

    fn of_row((unkeyed_references, refused_facts, _): MemoryResolutionRow) -> Self {
        Self::new(unkeyed_references, refused_facts)
    }

    /// The signed difference moving the counts from `self` to `next`.
    fn moves_to(self, next: Self) -> Moves {
        [
            difference(
                self.unkeyed_references,
                next.unkeyed_references,
                ResolutionEvent::UnkeyedReferenceKept,
                ResolutionEvent::UnkeyedReferenceWithdrawn,
            ),
            difference(
                self.refused_facts,
                next.refused_facts,
                ResolutionEvent::FactRefused,
                ResolutionEvent::RefusalWithdrawn,
            ),
        ]
    }
}

fn difference(
    from: u32,
    to: u32,
    up: ResolutionEvent,
    down: ResolutionEvent,
) -> (ResolutionEvent, u64) {
    if to >= from {
        (up, u64::from(to - from))
    } else {
        (down, u64::from(from - to))
    }
}

fn key(scope: RowScope, memory: MemoryId) -> MemoryResolutionKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    )
}

fn record(txn: &WriteTransaction, moves: &Moves) -> Result<(), SettlementError> {
    if moves.iter().any(|&(_, times)| times > 0) {
        SpaceSettlement::record_resolution_repeated(txn, moves)?;
    }
    Ok(())
}

/// The counted resolution `memory` holds now: zero for a memory that never
/// published or whose publication is withdrawn.
fn counted(
    table: &impl ReadableTable<MemoryResolutionKey, MemoryResolutionRow>,
    scope: RowScope,
    memory: MemoryId,
) -> Result<MemoryResolution, SettlementError> {
    Ok(table
        .get(key(scope, memory))?
        .map(|row| row.value())
        .filter(|&(_, _, counted)| counted)
        .map(MemoryResolution::of_row)
        .unwrap_or_default())
}

/// Counts `now` as `memory`'s current publication, replacing what its
/// previous publication counted.
///
/// # Errors
/// The storage or counting error the store reports.
pub fn publish(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    now: MemoryResolution,
) -> Result<(), SettlementError> {
    let events = {
        let mut table = txn.open_table(MEMORY_RESOLUTION_TABLE)?;
        let before = counted(&table, scope, memory)?;
        table.insert(
            key(scope, memory),
            (now.unkeyed_references, now.refused_facts, true),
        )?;
        before.moves_to(now)
    };
    record(txn, &events)
}

/// Withdraws `memory`'s publication from the counts and keeps it for a
/// restore: a soft FORGET.
///
/// # Errors
/// The storage or counting error the store reports.
pub fn withdraw(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<(), SettlementError> {
    let events = {
        let mut table = txn.open_table(MEMORY_RESOLUTION_TABLE)?;
        let before = counted(&table, scope, memory)?;
        if before != MemoryResolution::default() {
            table.insert(
                key(scope, memory),
                (before.unkeyed_references, before.refused_facts, false),
            )?;
        }
        before.moves_to(MemoryResolution::default())
    };
    record(txn, &events)
}

/// Counts `memory`'s withdrawn publication again: a reverted FORGET whose
/// assertions came back.
///
/// # Errors
/// The storage or counting error the store reports.
pub fn restore(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<(), SettlementError> {
    let events = {
        let mut table = txn.open_table(MEMORY_RESOLUTION_TABLE)?;
        let Some((unkeyed_references, refused_facts, false)) =
            table.get(key(scope, memory))?.map(|row| row.value())
        else {
            return Ok(());
        };
        table.insert(
            key(scope, memory),
            (unkeyed_references, refused_facts, true),
        )?;
        MemoryResolution::default()
            .moves_to(MemoryResolution::new(unkeyed_references, refused_facts))
    };
    record(txn, &events)
}

/// Removes `memory`'s row, withdrawing what it still counts: a hard FORGET,
/// an expired restore or a discarded source.
///
/// # Errors
/// The storage or counting error the store reports.
pub fn remove(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<(), SettlementError> {
    let events = {
        let mut table = txn.open_table(MEMORY_RESOLUTION_TABLE)?;
        let before = counted(&table, scope, memory)?;
        table.remove(key(scope, memory))?;
        before.moves_to(MemoryResolution::default())
    };
    record(txn, &events)
}

/// Removes every row of `scope`: a purged space keeps no counts.
///
/// # Errors
/// The storage error redb reports.
pub fn purge_scope(txn: &WriteTransaction, scope: RowScope) -> Result<(), SettlementError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut table = txn.open_table(MEMORY_RESOLUTION_TABLE)?;
    for entry in table.extract_if((ns, space, [0; 16])..=(ns, space, [0xFF; 16]), |_, _| true)? {
        entry?;
    }
    Ok(())
}
