//! The said-at window's vote in fusion.
//!
//! A recall with a [`SaidAtWindow`] gives every fused memory said inside it
//! one more reciprocal-rank vote, at its place among the in-window memories in
//! the fused order. A memory said outside the window, or whose source names no
//! time, keeps its score: the window raises, it never removes. With no window
//! the fused order is untouched.
//!
//! Which fused memories were said inside the window is read from the space's
//! said-at index, one range scan per span bounded by the number of fused
//! memories. A span holding more memories than that, and a memory still
//! pending in the request's transaction, is answered from the memory's own
//! row instead.
//!
//! A statement's occurred time votes the same way: every fused memory that
//! evidences a readable statement whose occurred time starts inside the
//! window gets one more vote, read from the space's occurred index. It is a
//! different time from the said-at — when what was said happened — and a
//! memory may earn both votes.

use std::collections::HashSet;
use std::num::NonZeroUsize;

use brain_core::MemoryId;
use brain_index::RankedItemId;
use brain_metadata::tables::memory::{memories_said_between, SaidAtIndexError};
use brain_metadata::tables::statement::{
    evidence_overflow_key, statements_occurred_between, OccurredIndexError, OpenStatementRows,
    StatementMetadata, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
};
use brain_metadata::RowScope;
use redb::{ReadTransaction, ReadableTable};

use crate::executor::ResidentSpaceRecordsError;
use crate::plan::recall::SaidAtWindow;
use crate::retrieval::fusion::{sort_by_fused_score, FusedItem};

/// The fused memories said inside `window`.
///
/// `pending` names the memories the index cannot hold yet, and `said_at`
/// reads one memory's said-at instant from its row.
pub fn said_in_window<E: From<ResidentSpaceRecordsError>>(
    window: &SaidAtWindow,
    (txn, scope): (&ReadTransaction, RowScope),
    ranks: &[FusedItem],
    pending: impl Fn(MemoryId) -> bool,
    mut said_at: impl FnMut(MemoryId) -> Result<Option<i64>, E>,
) -> Result<HashSet<MemoryId>, E> {
    let fused: HashSet<MemoryId> = ranks
        .iter()
        .filter_map(|item| match item.id {
            RankedItemId::Memory(id) => Some(id),
            _ => None,
        })
        .collect();
    let Some(budget) = NonZeroUsize::new(fused.len()) else {
        return Ok(HashSet::new());
    };
    let mut inside = HashSet::new();
    let mut complete = true;
    for span in window.spans() {
        let scan = memories_said_between(txn, scope, span.from(), span.until(), budget)
            .map_err(|error| E::from(index_error(error)))?;
        complete &= scan.complete();
        if !complete {
            break;
        }
        inside.extend(
            scan.memories()
                .iter()
                .map(|(id, _)| *id)
                .filter(|id| fused.contains(id)),
        );
    }
    for id in fused {
        if (!complete || pending(id)) && said_at(id)?.is_some_and(|at| window.contains(at)) {
            inside.insert(id);
        }
    }
    Ok(inside)
}

/// The fused memories evidencing a readable statement of `scope` whose
/// occurred time starts inside `window`.
///
/// Each span is one occurred-index range scan bounded by the number of fused
/// memories. When a span names more statements than that, the window is
/// answered from each fused memory's own statements instead, so the work
/// stays proportional to the fused memories either way.
pub fn occurred_in_window<E: From<ResidentSpaceRecordsError>>(
    window: &SaidAtWindow,
    (txn, scope): (&ReadTransaction, RowScope),
    ranks: &[FusedItem],
) -> Result<HashSet<MemoryId>, E> {
    let fused: HashSet<MemoryId> = ranks
        .iter()
        .filter_map(|item| match item.id {
            RankedItemId::Memory(id) => Some(id),
            _ => None,
        })
        .collect();
    let Some(budget) = NonZeroUsize::new(fused.len()) else {
        return Ok(HashSet::new());
    };
    let rows = txn.open_statement_rows().map_err(table_error)?;
    let mut inside = HashSet::new();
    for span in window.spans() {
        let scan = statements_occurred_between(txn, scope, span.from(), span.until(), budget)
            .map_err(|error| E::from(occurred_error(error)))?;
        if !scan.complete() {
            return occurred_by_memory(window, (txn, scope), &rows, fused);
        }
        for (id, _) in scan.statements() {
            let Some(row) = rows.get(id.to_bytes()).map_err(storage_error)? else {
                continue;
            };
            let row = row.value();
            if row.scope() != scope || !row.is_readable() {
                continue;
            }
            for memory in evidence_memories(txn, &row)? {
                if fused.contains(&memory) {
                    inside.insert(memory);
                }
            }
        }
    }
    Ok(inside)
}

/// Each fused memory whose own readable statements hold one occurred inside
/// `window`.
fn occurred_by_memory<E: From<ResidentSpaceRecordsError>>(
    window: &SaidAtWindow,
    (txn, scope): (&ReadTransaction, RowScope),
    rows: &impl ReadableTable<[u8; 16], StatementMetadata>,
    fused: HashSet<MemoryId>,
) -> Result<HashSet<MemoryId>, E> {
    let by_evidence = txn
        .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
        .map_err(table_error)?;
    let mut inside = HashSet::new();
    for memory in fused {
        let key = |statement| {
            (
                scope.namespace_id,
                scope.space_id_bytes,
                memory.to_be_bytes(),
                statement,
            )
        };
        for entry in by_evidence
            .range(key([0; 16])..=key([0xff; 16]))
            .map_err(storage_error)?
        {
            let (key, _) = entry.map_err(storage_error)?;
            let Some(row) = rows.get(key.value().3).map_err(storage_error)? else {
                continue;
            };
            let row = row.value();
            if row.is_readable()
                && row
                    .occurred()
                    .is_some_and(|occurred| window.contains(occurred.start_unix_nanos()))
            {
                inside.insert(memory);
                break;
            }
        }
    }
    Ok(inside)
}

/// The memories a statement row cites as evidence, inline or overflowed.
fn evidence_memories<E: From<ResidentSpaceRecordsError>>(
    txn: &ReadTransaction,
    row: &StatementMetadata,
) -> Result<Vec<MemoryId>, E> {
    let Some(overflow) = row.evidence_overflow_id_bytes else {
        return Ok(row
            .evidence_inline
            .iter()
            .map(|entry| MemoryId::from_be_bytes(entry.memory_id_bytes))
            .collect());
    };
    let table = txn
        .open_table(EVIDENCE_OVERFLOW_TABLE)
        .map_err(table_error)?;
    let entry = table
        .get(evidence_overflow_key(row.scope(), overflow))
        .map_err(storage_error)?;
    Ok(entry.map_or_else(Vec::new, |entry| {
        entry
            .value()
            .memory_ids
            .iter()
            .map(|bytes| MemoryId::from_be_bytes(*bytes))
            .collect()
    }))
}

/// Give each memory of `inside` one reciprocal-rank vote `1 / (k + r)`, `r`
/// its 1-based place among them in the fused order, and restore the order.
pub fn raise_said_in_window(ranks: &mut [FusedItem], k: u32, inside: &HashSet<MemoryId>) {
    if inside.is_empty() {
        return;
    }
    let mut place = 0u32;
    for item in ranks.iter_mut() {
        if matches!(item.id, RankedItemId::Memory(id) if inside.contains(&id)) {
            place += 1;
            item.fused_score += 1.0 / (f64::from(k) + f64::from(place));
        }
    }
    sort_by_fused_score(ranks);
}

fn occurred_error(error: OccurredIndexError) -> ResidentSpaceRecordsError {
    match error {
        OccurredIndexError::Table(error) => ResidentSpaceRecordsError::MemoryTable(error),
        OccurredIndexError::Storage(error) => ResidentSpaceRecordsError::MemoryStorage(error),
    }
}

fn table_error<E: From<ResidentSpaceRecordsError>>(error: redb::TableError) -> E {
    E::from(ResidentSpaceRecordsError::MemoryTable(error))
}

fn storage_error<E: From<ResidentSpaceRecordsError>>(error: redb::StorageError) -> E {
    E::from(ResidentSpaceRecordsError::MemoryStorage(error))
}

fn index_error(error: SaidAtIndexError) -> ResidentSpaceRecordsError {
    match error {
        SaidAtIndexError::Table(error) => ResidentSpaceRecordsError::MemoryTable(error),
        SaidAtIndexError::Storage(error) => ResidentSpaceRecordsError::MemoryStorage(error),
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_said_at_tests.rs"]
mod tests;
