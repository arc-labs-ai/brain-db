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

use std::collections::HashSet;
use std::num::NonZeroUsize;

use brain_core::MemoryId;
use brain_index::RankedItemId;
use brain_metadata::tables::memory::{memories_said_between, SaidAtIndexError};
use brain_metadata::RowScope;
use redb::ReadTransaction;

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

fn index_error(error: SaidAtIndexError) -> ResidentSpaceRecordsError {
    match error {
        SaidAtIndexError::Table(error) => ResidentSpaceRecordsError::MemoryTable(error),
        SaidAtIndexError::Storage(error) => ResidentSpaceRecordsError::MemoryStorage(error),
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_said_at_tests.rs"]
mod tests;
