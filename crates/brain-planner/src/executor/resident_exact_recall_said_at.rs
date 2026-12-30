//! The said-at window's vote in fusion.
//!
//! A recall with a [`SaidAtWindow`] gives every fused memory said inside it
//! one more reciprocal-rank vote, at its place among the in-window memories in
//! the fused order. A memory said outside the window, or whose source names no
//! time, keeps its score: the window raises, it never removes. With no window
//! the fused order is untouched. The memories that earned a vote are also
//! the window's memories the recall's shape orders first among what it
//! admits.
//!
//! Which fused memories were said inside the window is read from the space's
//! said-at index, one range scan per span bounded by the number of fused
//! memories. A span holding more memories than that, and a memory still
//! pending in the request's transaction, is answered from the memory's own
//! row instead.
//!
//! A statement's occurred time votes the same way: every fused memory that
//! evidences a claim the recall's read admits — the one claim eligibility
//! every recall lane reads through, at the read's record view — whose
//! occurred time starts inside the window gets one more vote; the space's
//! occurred index names the candidates. It is a
//! different time from the said-at — when what was said happened — and a
//! memory may earn both votes.

use std::collections::HashSet;
use std::num::NonZeroUsize;

use brain_core::{MemoryId, StatementId};
use brain_index::RankedItemId;
use brain_metadata::query_access::{
    CandidateRefusal, CursorItem, IndexKey, ReadBudget, ScopedReadError,
};
use brain_metadata::tables::memory::{memories_said_between, SaidAtIndexError};
use brain_metadata::tables::statement::{
    evidence_overflow_key, statements_occurred_between, OccurredIndexError, OpenStatementRows,
    StatementMetadata, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
};
use brain_metadata::{EventPosting, RowScope, VersionId, VersionRow};
use redb::{ReadTransaction, ReadableTable};

use super::required::{cited_event_interval, CitedTimeFault};
use crate::executor::{
    RequiredResidentReadError, ResidentReadFamily, ResidentRecallRead, ResidentSpaceRecordsError,
};
use crate::plan::recall::SaidAtWindow;
use crate::query::{Scalar, ScalarType, TimeAxis, TimeForm, TimeRange};
use crate::retrieval::fusion::{sort_by_fused_score, FusedItem};

/// The event point of the selected claim image.
pub fn claim_event_at(row: &StatementMetadata) -> Option<u64> {
    row.event_at_unix_nanos
}

fn point(axis: TimeAxis, time: Option<u64>) -> Scalar {
    time.map_or(Scalar::Null(ScalarType::Time(axis)), |value| {
        Scalar::Time(axis, value)
    })
}

impl ResidentRecallRead<'_> {
    /// Resolve a time operand from the same source version used by the row.
    pub fn required_source_time(
        &self,
        source: VersionId,
        axis: TimeAxis,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<Scalar>, RequiredResidentReadError> {
        Ok(self.reopen_source(source, budget)?.map(|row| match axis {
            TimeAxis::SaidAt => point(axis, row.said_at_unix_nanos().map(TimeAxis::said_at_key)),
            TimeAxis::Asserted => Scalar::Time(axis, row.ingested_at),
            _ => Scalar::MissingTime(axis, TimeForm::Point),
        }))
    }

    /// Resolve claim time from its selected retained image; its event
    /// interval is the one its rows carry, so a
    /// witness is judged by the time its row was matched by.
    pub fn required_claim_time(
        &self,
        claim: VersionId,
        axis: TimeAxis,
        form: TimeForm,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<Scalar>, RequiredResidentReadError> {
        let VersionRow::Statement(id) = claim.row() else {
            return Err(ScopedReadError::WitnessMismatch.into());
        };
        let Some(claim) = self.reopen_claim(claim, None, budget)? else {
            return Ok(None);
        };
        if (axis, form) == (TimeAxis::Event, TimeForm::Interval) {
            let pin = self.required_pin(ResidentReadFamily::Claims)?;
            return cited_event_interval(
                pin,
                id,
                &claim,
                || budget.lookup().map_err(RequiredResidentReadError::from),
                |fault| match fault {
                    CitedTimeFault::Assertion(error) => {
                        ScopedReadError::from(Box::new(error)).into()
                    }
                    CitedTimeFault::Projection(error) => RequiredResidentReadError::Event(error),
                },
            )
            .map(Some);
        }
        let row = claim.row();
        let validity = row.validity_interval();
        Ok(Some(match (axis, form) {
            (TimeAxis::Event, TimeForm::Point) => point(axis, claim_event_at(row)),
            (TimeAxis::Valid, TimeForm::Point) => point(axis, validity.from()),
            (TimeAxis::Valid, TimeForm::Interval) => Scalar::Interval(if validity.is_empty() {
                TimeRange::empty(axis)
            } else {
                TimeRange::new(axis, validity.from(), validity.to())?
            }),
            _ => Scalar::MissingTime(axis, form),
        }))
    }

    /// Resolve the time of an event member after rechecking the posting, fact,
    /// citing source, and every source used to derive the time on this pin.
    pub fn required_event_time(
        &self,
        posting: &EventPosting,
        form: TimeForm,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<Scalar>, RequiredResidentReadError> {
        let pin = self.required_pin(ResidentReadFamily::Events)?;
        budget.lookup()?;
        if !posting.matches_member(pin.transaction())? {
            return Err(ScopedReadError::WitnessMismatch.into());
        }

        let witness = posting.witness();
        let source = witness.memory();
        let fact = posting.fact_id();
        match pin.claim(IndexKey::Source(source), fact, None, budget)? {
            CursorItem::Claim(claim) if claim.row().predicate_id == posting.predicate().raw() => {}
            CursorItem::Refused(
                CandidateRefusal::NotAdmitted
                | CandidateRefusal::ExcludedSources
                | CandidateRefusal::Invisible,
            ) => {
                return Ok(None);
            }
            CursorItem::Refused(CandidateRefusal::UnavailableSources) => {
                return Err(ScopedReadError::MissingSource(source).into());
            }
            _ => return Err(ScopedReadError::WitnessMismatch.into()),
        }

        let Some((_, row)) = pin.required_source(source, budget)? else {
            return Ok(None);
        };
        if witness.end() > row.text_size {
            return Err(ScopedReadError::WitnessMismatch.into());
        }
        let axis = TimeAxis::Event;
        if posting.time_source_withdrawn() {
            return Ok(Some(Scalar::MissingTime(axis, form)));
        }
        if let Some((_, _, time_source)) = posting.resolved_time()? {
            for source in time_source.memories().into_iter().flatten() {
                if pin.required_source(source, budget)?.is_none() {
                    return Ok(Some(Scalar::MissingTime(axis, form)));
                }
            }
        }
        let interval = posting.event_interval()?;
        Ok(Some(match (form, interval) {
            (TimeForm::Point, time) => point(axis, time.map(|time| time.start_unix_nanos())),
            (TimeForm::Interval, Some(time)) => Scalar::Interval(TimeRange::new(
                axis,
                Some(time.start_unix_nanos()),
                Some(time.end_unix_nanos()),
            )?),
            (TimeForm::Interval, None) => Scalar::Null(ScalarType::Interval(axis)),
        }))
    }
}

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

/// The fused memories evidencing a claim whose occurred time starts inside
/// `window`.
///
/// The space's occurred index and statement rows only name candidates: each
/// `(claim, memory)` pair counts when `admit` returns the occurred start of
/// the claim as the recall's read admits it citing that memory, at the
/// read's record view; `None` when the read does not admit it.
///
/// Each span is one occurred-index range scan bounded by the number of fused
/// memories. When a span names more statements than that, the window is
/// answered from each fused memory's own statements instead, so the work
/// stays proportional to the fused memories either way.
pub fn occurred_in_window<E: From<ResidentSpaceRecordsError>>(
    window: &SaidAtWindow,
    (txn, scope): (&ReadTransaction, RowScope),
    ranks: &[FusedItem],
    mut admit: impl FnMut(StatementId, MemoryId) -> Result<Option<i64>, E>,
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
            return occurred_by_memory(window, (txn, scope), fused, admit);
        }
        for (id, _) in scan.statements() {
            let Some(row) = rows.get(id.to_bytes()).map_err(storage_error)? else {
                continue;
            };
            let row = row.value();
            if row.scope() != scope {
                continue;
            }
            for memory in evidence_memories(txn, &row)? {
                if fused.contains(&memory)
                    && !inside.contains(&memory)
                    && admit(*id, memory)?.is_some_and(|at| window.contains(at))
                {
                    inside.insert(memory);
                }
            }
        }
    }
    Ok(inside)
}

/// Each fused memory one of whose own claims, as `admit` admits it,
/// occurred inside `window`.
fn occurred_by_memory<E: From<ResidentSpaceRecordsError>>(
    window: &SaidAtWindow,
    (txn, scope): (&ReadTransaction, RowScope),
    fused: HashSet<MemoryId>,
    mut admit: impl FnMut(StatementId, MemoryId) -> Result<Option<i64>, E>,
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
            let statement = StatementId::from_bytes(key.value().3);
            if admit(statement, memory)?.is_some_and(|at| window.contains(at)) {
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

/// The window's votes in `ranks` (smoothing `k`): one for each memory
/// `said` inside the window and one for each memory evidencing a claim that
/// `occurred` inside it. Returns the window's memories, those holding either
/// vote.
pub fn vote_window(
    ranks: &mut [FusedItem],
    k: u32,
    said: HashSet<MemoryId>,
    occurred: HashSet<MemoryId>,
) -> HashSet<MemoryId> {
    raise_said_in_window(ranks, k, &said);
    raise_said_in_window(ranks, k, &occurred);
    let mut window = said;
    window.extend(occurred);
    window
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
