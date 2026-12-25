//! The read's resolution step, as this crate reaches it.
//!
//! Retrieval produces candidates; resolution produces an answer. The division
//! is structural and it is enforced here by what each function is allowed to
//! see:
//!
//! - [`cell_page`] reads a **declared** `(subject, predicate)` out of the cell
//!   index, by lookup. No candidate, score or rank is in scope, so nothing a
//!   retrieval happened to return can reach the value.
//! - [`resolve_passages`] resolves a read with **no** declared cell. It sees
//!   candidate ids in fused-rank order and nothing else.
//!
//! Neither derives the cell. The engine does not get to work out which
//! question it was asked: matching a cue against predicate embeddings puts the
//! memory's own predicate top-1 3.1% of the time, and a confident answer about
//! the wrong predicate is worse than the list it replaces.
//!
//! **A declared cell is `(subject, predicate)` and nothing else.** Kind is a
//! row filter, never part of the address: `StatementKind::Custom(u8)` is
//! open-ended, so a kind above the predicate would make a declared cell
//! unaddressable.

use brain_core::nodes::relation::ValidityInterval;
use brain_core::{EntityId, PredicateId, Statement};
use brain_index::RankedItemId;
use brain_metadata::RowScope;
use brain_planner::resolution::{
    read_cell, resolve, Answer, CellReading, DeclaredCell, DropReason, Resolution, Want,
};
use redb::ReadTransaction;

use crate::error::OpError;

/// The cell a request declared, or `None` when it declared none.
///
/// Both halves are required. A subject with no predicate is a subject walk and
/// a predicate with no subject is a predicate walk; neither addresses a cell,
/// and answering either as though it did is how an index with the wrong key
/// order came to be called a cell index.
#[must_use]
pub fn declared_cell(
    subject: Option<EntityId>,
    predicate: Option<PredicateId>,
) -> Option<DeclaredCell> {
    Some(DeclaredCell::new(subject?, predicate?))
}

/// Read the declared cell in the caller's own scope.
///
/// # Errors
/// [`OpError::Internal`] when the cell or contest index cannot be read.
pub fn read_declared_cell(
    rtxn: &ReadTransaction,
    scope: RowScope,
    cell: DeclaredCell,
) -> Result<CellReading, OpError> {
    read_cell(rtxn, scope, cell).map_err(|e| OpError::Internal(format!("cell read: {e}")))
}

/// One page of a declared cell's claims.
pub struct CellPage {
    /// The claims on this page, in statement-id order — the one column of the
    /// cell index that never moves, so a supersession between two fetches can
    /// neither gap a row nor re-emit one.
    pub rows: Vec<Statement>,
    /// `true` when a further wire-visible claim exists past the last row here.
    pub has_more: bool,
    /// The resume point: the last emitted claim's id. `None` on an empty page.
    pub last: Option<[u8; 16]>,
    /// Cell-index rows the read walked.
    ///
    /// Equal to the cell's own membership, because the read addresses the cell:
    /// it touches no other predicate of the subject. This is the number that
    /// says so, rather than a comment asserting it — a subject-anchored walk
    /// visits one row per statement of the subject across every predicate, and
    /// that is the difference this field makes visible.
    pub index_rows_visited: usize,
    /// `true` when the cell holds more claims than one read returns.
    pub truncated: bool,
}

/// Where a [`cell_page`] read resumes and how much it returns.
#[derive(Clone, Copy)]
pub struct PageWindow {
    /// The last claim id of the previous page; `None` starts at the front.
    pub after: Option<[u8; 16]>,
    pub limit: usize,
}

/// Page a declared cell.
///
/// `current_only` is answered by [`CellReading::current`] and not by the cell
/// index's `is_current` bit. The bit is the **stored** state and a pre-filter
/// only: time eligibility is never stored, so a lapsed lease and a future plan
/// are both stored `Current` rows carrying the bit set, and reading currency
/// off the bit reports both as current. The window is conjoined at read, at
/// `now_unix_nanos`.
///
/// **A live contest voids the cell's currency.** When the contest index names
/// claims for this cell, no row in it is current (**I7**), so `current_only`
/// returns the contesting claims rather than whatever row the cell index still
/// shows as current — a row the ladder had already displaced must not answer as
/// current.
///
/// `admits` is the caller's row filter — kind, confidence, tombstone, time.
/// Every one of them narrows what is REPORTED and none of them is part of the
/// cell's address.
///
/// # Errors
/// [`OpError::Internal`] when the cell or contest index cannot be read.
pub fn cell_page(
    rtxn: &ReadTransaction,
    scope: RowScope,
    cell: DeclaredCell,
    current_only: bool,
    now_unix_nanos: u64,
    window: PageWindow,
    admits: &dyn Fn(&Statement) -> bool,
) -> Result<CellPage, OpError> {
    let reading = read_declared_cell(rtxn, scope, cell)?;

    let mut claims: Vec<Statement> = if current_only {
        if reading.contesting.is_empty() {
            reading
                .current(now_unix_nanos)
                .map(|c| c.statement.clone())
                .collect()
        } else {
            reading
                .contesting
                .iter()
                .map(|c| c.statement.clone())
                .collect()
        }
    } else {
        reading
            .claims
            .iter()
            .chain(reading.contesting.iter())
            .map(|c| c.statement.clone())
            .collect()
    };
    claims.retain(|s| admits(s));
    claims.sort_by_key(|s| s.id.to_bytes());
    claims.dedup_by_key(|s| s.id.to_bytes());

    let PageWindow { after, limit } = window;
    let start = match after {
        Some(id) => claims.partition_point(|s| s.id.to_bytes() <= id),
        None => 0,
    };
    let rest = &claims[start.min(claims.len())..];
    let take = limit.min(rest.len());
    let rows: Vec<Statement> = rest[..take].to_vec();
    let has_more = rest.len() > take;
    let last = rows.last().map(|s| s.id.to_bytes());

    Ok(CellPage {
        rows,
        has_more,
        last,
        index_rows_visited: reading.index_rows_visited,
        truncated: reading.truncated,
    })
}

/// Whether a claim falls inside an inclusive object-time window.
///
/// An `Event` matches on its event time and has none to match when that is
/// unset; every other kind matches when it is in force at some instant of the
/// window, over its half-open `[valid_from, valid_to)` span, where an unset
/// `valid_from` defaults to the extraction instant, an unset `valid_to` is
/// open-ended, and a span whose end is its start matches no window. This is the WORLD-time filter the caller asked
/// for and is not the currency window: a claim can be in the asked-for window
/// and still not be in force at the read instant.
#[must_use]
pub fn time_admits(s: &Statement, lo: u64, hi: u64) -> bool {
    if s.kind == brain_core::StatementKind::Event {
        return s.event_at_unix_nanos.is_some_and(|t| t >= lo && t <= hi);
    }
    let from = s.valid_from_unix_nanos.unwrap_or(s.extracted_at_unix_nanos);
    ValidityInterval::stored(Some(from), s.valid_to_unix_nanos)
        .holds_during(Some(lo), hi.checked_add(1))
}

/// Resolve a read that declared no cell.
///
/// The shape is `PASSAGES`, and the plan records that it was **not declared**
/// rather than that nothing matched. `max_evidence` is the caller's cap: it can
/// only narrow `passage_limit`, never raise it, because `K` is a property of
/// candidate generation and never of the answer.
///
/// `upstream_drops` names the rows an earlier stage removed, with the stage
/// that removed it. For `PASSAGES` the candidate set IS the evidence, so every
/// entry here is an evidence gap and one entry is enough to make
/// `evidence_complete` false. A stage that removes a candidate and passes
/// nothing here reports a complete answer over a thinned set, which is the one
/// thing this field exists to prevent.
///
/// # Errors
/// [`OpError::InvalidRequest`] when the resolution refuses — which, with no
/// `want` and no cell, it does not, so this is the refusal surfacing rather
/// than a case to handle.
pub fn resolve_passages(
    candidates: &[RankedItemId],
    max_evidence: Option<usize>,
    now_unix_nanos: u64,
    upstream_drops: &[(RankedItemId, DropReason)],
) -> Result<Answer, OpError> {
    let resolution = Resolution {
        want: None,
        cell: None,
        candidates,
        exclude: &[],
        max_evidence,
        upstream_drops,
        scalar: None,
        now_unix_nanos,
    };
    resolve(&resolution).map_err(|refusal| {
        OpError::InvalidRequest(format!(
            "resolution refused {:?} (offered {:?}): {:?}",
            refusal.asked, refusal.offered, refusal.because
        ))
    })
}

/// Resolve a read over a cell the caller declared, for a shape the caller
/// asked for.
///
/// The arity comes from the KIND's declared cardinality and `SINGULAR`
/// requires every row in the cell to agree — one disagreeing kind makes the
/// cell a `SET` rather than silently taking one row's arity for the whole
/// cell. The candidate set supplies evidence and never moves the shape.
///
/// # Errors
/// [`OpError::InvalidRequest`] when the requested shape cannot be served at
/// all — `SCALAR` on a cue with no filter set to count over. A shape the truth
/// state DISPLACES is not a refusal: it comes back as the state's own shape,
/// naming what displaced it.
pub fn resolve_cell(
    reading: &CellReading,
    want: Want,
    candidates: &[RankedItemId],
    max_evidence: Option<usize>,
    now_unix_nanos: u64,
) -> Result<Answer, OpError> {
    let resolution = Resolution {
        want: Some(want),
        cell: Some(reading),
        candidates,
        exclude: &[],
        max_evidence,
        upstream_drops: &[],
        scalar: None,
        now_unix_nanos,
    };
    resolve(&resolution).map_err(|refusal| {
        OpError::InvalidRequest(format!(
            "resolution refused {:?} (offered {:?}): {:?}",
            refusal.asked, refusal.offered, refusal.because
        ))
    })
}
