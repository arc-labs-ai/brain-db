//! The cell log: every derived claim that entered a `(subject, predicate)`
//! cell, keyed by the origin of the write it was derived from.
//!
//! A cell's stored rows are the fold of its logged claims in origin order,
//! each claim settled at its own derivation time. A claim whose origin sorts
//! after every logged claim of its cell settles against the rows as they
//! stand; one that sorts before a logged claim re-folds the cell, so the rows
//! end as they would have had the claims arrived in origin order.
//!
//! An operator or test write settles in arrival order and is not logged. A
//! cell holding such a row, a resolved contest, or evidence no logged claim
//! contributed is no longer a fold of its log, and a late claim there settles
//! in arrival order.

use brain_core::derivation_order::{ClaimOrigin, OriginKey};
use brain_core::nodes::statement::EvidenceSpan;
use brain_core::{EntityId, EvidenceRef, MemoryId, PredicateId, StatementId};
use redb::{ReadableTable, TableDefinition, WriteTransaction};

use crate::tables::scope::RowScope;
use crate::tables::statement::StatementMetadata;

use super::StatementOpError;

/// One key of [`CELL_LOG_TABLE`]: scope, subject, predicate, the claim's
/// origin in big-endian order, then its statement id.
pub type CellLogKey = (u32, [u8; 16], [u8; 16], u32, [u8; 12], [u8; 16]);

/// The cell log, ordered by cell and then by origin.
#[allow(clippy::type_complexity)] // a redb composite-key tuple
pub const CELL_LOG_TABLE: TableDefinition<'static, CellLogKey, CellLogEntry> =
    TableDefinition::new("statement_cell_log");

/// One key of [`CELL_LOG_BY_ORIGIN_TABLE`]: scope, the origin LSN of a
/// write, then a cell it logged a claim in.
pub type CellByOriginKey = (u32, [u8; 16], u64, [u8; 16], u32);

/// The cells each write logged claims in, so a withdrawal of the write finds
/// them without reading the cells it never entered.
pub const CELL_LOG_BY_ORIGIN_TABLE: TableDefinition<'static, CellByOriginKey, ()> =
    TableDefinition::new("statement_cell_log_by_origin");

/// A claim as it entered its cell, and where it stands in the cell's fold.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct CellLogEntry {
    /// The claim as the ladder first saw it, with its session and its
    /// citation spans, before any verdict changed it.
    pub entered: StatementMetadata,
    /// The derivation time the claim settles at.
    pub at_unix_nanos: u64,
    /// The claim it is evidence for when the fold folded it; `None` when it
    /// is a row of its own.
    pub folded_into_bytes: Option<[u8; 16]>,
}

crate::impl_redb_rkyv_value!(CellLogEntry, "brain_metadata::CellLogEntry");

/// How a claim takes its place in its cell.
#[derive(Clone, Copy, Debug)]
pub enum CellOrder<'a> {
    /// Settles against the cell as it stands and is not logged: an operator
    /// write, a test write, or a claim with no origin.
    Arrival { at_unix_nanos: u64 },
    /// Settles in origin order and enters the cell log, carrying the citation
    /// spans a fold moves with it.
    Origin {
        claim: ClaimOrigin,
        at_unix_nanos: u64,
        citations: &'a [EvidenceSpan],
    },
}

impl CellOrder<'_> {
    /// The time the claim settles at.
    #[must_use]
    pub const fn at_unix_nanos(&self) -> u64 {
        match self {
            Self::Arrival { at_unix_nanos } | Self::Origin { at_unix_nanos, .. } => *at_unix_nanos,
        }
    }
}

/// One logged claim of a cell, decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct LoggedClaim {
    pub claim: ClaimOrigin,
    pub entry: CellLogEntry,
}

impl LoggedClaim {
    #[must_use]
    pub fn statement_id(&self) -> StatementId {
        StatementId::from_bytes(self.entry.entered.statement_id_bytes)
    }

    #[must_use]
    pub fn folded_into(&self) -> Option<StatementId> {
        self.entry.folded_into_bytes.map(StatementId::from_bytes)
    }

    /// Whether the claim was derived from `memory`: its own evidence cites it.
    #[must_use]
    pub fn derived_from(&self, memory: MemoryId) -> bool {
        self.entry
            .entered
            .evidence_inline
            .iter()
            .any(|e| e.memory_id_bytes == memory.to_be_bytes())
    }
}

fn cell_bounds(
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
) -> (CellLogKey, CellLogKey) {
    let (ns, sp, subject, predicate) = (
        scope.namespace_id,
        scope.space_id_bytes,
        subject.to_bytes(),
        predicate.raw(),
    );
    (
        (ns, sp, subject, predicate, [0; 12], [0; 16]),
        (ns, sp, subject, predicate, [0xFF; 12], [0xFF; 16]),
    )
}

/// Every key of one scope, for a space purge.
#[must_use]
pub fn cell_log_scope_bounds(scope: RowScope) -> (CellLogKey, CellLogKey) {
    let (ns, sp) = (scope.namespace_id, scope.space_id_bytes);
    (
        (ns, sp, [0; 16], 0, [0; 12], [0; 16]),
        (ns, sp, [0xFF; 16], u32::MAX, [0xFF; 12], [0xFF; 16]),
    )
}

/// Every key of one scope in [`CELL_LOG_BY_ORIGIN_TABLE`], for a space purge.
#[must_use]
pub fn cell_by_origin_scope_bounds(scope: RowScope) -> (CellByOriginKey, CellByOriginKey) {
    let (ns, sp) = (scope.namespace_id, scope.space_id_bytes);
    (
        (ns, sp, 0, [0; 16], 0),
        (ns, sp, u64::MAX, [0xFF; 16], u32::MAX),
    )
}

/// The cells the write at `origin` logged claims in.
pub fn origin_cells(
    wtxn: &WriteTransaction,
    scope: RowScope,
    origin: OriginKey,
) -> Result<Vec<(EntityId, PredicateId)>, StatementOpError> {
    let (ns, sp, lsn) = (scope.namespace_id, scope.space_id_bytes, origin.lsn());
    let t = wtxn.open_table(CELL_LOG_BY_ORIGIN_TABLE)?;
    let mut out = Vec::new();
    for row in t.range((ns, sp, lsn, [0; 16], 0)..=(ns, sp, lsn, [0xFF; 16], u32::MAX))? {
        let key = row?.0.value();
        out.push((EntityId::from_bytes(key.3), PredicateId::from(key.4)));
    }
    Ok(out)
}

/// Remove the claims `memory`, derived from the write at `origin`, logged in
/// one cell, and return them in origin order.
pub fn take_origin(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
    origin: OriginKey,
    memory: MemoryId,
) -> Result<Vec<LoggedClaim>, StatementOpError> {
    let (taken, kept): (Vec<LoggedClaim>, Vec<LoggedClaim>) =
        cell_claims(wtxn, scope, subject, predicate)?
            .into_iter()
            .filter(|logged| logged.claim.origin() == origin)
            .partition(|logged| logged.derived_from(memory));
    let mut log = wtxn.open_table(CELL_LOG_TABLE)?;
    for logged in &taken {
        log.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            subject.to_bytes(),
            predicate.raw(),
            logged.claim.to_be_bytes(),
            logged.entry.entered.statement_id_bytes,
        ))?;
    }
    if kept.is_empty() {
        wtxn.open_table(CELL_LOG_BY_ORIGIN_TABLE)?.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            origin.lsn(),
            subject.to_bytes(),
            predicate.raw(),
        ))?;
    }
    Ok(taken)
}

/// Whether the cell logs a claim derived from a write after `claim`'s. A
/// claim of the same write never re-folds the cell: a write's claims enter
/// in their own order, and a write derived again replaces its claims.
pub fn has_later_claim(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
    claim: ClaimOrigin,
) -> Result<bool, StatementOpError> {
    let (_, hi) = cell_bounds(scope, subject, predicate);
    let t = wtxn.open_table(CELL_LOG_TABLE)?;
    let last = t.range(..=hi)?.next_back().transpose()?;
    Ok(last.is_some_and(|(key, _)| {
        let key = key.value();
        key.0 == scope.namespace_id
            && key.1 == scope.space_id_bytes
            && key.2 == subject.to_bytes()
            && key.3 == predicate.raw()
            && ClaimOrigin::from_be_bytes(key.4)
                .is_some_and(|logged| logged.origin() > claim.origin())
    }))
}

/// The cell's logged claims in origin order.
pub fn cell_claims(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
) -> Result<Vec<LoggedClaim>, StatementOpError> {
    let (lo, hi) = cell_bounds(scope, subject, predicate);
    let t = wtxn.open_table(CELL_LOG_TABLE)?;
    let mut out = Vec::new();
    for row in t.range(lo..=hi)? {
        let (key, value) = row?;
        let claim =
            ClaimOrigin::from_be_bytes(key.value().4).ok_or(StatementOpError::DecodeFailed)?;
        out.push(LoggedClaim {
            claim,
            entry: value.value(),
        });
    }
    Ok(out)
}

/// The log entry for a claim entering its cell: the claim as the ladder saw
/// it, its session and its citation spans. `None` when the claim's evidence
/// is not inline, because a fold could not move it.
#[must_use]
pub fn entered(
    scope: RowScope,
    session: brain_core::SessionId,
    incoming: &brain_core::Statement,
    citations: &[EvidenceSpan],
) -> Option<StatementMetadata> {
    if !matches!(incoming.evidence, EvidenceRef::Inline(_)) {
        return None;
    }
    let mut entered = crate::tables::statement::metadata_from_statement(incoming, scope);
    entered.session_id = session.raw();
    entered.extend_canonical_citations(citations);
    Some(entered)
}

/// Remove one claim's log entry, leaving the write's place in the
/// by-origin index.
pub fn remove(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
    claim: ClaimOrigin,
    id: StatementId,
) -> Result<(), StatementOpError> {
    wtxn.open_table(CELL_LOG_TABLE)?.remove(&(
        scope.namespace_id,
        scope.space_id_bytes,
        subject.to_bytes(),
        predicate.raw(),
        claim.to_be_bytes(),
        id.to_bytes(),
    ))?;
    Ok(())
}

/// Write or rewrite one claim's log entry.
pub fn put(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    claim: ClaimOrigin,
    entry: &CellLogEntry,
) -> Result<(), StatementOpError> {
    let key: CellLogKey = (
        scope.namespace_id,
        scope.space_id_bytes,
        subject.to_bytes(),
        entry.entered.predicate_id,
        claim.to_be_bytes(),
        entry.entered.statement_id_bytes,
    );
    wtxn.open_table(CELL_LOG_TABLE)?.insert(&key, entry)?;
    wtxn.open_table(CELL_LOG_BY_ORIGIN_TABLE)?.insert(
        &(
            scope.namespace_id,
            scope.space_id_bytes,
            claim.origin().lsn(),
            subject.to_bytes(),
            entry.entered.predicate_id,
        ),
        &(),
    )?;
    Ok(())
}
