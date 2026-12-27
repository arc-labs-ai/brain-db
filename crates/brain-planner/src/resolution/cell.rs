//! The declared cell, and reading its state out of the cell index.
//!
//! A cell is one `(subject, predicate)`. The write-time ladder already decided
//! which claim in it is current, so the cell's state is a **lookup** — a
//! bounded range over the index prefix that holds exactly that cell — and the
//! candidate set is not an input to it.
//!
//! The index is `statements_by_cell`, keyed
//! `(namespace, space, subject, predicate, is_current, statement_id)`. Kind is
//! not a key column: `StatementKind::Custom(u8)` is open-ended, so a kind above
//! the predicate would make the commonest read of all — a caller naming the
//! subject and the predicate it is asking about — a walk over that subject's
//! every other predicate. The cell a caller declares is therefore exactly the
//! cell the index addresses, and there is one way to read it.
//!
//! Currency is **not** taken from the key's `is_current` bit. That bit is the
//! stored state and a pre-filter only; I7 says time eligibility is never
//! stored, so a lapsed lease is a stored-`Current` row the validity window
//! excludes. [`CellReading::current`] applies `Statement::is_current(now)`,
//! which is the authority [`CellReadout::current`] names.

use crate::executor::QueryDeadline;
use crate::query::{
    execute_rows, read_error, AdmittedRow, IdentityType, PhysicalPlan, PullError, QueryFault,
    QueryStop, ReadGrant, RelationOccurrence, RowPlan, RowStep, Scalar, ScopedSeek, VersionedRow,
    Witness, WorkBudget, EXACT_RECALL_BUDGET,
};
use brain_core::{EntityId, KindCardinality, MemoryId, PredicateId, Statement, StatementKind};
use brain_metadata::query_access::{
    CandidateRefusal, ClaimEnd, IndexKey, ScopedRead, ScopedReadError,
};
use brain_metadata::statement::statements_contesting;
use brain_metadata::{
    kind_behavior, read_evidence_ids, statement_cell_read, CellReadout, RowScope,
};
use brain_metadata::{VersionId, VersionRow};
use redb::ReadTransaction;

/// Hard cap on how many rows one cell read returns. A cell holding more than
/// this is pathological; the reading records the truncation rather than
/// pretending it saw the whole cell.
pub const CELL_ROW_CAP: usize = 512;

/// The cell the CALLER declared. The engine never derives one from a cue —
/// matching a cue against predicate embeddings was measured and does not work.
///
/// `(subject, predicate)` and nothing else: that pair is the cell §5b measures,
/// the cell §6c's ladder resolves over, and the cell `statements_by_cell`
/// addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeclaredCell {
    pub subject: EntityId,
    pub predicate: PredicateId,
}

impl DeclaredCell {
    #[must_use]
    pub const fn new(subject: EntityId, predicate: PredicateId) -> Self {
        Self { subject, predicate }
    }
}

/// One claim the cell index holds, with the memories it cites.
#[derive(Debug, Clone, PartialEq)]
pub struct CellClaim {
    pub statement: Statement,
    /// The evidence memories this claim cites. A caller that did not receive
    /// one of these received incomplete evidence for a claim that is
    /// nonetheless true.
    pub cites: Vec<MemoryId>,
}

/// What the cell index says about one cell. Produced before any candidate is
/// looked at, and never amended by one.
#[derive(Debug, Clone, PartialEq)]
pub struct CellReading {
    pub cell: DeclaredCell,
    /// Every row the index holds in this cell, current and displaced alike.
    /// Empty means the cell does not exist.
    pub claims: Vec<CellClaim>,
    /// The claims the contest index names for this cell. Non-empty means no row
    /// is current and the cell's value is disputed.
    pub contesting: Vec<CellClaim>,
    /// The cardinality that sets the arity. `None` when the cell holds no row to
    /// take a kind from.
    pub cardinality: Option<KindCardinality>,
    /// Cell-index rows the read walked. Equal to the cell's own membership: the
    /// read touches no other predicate of the subject, and this is the number
    /// that says so rather than a label asserting it.
    pub index_rows_visited: usize,
    /// `true` when the read hit [`CELL_ROW_CAP`] and the cell may hold more.
    pub truncated: bool,
}

impl CellReading {
    /// An empty reading for a cell the index holds nothing for.
    #[must_use]
    pub fn absent(cell: DeclaredCell) -> Self {
        Self {
            cell,
            claims: Vec::new(),
            contesting: Vec::new(),
            cardinality: None,
            index_rows_visited: 0,
            truncated: false,
        }
    }

    /// Whether the index holds this cell at all. A cell with only displaced
    /// rows exists; a cell with no rows does not.
    #[must_use]
    pub fn exists(&self) -> bool {
        !self.claims.is_empty() || !self.contesting.is_empty()
    }

    /// The claims a read may report a value from: stored `Current`, not
    /// tombstoned, not superseded, and in force at `now`.
    ///
    /// The validity window is conjoined here and not in the index: a lapsed
    /// lease and a future plan are both stored `Current` and both carry the
    /// key's `is_current` bit, and neither is reportable.
    pub fn current(&self, now_unix_nanos: u64) -> impl Iterator<Item = &CellClaim> {
        self.claims
            .iter()
            .filter(move |c| c.statement.is_current(now_unix_nanos))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CellReadError {
    #[error(transparent)]
    Scoped(#[from] ScopedReadError),
    #[error("cell index: {0}")]
    Index(String),
}

/// Read one cell's state out of the index.
///
/// Reads the declared cell and nothing else: no candidate, score or rank is in
/// scope here, which is what makes the value a lookup rather than an
/// intersection with whatever retrieval happened to return.
///
/// Two reads, deliberately. The cell index answers membership and currency; it
/// reports a contested cell as "exists, nothing current", which is `EMPTY`'s
/// own condition, so the contest index is what separates the two. Collapsing
/// them into one read would make a disagreement indistinguishable from an
/// emptying.
pub fn read_cell(
    rtxn: &ReadTransaction,
    scope: RowScope,
    cell: DeclaredCell,
) -> Result<CellReading, CellReadError> {
    let readout: CellReadout =
        statement_cell_read(rtxn, scope, cell.subject, cell.predicate, CELL_ROW_CAP)
            .map_err(|e| CellReadError::Index(format!("statement_cell_read: {e}")))?;

    let contesting_rows = statements_contesting(rtxn, scope, cell.subject, cell.predicate)
        .map_err(|e| CellReadError::Index(format!("statements_contesting: {e}")))?;

    let cardinality = cardinality_of(rtxn, &readout.claims);
    let index_rows_visited = readout.index_rows_visited;
    let truncated = readout.truncated;

    let claims = readout
        .claims
        .into_iter()
        .map(|s| with_citations(rtxn, scope, s))
        .collect::<Result<Vec<_>, _>>()?;
    let contesting = contesting_rows
        .into_iter()
        .map(|s| with_citations(rtxn, scope, s))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(CellReading {
        cell,
        claims,
        contesting,
        cardinality,
        index_rows_visited,
        truncated,
    })
}

pub fn read_scoped_cell(
    read: &ScopedRead<'_>,
    cell: DeclaredCell,
    logical: &RowPlan,
    qname: &str,
    deadline: &QueryDeadline,
) -> Result<(CellReading, u64), CellReadError> {
    use std::cell::{Cell, RefCell};
    let scope = logical.contract().scope();
    let PhysicalPlan::Rows(plan) =
        PhysicalPlan::lower_rows(logical, None, EXACT_RECALL_BUDGET, deadline.expires_at())
            .map_err(|error| CellReadError::Index(error.to_string()))?
    else {
        unreachable!("row lowering produces a row plan");
    };
    let mut budget = WorkBudget::new(
        CELL_ROW_CAP,
        EXACT_RECALL_BUDGET.ceiling().candidates() as usize,
        EXACT_RECALL_BUDGET.ceiling().bytes() as usize,
        deadline.clone(),
    )
    .map_err(|error| CellReadError::Index(error.to_string()))?;
    let key = IndexKey::Endpoint {
        end: ClaimEnd::Subject,
        entity: cell.subject,
        predicate: Some(cell.predicate),
    };
    let admitted = RefCell::new(None);
    let dropped = Cell::new(0);
    let refused = |reason| {
        if reason == CandidateRefusal::UnavailableSources {
            dropped.set(dropped.get() + 1);
        }
    };
    let source = ScopedSeek::recorded_source(
        read,
        scope,
        |_| Ok(key),
        |row, projected, budget| {
            let AdmittedRow::Claim(claim) = row else {
                return Err(QueryFault::SourceContract.into());
            };
            let statement = claim.statement().map_err(read_error)?;
            let cites = claim.evidence().sample().to_vec();
            let row = versioned(
                scope,
                claim.id(),
                IdentityType::Claim,
                statement.id.to_bytes(),
            );
            projected.push(&Scalar::Identity(IdentityType::Claim, row.id))?;
            projected.push(&Scalar::Identity(
                IdentityType::Entity,
                cell.subject.to_bytes(),
            ))?;
            projected.text(qname)?;
            for &memory in &cites {
                let version = read
                    .visible_version(VersionRow::Memory(memory), &mut ReadGrant::new(budget)?)
                    .map_err(read_error)?;
                if let Some(version) = version {
                    let source =
                        versioned(scope, version, IdentityType::Memory, memory.to_be_bytes());
                    projected.witness(
                        Witness::reference(RelationOccurrence(1), row, source)
                            .map_err(QueryFault::from)?,
                        budget,
                    )?;
                }
            }
            admitted.replace(Some(CellClaim { statement, cites }));
            Ok(true)
        },
        &refused,
    );
    let mut reading = CellReading::absent(cell);
    let mut rows = match execute_rows(&plan, &source, &mut budget) {
        Ok(rows) => rows,
        Err(PullError::Stopped(stop)) => {
            return Err(CellReadError::Scoped(ScopedReadError::Stopped(stop)))
        }
        Err(error) => return Err(CellReadError::Index(error.to_string())),
    };
    loop {
        match rows
            .next()
            .map_err(|error| CellReadError::Index(error.to_string()))?
        {
            RowStep::Row(_) => {
                let claim = admitted
                    .take()
                    .expect("each projected row carries an admitted claim");
                if !claim.cites.is_empty() {
                    if claim.statement.currency == brain_core::Currency::Contested {
                        reading.contesting.push(claim.clone());
                    }
                    reading.claims.push(claim);
                }
            }
            RowStep::Exhausted => break,
            RowStep::Stopped(QueryStop::Rows | QueryStop::Work | QueryStop::Frontier) => {
                reading.truncated = true;
                break;
            }
            RowStep::Stopped(stop) => {
                return Err(CellReadError::Scoped(ScopedReadError::Stopped(stop)))
            }
        }
    }
    reading.index_rows_visited = CELL_ROW_CAP - rows.budget().remaining_rows();
    reading.cardinality = cardinality_from_kinds(
        read.transaction(),
        reading.claims.iter().map(|claim| claim.statement.kind),
    );
    Ok((reading, dropped.get()))
}

fn versioned(
    scope: crate::query::QueryScope,
    version: VersionId,
    kind: IdentityType,
    id: [u8; 16],
) -> VersionedRow {
    VersionedRow {
        scope,
        kind,
        id,
        recorded_from: version.recorded_from(),
    }
}

fn with_citations(
    rtxn: &ReadTransaction,
    scope: RowScope,
    statement: Statement,
) -> Result<CellClaim, CellReadError> {
    let cites = read_evidence_ids(rtxn, scope, &statement.evidence)
        .map_err(|e| CellReadError::Index(format!("read_evidence_ids: {e}")))?;
    Ok(CellClaim { statement, cites })
}

/// The cell's arity, from the kinds the cell's own rows carry.
///
/// `Single` only when every row agrees, because a cell holding one
/// single-valued and one set-valued row cannot be reported as holding at most
/// one value. A caller cannot declare the arity: kind is a row filter and not
/// part of the cell's address, so the rows are the only thing that knows.
fn cardinality_of(rtxn: &ReadTransaction, rows: &[Statement]) -> Option<KindCardinality> {
    cardinality_from_kinds(rtxn, rows.iter().map(|row| row.kind))
}

fn cardinality_from_kinds(
    rtxn: &ReadTransaction,
    rows: impl IntoIterator<Item = StatementKind>,
) -> Option<KindCardinality> {
    let mut kinds = Vec::new();
    for kind in rows {
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    if kinds.is_empty() {
        return None;
    }
    let mut all_single = true;
    for k in kinds {
        match kind_behavior(rtxn, k) {
            Ok(b) => all_single &= b.cardinality == KindCardinality::Single,
            // An unresolvable kind cannot be asserted to hold one value.
            Err(_) => all_single = false,
        }
    }
    Some(if all_single {
        KindCardinality::Single
    } else {
        KindCardinality::Set
    })
}
