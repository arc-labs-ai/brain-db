//! The write path into a `(subject, predicate)` cell: the verdict the truth
//! ladder reaches for an incoming claim against the cell's current claims,
//! and the rows that verdict writes.
//!
//! An open dispute in a single-valued cell takes precedence over the ladder.
//! The cell read for a write is narrowed to the incoming claim's kind.

use crate::StatementWriteTransaction;
use brain_core::nodes::relation::ValidityInterval;
use brain_core::{
    Cardinality, Claim, ContestScope, Currency, EntityId, EvidenceEntry, NoHierarchy, Outcome,
    Predicate, PredicateFacts, Refinement, Rung, Side, Statement, StatementId, StatementKind,
};
use redb::{ReadableTable, WriteTransaction};

use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, ContradictionAudit,
    STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::merge::EvidenceFold;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    cell_index_bounds, metadata_from_statement, statement_from_metadata, EvidenceEntryRow,
    OpenStatementRows, StatementMetadata, STATEMENTS_BY_CELL_TABLE,
};

use super::cell_log::{self, CellLogEntry, CellOrder};
use super::resolve::{
    contest_audit_id, contest_record, currency_byte, currency_to_byte, CellEnding,
};
use super::row_write::{close_validity, flip_by_subject_to_noncurrent, insert_new_statement};
use super::{RecordView, StatementOpError};

mod refold;
pub use refold::CellWithdrawn;

// ---------------------------------------------------------------------------
// The verdict over a whole cell.
// ---------------------------------------------------------------------------

/// What the write path does to the cell, with the rung that decided it.
///
/// The ladder resolves one pair. A cell may hold several current claims, so
/// the pairwise verdicts are folded by [`decide`] and the fold is reported
/// here together with the rung of the pair that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CellVerdict {
    /// Nothing current in the cell resolved against the incoming claim: it is
    /// inserted current and displaces nothing. Also the empty cell.
    Admit,
    /// The incoming claim is evidence for `into`, not a row of its own — a
    /// re-assertion of the same object, or a coarser claim already implied by
    /// the finer one on record.
    Fold { into: StatementId, rung: Rung },
    /// The incoming claim becomes current and supersedes exactly the claims it
    /// beat. Claims it merely coexists with keep their currency.
    Win {
        superseded: Vec<StatementId>,
        rung: Rung,
    },
    /// The incoming claim is written already superseded by `winner`. It is
    /// neither refused nor deleted: the record axis keeps it.
    Lose { winner: StatementId, rung: Rung },
    /// No claim over `scope` is current. `with` names every claim already on
    /// record that contests, and the incoming claim joins them.
    Contest {
        scope: ContestScope,
        with: Vec<StatementId>,
        rung: Rung,
    },
}

/// The claim the ladder sees, projected from a stored statement.
#[must_use]
pub fn claim_of(s: &Statement) -> Claim<'_> {
    Claim {
        subject: &s.subject,
        object: &s.object,
        polarity: s.polarity,
        modality: s.modality,
        tier: s.tier,
        valid_from: s.valid_from_unix_nanos,
        writer: s.writer,
    }
}

/// What the ladder is told about the predicate.
///
/// `single_valued` comes from the kind's cardinality or the predicate's
/// `stateful` declaration — the same signal the write path already used to
/// decide auto-supersession.
///
/// `volatile` is a separate declaration: whether the predicate's value
/// legitimately changes over time, which is what makes a later `valid_from` a
/// supersession rather than a disagreement. It is not derivable from
/// `stateful` — a single-valued predicate is one that holds one value, not one
/// whose value may change — so it is taken from the predicate's own registry
/// row, which the schema declares independently of `stateful`. Deriving it
/// from anything else is how a system comes to overwrite facts that cannot
/// change.
#[must_use]
pub fn predicate_facts(kind_single: bool, pred: &Predicate) -> PredicateFacts {
    PredicateFacts {
        cardinality: if kind_single || pred.is_stateful {
            Cardinality::ManyToOne
        } else {
            Cardinality::OneToMany
        },
        volatile: pred.volatile,
    }
}

/// Fold the pairwise verdicts over one cell into a single ending.
///
/// The precedence is forced by what each outcome asserts about currency:
///
/// 1. **A contest wins.** `Contested` says no claim over its scope is
///    current, which no other outcome can be true alongside. The rung
///    reported is the earliest rung that reached a contest, so a polarity
///    contest is never reported as a bare rung-4 disagreement.
/// 2. **Losing beats winning.** A claim defeated by one current claim cannot
///    itself be current, whatever it does to the rest of the cell.
/// 3. **Folding beats winning.** A claim already on record in finer or
///    identical form is strengthened, not duplicated.
/// 4. **Otherwise the incoming claim is current** and supersedes exactly the
///    claims it beat.
///
/// This fold is the WRITE path's, and it is the one place a row-versus-not-a-row
/// distinction is legitimate: the incoming claim is not yet a row, so a verdict
/// that leaves it implied by a finer claim already on record makes it evidence
/// and never writes it. A cell where every claim is already a row — the state an
/// entity merge produces — has no such distinction to read, and
/// [`brain_core::resolve_claim_set`] folds the same ladder over it instead.
/// Both folds share one precedence, and neither adds a rung.
fn decide<H: Refinement>(
    incoming: &Statement,
    cell: &[Statement],
    facts: &PredicateFacts,
    hierarchy: &H,
    now_unix_nanos: u64,
) -> CellVerdict {
    let incoming_claim = claim_of(incoming);

    let mut contest: Option<(ContestScope, Rung)> = None;
    let mut lose: Option<(StatementId, Rung)> = None;
    let mut fold: Option<(StatementId, Rung)> = None;
    let mut beaten: Vec<StatementId> = Vec::new();
    let mut win_rung: Option<Rung> = None;

    for current in cell {
        let verdict = brain_core::resolve_claims(
            &incoming_claim,
            &claim_of(current),
            facts,
            hierarchy,
            now_unix_nanos,
        );
        match verdict.outcome {
            Outcome::Contested(scope) => {
                contest = Some(match contest {
                    // A cell-wide contest subsumes an object-scoped one, and
                    // the earliest rung is the one that explains it.
                    Some((prev_scope, prev_rung)) => (
                        if prev_scope == ContestScope::Cell || scope == ContestScope::Cell {
                            ContestScope::Cell
                        } else {
                            ContestScope::Object
                        },
                        if (verdict.rung as u8) < (prev_rung as u8) {
                            verdict.rung
                        } else {
                            prev_rung
                        },
                    ),
                    None => (scope, verdict.rung),
                });
            }
            // The incoming claim is the LEFT side of every pairing here, so a
            // verdict naming the right side names the row it met.
            Outcome::Holds(Side::Right) => {
                if lose.is_none() {
                    lose = Some((current.id, verdict.rung));
                }
            }
            Outcome::OneClaim => {
                // Same object at equal tiers is the strongest identity in the
                // cell, so it displaces a refinement recorded from another
                // pair.
                fold = Some((current.id, verdict.rung));
            }
            // The row it met is the finer claim, so the incoming coarser one is
            // implied by it. It is not yet a row, so it becomes evidence and is
            // never written — the disposal only a write path can choose.
            Outcome::Implies(Side::Right) => {
                if fold.is_none() {
                    fold = Some((current.id, verdict.rung));
                }
            }
            // The incoming claim holds the cell, whether it outranked the row
            // on provenance or world time or implies it as the finer claim. The
            // row is already written, so it is superseded and kept.
            Outcome::Holds(Side::Left) | Outcome::Implies(Side::Left) => {
                beaten.push(current.id);
                win_rung = Some(match win_rung {
                    Some(prev) if (prev as u8) <= (verdict.rung as u8) => prev,
                    _ => verdict.rung,
                });
            }
            Outcome::Coexist | Outcome::Succeeds(_) => {}
        }
    }

    if let Some((scope, rung)) = contest {
        let with = cell
            .iter()
            .filter(|c| scope == ContestScope::Cell || c.object == incoming.object)
            .map(|c| c.id)
            .collect();
        return CellVerdict::Contest { scope, with, rung };
    }
    if let Some((winner, rung)) = lose {
        return CellVerdict::Lose { winner, rung };
    }
    if let Some((into, rung)) = fold {
        return CellVerdict::Fold { into, rung };
    }
    match win_rung {
        Some(rung) => CellVerdict::Win {
            superseded: beaten,
            rung,
        },
        None => CellVerdict::Admit,
    }
}

/// Where a dated plan hands a single-valued cell over: the claims on record
/// the incoming claim takes over from at its own start (each closed at that
/// start), and the instant a plan on record takes over from the incoming
/// claim (its own end). Neither changes a currency: every claim stays current
/// and in force over its own window.
#[derive(Debug, Default, PartialEq, Eq)]
struct Succession {
    closes: Vec<StatementId>,
    own_end: Option<u64>,
}

fn plan_succession<H: Refinement>(
    incoming: &Statement,
    cell: &[Statement],
    facts: &PredicateFacts,
    hierarchy: &H,
    now_unix_nanos: u64,
) -> Succession {
    let incoming_claim = claim_of(incoming);
    let mut succession = Succession::default();
    for current in cell {
        let verdict = brain_core::resolve_claims(
            &incoming_claim,
            &claim_of(current),
            facts,
            hierarchy,
            now_unix_nanos,
        );
        match verdict.outcome {
            Outcome::Succeeds(Side::Left) => succession.closes.push(current.id),
            Outcome::Succeeds(Side::Right) => {
                if let Some(start) = current.valid_from_unix_nanos {
                    succession.own_end = Some(succession.own_end.map_or(start, |e| e.min(start)));
                }
            }
            _ => {}
        }
    }
    succession
}

// ---------------------------------------------------------------------------
// Applying a verdict.
// ---------------------------------------------------------------------------

/// Resolve `incoming` against the claims in its cell, apply the verdict and
/// report how the write ended.
///
/// A claim in origin order enters the cell log. When a claim already logged
/// in the cell sorts after it, the cell is re-folded in origin order and ends
/// as it would have had every logged claim arrived in that order; otherwise
/// the claim settles against the rows as they stand. A claim in arrival order
/// settles against the rows as they stand and is not logged.
///
/// The predicate's `volatile` declaration is read off `pred`, so the ladder's
/// world-time rung and the registry row the write validated against can never
/// disagree about whether the value may change.
pub fn resolve_cell(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    incoming: &Statement,
    pred: &Predicate,
    kind_single: bool,
    order: CellOrder<'_>,
) -> Result<CellEnding, StatementOpError> {
    let now_unix_nanos = order.at_unix_nanos();
    let Some(subject) = incoming.subject.as_entity() else {
        // A memory subject has no cell: the by-subject cell index is keyed on
        // an entity, and a temporal Event is append-only by kind.
        return insert_current(wtxn, scope, session, incoming, now_unix_nanos)
            .map(|()| CellEnding::Admitted);
    };
    let CellOrder::Origin {
        claim,
        at_unix_nanos,
        citations,
    } = order
    else {
        return settle(
            wtxn,
            scope,
            session,
            subject,
            incoming,
            pred,
            kind_single,
            now_unix_nanos,
        );
    };
    let Some(entered) = cell_log::entered(scope, session, incoming, citations) else {
        return settle(
            wtxn,
            scope,
            session,
            subject,
            incoming,
            pred,
            kind_single,
            now_unix_nanos,
        );
    };
    if cell_log::has_later_claim(wtxn, scope, subject, incoming.predicate, claim)? {
        let arriving = refold::Arriving {
            claim,
            at_unix_nanos,
            entered: entered.clone(),
            statement: incoming,
        };
        if let Some(refolded) = refold::refold(wtxn, scope, subject, pred, arriving)? {
            let entry = CellLogEntry {
                entered,
                at_unix_nanos,
                folded_into_bytes: refolded.folded_into.map(StatementId::to_bytes),
            };
            cell_log::put(wtxn, scope, subject, claim, &entry)?;
            return Ok(refolded.ending);
        }
    }
    let ending = settle(
        wtxn,
        scope,
        session,
        subject,
        incoming,
        pred,
        kind_single,
        now_unix_nanos,
    )?;
    let folded_into_bytes = match &ending {
        CellEnding::Folded { into } => Some(into.to_bytes()),
        _ => None,
    };
    let entry = CellLogEntry {
        entered,
        at_unix_nanos,
        folded_into_bytes,
    };
    cell_log::put(wtxn, scope, subject, claim, &entry)?;
    Ok(ending)
}

/// Withdraw every claim `memory`, derived from the write at `origin`, logged
/// in `scope`'s cells,
/// after the write's evidence was withdrawn from their rows, so each cell
/// ends as if the write had never been made: a cell whose remaining rows are
/// a fold of its remaining log is folded again without the write's claims,
/// and the rows they held are retired with `reason` at `at_unix_nanos`; any
/// other cell only loses the write's log entries.
pub fn withdraw_origin_claims(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    origin: brain_core::derivation_order::OriginKey,
    memory: brain_core::MemoryId,
    reason: brain_core::TombstoneReason,
    at_unix_nanos: u64,
) -> Result<refold::CellWithdrawn, StatementOpError> {
    let mut out = refold::CellWithdrawn::default();
    for (subject, predicate) in cell_log::origin_cells(wtxn, scope, origin)? {
        let pred = {
            use crate::tables::predicate::{PredicateDefinition, PREDICATES_TABLE};
            let t = wtxn.open_table(PREDICATES_TABLE)?;
            let row: Option<PredicateDefinition> = t.get(&predicate.raw())?.map(|g| g.value());
            row.as_ref()
                .map(PredicateDefinition::to_predicate)
                .ok_or(StatementOpError::UnknownPredicate(predicate.raw()))?
        };
        let pred = crate::space_schema::space_declared_predicate(wtxn, scope, pred)?;
        let cell = refold::withdraw(
            wtxn,
            scope,
            subject,
            &pred,
            (origin, memory),
            reason,
            at_unix_nanos,
        )?;
        out.retired.extend(cell.retired);
        out.refolded += cell.refolded;
    }
    Ok(out)
}

/// Settle `incoming` against the cell's rows as they stand.
#[allow(clippy::too_many_arguments)]
fn settle(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    subject: EntityId,
    incoming: &Statement,
    pred: &Predicate,
    kind_single: bool,
    now_unix_nanos: u64,
) -> Result<CellEnding, StatementOpError> {
    let facts = predicate_facts(kind_single, pred);
    if facts.single_valued() && cell_has_open_dispute(wtxn, scope, subject, incoming.predicate)? {
        return insert_contesting(
            wtxn,
            scope,
            session,
            subject,
            incoming,
            Vec::new(),
            now_unix_nanos,
        );
    }
    let cell = load_overlapping_cell(wtxn, scope, subject, incoming)?;
    // Rung 2 reads the hierarchy this scope declares (§6a). It is opened on
    // the transaction that is writing the claim, so a `SCHEMA_UPLOAD` and a
    // statement in one transaction agree about what refines what. A scope
    // that declares no hierarchy opens no edge table and nothing refines
    // anything, which is the precision-degrades-never-correctness default.
    let declared = crate::schema::hierarchy::DeclaredHierarchyW::open(wtxn, scope);
    let succession = match &declared {
        Ok(h) => plan_succession(incoming, &cell, &facts, h, now_unix_nanos),
        Err(_) => plan_succession(incoming, &cell, &facts, &NoHierarchy, now_unix_nanos),
    };
    let incoming_owned;
    let incoming = match succession.own_end {
        Some(end) if incoming.valid_to_unix_nanos.is_none_or(|to| to > end) => {
            let mut row = incoming.clone();
            row.valid_to_unix_nanos = Some(end);
            incoming_owned = row;
            &incoming_owned
        }
        _ => incoming,
    };
    let verdict = match &declared {
        Ok(h) => decide(incoming, &cell, &facts, h, now_unix_nanos),
        Err(e) => {
            // The rung fails toward conflict: an undecidable pair passes to
            // world time and, failing that, contests. Never a silent merge.
            tracing::warn!(
                target: "brain_metadata::statement",
                error = %e,
                "declared hierarchy unreadable; resolving without refinement",
            );
            decide(incoming, &cell, &facts, &NoHierarchy, now_unix_nanos)
        }
    };

    if matches!(verdict, CellVerdict::Admit | CellVerdict::Win { .. }) {
        let start = incoming
            .valid_from_unix_nanos
            .unwrap_or(incoming.extracted_at_unix_nanos);
        for id in &succession.closes {
            close_validity(wtxn, scope, *id, start)?;
        }
    }
    match verdict {
        CellVerdict::Admit => {
            insert_current(wtxn, scope, session, incoming, now_unix_nanos)?;
            if succession.closes.is_empty() {
                Ok(CellEnding::Admitted)
            } else {
                Ok(CellEnding::Scheduled {
                    succeeds: succession.closes,
                })
            }
        }
        CellVerdict::Win { superseded, .. } => {
            // The displaced claim's world-time end comes from the winner's
            // `valid_from`, never from its record time, or "when did X stop
            // being true" always answers "when we were told otherwise".
            let closed_at = incoming
                .valid_from_unix_nanos
                .unwrap_or(incoming.extracted_at_unix_nanos);
            // The winner continues the chain of the claim it displaced: it
            // takes that chain's root and the next version, so the record
            // axis reads as one dense history rather than a set of unrelated
            // rows. A win over several claims at once continues the longest
            // of them; the others end their own chains where they stand.
            let mut row = incoming.clone();
            if let Some(prior) = cell
                .iter()
                .filter(|c| superseded.contains(&c.id))
                .max_by_key(|c| c.version)
            {
                row.supersedes = Some(prior.id);
                row.chain_root = prior.chain_root;
                row.version = prior.version.saturating_add(1);
            }
            for id in &superseded {
                retire(
                    wtxn,
                    scope,
                    *id,
                    Currency::Superseded,
                    Some(row.id),
                    Some(closed_at),
                    now_unix_nanos,
                )?;
            }
            insert_current(wtxn, scope, session, &row, now_unix_nanos)?;
            Ok(CellEnding::Won {
                superseded,
                chain_root: row.chain_root,
            })
        }
        CellVerdict::Lose { winner, .. } => {
            let mut row = incoming.clone();
            row.superseded_by = Some(winner);
            row.currency = Currency::Superseded;
            row.state_since_unix_nanos = now_unix_nanos;
            row.record_invalidated_at_unix_nanos = Some(now_unix_nanos);
            // Its own chain root: the winner predates it and did not supersede
            // it, so grafting it onto the winner's chain would claim an
            // ordering the ladder never established. The record axis reaches
            // it by id and the evidence DAG by its edges.
            insert_new_statement(wtxn, scope, session, &row)?;
            Ok(CellEnding::Lost { winner })
        }
        CellVerdict::Fold { into, .. } => {
            fold_evidence_into(wtxn, into, incoming, now_unix_nanos)?;
            Ok(CellEnding::Folded { into })
        }
        CellVerdict::Contest { with, .. } => {
            for id in &with {
                retire(
                    wtxn,
                    scope,
                    *id,
                    Currency::Contested,
                    // A contesting claim is not superseded and its world-time
                    // interval did not end: nothing displaced it.
                    None,
                    None,
                    now_unix_nanos,
                )?;
            }
            insert_contesting(
                wtxn,
                scope,
                session,
                subject,
                incoming,
                with,
                now_unix_nanos,
            )
        }
    }
}

/// Opens a contest under the audit ID derived from the claim that opened it.
/// Callers can pass that ID back after a restore. A write into a cell with a
/// pending contest joins it and preserves its ID.
///
/// The ending names the contest and its other live contestants.
fn insert_contesting(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    subject: EntityId,
    incoming: &Statement,
    mut contesting: Vec<StatementId>,
    now_unix_nanos: u64,
) -> Result<CellEnding, StatementOpError> {
    let mut row = incoming.clone();
    row.currency = Currency::Contested;
    row.state_since_unix_nanos = now_unix_nanos;
    insert_new_statement(wtxn, scope, session, &row)?;

    contesting.push(row.id);
    contest_record(
        wtxn,
        scope,
        subject,
        row.predicate,
        &contesting,
        contest_audit_id(subject, row.predicate, row.id, now_unix_nanos),
        now_unix_nanos,
    )?;
    let open: ContradictionAudit = {
        let t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        let found = t
            .get(&contest_index_key(scope, subject, row.predicate))?
            .map(|g| g.value());
        found.ok_or(StatementOpError::DecodeFailed)?
    };
    let statements = wtxn.open_statement_rows()?;
    let mut with = Vec::new();
    for id in &open.contradicting_statement_ids {
        if *id == row.id.to_bytes() {
            continue;
        }
        let Some(claim) = statements.get(id)?.map(|guard| guard.value()) else {
            continue;
        };
        if claim.scope() == scope && RecordView::Present.contested(&claim) {
            with.push(claim.statement_id());
        }
    }
    Ok(CellEnding::Contested {
        conflict_id: open.audit_id(),
        with,
    })
}

/// Returns true when the cell's contest row is pending.
pub fn cell_has_open_dispute(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
) -> Result<bool, StatementOpError> {
    let t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
    let open = t
        .get(&contest_index_key(scope, subject, predicate))?
        .is_some_and(|row| row.value().outcome == contradiction_outcome::PENDING);
    Ok(open)
}

/// Insert a claim as the cell's current value.
pub fn insert_current(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    s: &Statement,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    let mut row = s.clone();
    row.currency = Currency::Current;
    row.state_since_unix_nanos = now_unix_nanos;
    insert_new_statement(wtxn, scope, session, &row)
}

/// Move a claim already on record into a state no read reports from.
///
/// A retracted claim keeps its state and this operation is a no-op for it.
///
/// `superseded_by` is set only when another claim displaced it; a contesting
/// claim was displaced by nobody. `valid_to` is written only when the state
/// change also ended the claim's world-time interval, and never over a
/// caller-pinned end.
pub fn retire(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    id: StatementId,
    currency: Currency,
    superseded_by: Option<StatementId>,
    valid_to: Option<u64>,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    let mut m: StatementMetadata = {
        let t = wtxn.open_statement_rows()?;
        let found = t.get(&id.to_bytes())?.map(|g| g.value());
        found.ok_or(StatementOpError::NotFound(id))?
    };
    if scope != m.scope() {
        return Err(StatementOpError::NotFound(id));
    }
    if m.currency == currency_byte::RETRACTED {
        return Ok(());
    }
    let was_current = m.is_current();

    m.currency = currency_to_byte(currency);
    m.state_since_unix_nanos = now_unix_nanos;
    m.record_invalidated_at_unix_nanos = Some(now_unix_nanos);
    m.is_current = 0;
    if let Some(by) = superseded_by {
        m.superseded_by_bytes = Some(by.to_bytes());
    }
    if let Some(end) = valid_to {
        if m.valid_to_unix_nanos.is_none_or(|to| to > end) && m.kind != StatementKind::Event.as_u8()
        {
            m.valid_to_unix_nanos = Some(end);
        }
    }

    let (subject_bytes, kind_byte, predicate_id, confidence) =
        (m.subject_entity_bytes, m.kind, m.predicate_id, m.confidence);
    {
        let mut t = wtxn.open_statement_rows_mut()?;
        t.put_graph_row(&m.statement_id_bytes, &m)?;
    }
    if was_current {
        flip_by_subject_to_noncurrent(
            wtxn,
            scope,
            subject_bytes,
            kind_byte,
            predicate_id,
            &m.statement_id_bytes,
        )?;
        super::crud::remove_from_predicate_index(
            wtxn,
            scope,
            predicate_id,
            kind_byte,
            confidence,
            &m.statement_id_bytes,
        )?;
    }
    Ok(())
}

/// Record the incoming claim as evidence for the claim it re-asserts, and
/// return what changed on it, or `None` when every entry was already there.
///
/// Evidence is keyed on `(source_group, memory_id)`. Independent credentials
/// citing one memory contribute separate entries and raise confidence through
/// noisy-OR. Repeated citations under one credential contribute once, regardless
/// of the delegated end user or extractor, and move neither confidence nor
/// recency. The merged list is stored inline up to `INLINE_EVIDENCE_CAP`
/// entries and in one overflow row beyond it, and every memory a new entry
/// cites indexes the target claim, so a FORGET of that memory reaches it.
pub fn fold_evidence_into(
    wtxn: &StatementWriteTransaction,
    target: StatementId,
    incoming: &Statement,
    now_unix_nanos: u64,
) -> Result<Option<EvidenceFold>, StatementOpError> {
    let mut m: StatementMetadata = {
        let t = wtxn.open_statement_rows()?;
        let row: Option<StatementMetadata> = t.get(&target.to_bytes())?.map(|g| g.value());
        row.ok_or(StatementOpError::NotFound(target))?
    };
    let scope = m.scope();
    let prior_reference = statement_from_metadata(&m)
        .ok_or(StatementOpError::DecodeFailed)?
        .evidence;
    let mut existing = super::evidence::read_evidence_entries_w(wtxn, scope, &prior_reference)?;
    let incoming_entries =
        super::evidence::read_evidence_entries_w(wtxn, scope, &incoming.evidence)?;

    let known = |e: &EvidenceEntry, set: &[EvidenceEntry]| set.iter().any(|k| k.key() == e.key());
    let mut appended: Vec<EvidenceEntry> = Vec::new();
    for e in incoming_entries {
        if !known(&e, &existing) {
            existing.push(e);
            appended.push(e);
        }
    }
    if appended.is_empty() {
        return Ok(None);
    }

    let confidence_before = m.confidence;
    let mut folded = restore_evidence(wtxn, &mut m, existing, &prior_reference, now_unix_nanos)?;
    super::row_write::recompute_confidence_from_evidence(wtxn, scope, &mut folded, now_unix_nanos)?;
    store_confidence(wtxn, &mut m, folded.confidence)?;
    for entry in &appended {
        wtxn.set_statement_evidence(&m, entry.memory_id.to_be_bytes(), true)?;
    }
    Ok(Some(EvidenceFold {
        into_bytes: m.statement_id_bytes,
        added: appended.iter().map(EvidenceEntryRow::from_entry).collect(),
        confidence_before,
        confidence_after: m.confidence,
    }))
}

/// Point the claim row `m` at `entries` as its whole evidence list, releasing
/// the overflow row `prior_reference` named when the new list no longer
/// cites it. Returns the claim with its new evidence reference; the row is
/// updated in memory and written by the caller.
pub fn restore_evidence(
    wtxn: &WriteTransaction,
    m: &mut StatementMetadata,
    entries: Vec<EvidenceEntry>,
    prior_reference: &brain_core::EvidenceRef,
    pack_at_unix_nanos: u64,
) -> Result<Statement, StatementOpError> {
    let scope = m.scope();
    let reference =
        super::evidence::pack_evidence_entries(wtxn, scope, entries, pack_at_unix_nanos)?;
    if &reference != prior_reference {
        super::evidence::reclaim_evidence_overflow(wtxn, scope, prior_reference)?;
    }
    let mut s = statement_from_metadata(m).ok_or(StatementOpError::DecodeFailed)?;
    s.evidence = reference;
    let rebuilt = metadata_from_statement(&s, scope);
    m.evidence_inline = rebuilt.evidence_inline;
    m.evidence_overflow_id_bytes = rebuilt.evidence_overflow_id_bytes;
    Ok(s)
}

/// Write the claim row `m` with `confidence`, re-keying its predicate-index
/// entry when it is current and the confidence moved.
pub fn store_confidence(
    wtxn: &StatementWriteTransaction,
    m: &mut StatementMetadata,
    confidence: f32,
) -> Result<(), StatementOpError> {
    let old_confidence = m.confidence;
    m.confidence = confidence;
    {
        let mut t = wtxn.open_statement_rows_mut()?;
        t.put_graph_row(&m.statement_id_bytes, &*m)?;
    }
    if m.is_current() && (old_confidence - m.confidence).abs() > f32::EPSILON {
        super::crud::rekey_predicate_index(
            wtxn,
            m.scope(),
            m.predicate_id,
            m.kind,
            old_confidence,
            m.confidence,
            &m.statement_id_bytes,
        )?;
    }
    Ok(())
}

/// Half-open validity interval `[from, to)` for a claim. An unset
/// `valid_from` defaults to `extracted_at` (the claim became true no later
/// than when it was ingested); an unset `valid_to` is open-ended.
fn fact_validity_interval(s: &Statement) -> ValidityInterval {
    let from = s.valid_from_unix_nanos.unwrap_or(s.extracted_at_unix_nanos);
    ValidityInterval::stored(Some(from), s.valid_to_unix_nanos)
}

/// Whether two claims' validity intervals overlap. Uses half-open
/// `[from, to)` semantics, so sequential claims (`old.valid_to ==
/// new.valid_from`, or `old.valid_to < new.valid_from`) do not overlap, while
/// a still-open `valid_to = None` claim overlaps any later one. A claim whose
/// window is empty is in force at no instant and overlaps nothing.
///
/// This decides which pairs the ladder is asked about, never the outcome of a
/// pair: two claims over disjoint intervals are not two values of one cell at
/// one time.
pub fn fact_intervals_overlap(a: &Statement, b: &Statement) -> bool {
    let b = fact_validity_interval(b);
    !b.is_empty() && fact_validity_interval(a).holds_during(b.from(), b.to())
}

/// The claims a write actually meets: every current claim in `(subject,
/// predicate, kind)` whose world-time interval intersects the incoming
/// claim's.
///
/// The intersection *detects* the conflict and never shortcuts past a rung —
/// a pair it admits is resolved by the ladder like any other. Two claims over
/// disjoint intervals are not two values of one cell at one time: "lived in
/// Berlin until 2021" and "lives in Lisbon since 2021" describe different
/// periods, and pairing them would contest a cell nobody disagreed about.
fn load_overlapping_cell(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    incoming: &Statement,
) -> Result<Vec<Statement>, StatementOpError> {
    let cell = load_current_cell(wtxn, scope, subject, incoming.predicate, incoming.kind)?;
    Ok(cell
        .into_iter()
        .filter(|c| c.id != incoming.id && fact_intervals_overlap(c, incoming))
        .collect())
}

/// Every claim the substrate still believes in `(subject, predicate)`, of the
/// incoming claim's own `kind`.
///
/// Addressed through the cell index, so the load costs the cell and not the
/// subject's other predicates. The `is_current` key bit is a pre-filter and
/// is deliberately not taken: currency is read off the primary row, where the
/// state the write path just set actually lives.
///
/// Narrowed to one kind because that is the set the ladder displaces
/// against, and widening it here would make a `Preference` write retire a
/// `Fact` on the same predicate. The cell index carries every kind, so a READ
/// of the cell still sees all of them (§5b) — this is the write-path subset,
/// not the cell.
pub fn load_current_cell(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    kind: StatementKind,
) -> Result<Vec<Statement>, StatementOpError> {
    let (lo, hi) = cell_index_bounds(scope, subject.to_bytes(), predicate.raw());
    let mut ids: Vec<[u8; 16]> = Vec::new();
    {
        let by_cell = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
        for entry in by_cell.range(lo..=hi)? {
            let (_, v) = entry?;
            ids.push(v.value());
        }
    }
    let st = wtxn.open_statement_rows()?;
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        let Some(m): Option<StatementMetadata> = st.get(&id)?.map(|g| g.value()) else {
            continue;
        };
        if m.is_current == 0 || m.kind != kind.as_u8() {
            continue;
        }
        if m.subject_entity_bytes != subject.to_bytes() || m.predicate_id != predicate.raw() {
            continue;
        }
        let s = statement_from_metadata(&m).ok_or(StatementOpError::DecodeFailed)?;
        out.push(s);
    }
    Ok(out)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::schema::predicate::predicate_intern;
    use crate::statement::crud::{statement_create, statement_get};
    use brain_core::{
        Entity, EntityType, EvidenceRef, ExtractorId, Polarity, PredicateId, SessionId,
        StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
    };

    const T0: u64 = 1_700_000_000_000_000_000;
    const DAY: u64 = 86_400_000_000_000;

    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("md.redb"),
            test_scope().namespace_id,
        );
        (dir, db)
    }

    fn make_entity(db: &crate::MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            T0,
        );
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// A single-valued Fact predicate: two differing objects cannot both be
    /// current, so the pair runs past the refinement rung.
    fn intern_single(db: &crate::MetadataDb, name: &str) -> PredicateId {
        intern(db, name, true)
    }

    fn intern(db: &crate::MetadataDb, name: &str, stateful: bool) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            2,
            1,
            "",
            stateful,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn claim(
        subject: EntityId,
        predicate: PredicateId,
        value: &str,
        tier: TrustTier,
        writer: WriterChannel,
    ) -> Statement {
        Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(value.into())),
            Polarity::Affirmed,
            tier,
            writer,
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            T0,
            1,
        )
    }

    fn backend() -> WriterChannel {
        WriterChannel::first_party(1)
    }

    fn own_channel(subject: EntityId) -> WriterChannel {
        WriterChannel::delegated(9, 9, SubjectRef::Entity(subject))
    }

    fn write(db: &crate::MetadataDb, s: &Statement, now: u64) -> StatementId {
        let wtxn = db.statement_write_txn().unwrap();
        let id = statement_create(&wtxn, test_scope(), SessionId::NONE, s, now).unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn load(db: &crate::MetadataDb, id: StatementId) -> Statement {
        let rtxn = db.read_txn().unwrap();
        statement_get(&rtxn, id).unwrap().expect("row on record")
    }

    #[test]
    fn retiring_a_retracted_claim_is_a_no_op() {
        let (_dir, db) = open_db();
        let subject = make_entity(&db, "retracted-subject");
        let predicate = intern_single(&db, "retracted-predicate");
        let claim = claim(
            subject,
            predicate,
            "withdrawn",
            TrustTier::Observed,
            backend(),
        );
        let id = write(&db, &claim, T0);
        let wtxn = db.statement_write_txn().unwrap();
        super::super::statement_retract(&wtxn, id, brain_core::TombstoneReason::Retract, T0 + 2)
            .unwrap();
        wtxn.commit().unwrap();
        let before = load(&db, id);
        assert_eq!(before.currency, Currency::Retracted);

        let wtxn = db.statement_write_txn().unwrap();
        retire(
            &wtxn,
            test_scope(),
            id,
            Currency::Superseded,
            Some(StatementId::new()),
            Some(T0 + 1),
            T0 + 3,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let after = load(&db, id);
        assert_eq!(after.currency, Currency::Retracted);
        assert_eq!(after.superseded_by, before.superseded_by);
        assert_eq!(after.valid_to_unix_nanos, before.valid_to_unix_nanos);
    }

    fn facts(single: bool, volatile: bool) -> PredicateFacts {
        PredicateFacts {
            cardinality: if single {
                Cardinality::ManyToOne
            } else {
                Cardinality::OneToMany
            },
            volatile,
        }
    }

    // ── the ladder is entered, not bypassed ──────────────────────────────

    /// A correction at a higher tier wins outright. Absorbing it would file
    /// the correction as support for the narrower claim it corrects, which is
    /// what made refinement a gate in front of the ladder rather than a rung
    /// inside it. The rung is asserted because reaching the same ending through
    /// refinement instead of tier is the regression this protects against.
    #[test]
    fn a_higher_tier_correction_is_not_absorbed_into_the_narrower_claim() {
        let s = EntityId::new();
        let current = claim(
            s,
            PredicateId::from(1),
            "team-payments",
            TrustTier::Observed,
            backend(),
        );
        let incoming = claim(
            s,
            PredicateId::from(1),
            "engineering",
            TrustTier::Asserted,
            backend(),
        );
        let v = decide(
            &incoming,
            std::slice::from_ref(&current),
            &facts(true, false),
            &NoHierarchy,
            T0,
        );
        assert_eq!(
            v,
            CellVerdict::Win {
                superseded: vec![current.id],
                rung: Rung::Tier,
            },
            "the tier rung must decide, and the narrower claim must be superseded"
        );
    }

    // ── polarity, and the scope of a contest ─────────────────────────────

    /// Polarity runs ahead of tier: the rung, not just the outcome, is the
    /// contract. A denial defeated outright by provenance would leave no
    /// conflict row and nothing for a resolution to act on.
    #[test]
    fn polarity_contests_before_a_higher_tier_can_decide() {
        let s = EntityId::new();
        let current = claim(
            s,
            PredicateId::from(1),
            "yes",
            TrustTier::Curated,
            backend(),
        );
        let mut incoming = claim(
            s,
            PredicateId::from(1),
            "yes",
            TrustTier::Observed,
            backend(),
        );
        incoming.polarity = Polarity::Denied;
        let v = decide(
            &incoming,
            std::slice::from_ref(&current),
            &facts(true, false),
            &NoHierarchy,
            T0,
        );
        assert_eq!(
            v,
            CellVerdict::Contest {
                scope: ContestScope::Object,
                with: vec![current.id],
                rung: Rung::Polarity,
            }
        );
    }

    // ── the subject's own channel ────────────────────────────────────────

    /// The exception is decided at the tier rung, and it covers the subject's
    /// channel wherever it sits in the pair.
    #[test]
    fn the_own_channel_exception_is_decided_at_the_tier_rung_either_way() {
        let s = EntityId::new();
        let p = PredicateId::from(1);
        let incoming_own = {
            let current = claim(s, p, "berlin", TrustTier::Asserted, backend());
            let incoming = claim(s, p, "lisbon", TrustTier::Observed, own_channel(s));
            decide(
                &incoming,
                std::slice::from_ref(&current),
                &facts(true, false),
                &NoHierarchy,
                T0,
            )
        };
        let current_own = {
            let current = claim(s, p, "lisbon", TrustTier::Observed, own_channel(s));
            let incoming = claim(s, p, "berlin", TrustTier::Asserted, backend());
            decide(
                &incoming,
                std::slice::from_ref(&current),
                &facts(true, false),
                &NoHierarchy,
                T0,
            )
        };
        for v in [incoming_own, current_own] {
            match v {
                CellVerdict::Contest { scope, rung, .. } => {
                    assert_eq!(scope, ContestScope::Cell);
                    assert_eq!(rung, Rung::Tier, "the exception belongs to the tier rung");
                }
                other => panic!("expected a cell contest, got {other:?}"),
            }
        }
    }

    /// A delegated channel for a DIFFERENT subject carries no exception, so
    /// the rung still decides and the loser is written already superseded.
    #[test]
    fn a_channel_delegated_for_another_subject_loses_at_the_tier_rung() {
        let s = EntityId::new();
        let other = EntityId::new();
        let p = PredicateId::from(1);
        let current = claim(s, p, "berlin", TrustTier::Asserted, backend());
        let incoming = claim(s, p, "lisbon", TrustTier::Observed, own_channel(other));
        let v = decide(
            &incoming,
            std::slice::from_ref(&current),
            &facts(true, false),
            &NoHierarchy,
            T0,
        );
        assert_eq!(
            v,
            CellVerdict::Lose {
                winner: current.id,
                rung: Rung::Tier,
            }
        );
    }

    /// A subject correcting itself through one channel is an update, not a
    /// dispute, even on a predicate nobody declared volatile. Every write in a
    /// hosted deployment is observed by construction, so without this the
    /// commonest write in the system would be terminal.
    #[test]
    fn one_channel_updating_one_subject_supersedes_on_a_non_volatile_predicate() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_single(&db, "home_city");
        let w = own_channel(subj);
        let mut old = claim(subj, pred, "berlin", TrustTier::Observed, w);
        old.valid_from_unix_nanos = Some(T0);
        let mut new = claim(subj, pred, "lisbon", TrustTier::Observed, w);
        new.valid_from_unix_nanos = Some(T0 + DAY);
        write(&db, &old, T0);
        write(&db, &new, T0 + DAY);

        let v = decide(
            &new,
            std::slice::from_ref(&old),
            &facts(true, /* volatile */ false),
            &NoHierarchy,
            T0 + DAY,
        );
        assert_eq!(
            v,
            CellVerdict::Win {
                superseded: vec![old.id],
                rung: Rung::WorldTime,
            },
            "rung 3's second trigger, not a contest"
        );

        let old_row = load(&db, old.id);
        assert_eq!(old_row.currency, Currency::Superseded);
        assert_eq!(old_row.superseded_by, Some(new.id));
        assert_eq!(
            old_row.valid_to_unix_nanos,
            Some(T0 + DAY),
            "the displaced claim's world-time end comes from the winner's valid_from"
        );
        assert_eq!(load(&db, new.id).currency, Currency::Current);
        assert!(load(&db, new.id).is_current(T0 + DAY));
    }

    /// The subject's own delegated channel correcting an entity-valued claim
    /// IS an update: rung 3's second trigger fires without the predicate being
    /// declared volatile. The predicate's facts come from its registry shape,
    /// so a stateful, non-volatile predicate is single-valued and the deciding
    /// rung is world time, not tier.
    #[test]
    fn the_subjects_own_channel_correcting_itself_supersedes() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "priya");
        let employer1 = make_entity(&db, "acme");
        let employer2 = make_entity(&db, "globex");
        let wtxn = db.write_txn().unwrap();
        let pred = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            "works_at",
            Some(StatementKind::Fact),
            /* object: Entity */ 1,
            /* schema_version */ 1,
            "",
            /* stateful */ true,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let own = own_channel(subj);

        let mut f1 = claim(subj, pred, "", TrustTier::Observed, own);
        f1.object = StatementObject::Entity(employer1);
        f1.valid_from_unix_nanos = Some(T0);
        write(&db, &f1, T0);
        let mut f2 = claim(subj, pred, "", TrustTier::Observed, own);
        f2.object = StatementObject::Entity(employer2);
        f2.valid_from_unix_nanos = Some(T0 + 1_000);
        write(&db, &f2, T0 + 1_000);

        let registered = Predicate {
            id: pred,
            namespace: "test".into(),
            name: "works_at".into(),
            kind_constraint: Some(StatementKind::Fact),
            object_type_constraint_byte: 1,
            object_entity_type_id: 0,
            subject_entity_type_id: 0,
            schema_version: 1,
            description: String::new(),
            is_stateful: true,
            volatile: false,
        };
        let verdict = decide(
            &f2,
            std::slice::from_ref(&f1),
            &predicate_facts(false, &registered),
            &NoHierarchy,
            T0 + 1_000,
        );
        assert_eq!(
            verdict,
            CellVerdict::Win {
                superseded: vec![f1.id],
                rung: Rung::WorldTime,
            },
            "rung 3's same-channel trigger must be what decides"
        );

        let f1_back = load(&db, f1.id);
        let f2_back = load(&db, f2.id);
        assert_eq!(f1_back.superseded_by, Some(f2.id));
        assert_eq!(f1_back.currency, Currency::Superseded);
        assert_eq!(f1_back.state_since_unix_nanos, T0 + 1_000);
        assert_eq!(
            f1_back.valid_to_unix_nanos,
            Some(T0 + 1_000),
            "the displaced claim ends where the winner begins"
        );
        assert_eq!(f2_back.currency, Currency::Current);
        assert!(f2_back.is_current(T0 + 1_000));
    }

    // ── world time ───────────────────────────────────────────────────────

    /// Announcing a plan must not retire the fact that is true today. A
    /// `valid_from` in the future is stored and both claims stay current, with
    /// read-time eligibility deciding which is in force.
    #[test]
    fn a_future_valid_from_leaves_the_present_claim_current() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_single(&db, "stationed_in");
        let w = own_channel(subj);
        let mut here = claim(subj, pred, "berlin", TrustTier::Observed, w);
        here.valid_from_unix_nanos = Some(T0);
        let mut planned = claim(subj, pred, "lisbon", TrustTier::Observed, w);
        planned.valid_from_unix_nanos = Some(T0 + 30 * DAY);
        write(&db, &here, T0);
        write(&db, &planned, T0 + DAY);

        let v = decide(
            &planned,
            std::slice::from_ref(&here),
            &facts(true, false),
            &NoHierarchy,
            T0 + DAY,
        );
        assert_eq!(
            v,
            CellVerdict::Admit,
            "a plan neither supersedes nor contests"
        );

        let here_row = load(&db, here.id);
        let planned_row = load(&db, planned.id);
        assert_eq!(here_row.currency, Currency::Current);
        assert!(
            here_row.is_current(T0 + DAY),
            "the present claim stays reportable"
        );
        assert_eq!(
            planned_row.currency,
            Currency::Current,
            "a plan is stored Current; eligibility is computed, never stored"
        );
        assert!(
            !planned_row.is_current(T0 + DAY),
            "a read declines to report it until its time arrives"
        );
        assert!(planned_row.is_current(T0 + 31 * DAY));
    }

    /// A dated plan hands the cell over at its start: before it the present
    /// value is the one in force, from it the plan, and never both.
    #[test]
    fn a_dated_plan_takes_the_cell_over_at_its_start() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "standup");
        let pred = intern_single(&db, "start_time");
        let w = own_channel(subj);
        let mut here = claim(subj, pred, "T09:30", TrustTier::Observed, w);
        here.valid_from_unix_nanos = Some(T0);
        let mut planned = claim(subj, pred, "T10:00", TrustTier::Observed, w);
        planned.valid_from_unix_nanos = Some(T0 + 4 * DAY);
        write(&db, &here, T0);
        write(&db, &planned, T0 + DAY);

        let here_row = load(&db, here.id);
        let planned_row = load(&db, planned.id);
        assert_eq!(here_row.currency, Currency::Current);
        assert_eq!(planned_row.currency, Currency::Current);
        assert_eq!(here_row.valid_to_unix_nanos, Some(T0 + 4 * DAY));
        for (at, want_here, want_plan) in [
            (T0 + DAY, true, false),
            (T0 + 4 * DAY - 1, true, false),
            (T0 + 4 * DAY, false, true),
            (T0 + 30 * DAY, false, true),
        ] {
            assert_eq!(here_row.is_current(at), want_here, "present at {at}");
            assert_eq!(planned_row.is_current(at), want_plan, "plan at {at}");
        }
    }

    /// A value stated after a plan was announced holds until the plan's start,
    /// and supersedes the value it replaces from its own start.
    #[test]
    fn a_value_stated_before_a_plan_starts_holds_until_the_plan() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "pickup");
        let pred = intern_single(&db, "pickup_time");
        let w = own_channel(subj);
        let mut first = claim(subj, pred, "T07:30", TrustTier::Observed, w);
        first.valid_from_unix_nanos = Some(T0);
        let mut planned = claim(subj, pred, "T06:45", TrustTier::Observed, w);
        planned.valid_from_unix_nanos = Some(T0 + 5 * DAY);
        let mut interim = claim(subj, pred, "T07:00", TrustTier::Observed, w);
        interim.valid_from_unix_nanos = Some(T0 + 2 * DAY);
        write(&db, &first, T0);
        write(&db, &planned, T0 + DAY);
        write(&db, &interim, T0 + 2 * DAY);

        let first_row = load(&db, first.id);
        let interim_row = load(&db, interim.id);
        let planned_row = load(&db, planned.id);
        assert_eq!(first_row.currency, Currency::Superseded);
        assert_eq!(first_row.valid_to_unix_nanos, Some(T0 + 2 * DAY));
        assert_eq!(interim_row.currency, Currency::Current);
        assert_eq!(interim_row.valid_to_unix_nanos, Some(T0 + 5 * DAY));
        assert!(interim_row.is_current(T0 + 3 * DAY));
        assert!(!interim_row.is_current(T0 + 5 * DAY));
        assert!(planned_row.is_current(T0 + 5 * DAY));
        assert!(!planned_row.is_current(T0 + 3 * DAY));
    }

    // ── re-assertion ─────────────────────────────────────────────────────

    /// The same object at equal tiers is a re-assertion: it strengthens the
    /// claim on record and is not a second row.
    #[test]
    fn a_re_assertion_folds_into_the_claim_it_repeats() {
        let s = EntityId::new();
        let p = PredicateId::from(1);
        let current = claim(s, p, "berlin", TrustTier::Observed, backend());
        let again = claim(
            s,
            p,
            "berlin",
            TrustTier::Observed,
            WriterChannel::first_party(2),
        );
        let v = decide(
            &again,
            std::slice::from_ref(&current),
            &facts(true, false),
            &NoHierarchy,
            T0,
        );
        assert_eq!(
            v,
            CellVerdict::Fold {
                into: current.id,
                rung: Rung::Refinement,
            }
        );
    }

    // ── the fold over several current claims ─────────────────────────────

    /// A contest with one claim in the cell voids the contested scope even
    /// when another pair in the same cell would have been decided otherwise:
    /// no outcome can be true alongside "no claim over this scope is current".
    #[test]
    fn a_contest_outranks_a_win_elsewhere_in_the_same_cell() {
        let s = EntityId::new();
        let p = PredicateId::from(1);
        let beaten = claim(s, p, "a", TrustTier::Reported, backend());
        let disputant = claim(s, p, "b", TrustTier::Observed, own_channel(s));
        let incoming = claim(s, p, "c", TrustTier::Asserted, backend());
        let v = decide(
            &incoming,
            &[beaten.clone(), disputant.clone()],
            &facts(true, false),
            &NoHierarchy,
            T0,
        );
        assert_eq!(
            v,
            CellVerdict::Contest {
                scope: ContestScope::Cell,
                with: vec![beaten.id, disputant.id],
                rung: Rung::Tier,
            },
            "a cell-wide contest covers every claim in the cell"
        );
    }

    /// Losing to one current claim beats winning against another: a claim a
    /// current claim defeated cannot itself be current.
    #[test]
    fn losing_to_one_claim_outranks_beating_another() {
        let s = EntityId::new();
        let p = PredicateId::from(1);
        let weaker = claim(s, p, "a", TrustTier::Reported, backend());
        let stronger = claim(s, p, "b", TrustTier::Curated, backend());
        let incoming = claim(s, p, "c", TrustTier::Observed, backend());
        let v = decide(
            &incoming,
            &[weaker, stronger.clone()],
            &facts(true, false),
            &NoHierarchy,
            T0,
        );
        assert_eq!(
            v,
            CellVerdict::Lose {
                winner: stronger.id,
                rung: Rung::Tier,
            }
        );
    }
}
