//! Resolution of a write against the current claims in its
//! `(subject, predicate)` cell.
//!
//! An open dispute in a single-valued cell takes precedence over the ladder.
//! Otherwise, overlapping claims enter [`brain_core::resolve_claims`].
//! Refinement is a rung inside that ladder, not a gate in front of it, so a
//! correction at a higher tier wins a single-valued cell outright instead of
//! being filed as evidence for the claim it corrects. In a multi-valued cell
//! a different object at any tier is admitted beside the values already there.
//!
//! A write therefore has one of five endings, and each of them changes the
//! cell:
//!
//! | ending | the incoming row | the claims it met |
//! |---|---|---|
//! | `Admit` | inserted `Current` | untouched |
//! | `Win` | inserted `Current` | `Superseded`, `valid_to` from the winner's `valid_from` |
//! | `Lose` | inserted already `Superseded` | untouched |
//! | `Fold` | not a row — evidence for the claim it re-asserts | gains evidence |
//! | `Contest` | inserted `Contested` | `Contested` over the contested scope |
//!
//! `Contested` means no row in the scope is `is_current`: a read of the cell
//! returns every contesting claim marked as such rather than a value. A
//! contest scoped to one object leaves the cell's other current objects
//! current, so a multi-valued predicate does not lose uninvolved values
//! because one of them acquired a denial.
//!
//! A losing claim is superseded, never deleted: the record axis keeps it and
//! the evidence DAG still reaches whatever was derived from it.
//!
//! Leaving `Contested` is an operation, not an inference —
//! [`contest_resolve`] — so nothing here re-decides a contest by re-reading
//! the rows.

use crate::StatementWriteTransaction;
use brain_core::{
    CellMember, ClaimModality, ContestScope, Currency, EntityId, EvidenceEntry, NoHierarchy,
    Outcome, Polarity, Predicate, PredicateFacts, Refinement, Side, Standing, Statement,
    StatementId, StatementKind, TrustTier,
};
use redb::{ReadableTable, WriteTransaction};

use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, ContestIndexKey, ContradictionAudit,
    STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::merge::{CellResettle, CurrencyReroute, EvidenceFold, ValidityBound};
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    cell_index_bounds, statement_from_metadata, subject_kind_byte, EvidenceEntryRow,
    OpenStatementRows, StatementMetadata, STATEMENTS_BY_CELL_TABLE,
};

use super::cell::{
    cell_has_open_dispute, claim_of, fact_intervals_overlap, fold_evidence_into, predicate_facts,
    restore_evidence, retire, store_confidence,
};
use super::row_write::{close_validity, reopen_validity};
use super::{RecordView, StatementOpError};

// ---------------------------------------------------------------------------
// Stored-state bytes.
// ---------------------------------------------------------------------------

/// The stored byte for each [`Currency`]. Stable; never reassigned.
pub mod currency_byte {
    pub const CURRENT: u8 = 0;
    pub const SUPERSEDED: u8 = 1;
    pub const CONTESTED: u8 = 2;
    pub const STALE: u8 = 3;
    pub const UNSUPPORTED: u8 = 4;
    pub const RETRACTED: u8 = 5;
    /// Declared never to have been true, as distinct from withdrawn.
    pub const VOIDED: u8 = 6;
}

/// The stored byte for a claim's state.
#[must_use]
pub const fn currency_to_byte(c: Currency) -> u8 {
    match c {
        Currency::Current => currency_byte::CURRENT,
        Currency::Superseded => currency_byte::SUPERSEDED,
        Currency::Contested => currency_byte::CONTESTED,
        Currency::Stale => currency_byte::STALE,
        Currency::Unsupported => currency_byte::UNSUPPORTED,
        Currency::Retracted => currency_byte::RETRACTED,
        Currency::Voided => currency_byte::VOIDED,
    }
}

/// Decode a stored state byte. An unrecognised byte is corruption, not a
/// default: reporting a value from a state the engine cannot name is the one
/// outcome a currency byte exists to prevent.
#[must_use]
pub const fn currency_from_byte(b: u8) -> Option<Currency> {
    Some(match b {
        currency_byte::CURRENT => Currency::Current,
        currency_byte::SUPERSEDED => Currency::Superseded,
        currency_byte::CONTESTED => Currency::Contested,
        currency_byte::STALE => Currency::Stale,
        currency_byte::UNSUPPORTED => Currency::Unsupported,
        currency_byte::RETRACTED => Currency::Retracted,
        currency_byte::VOIDED => Currency::Voided,
        _ => return None,
    })
}

/// The stored byte for each [`Polarity`]. Stable; never reassigned.
pub mod polarity_byte {
    pub const AFFIRMED: u8 = 0;
    pub const DENIED: u8 = 1;
}

/// The stored byte for a claim's polarity.
#[must_use]
pub const fn polarity_to_byte(p: Polarity) -> u8 {
    match p {
        Polarity::Affirmed => polarity_byte::AFFIRMED,
        Polarity::Denied => polarity_byte::DENIED,
    }
}

/// Decode a stored polarity byte. An unrecognised byte is corruption, not a
/// default: reading a denial as an affirmation reverses the claim.
#[must_use]
pub const fn polarity_from_byte(b: u8) -> Option<Polarity> {
    Some(match b {
        polarity_byte::AFFIRMED => Polarity::Affirmed,
        polarity_byte::DENIED => Polarity::Denied,
        _ => return None,
    })
}

/// The stored byte for each [`ClaimModality`]. Stable; never reassigned.
pub mod modality_byte {
    pub const ACTUAL: u8 = 0;
    pub const INTENDED: u8 = 1;
    pub const SCHEDULED: u8 = 2;
    pub const REQUIRED: u8 = 3;
    pub const PERMITTED: u8 = 4;
    pub const POSSIBLE: u8 = 5;
    pub const EXPECTED: u8 = 6;
    pub const DESIRED: u8 = 7;
    pub const COUNTERFACTUAL: u8 = 8;
    pub const RECOMMENDED: u8 = 9;
}

/// The stored byte for a claim's modality.
#[must_use]
pub const fn modality_to_byte(m: ClaimModality) -> u8 {
    match m {
        ClaimModality::Actual => modality_byte::ACTUAL,
        ClaimModality::Intended => modality_byte::INTENDED,
        ClaimModality::Scheduled => modality_byte::SCHEDULED,
        ClaimModality::Required => modality_byte::REQUIRED,
        ClaimModality::Permitted => modality_byte::PERMITTED,
        ClaimModality::Possible => modality_byte::POSSIBLE,
        ClaimModality::Expected => modality_byte::EXPECTED,
        ClaimModality::Desired => modality_byte::DESIRED,
        ClaimModality::Counterfactual => modality_byte::COUNTERFACTUAL,
        ClaimModality::Recommended => modality_byte::RECOMMENDED,
    }
}

/// Decode a stored modality byte. An unrecognised byte is corruption, not a
/// default: reading an intent as an act reverses what the claim states.
#[must_use]
pub const fn modality_from_byte(b: u8) -> Option<ClaimModality> {
    Some(match b {
        modality_byte::ACTUAL => ClaimModality::Actual,
        modality_byte::INTENDED => ClaimModality::Intended,
        modality_byte::SCHEDULED => ClaimModality::Scheduled,
        modality_byte::REQUIRED => ClaimModality::Required,
        modality_byte::PERMITTED => ClaimModality::Permitted,
        modality_byte::POSSIBLE => ClaimModality::Possible,
        modality_byte::EXPECTED => ClaimModality::Expected,
        modality_byte::DESIRED => ClaimModality::Desired,
        modality_byte::COUNTERFACTUAL => ClaimModality::Counterfactual,
        modality_byte::RECOMMENDED => ClaimModality::Recommended,
        _ => return None,
    })
}

/// The stored byte for each [`TrustTier`]. Stable; never reassigned, and
/// ordered, because the tier rung compares them.
pub mod tier_byte {
    pub const REPORTED: u8 = 0;
    pub const OBSERVED: u8 = 1;
    pub const ASSERTED: u8 = 2;
    pub const CURATED: u8 = 3;
}

/// The stored byte for a claim's provenance tier.
#[must_use]
pub const fn tier_to_byte(t: TrustTier) -> u8 {
    match t {
        TrustTier::Reported => tier_byte::REPORTED,
        TrustTier::Observed => tier_byte::OBSERVED,
        TrustTier::Asserted => tier_byte::ASSERTED,
        TrustTier::Curated => tier_byte::CURATED,
    }
}

/// Decode a stored tier byte. An unrecognised byte is corruption, not a
/// default: a tier the engine cannot name must never be substituted with one
/// it can, because the substitute decides resolutions.
#[must_use]
pub const fn tier_from_byte(b: u8) -> Option<TrustTier> {
    Some(match b {
        tier_byte::REPORTED => TrustTier::Reported,
        tier_byte::OBSERVED => TrustTier::Observed,
        tier_byte::ASSERTED => TrustTier::Asserted,
        tier_byte::CURATED => TrustTier::Curated,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Applying a verdict.
// ---------------------------------------------------------------------------

/// How one claim write ended in its `(subject, predicate)` cell.
///
/// Every ending but [`CellEnding::Folded`] stores the incoming claim as a row under its
/// own id; [`CellEnding::stored_id`] names where the write's content lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CellEnding {
    /// The claim is current and displaced nothing. Also every claim that
    /// enters no cell: a memory-subject claim and a new `Event`.
    Admitted,
    /// The claim is current and takes over from `succeeds` at its own
    /// `valid_from`, which lies after the claims it succeeds began: each of
    /// them ends there (`valid_to`) and stays current, and reported, until
    /// then. A scheduled change is this ending ("from next Monday the standup
    /// is at 10:00" succeeds "the standup is at 9:30").
    Scheduled { succeeds: Vec<StatementId> },
    /// The claim is current and superseded exactly `superseded`, each kept on
    /// record. `chain_root` is the root of the chain the claim continues: the
    /// longest chain it displaced, or its own when it displaced none.
    Won {
        superseded: Vec<StatementId>,
        chain_root: StatementId,
    },
    /// The claim is on record already superseded by `winner`.
    Lost { winner: StatementId },
    /// The claim is not a row: it is evidence for `into`, the claim it
    /// re-asserts. An `Event` already on record for the same occurrence folds
    /// into that event.
    Folded { into: StatementId },
    /// The claim is on record `Contested` in the open contest `conflict_id`,
    /// with every other claim that contest names.
    Contested {
        conflict_id: brain_core::AuditId,
        with: Vec<StatementId>,
    },
}

impl CellEnding {
    /// The id the write's content is stored under: the claim it folded into,
    /// or `incoming`, the claim's own id.
    #[must_use]
    pub fn stored_id(&self, incoming: StatementId) -> StatementId {
        match self {
            Self::Folded { into } => *into,
            Self::Admitted
            | Self::Scheduled { .. }
            | Self::Won { .. }
            | Self::Lost { .. }
            | Self::Contested { .. } => incoming,
        }
    }
}

// ---------------------------------------------------------------------------
// Re-resolving a cell whose claims are all rows.
// ---------------------------------------------------------------------------

/// Re-resolve the survivor cell `(subject, predicate)` after an entity merge
/// brought the claims named in `arrived` into it.
///
/// Runs [`brain_core::resolve_claim_set`] over each kind of the cell in which
/// claims that arrived meet claims that were already there, grouped into runs
/// of overlapping world-time intervals: two claims over disjoint intervals
/// are not two values of one cell at one time. A group whose claims all
/// arrived or were all already there is left as it stands, because the write
/// path resolved it.
///
/// A claim the set defeats is `Superseded` by a claim that holds the cell
/// against it, its world-time interval closed at the holder's `valid_from`;
/// an implied claim is treated the same, as the write path treats a row the
/// incoming finer claim implies. A claim a contest reaches is `Contested`,
/// and the cell's contest row opens under [`contest_audit_id`] of the first
/// such claim, or widens the row already open. Of two current rows naming one
/// object at one tier, the later-recorded one folds into the earlier one: it
/// is `Superseded` by it with its world-time interval left open, and its
/// evidence joins the earlier row's.
///
/// Returns the diff an unmerge needs to restore every moved claim, every
/// folded evidence list and the contest row exactly, or `None` when nothing
/// moved.
pub fn cell_resettle(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    arrived: &[StatementId],
    now_unix_nanos: u64,
) -> Result<Option<CellResettle>, StatementOpError> {
    let pred = predicate_definition(wtxn, predicate)?
        .ok_or(StatementOpError::UnknownPredicate(predicate.raw()))?;
    let pred = crate::space_schema::space_declared_predicate(wtxn, scope, pred)?;
    let contest_key = contest_index_key(scope, subject, predicate);
    let contest_before: Option<ContradictionAudit> = {
        let t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        let found = t.get(&contest_key)?.map(|g| g.value());
        found
    };
    let contesting: Vec<[u8; 16]> = contest_before
        .as_ref()
        .filter(|row| row.outcome == contradiction_outcome::PENDING)
        .map(|row| row.contradicting_statement_ids.clone())
        .unwrap_or_default();

    let mut by_kind: std::collections::BTreeMap<u8, Vec<Statement>> =
        std::collections::BTreeMap::new();
    for m in cell_rows(wtxn, scope, subject, predicate)? {
        let standing = m.is_current()
            || (RecordView::Present.contested(&m) && contesting.contains(&m.statement_id_bytes));
        if !standing || m.is_tombstoned() {
            continue;
        }
        let s = statement_from_metadata(&m).ok_or(StatementOpError::DecodeFailed)?;
        by_kind.entry(m.kind).or_default().push(s);
    }

    let declared = crate::schema::hierarchy::DeclaredHierarchyW::open(wtxn, scope);
    if let Err(e) = &declared {
        // The rung fails toward conflict, as on the write path.
        tracing::warn!(
            target: "brain_metadata::statement",
            error = %e,
            "declared hierarchy unreadable; re-resolving a merged cell without refinement",
        );
    }
    let mut claims: Vec<CurrencyReroute> = Vec::new();
    let mut folds: Vec<EvidenceFold> = Vec::new();
    let mut contested: Vec<StatementId> = Vec::new();
    let mut opening: Option<StatementId> = None;
    let mut bounds: Vec<ValidityBound> = Vec::new();
    for (kind, group) in by_kind {
        let kind_single =
            crate::schema::kind::kind_supersedes_w(wtxn, StatementKind::from_u8(kind))?;
        let facts = predicate_facts(kind_single, &pred);
        for run in overlapping_runs(group) {
            let arrivals = run.iter().filter(|c| arrived.contains(&c.id)).count();
            if arrivals == 0 || arrivals == run.len() {
                continue;
            }
            let verdict = match &declared {
                Ok(h) => settle_run(&run, &facts, h, now_unix_nanos),
                Err(_) => settle_run(&run, &facts, &NoHierarchy, now_unix_nanos),
            };
            // A dated plan the merge brought together with the claim it is
            // later than takes the cell over at its own start: the earlier
            // claim stays current and ends there, as on the write path.
            let hand_overs = match &declared {
                Ok(h) => run_hand_overs(&run, &verdict, &facts, h, now_unix_nanos),
                Err(_) => run_hand_overs(&run, &verdict, &facts, &NoHierarchy, now_unix_nanos),
            };
            for (ended, start) in hand_overs {
                if let Some(bound) = close_validity(wtxn, scope, run[ended].id, start)? {
                    bounds.push(bound);
                }
            }
            for (i, standing) in verdict.into_iter().enumerate() {
                let claim = &run[i];
                if claim.currency == Currency::Contested {
                    contested.push(claim.id);
                }
                match standing {
                    Settled::Stands => {}
                    Settled::Contested => {
                        if claim.currency != Currency::Current {
                            continue;
                        }
                        claims.push(currency_reroute(claim, Currency::Contested));
                        retire(
                            wtxn,
                            scope,
                            claim.id,
                            Currency::Contested,
                            None,
                            None,
                            now_unix_nanos,
                        )?;
                        opening.get_or_insert(claim.id);
                        contested.push(claim.id);
                    }
                    Settled::Defeated { by } => {
                        if claim.currency != Currency::Current {
                            continue;
                        }
                        claims.push(currency_reroute(claim, Currency::Superseded));
                        let closed_at = by.map(|h| {
                            run[h]
                                .valid_from_unix_nanos
                                .unwrap_or(run[h].extracted_at_unix_nanos)
                        });
                        retire(
                            wtxn,
                            scope,
                            claim.id,
                            Currency::Superseded,
                            by.map(|h| run[h].id),
                            closed_at,
                            now_unix_nanos,
                        )?;
                    }
                    Settled::Folded { into } => {
                        if claim.currency != Currency::Current {
                            continue;
                        }
                        let into = run[into].id;
                        claims.push(currency_reroute(claim, Currency::Superseded));
                        // The value did not change, so its world-time interval
                        // stays open on the row that no longer carries it.
                        retire(
                            wtxn,
                            scope,
                            claim.id,
                            Currency::Superseded,
                            Some(into),
                            None,
                            now_unix_nanos,
                        )?;
                        if let Some(fold) = fold_evidence_into(wtxn, into, claim, now_unix_nanos)? {
                            folds.push(fold);
                        }
                    }
                }
            }
        }
    }

    let contest_written = opening.is_some();
    if let Some(opening) = opening {
        contest_record(
            wtxn,
            scope,
            subject,
            predicate,
            &contested,
            contest_audit_id(subject, predicate, opening, now_unix_nanos),
            now_unix_nanos,
        )?;
    }
    if claims.is_empty() && bounds.is_empty() {
        return Ok(None);
    }
    Ok(Some(CellResettle {
        predicate_id: predicate.raw(),
        claims,
        contest_written: u8::from(contest_written),
        contest_before,
        folds,
        bounds,
    }))
}

/// Every hand-over among the claims of a settled run that still stand
/// current: the claim a dated plan succeeds, and the plan's start.
fn run_hand_overs<H: Refinement>(
    run: &[Statement],
    verdict: &[Settled],
    facts: &PredicateFacts,
    hierarchy: &H,
    now_unix_nanos: u64,
) -> Vec<(usize, u64)> {
    let standing: Vec<usize> = verdict
        .iter()
        .enumerate()
        .filter(|(i, settled)| {
            matches!(settled, Settled::Stands) && run[*i].currency == Currency::Current
        })
        .map(|(i, _)| i)
        .collect();
    let mut hand_overs = Vec::new();
    for (at, &i) in standing.iter().enumerate() {
        for &j in &standing[at + 1..] {
            let outcome = brain_core::resolve_claims(
                &claim_of(&run[i]),
                &claim_of(&run[j]),
                facts,
                hierarchy,
                now_unix_nanos,
            )
            .outcome;
            let (plan, ended) = match outcome {
                Outcome::Succeeds(Side::Left) => (i, j),
                Outcome::Succeeds(Side::Right) => (j, i),
                _ => continue,
            };
            if let Some(start) = run[plan].valid_from_unix_nanos {
                hand_overs.push((ended, start));
            }
        }
    }
    hand_overs
}

/// Undo one [`cell_resettle`] on the cell `(subject, predicate)` it ran on.
///
/// A claim returns to `Current` with its recorded fields only while it is
/// still in the state the merge put it in, and the contest row returns to its
/// recorded prior only while it is still open: a claim or a contest an
/// operation moved since the merge is that operation's, and restoring over it
/// would undo a correction. Every entry a fold added is removed from the
/// claim it was folded into (see [`unfold_evidence`]).
pub fn cell_resettle_revert(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    resettle: &CellResettle,
) -> Result<(), StatementOpError> {
    let predicate = brain_core::PredicateId(resettle.predicate_id);
    if resettle.contest_written != 0 {
        let key = contest_index_key(scope, subject, predicate);
        let mut t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        let open = t
            .get(&key)?
            .is_some_and(|row| row.value().outcome == contradiction_outcome::PENDING);
        if open {
            match &resettle.contest_before {
                Some(row) => {
                    t.insert(&key, row)?;
                }
                None => {
                    t.remove(&key)?;
                }
            }
        }
    }
    for bound in resettle.bounds.iter().rev() {
        reopen_validity(wtxn, scope, bound)?;
    }
    for fold in resettle.folds.iter().rev() {
        unfold_evidence(wtxn, scope, fold)?;
    }
    for c in resettle.claims.iter().rev() {
        let found: Option<StatementMetadata> = {
            let t = wtxn.open_statement_rows()?;
            let row = t.get(&c.statement_id_bytes)?.map(|g| g.value());
            row
        };
        let Some(mut m) = found else {
            continue;
        };
        if m.scope() != scope
            || m.is_tombstoned()
            || m.is_current()
            || m.currency != c.currency_after
            || m.subject_entity_bytes != subject.to_bytes()
            || m.predicate_id != resettle.predicate_id
        {
            continue;
        }
        m.currency = currency_to_byte(Currency::Current);
        m.is_current = 1;
        m.superseded_by_bytes = c.superseded_by_before;
        m.valid_to_unix_nanos = c.valid_to_before;
        m.clear_displaced_end();
        m.state_since_unix_nanos = c.state_since_before;
        m.record_invalidated_at_unix_nanos = c.record_invalidated_at_before;
        {
            let mut t = wtxn.open_statement_rows_mut()?;
            t.put_graph_row(&m.statement_id_bytes, &m)?;
        }
        super::crud::flip_by_subject_to_current(
            wtxn,
            scope,
            m.subject_entity_bytes,
            m.kind,
            m.predicate_id,
            &m.statement_id_bytes,
        )?;
        super::crud::add_to_predicate_index(
            wtxn,
            scope,
            m.predicate_id,
            m.kind,
            m.confidence,
            &m.statement_id_bytes,
        )?;
    }
    Ok(())
}

/// Remove from the claim `fold` grew every entry the fold added, and drop the
/// evidence-index rows of memories it no longer cites. Its confidence returns
/// to the value before the fold while it still holds the value the fold
/// left; a confidence moved since is recomputed over the remaining entries at
/// the claim's extraction instant. A claim that is gone, or that no longer
/// carries an added entry, keeps what it has.
fn unfold_evidence(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    fold: &EvidenceFold,
) -> Result<(), StatementOpError> {
    let found: Option<StatementMetadata> = {
        let t = wtxn.open_statement_rows()?;
        let row = t.get(&fold.into_bytes)?.map(|g| g.value());
        row
    };
    let Some(mut m) = found else {
        return Ok(());
    };
    if m.scope() != scope {
        return Ok(());
    }
    let prior_reference = statement_from_metadata(&m)
        .ok_or(StatementOpError::DecodeFailed)?
        .evidence;
    let mut entries = super::evidence::read_evidence_entries_w(wtxn, scope, &prior_reference)?;
    let added: Vec<EvidenceEntry> = fold.added.iter().map(EvidenceEntryRow::to_entry).collect();
    let before = entries.len();
    entries.retain(|e| !added.iter().any(|a| a.key() == e.key()));
    if entries.len() == before {
        return Ok(());
    }
    let pack_at = m.extracted_at_unix_nanos;
    let mut restored = restore_evidence(wtxn, &mut m, entries.clone(), &prior_reference, pack_at)?;
    if m.confidence.to_bits() == fold.confidence_after.to_bits() {
        restored.confidence = fold.confidence_before;
    } else {
        super::row_write::recompute_confidence_from_evidence(wtxn, scope, &mut restored, pack_at)?;
    }
    store_confidence(wtxn, &mut m, restored.confidence)?;
    for a in &added {
        if entries.iter().any(|e| e.memory_id == a.memory_id) {
            continue;
        }
        wtxn.set_statement_evidence(&m, a.memory_id.to_be_bytes(), false)?;
        m.remove_canonical_citations(a.memory_id);
        crate::space_occurrence::forget_event_fact(
            wtxn,
            StatementId::from_bytes(m.statement_id_bytes),
            Some(a.memory_id),
        )
        .map_err(|error| {
            StatementOpError::Storage(redb::StorageError::Io(std::io::Error::other(error)))
        })?;
    }
    wtxn.open_statement_rows_mut()?
        .put_graph_row(&m.statement_id_bytes, &m)?;
    Ok(())
}

/// Where one claim of a run stands after the run is resolved as a set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Settled {
    /// It keeps the state it has.
    Stands,
    /// A contest reaches it.
    Contested,
    /// A claim of the run holds the cell against it; `by` names the run index
    /// of the claim that does, preferring one left current.
    Defeated { by: Option<usize> },
    /// It names the same object at the same tier as the earlier-recorded
    /// current claim at run index `into`, and folds into it.
    Folded { into: usize },
}

/// The order claims were recorded in: extraction instant, then id.
fn record_order(s: &Statement) -> (u64, [u8; 16]) {
    (s.extracted_at_unix_nanos, s.id.to_bytes())
}

fn settle_run<H: Refinement>(
    run: &[Statement],
    facts: &PredicateFacts,
    hierarchy: &H,
    now_unix_nanos: u64,
) -> Vec<Settled> {
    // An open contest covers the whole cell of a single-valued predicate and
    // the objects its members name in a multi-valued one.
    let prior_scope = if facts.single_valued() {
        ContestScope::Cell
    } else {
        ContestScope::Object
    };
    let members: Vec<CellMember<'_>> = run
        .iter()
        .map(|s| CellMember {
            claim: claim_of(s),
            contested: (s.currency == Currency::Contested).then_some(prior_scope),
        })
        .collect();
    let verdict = brain_core::resolve_claim_set(&members, facts, hierarchy, now_unix_nanos);
    let holds = |holder: usize, loser: usize| {
        matches!(
            brain_core::resolve_claims(
                &members[holder].claim,
                &members[loser].claim,
                facts,
                hierarchy,
                now_unix_nanos,
            )
            .outcome,
            Outcome::Holds(Side::Left) | Outcome::Implies(Side::Left)
        )
    };
    // Every row of a `one_claim` group is paired with every other, so each
    // later row names the group's earliest row.
    let mut folded_into: Vec<Option<usize>> = vec![None; run.len()];
    for &(i, j) in &verdict.one_claim {
        let (earlier, later) = if record_order(&run[i]) <= record_order(&run[j]) {
            (i, j)
        } else {
            (j, i)
        };
        let replace = folded_into[later]
            .is_none_or(|prev| record_order(&run[earlier]) < record_order(&run[prev]));
        if replace {
            folded_into[later] = Some(earlier);
        }
    }
    verdict
        .standings
        .iter()
        .enumerate()
        .map(|(i, standing)| match standing {
            Standing::Current => match folded_into[i] {
                Some(into) => Settled::Folded { into },
                None => Settled::Stands,
            },
            Standing::Contested(_) => Settled::Contested,
            Standing::Displaced | Standing::Implied => {
                let standing_holder = (0..run.len())
                    .find(|&j| j != i && verdict.standings[j] == Standing::Current && holds(j, i));
                Settled::Defeated {
                    by: standing_holder.or_else(|| (0..run.len()).find(|&j| j != i && holds(j, i))),
                }
            }
        })
        .collect()
}

/// Split a kind's claims into runs connected by overlapping world-time
/// intervals, each run in the order the claims were given.
fn overlapping_runs(group: Vec<Statement>) -> Vec<Vec<Statement>> {
    let n = group.len();
    let mut run_of: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            if fact_intervals_overlap(&group[i], &group[j]) {
                let (from, to) = (run_of[j], run_of[i]);
                if from != to {
                    run_of
                        .iter_mut()
                        .filter(|r| **r == from)
                        .for_each(|r| *r = to);
                }
            }
        }
    }
    let mut runs: std::collections::BTreeMap<usize, Vec<Statement>> =
        std::collections::BTreeMap::new();
    for (s, run) in group.into_iter().zip(run_of) {
        runs.entry(run).or_default().push(s);
    }
    runs.into_values().filter(|run| run.len() > 1).collect()
}

fn currency_reroute(claim: &Statement, after: Currency) -> CurrencyReroute {
    CurrencyReroute {
        statement_id_bytes: claim.id.to_bytes(),
        currency_after: currency_to_byte(after),
        superseded_by_before: claim.superseded_by.map(|id| id.to_bytes()),
        valid_to_before: claim.valid_to_unix_nanos,
        state_since_before: claim.state_since_unix_nanos,
        record_invalidated_at_before: claim.record_invalidated_at_unix_nanos,
    }
}

/// Every row in the cell `(subject, predicate)`, both `is_current` halves, in
/// cell-index order.
fn cell_rows(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
) -> Result<Vec<StatementMetadata>, StatementOpError> {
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
        if m.scope() != scope
            || m.subject_entity_bytes != subject.to_bytes()
            || m.predicate_id != predicate.raw()
        {
            continue;
        }
        out.push(m);
    }
    Ok(out)
}

/// The registry row for `predicate`, read on the writing transaction.
fn predicate_definition(
    wtxn: &WriteTransaction,
    predicate: brain_core::PredicateId,
) -> Result<Option<Predicate>, StatementOpError> {
    use crate::tables::predicate::{PredicateDefinition, PREDICATES_TABLE};
    let t = wtxn.open_table(PREDICATES_TABLE)?;
    let row: Option<PredicateDefinition> = t.get(&predicate.raw())?.map(|g| g.value());
    Ok(row.as_ref().map(PredicateDefinition::to_predicate))
}

// ---------------------------------------------------------------------------
// The contest index.
// ---------------------------------------------------------------------------

/// The id a contest over `(subject, predicate)` opens under.
///
/// The conflict id is a handle a caller passes back, so the same
/// disagreement answers to the same id in a restored corpus as in the one
/// that minted it. It is therefore **derived from the write that opened the
/// contest** and never minted: the cell, the opening claim's own id, and the
/// instant the contest was detected. Each of those is an input to that write
/// and is carried by the record that journals it, so replay reaches this
/// function with the same four arguments and returns the same id.
///
/// The scope is not an input: a statement id is unique across the file, so
/// the opening claim already carries the space its contest opened in, and two
/// spaces contesting one pair derive two ids because two different claims
/// opened them.
///
/// `opening_claim` is what separates one contest on a cell from the next: a
/// contest closed and then reopened is opened by a different claim, so it is
/// a different disagreement and gets a different id, while widening an open
/// contest never reaches here.
///
/// The value is UUIDv7-shaped, because the contest row's id is one: the
/// 48-bit millisecond prefix is `detected_at_unix_nanos`, so audit rows still
/// sort by detection time, and the remaining bits come from a
/// domain-separated digest. The digest is what keeps the conflict id out of
/// the statement id space — the two are separate handles and a caller must
/// not be able to pass one where the other is expected.
#[must_use]
pub fn contest_audit_id(
    subject: EntityId,
    predicate: brain_core::PredicateId,
    opening_claim: StatementId,
    detected_at_unix_nanos: u64,
) -> brain_core::AuditId {
    let mut h = blake3::Hasher::new();
    h.update(b"brain.statement.contest.audit_id");
    h.update(&subject.to_bytes());
    h.update(&predicate.raw().to_be_bytes());
    h.update(&opening_claim.to_bytes());
    h.update(&detected_at_unix_nanos.to_be_bytes());
    let digest = h.finalize();
    let d = digest.as_bytes();

    let mut b = [0u8; 16];
    let millis = detected_at_unix_nanos / 1_000_000;
    b[..6].copy_from_slice(&millis.to_be_bytes()[2..]);
    b[6..].copy_from_slice(&d[..10]);
    // UUID version 7 in the high nibble of octet 6, RFC 4122 variant in the
    // top two bits of octet 8.
    b[6] = 0x70 | (b[6] & 0x0f);
    b[8] = 0x80 | (b[8] & 0x3f);
    brain_core::AuditId::from_bytes(b)
}

/// Open the contest over `(subject, predicate)` under `audit_id`, or widen
/// the open one.
///
/// One row per cell **in one scope**: a second contest on the same cell unions its claims into
/// the open row and **keeps that row's id**, which is the id an operator may
/// already hold — `audit_id` is consumed only when this call opens a row. A
/// closed row is reopened under `audit_id`, because the claims of a closed
/// contest are not the claims of a new one.
///
/// The caller supplies the id rather than this function minting one, so that
/// the id is a function of the opening write and a replay of that write
/// reproduces it. [`contest_audit_id`] is how every caller derives it.
pub fn contest_record(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    contesting: &[StatementId],
    audit_id: brain_core::AuditId,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    let key = contest_index_key(scope, subject, predicate);
    let mut t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
    let existing: Option<ContradictionAudit> = t.get(&key)?.map(|g| g.value());
    let (audit_id_bytes, mut ids) = match existing {
        Some(row) if row.outcome == contradiction_outcome::PENDING => {
            (row.audit_id_bytes, row.contradicting_statement_ids)
        }
        _ => (audit_id.to_bytes(), Vec::new()),
    };
    for s in contesting {
        let b = s.to_bytes();
        if !ids.contains(&b) {
            ids.push(b);
        }
    }
    let row = ContradictionAudit {
        audit_id_bytes,
        subject_bytes: subject.to_bytes(),
        predicate_id: predicate.raw(),
        contradicting_statement_ids: ids,
        detected_at_unix_nanos: now_unix_nanos,
        resolved_at_unix_nanos: None,
        outcome: contradiction_outcome::PENDING,
    };
    t.insert(&key, &row)?;
    Ok(())
}

/// What moving one cell's open contest did, so the move can be undone.
///
/// Carries the source row's own identity rather than a pointer to it: once
/// the move has happened the source key holds nothing, and a union has
/// discarded the source row's id. Both are values an operator may hold, so
/// the record keeps them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContestMoved {
    pub predicate_id: u32,
    /// The id the source cell's contest row carried.
    pub audit_id_bytes: [u8; 16],
    pub detected_at_unix_nanos: u64,
    /// The claims that row named.
    pub claim_ids: Vec<[u8; 16]>,
    /// The destination cell already held an open contest, so the source's
    /// claims were unioned into it and the source's id stopped resolving.
    pub unioned: bool,
}

/// Move the open contest over `(from_subject, predicate)` onto
/// `(to_subject, predicate)` within one scope.
///
/// An entity merge re-points a claim's subject, which re-keys its cell. The
/// contest index is keyed on the same cell (§5b), so a merge that moved the
/// claims and not the contest row would leave the contest addressed by the
/// merged-away subject while the claims sit in the survivor's cell:
/// `statements_contesting(survivor)` answers nothing, the cell index reports
/// the survivor's cell as existing with nothing current, and §5b's read
/// answers `EMPTY` for a contested cell — the one confusion the contest index
/// exists to resolve.
///
/// One row per cell, so a destination that already holds an open contest
/// takes the union of both claim lists and **keeps its own id**: that is the
/// rule [`contest_record`] already applies when a second contest widens an
/// open one, and the alternative — keeping the source's id — would stop the
/// id the destination's operator holds from resolving instead. Which of the
/// two ids survives is a choice either way; this one matches the widening
/// rule rather than adding a second.
///
/// A **closed** source row does not move. It records a disagreement that
/// happened on the merged entity's cell, the merged entity's row survives the
/// merge for audit and unmerge, and re-keying it onto the survivor would
/// assert that the survivor's cell once disagreed, which it did not.
///
/// Returns what it did, or `None` when the source cell held no open contest.
pub fn contest_resubject(
    wtxn: &WriteTransaction,
    scope: RowScope,
    from_subject: EntityId,
    to_subject: EntityId,
    predicate: brain_core::PredicateId,
) -> Result<Option<ContestMoved>, StatementOpError> {
    let from_key = contest_index_key(scope, from_subject, predicate);
    let to_key = contest_index_key(scope, to_subject, predicate);
    let mut t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;

    let source: Option<ContradictionAudit> = t.get(&from_key)?.map(|g| g.value());
    let Some(source) = source else {
        return Ok(None);
    };
    if source.outcome != contradiction_outcome::PENDING {
        return Ok(None);
    }
    t.remove(&from_key)?;

    let destination: Option<ContradictionAudit> = t.get(&to_key)?.map(|g| g.value());
    let moved = ContestMoved {
        predicate_id: predicate.raw(),
        audit_id_bytes: source.audit_id_bytes,
        detected_at_unix_nanos: source.detected_at_unix_nanos,
        claim_ids: source.contradicting_statement_ids.clone(),
        unioned: matches!(
            &destination,
            Some(row) if row.outcome == contradiction_outcome::PENDING
        ),
    };

    let row = match destination {
        Some(mut open) if open.outcome == contradiction_outcome::PENDING => {
            for id in &source.contradicting_statement_ids {
                if !open.contradicting_statement_ids.contains(id) {
                    open.contradicting_statement_ids.push(*id);
                }
            }
            // The earlier detection is when this cell first disagreed.
            open.detected_at_unix_nanos = open
                .detected_at_unix_nanos
                .min(source.detected_at_unix_nanos);
            open.subject_bytes = to_subject.to_bytes();
            open
        }
        // A closed row at the destination is a past disagreement on that
        // cell; the arriving open one replaces it, because a cell holds one
        // contest row and an open contest is the live fact about it. The
        // replaced record is gone, and an unmerge does not bring it back:
        // the table holds the cell's current contest, not its history.
        _ => ContradictionAudit {
            subject_bytes: to_subject.to_bytes(),
            ..source
        },
    };
    t.insert(&to_key, &row)?;
    Ok(Some(moved))
}

/// Undo one [`contest_resubject`], putting the open contest back on
/// `from_subject`'s cell.
///
/// Reverses only a destination row that is still **open**. A contest resolved
/// between the merge and the unmerge was left by an operation (§6c), and
/// re-opening it here would be this layer inferring a contest, which is the
/// one thing the contest row exists to stop.
pub fn contest_restore(
    wtxn: &WriteTransaction,
    scope: RowScope,
    from_subject: EntityId,
    to_subject: EntityId,
    moved: &ContestMoved,
) -> Result<(), StatementOpError> {
    let predicate = brain_core::PredicateId(moved.predicate_id);
    let from_key = contest_index_key(scope, from_subject, predicate);
    let to_key = contest_index_key(scope, to_subject, predicate);
    let mut t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;

    let destination: Option<ContradictionAudit> = t.get(&to_key)?.map(|g| g.value());
    let Some(mut open) = destination else {
        return Ok(());
    };
    if open.outcome != contradiction_outcome::PENDING {
        return Ok(());
    }

    if moved.unioned {
        open.contradicting_statement_ids
            .retain(|id| !moved.claim_ids.contains(id));
        t.insert(&to_key, &open)?;
    } else {
        t.remove(&to_key)?;
    }

    t.insert(
        &from_key,
        &ContradictionAudit {
            audit_id_bytes: moved.audit_id_bytes,
            subject_bytes: from_subject.to_bytes(),
            predicate_id: moved.predicate_id,
            contradicting_statement_ids: moved.claim_ids.clone(),
            detected_at_unix_nanos: moved.detected_at_unix_nanos,
            resolved_at_unix_nanos: None,
            outcome: contradiction_outcome::PENDING,
        },
    )?;
    Ok(())
}

/// Whether `statement` is one of the claims contesting its cell.
///
/// Requires the open row to name THIS claim. The row outlives the write that
/// opened it, so a later write on the same cell would otherwise inherit a
/// contest it did not join.
pub fn contest_names(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    statement: StatementId,
) -> Result<bool, StatementOpError> {
    let t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
    let found: Option<ContradictionAudit> = t
        .get(&contest_index_key(scope, subject, predicate))?
        .map(|g| g.value());
    let Some(row) = found else {
        return Ok(false);
    };
    if row.outcome != contradiction_outcome::PENDING {
        return Ok(false);
    }
    Ok(row
        .contradicting_statement_ids
        .contains(&statement.to_bytes()))
}

/// The live claims contesting `(subject, predicate)`, in the order they joined.
///
/// This is the read a contested cell answers from: once a contest voids every
/// row's currency, the cell index can no longer enumerate them under its
/// current prefix, and without this row a read would have to re-run the ladder
/// over the cell's whole history to tell a contest from ordinary supersession.
pub fn contest_claims(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
) -> Result<Vec<Statement>, StatementOpError> {
    let ids = {
        let t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        let found: Option<ContradictionAudit> = t
            .get(&contest_index_key(scope, subject, predicate))?
            .map(|g| g.value());
        let Some(row) = found else {
            return Ok(Vec::new());
        };
        if row.outcome != contradiction_outcome::PENDING {
            return Ok(Vec::new());
        }
        row.contradicting_statement_ids
    };
    let st = wtxn.open_statement_rows()?;
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        let Some(m): Option<StatementMetadata> = st.get(&id)?.map(|g| g.value()) else {
            continue;
        };
        if m.scope() != scope || !RecordView::Present.contested(&m) {
            continue;
        }
        out.push(statement_from_metadata(&m).ok_or(StatementOpError::DecodeFailed)?);
    }
    Ok(out)
}

/// Close the contest over `(subject, predicate)` in favour of `survivor`.
///
/// Leaving `Contested` is an operation and never an inference: every other
/// contesting claim is superseded by the survivor, the survivor returns to
/// `Current`, and the row records when it closed. The tier gate on who may
/// perform this lives with the operation's caller — the highest tier present
/// in the contest, which is strictly more than either single claim's.
pub fn contest_resolve(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    survivor: StatementId,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    let claims = contest_claims(wtxn, scope, subject, predicate)?;
    if !claims.iter().any(|c| c.id == survivor) {
        return Err(StatementOpError::InvalidArgument(
            "the survivor must be one of the contesting claims",
        ));
    }
    let survivor_from = claims
        .iter()
        .find(|c| c.id == survivor)
        .and_then(|c| c.valid_from_unix_nanos);
    for c in &claims {
        if c.id == survivor {
            continue;
        }
        retire(
            wtxn,
            scope,
            c.id,
            Currency::Superseded,
            Some(survivor),
            survivor_from,
            now_unix_nanos,
        )?;
    }
    close_contest(wtxn, scope, subject, predicate, now_unix_nanos)?;
    restore_current(wtxn, scope, survivor, now_unix_nanos)
}

/// Close a pending contest once the withdrawal of a member leaves fewer than
/// two live contestants. A sole survivor returns to the current index.
/// Call after storing the withdrawal, with the withdrawn row's prior state.
pub fn settle_contest_after_withdrawal(
    wtxn: &StatementWriteTransaction,
    before: &StatementMetadata,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    if !RecordView::Present.contested(before) || before.subject_kind != subject_kind_byte::ENTITY {
        return Ok(());
    }
    let scope = before.scope();
    let subject = EntityId::from_bytes(before.subject_entity_bytes);
    let predicate = brain_core::PredicateId(before.predicate_id);
    if !contest_names(wtxn, scope, subject, predicate, before.statement_id())? {
        return Ok(());
    }
    let claims = contest_claims(wtxn, scope, subject, predicate)?;
    if claims.len() < 2 {
        close_contest(wtxn, scope, subject, predicate, now_unix_nanos)?;
        if let [survivor] = claims.as_slice() {
            restore_current(wtxn, scope, survivor.id, now_unix_nanos)?;
        }
    }
    Ok(())
}

fn close_contest(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    let key = contest_index_key(scope, subject, predicate);
    let mut t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
    let existing: Option<ContradictionAudit> = t.get(&key)?.map(|g| g.value());
    if let Some(mut row) = existing {
        row.outcome = contradiction_outcome::RESOLVED;
        row.resolved_at_unix_nanos = Some(now_unix_nanos);
        t.insert(&key, &row)?;
    }
    Ok(())
}

/// Return a claim to the current index only after its cell has no open dispute.
fn restore_current(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    id: StatementId,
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
    if !RecordView::Present.contested(&m) {
        return Ok(());
    }
    if m.subject_kind == subject_kind_byte::ENTITY
        && cell_has_open_dispute(
            wtxn,
            scope,
            EntityId::from_bytes(m.subject_entity_bytes),
            brain_core::PredicateId(m.predicate_id),
        )?
    {
        return Ok(());
    }
    m.currency = currency_to_byte(Currency::Current);
    m.state_since_unix_nanos = now_unix_nanos;
    m.record_invalidated_at_unix_nanos = None;
    m.is_current = 1;
    let (subject_bytes, kind_byte, predicate_id, confidence) =
        (m.subject_entity_bytes, m.kind, m.predicate_id, m.confidence);
    {
        let mut t = wtxn.open_statement_rows_mut()?;
        t.put_graph_row(&m.statement_id_bytes, &m)?;
    }
    super::crud::flip_by_subject_to_current(
        wtxn,
        scope,
        subject_bytes,
        kind_byte,
        predicate_id,
        &m.statement_id_bytes,
    )?;
    super::crud::add_to_predicate_index(
        wtxn,
        scope,
        predicate_id,
        kind_byte,
        confidence,
        &m.statement_id_bytes,
    )?;
    Ok(())
}

/// Open contests in one scope, up to `limit`.
///
/// Reads the contest rows of `scope` and no other: the key's leading
/// `(namespace, space)` prefix is the tenant wall, so a caller never receives
/// another tenant's subject or predicate ids.
///
/// Each row's claim list is pruned to its live contestants, and a row left
/// with fewer than two is closed. That is a
/// liveness prune over ids, not a re-decision: nothing here re-reads the
/// objects and asks whether the cell still disagrees, because a contest is
/// left by an operation.
pub fn contest_list_open(
    wtxn: &WriteTransaction,
    scope: RowScope,
    limit: usize,
    now_unix_nanos: u64,
) -> Result<Vec<ContradictionAudit>, StatementOpError> {
    let mut open: Vec<ContradictionAudit> = Vec::new();
    let mut rewrites: Vec<(ContestIndexKey, ContradictionAudit)> = Vec::new();
    {
        let t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        let st = wtxn.open_statement_rows()?;
        let (lo, hi) = crate::tables::contradiction::contest_index_scope_bounds(scope);
        for entry in t.range(lo..=hi)? {
            let (k, v) = entry?;
            let key = k.value();
            let mut row = v.value();
            if row.outcome != contradiction_outcome::PENDING {
                continue;
            }
            let mut live: Vec<[u8; 16]> = Vec::new();
            for id in &row.contradicting_statement_ids {
                let Some(m): Option<StatementMetadata> = st.get(id)?.map(|g| g.value()) else {
                    continue;
                };
                if m.scope() != scope || !RecordView::Present.contested(&m) {
                    continue;
                }
                live.push(*id);
            }
            row.contradicting_statement_ids = live;
            if row.contradicting_statement_ids.len() >= 2 {
                open.push(row.clone());
                rewrites.push((key, row));
                if open.len() >= limit {
                    break;
                }
            } else {
                row.outcome = contradiction_outcome::RESOLVED;
                row.resolved_at_unix_nanos = Some(now_unix_nanos);
                rewrites.push((key, row));
            }
        }
    }
    {
        let mut t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        for (key, row) in rewrites {
            t.insert(&key, &row)?;
        }
    }
    Ok(open)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::super::cell::insert_current;
    use super::*;
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::schema::predicate::predicate_intern;
    use crate::statement::crud::{statement_create, statement_get};
    use crate::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;
    use crate::test_support as resident_memory;
    use brain_core::{
        Entity, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, Polarity, PredicateId,
        SessionId, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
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

    /// A multi-valued Fact predicate: values accumulate, so a cell can hold
    /// several current claims and the ladder is exercised pairwise over them.
    fn intern_multi(db: &crate::MetadataDb, name: &str) -> PredicateId {
        intern(db, name, false)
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

    // ── the ladder is entered, not bypassed ──────────────────────────────

    /// The cell ends with exactly one current claim — the correction — and the
    /// narrower claim is `Superseded` rather than absorbed or deleted.
    #[test]
    fn a_higher_tier_correction_leaves_only_itself_current() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_single(&db, "works_in");
        let narrow = claim(subj, pred, "team-payments", TrustTier::Observed, backend());
        let wide = claim(subj, pred, "engineering", TrustTier::Asserted, backend());
        write(&db, &narrow, T0);
        write(&db, &wide, T0 + 1);

        let narrow = load(&db, narrow.id);
        let wide = load(&db, wide.id);
        assert_eq!(narrow.currency, Currency::Superseded);
        assert_eq!(narrow.superseded_by, Some(wide.id));
        assert_eq!(narrow.state_since_unix_nanos, T0 + 1);
        assert!(!narrow.is_current(T0 + 1));
        assert_eq!(wide.currency, Currency::Current);
        assert!(wide.is_current(T0 + 1));
    }

    // ── polarity, and the scope of a contest ─────────────────────────────

    /// A denial of the same object contests it at rung 0, so neither the
    /// affirmation nor the denial is current. Folding the denial into the
    /// claim it denies would strengthen what it contradicts.
    #[test]
    fn a_denial_of_the_same_object_leaves_neither_row_current() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "is_customer");
        let affirmed = claim(subj, pred, "yes", TrustTier::Observed, backend());
        let mut denied = claim(subj, pred, "yes", TrustTier::Observed, backend());
        denied.polarity = Polarity::Denied;
        write(&db, &affirmed, T0);
        write(&db, &denied, T0 + 1);

        for id in [affirmed.id, denied.id] {
            let row = load(&db, id);
            assert_eq!(row.currency, Currency::Contested, "{id:?}");
            assert_eq!(row.state_since_unix_nanos, T0 + 1);
            assert!(!row.is_current(T0 + 1), "{id:?} must not be reportable");
            assert_eq!(
                row.superseded_by, None,
                "a contesting claim was displaced by nobody"
            );
        }

        let wtxn = db.write_txn().unwrap();
        let contesting = contest_claims(&wtxn, test_scope(), subj, pred).unwrap();
        wtxn.commit().unwrap();
        let mut ids: Vec<_> = contesting.iter().map(|c| c.id).collect();
        ids.sort_unstable_by_key(|i| i.to_bytes());
        let mut want = vec![affirmed.id, denied.id];
        want.sort_unstable_by_key(|i| i.to_bytes());
        assert_eq!(
            ids, want,
            "a read of the cell returns every contesting claim"
        );
    }

    /// A polarity contest is scoped to the disputed object. Four uncontested
    /// current values must not be voided because a fifth acquired a denial.
    #[test]
    fn a_denial_leaves_the_other_objects_of_a_multi_valued_cell_current() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "speaks");
        let other = claim(subj, pred, "german", TrustTier::Observed, backend());
        let disputed = claim(subj, pred, "french", TrustTier::Observed, backend());
        let mut denial = claim(subj, pred, "french", TrustTier::Observed, backend());
        denial.polarity = Polarity::Denied;
        write(&db, &other, T0);
        write(&db, &disputed, T0 + 1);
        write(&db, &denial, T0 + 2);

        assert_eq!(load(&db, other.id).currency, Currency::Current);
        assert!(load(&db, other.id).is_current(T0 + 2));
        assert_eq!(load(&db, disputed.id).currency, Currency::Contested);
        assert_eq!(load(&db, denial.id).currency, Currency::Contested);
    }

    /// A memory that states the value a single-valued cell holds and a value
    /// it rules out — a meeting time and the time it is not, an agreed amount
    /// and the amount it replaced, a chosen option and the one passed over —
    /// leaves the held value current and the ruled-out value on record as a
    /// current denial, in either write order, with no contest in the cell.
    #[test]
    fn a_ruled_out_value_is_kept_denied_beside_the_held_value_without_a_contest() {
        for (name, held, ruled_out) in [
            ("starts_at", "T09:30", "T09:00"),
            ("notice_period", "30 days", "60 days"),
            ("flooring", "oak", "tile"),
        ] {
            for denial_first in [false, true] {
                let (_dir, db) = open_db();
                let subj = make_entity(&db, "subject");
                let pred = intern_single(&db, name);
                let affirmed = claim(subj, pred, held, TrustTier::Observed, backend());
                let mut denied = claim(subj, pred, ruled_out, TrustTier::Observed, backend());
                denied.polarity = Polarity::Denied;
                if denial_first {
                    write(&db, &denied, T0);
                    write(&db, &affirmed, T0 + 1);
                } else {
                    write(&db, &affirmed, T0);
                    write(&db, &denied, T0 + 1);
                }

                let held_row = load(&db, affirmed.id);
                let denied_row = load(&db, denied.id);
                assert_eq!(held_row.currency, Currency::Current, "{name}");
                assert_eq!(held_row.polarity, Polarity::Affirmed, "{name}");
                assert_eq!(denied_row.currency, Currency::Current, "{name}");
                assert_eq!(denied_row.polarity, Polarity::Denied, "{name}");
                let wtxn = db.write_txn().unwrap();
                let contesting = contest_claims(&wtxn, test_scope(), subj, pred).unwrap();
                wtxn.commit().unwrap();
                assert!(contesting.is_empty(), "{name}: no contest opens");
            }
        }
    }

    // ── the subject's own channel ────────────────────────────────────────

    /// A claim written through the subject's own delegated channel is never
    /// defeated silently by a higher tier: the party holding ground truth can
    /// always force a visible contest, which is what makes a backend or
    /// curation error falsifiable.
    #[test]
    fn the_subjects_own_channel_is_never_silently_defeated_by_a_higher_tier() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_single(&db, "home_city");
        let backend_claim = claim(subj, pred, "berlin", TrustTier::Asserted, backend());
        let subject_claim = claim(subj, pred, "lisbon", TrustTier::Observed, own_channel(subj));
        write(&db, &backend_claim, T0);
        write(&db, &subject_claim, T0 + 1);

        let b = load(&db, backend_claim.id);
        let own = load(&db, subject_claim.id);
        assert_eq!(b.currency, Currency::Contested);
        assert_eq!(own.currency, Currency::Contested);
        assert_eq!(
            own.superseded_by, None,
            "the subject's claim must not be written already superseded"
        );
        assert!(!b.is_current(T0 + 1) && !own.is_current(T0 + 1));
    }

    // ── the record axis keeps the loser ──────────────────────────────────

    /// A losing claim is written already superseded — not refused, not
    /// deleted. The record axis reaches it by id and its evidence survives, so
    /// anything derived from it is still explicable.
    #[test]
    fn a_losing_claim_is_written_superseded_and_stays_on_the_record_axis() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_single(&db, "works_in");
        let winner = claim(subj, pred, "engineering", TrustTier::Curated, backend());
        let loser = claim(subj, pred, "team-payments", TrustTier::Observed, backend());
        write(&db, &winner, T0);
        let returned = write(&db, &loser, T0 + 1);

        assert_eq!(returned, loser.id, "the write is not refused");
        let row = load(&db, loser.id);
        assert_eq!(row.currency, Currency::Superseded);
        assert_eq!(row.superseded_by, Some(winner.id));
        assert_eq!(row.state_since_unix_nanos, T0 + 1);
        assert!(!row.is_current(T0 + 1));
        assert_eq!(
            row.chain_root, loser.id,
            "the winner predates it and did not supersede it"
        );
        assert_eq!(
            load(&db, winner.id).currency,
            Currency::Current,
            "the current claim stands"
        );
    }

    // ── evidence is keyed on (source_group, memory_id) ────────────────────────────

    /// One claim with one evidence entry, cited by `writer` through
    /// `extractor`. The per-entry confidence is populated so the fold's
    /// recompute has something to aggregate — a wire-shaped entry carries zero
    /// and keeps the caller's statement-level value instead.
    fn claim_citing(
        db: &crate::MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        value: &str,
        writer: WriterChannel,
        memory_slot: u64,
        extractor: u32,
    ) -> Statement {
        let wtxn = db.write_txn().unwrap();
        let memory = resident_memory::write_memory(
            &wtxn,
            test_scope(),
            brain_core::MemoryId::pack(1, memory_slot, 0),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let mut s = claim(subject, predicate, value, TrustTier::Observed, writer);
        s.evidence = EvidenceRef::inline_from_slice(&[brain_core::EvidenceEntry::from_parts(
            memory,
            writer.source_group(),
            0.6,
            T0,
            ExtractorId::from(extractor),
        )]);
        s
    }

    fn entries_of(db: &crate::MetadataDb, id: StatementId) -> Vec<brain_core::EvidenceEntry> {
        let wtxn = db.write_txn().unwrap();
        let s = load(db, id);
        let out =
            crate::statement::evidence::read_evidence_entries_w(&wtxn, test_scope(), &s.evidence)
                .unwrap();
        wtxn.commit().unwrap();
        out
    }

    /// Independent first-party credentials citing one memory contribute two
    /// entries and raise confidence through noisy-OR.
    #[test]
    fn two_writers_citing_one_memory_through_one_extractor_are_two_entries_and_confidence_moves() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "corroborated");
        let memory = 7;

        let first = claim_citing(
            &db,
            subj,
            pred,
            "berlin",
            WriterChannel::first_party(1),
            memory,
            0,
        );
        write(&db, &first, T0);
        let after_one = load(&db, first.id).confidence;

        let second = claim_citing(
            &db,
            subj,
            pred,
            "berlin",
            WriterChannel::first_party(2),
            memory,
            0,
        );
        write(&db, &second, T0);

        let entries = entries_of(&db, first.id);
        assert_eq!(
            entries.len(),
            2,
            "two sources are two pieces of evidence, whatever they cite"
        );
        let groups: std::collections::BTreeSet<_> =
            entries.iter().map(|e| e.source_group).collect();
        assert_eq!(groups.len(), 2, "both credential groups are on the record");

        let after_two = load(&db, first.id).confidence;
        assert!(
            after_two > after_one + 1e-6,
            "corroboration from a second writer must raise confidence: {after_one} -> {after_two}"
        );
        // Noisy-OR over two 0.6 entries at zero age.
        assert!(
            (after_two - 0.84).abs() < 1e-3,
            "confidence is noisy-OR over the enlarged set, got {after_two}"
        );
    }

    /// One writer citing one memory through TWO extractors is ONE entry.
    ///
    /// The self-corroboration path, and the security-relevant half: with the
    /// extractor in the key, any writer able to trigger a second extractor
    /// over its own memory counted itself twice and raised its own claim's
    /// confidence without a second source ever agreeing.
    #[test]
    fn one_writer_citing_one_memory_through_two_extractors_is_one_entry() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "self_cited");
        let writer = WriterChannel::first_party(1);
        let memory = 7;

        let first = claim_citing(&db, subj, pred, "berlin", writer, memory, 0);
        write(&db, &first, T0);
        let before = load(&db, first.id).confidence;

        let again = claim_citing(&db, subj, pred, "berlin", writer, memory, 9);
        write(&db, &again, T0);

        assert_eq!(
            entries_of(&db, first.id).len(),
            1,
            "a second extractor over one writer's own memory corroborates nothing"
        );
        assert!(
            (load(&db, first.id).confidence - before).abs() < f32::EPSILON,
            "confidence must not move: no source agreed"
        );
    }

    /// Repeated citations from one credential remain one entry. Repetition
    /// changes neither confidence nor the observation timestamp used for decay.
    #[test]
    fn fifty_re_assertions_from_one_writer_remain_one_entry_and_move_nothing() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "repeated");
        let writer = WriterChannel::first_party(1);
        let memory = 7;

        let first = claim_citing(&db, subj, pred, "berlin", writer, memory, 0);
        write(&db, &first, T0);
        let before = load(&db, first.id).confidence;
        let recency_before = entries_of(&db, first.id)[0].timestamp_unix_nanos;

        for i in 1..=50u64 {
            let again = claim_citing(&db, subj, pred, "berlin", writer, memory, 0);
            write(&db, &again, T0 + i * DAY);
        }

        let entries = entries_of(&db, first.id);
        assert_eq!(entries.len(), 1, "one writer, one source, one entry");
        assert!(
            (load(&db, first.id).confidence - before).abs() < f32::EPSILON,
            "re-submission must not manufacture confidence"
        );
        assert_eq!(
            entries[0].timestamp_unix_nanos, recency_before,
            "recency does not move either: a repeat is not a new observation"
        );
    }

    /// A credential citing a second memory contributes a second piece of
    /// evidence under its `(source_group, memory_id)` key.
    #[test]
    fn one_writer_citing_a_second_memory_is_a_second_entry() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "two_places");
        let writer = WriterChannel::first_party(1);

        let first = claim_citing(&db, subj, pred, "berlin", writer, 7, 0);
        write(&db, &first, T0);
        let before = load(&db, first.id).confidence;

        let elsewhere = claim_citing(&db, subj, pred, "berlin", writer, 8, 0);
        write(&db, &elsewhere, T0);

        assert_eq!(entries_of(&db, first.id).len(), 2);
        assert!(load(&db, first.id).confidence > before + 1e-6);
    }

    /// A second writer's WIRE-shaped citation is a second entry, and its
    /// confidence does not move — the keying is fixed, the aggregation is not.
    ///
    /// `evidence_ref_from_wire` builds entries with `confidence_milli = 0` and
    /// `timestamp = 0`, because the wire carries no per-entry metadata, and a
    /// zero per-entry confidence is also the marker
    /// `recompute_confidence_from_evidence` reads for "do not aggregate" —
    /// which is what keeps §12a's rule that a wire-sourced statement keeps its
    /// confidence rather than being swept toward zero. So §6's "fifty from
    /// fifty writers ... do move both" is reached only where evidence carries
    /// per-entry metadata, which on the hosted path it does not. This test
    /// pins the half that works and names the half that does not, so the
    /// second is a known boundary rather than a silent one: closing it needs a
    /// marker for "wire-sourced" that is distinct from "confidence is zero".
    #[test]
    fn a_second_writers_wire_shaped_citation_is_a_second_entry_but_does_not_move_confidence() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "wire_corroborated");
        let memory = brain_core::MemoryId::pack(1, 7, 0);
        let wtxn = db.write_txn().unwrap();
        resident_memory::write_memory(&wtxn, test_scope(), memory).unwrap();
        wtxn.commit().unwrap();

        let wire_claim = |writer: WriterChannel| {
            let mut s = claim(subj, pred, "berlin", TrustTier::Observed, writer);
            s.evidence = brain_protocol_shaped_evidence(memory, writer);
            s
        };

        let first = wire_claim(WriterChannel::first_party(1));
        write(&db, &first, T0);
        let before = load(&db, first.id).confidence;

        let second = wire_claim(WriterChannel::first_party(2));
        write(&db, &second, T0);

        assert_eq!(
            entries_of(&db, first.id).len(),
            2,
            "two writers are two entries on the wire path too"
        );
        assert!(
            (load(&db, first.id).confidence - before).abs() < f32::EPSILON,
            "and the confidence does not move, because a wire entry carries no \
             per-entry confidence to aggregate"
        );
    }

    /// Evidence in exactly the shape `brain_protocol::evidence_ref_from_wire`
    /// produces: the cited memory and the citing writer, with no per-entry
    /// confidence, timestamp or extractor.
    fn brain_protocol_shaped_evidence(
        memory: brain_core::MemoryId,
        writer: WriterChannel,
    ) -> EvidenceRef {
        EvidenceRef::inline_from_slice(&[brain_core::EvidenceEntry {
            memory_id: memory,
            source_group: writer.source_group(),
            confidence_milli: 0,
            timestamp_unix_nanos: 0,
            extractor_id: ExtractorId::from(0),
        }])
    }

    /// Different end users under one credential contribute only once per memory.
    #[test]
    fn two_subjects_in_one_source_group_citing_one_memory_do_not_raise_confidence() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "one_principal_two_subjects");
        let alice = WriterChannel::delegated(7, 8, SubjectRef::Entity(EntityId::new()));
        let bob = WriterChannel::delegated(7, 9, SubjectRef::Entity(EntityId::new()));
        assert_ne!(alice.identity(), bob.identity());
        assert_eq!(alice.source_group(), bob.source_group());

        let first = claim_citing(&db, subj, pred, "berlin", alice, 7, 0);
        write(&db, &first, T0);
        assert!((load(&db, first.id).confidence - 0.6).abs() < 1e-6);

        let second = claim_citing(&db, subj, pred, "berlin", bob, 7, 0);
        write(&db, &second, T0);

        let entries = entries_of(&db, first.id);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].source_group, alice.source_group());
        assert!((load(&db, first.id).confidence - 0.6).abs() < 1e-6);
    }

    /// Independent principals citing one memory contribute separate evidence.
    #[test]
    fn two_principals_citing_one_memory_raise_confidence() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "two_principals_one_memory");
        let alice = WriterChannel::delegated(7, 70, SubjectRef::Entity(EntityId::new()));
        let bob = WriterChannel::delegated(8, 80, SubjectRef::Entity(EntityId::new()));
        assert_ne!(alice.source_group(), bob.source_group());

        let first = claim_citing(&db, subj, pred, "berlin", alice, 7, 0);
        write(&db, &first, T0);
        assert!((load(&db, first.id).confidence - 0.6).abs() < 1e-6);

        let second = claim_citing(&db, subj, pred, "berlin", bob, 7, 0);
        write(&db, &second, T0);

        let entries = entries_of(&db, first.id);
        assert_eq!(entries.len(), 2);
        assert!(entries
            .iter()
            .any(|e| e.source_group == alice.source_group()));
        assert!(entries.iter().any(|e| e.source_group == bob.source_group()));
        assert!((load(&db, first.id).confidence - 0.84).abs() < 1e-6);
    }

    /// A folded citation of a memory the claim did not cite indexes the claim
    /// under that memory, so a FORGET of the memory reaches the claim.
    #[test]
    fn a_folded_citation_indexes_the_claim_it_joins() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "indexed_fold");
        let writer = WriterChannel::first_party(1);

        let first = claim_citing(&db, subj, pred, "berlin", writer, 7, 0);
        write(&db, &first, T0);
        let again = claim_citing(&db, subj, pred, "berlin", writer, 8, 0);
        assert_eq!(write(&db, &again, T0 + 1), first.id);

        let rtxn = db.read_txn().unwrap();
        let index = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        let scope = test_scope();
        for slot in [7, 8] {
            let memory = brain_core::MemoryId::pack(1, slot, 0);
            assert!(
                index
                    .get(&(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        memory.to_be_bytes(),
                        first.id.to_bytes(),
                    ))
                    .unwrap()
                    .is_some(),
                "memory {slot} must index the claim that cites it"
            );
        }
    }

    // ── tier and cardinality ─────────────────────────────────────────────

    /// A higher-tier claim naming a different object of a multi-valued cell
    /// is admitted beside the value already there, which stays current.
    #[test]
    fn a_higher_tier_value_is_admitted_beside_a_multi_valued_value() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "speaks_tiered");
        let observed = claim(subj, pred, "german", TrustTier::Observed, backend());
        let asserted = claim(subj, pred, "french", TrustTier::Asserted, backend());
        assert_eq!(create(&db, &observed, T0), CellEnding::Admitted);
        assert_eq!(create(&db, &asserted, T0 + 1), CellEnding::Admitted);
        let weaker = claim(subj, pred, "dutch", TrustTier::Reported, backend());
        assert_eq!(create(&db, &weaker, T0 + 2), CellEnding::Admitted);
        for id in [observed.id, asserted.id, weaker.id] {
            assert_eq!(load(&db, id).currency, Currency::Current, "{id:?}");
        }
    }

    // ── a merged cell holding one object twice ───────────────────────────

    #[test]
    fn memories_count_statements_unfold() {
        use crate::cascade::statement_cascade_overflow_tests::{
            assert_statement_counts, count_fixture, statement_row,
        };
        use crate::tables::MemoryCounts;

        let (_dir, db, identity, memories, id) = count_fixture(1);
        let row = statement_row(&db, id);
        let scope = row.scope();
        let mut later = statement_from_metadata(&row).unwrap();
        let SubjectRef::Entity(subject) = later.subject else {
            panic!("expected an entity subject");
        };
        later.id = StatementId::new();
        later.chain_root = later.id;
        later.extracted_at_unix_nanos += 1;
        later.evidence = EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            memories[1],
            later.writer.source_group(),
            0.8,
            T0 + 1,
            ExtractorId::from(0),
        )]);
        let txn = db.statement_write_txn().unwrap();
        insert_current(&txn, scope, SessionId::NONE, &later, T0 + 1).unwrap();
        txn.commit().unwrap();
        let check = |expected: fn(usize) -> u64| {
            assert_statement_counts(&db, identity, &memories, expected);
            assert!(
                MemoryCounts::dirty_memories(&db.read_txn().unwrap(), scope, 1)
                    .unwrap()
                    .is_empty()
            );
        };
        check(|i| u64::from(i < 2));

        let txn = db.statement_write_txn().unwrap();
        let resettle = cell_resettle(&txn, scope, subject, later.predicate, &[id], T0 + 2)
            .unwrap()
            .expect("the two claims fold");
        txn.commit().unwrap();
        check(|i| match i {
            0 => 1,
            1 => 2,
            _ => 0,
        });

        let txn = db.statement_write_txn().unwrap();
        cell_resettle_revert(&txn, scope, subject, &resettle).unwrap();
        txn.commit().unwrap();
        check(|i| u64::from(i < 2));
    }

    /// Two current rows naming one object at one tier, as an entity merge
    /// leaves them, fold: the later-recorded row is superseded by the earlier
    /// one with its interval left open, and the earlier row carries the union
    /// of both evidence lists — each `(source_group, memory_id)` once, inline
    /// up to `INLINE_EVIDENCE_CAP` and spilled past it. Record order decides,
    /// not which row arrived. The unmerge removes exactly what the fold added.
    #[test]
    fn same_object_folds_and_merges_evidence() {
        for (single, name) in [(true, "fold_single"), (false, "fold_multi")] {
            let (_dir, db) = open_db();
            let scope = test_scope();
            let subj = make_entity(&db, "ada");
            let pred = intern(&db, name, single);
            let writer = backend();

            let wtxn = db.statement_write_txn().unwrap();
            let memories: Vec<brain_core::MemoryId> = (1..=9u64)
                .map(|slot| {
                    resident_memory::write_memory(
                        &wtxn,
                        scope,
                        brain_core::MemoryId::pack(1, slot, 0),
                    )
                    .unwrap()
                })
                .collect();
            let citing = |slots: &[usize]| {
                let entries: Vec<EvidenceEntry> = slots
                    .iter()
                    .map(|i| {
                        EvidenceEntry::from_parts(
                            memories[*i],
                            writer.source_group(),
                            0.6,
                            T0,
                            ExtractorId::from(0),
                        )
                    })
                    .collect();
                EvidenceRef::inline_from_slice(&entries)
            };
            let mut earlier = claim(subj, pred, "berlin", TrustTier::Observed, writer);
            earlier.evidence = citing(&[0, 1, 2, 3, 4]);
            let mut later = claim(subj, pred, "berlin", TrustTier::Observed, writer);
            later.evidence = citing(&[3, 4, 5, 6, 7, 8]);
            later.extracted_at_unix_nanos = T0 + 1;
            insert_current(&wtxn, scope, SessionId::NONE, &earlier, T0).unwrap();
            insert_current(&wtxn, scope, SessionId::NONE, &later, T0 + 1).unwrap();
            wtxn.commit().unwrap();
            let earlier_before = load(&db, earlier.id);
            let later_before = load(&db, later.id);

            let wtxn = db.statement_write_txn().unwrap();
            let resettle = cell_resettle(&wtxn, scope, subj, pred, &[earlier.id], T0 + 2)
                .unwrap()
                .expect("the fold moved a claim");
            wtxn.commit().unwrap();

            let kept = load(&db, earlier.id);
            let folded = load(&db, later.id);
            assert_eq!(kept.currency, Currency::Current, "{name}");
            assert_eq!(folded.currency, Currency::Superseded, "{name}");
            assert_eq!(folded.superseded_by, Some(earlier.id), "{name}");
            assert_eq!(
                folded.valid_to_unix_nanos, None,
                "{name}: the value did not end"
            );
            assert!(
                matches!(kept.evidence, EvidenceRef::Overflow(_)),
                "{name}: nine entries exceed the inline cap and spill"
            );
            let entries = entries_of(&db, earlier.id);
            let keys: std::collections::BTreeSet<_> = entries.iter().map(|e| e.key()).collect();
            assert_eq!(entries.len(), 9, "{name}: the union of both lists");
            assert_eq!(keys.len(), 9, "{name}: each key once");
            assert!(
                kept.confidence > earlier_before.confidence,
                "{name}: corroboration raised confidence"
            );
            assert_eq!(resettle.folds.len(), 1, "{name}");
            assert_eq!(
                resettle.folds[0].added.len(),
                4,
                "{name}: only the entries the earlier row lacked"
            );
            {
                let rtxn = db.read_txn().unwrap();
                let index = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
                for m in &memories {
                    assert!(
                        index
                            .get(&(
                                scope.namespace_id,
                                scope.space_id_bytes,
                                m.to_be_bytes(),
                                earlier.id.to_bytes(),
                            ))
                            .unwrap()
                            .is_some(),
                        "{name}: every cited memory indexes the kept claim"
                    );
                }
            }

            let wtxn = db.statement_write_txn().unwrap();
            cell_resettle_revert(&wtxn, scope, subj, &resettle).unwrap();
            wtxn.commit().unwrap();
            assert_eq!(load(&db, earlier.id), earlier_before, "{name}");
            assert_eq!(load(&db, later.id), later_before, "{name}");
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                redb::ReadableTableMetadata::len(
                    &rtxn
                        .open_table(crate::tables::statement::EVIDENCE_OVERFLOW_TABLE)
                        .unwrap()
                )
                .unwrap(),
                0,
                "{name}: the spilled list is released"
            );
            let index = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
            for (i, m) in memories.iter().enumerate() {
                let cited = index
                    .get(&(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        m.to_be_bytes(),
                        earlier.id.to_bytes(),
                    ))
                    .unwrap()
                    .is_some();
                assert_eq!(cited, i < 5, "{name}: memory {i} index after unmerge");
            }
        }
    }

    // ── leaving a contest ────────────────────────────────────────────────

    /// A contest is left by an operation. Resolving it in favour of one claim
    /// returns that claim to `Current` and supersedes the rest — and a list of
    /// open contests never re-decides one by re-reading the rows.
    #[test]
    fn resolving_a_contest_restores_exactly_one_claim_to_current() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_single(&db, "home_city");
        let a = claim(subj, pred, "berlin", TrustTier::Asserted, backend());
        let b = claim(subj, pred, "lisbon", TrustTier::Observed, own_channel(subj));
        write(&db, &a, T0);
        write(&db, &b, T0 + 1);
        assert_eq!(load(&db, a.id).currency, Currency::Contested);

        let wtxn = db.statement_write_txn().unwrap();
        let open = contest_list_open(&wtxn, test_scope(), 16, T0 + 2).unwrap();
        assert_eq!(open.len(), 1, "the contest is listed while it is open");
        contest_resolve(&wtxn, test_scope(), subj, pred, b.id, T0 + 3).unwrap();
        wtxn.commit().unwrap();

        let a_row = load(&db, a.id);
        let b_row = load(&db, b.id);
        assert_eq!(b_row.currency, Currency::Current);
        assert!(b_row.is_current(T0 + 3));
        assert_eq!(a_row.currency, Currency::Superseded);
        assert_eq!(a_row.superseded_by, Some(b.id));
        assert_eq!(a_row.state_since_unix_nanos, T0 + 3);

        let wtxn = db.write_txn().unwrap();
        let open = contest_list_open(&wtxn, test_scope(), 16, T0 + 4).unwrap();
        wtxn.commit().unwrap();
        assert!(open.is_empty(), "a resolved contest is no longer open");
    }

    #[test]
    fn restoring_a_tombstoned_claim_leaves_it_non_current_during_a_dispute() {
        let (_dir, db) = open_db();
        let subject = make_entity(&db, "ada");
        let predicate = intern_single(&db, "home_city");
        let a = claim(subject, predicate, "berlin", TrustTier::Observed, backend());
        let b = claim(
            subject,
            predicate,
            "lisbon",
            TrustTier::Observed,
            own_channel(subject),
        );
        write(&db, &a, T0);
        write(&db, &b, T0 + 1);

        let wtxn = db.statement_write_txn().unwrap();
        crate::statement::statement_tombstone(
            &wtxn,
            a.id,
            brain_core::TombstoneReason::SourceMemoryForgotten,
            T0 + 2,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let tombstoned = load(&db, a.id);

        let wtxn = db.statement_write_txn().unwrap();
        restore_current(&wtxn, test_scope(), a.id, T0 + 3).unwrap();
        wtxn.commit().unwrap();

        let restored = load(&db, a.id);
        assert_ne!(restored.currency, Currency::Current);
        assert_eq!(restored.currency, tombstoned.currency);
        assert_eq!(
            restored.state_since_unix_nanos,
            tombstoned.state_since_unix_nanos
        );
        let rtxn = db.read_txn().unwrap();
        let statements = rtxn.open_statement_rows().unwrap();
        assert_eq!(
            statements
                .get(&a.id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .is_current,
            0
        );
    }

    /// The contest row names the claims that joined THIS contest, so a later
    /// write on the same cell does not inherit one it did not join.
    #[test]
    fn a_contest_row_names_only_the_claims_that_joined_it() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_multi(&db, "speaks");
        let affirmed = claim(subj, pred, "french", TrustTier::Observed, backend());
        let mut denial = claim(subj, pred, "french", TrustTier::Observed, backend());
        denial.polarity = Polarity::Denied;
        let unrelated = claim(subj, pred, "german", TrustTier::Observed, backend());
        write(&db, &affirmed, T0);
        write(&db, &denial, T0 + 1);
        write(&db, &unrelated, T0 + 2);

        let wtxn = db.write_txn().unwrap();
        assert!(contest_names(&wtxn, test_scope(), subj, pred, affirmed.id).unwrap());
        assert!(contest_names(&wtxn, test_scope(), subj, pred, denial.id).unwrap());
        assert!(
            !contest_names(&wtxn, test_scope(), subj, pred, unrelated.id).unwrap(),
            "an uninvolved value must not inherit the open contest"
        );
        wtxn.commit().unwrap();
        assert_eq!(load(&db, unrelated.id).currency, Currency::Current);
    }

    // ── the stored-state byte ────────────────────────────────────────────

    /// Every state round-trips, and an unrecognised byte is corruption rather
    /// than a default — reporting a value from a state the engine cannot name
    /// is the one outcome the byte exists to prevent.
    #[test]
    fn every_currency_round_trips_and_an_unknown_byte_is_refused() {
        for c in [
            Currency::Current,
            Currency::Superseded,
            Currency::Contested,
            Currency::Stale,
            Currency::Unsupported,
            Currency::Retracted,
            Currency::Voided,
        ] {
            assert_eq!(currency_from_byte(currency_to_byte(c)), Some(c));
        }
        assert_eq!(currency_from_byte(7), None);
        assert_eq!(currency_from_byte(255), None);
    }

    /// Reading a denial as an affirmation reverses the claim, so an
    /// unrecognised byte is refused rather than defaulted.
    #[test]
    fn every_polarity_round_trips_and_an_unknown_byte_is_refused() {
        for p in [Polarity::Affirmed, Polarity::Denied] {
            assert_eq!(polarity_from_byte(polarity_to_byte(p)), Some(p));
        }
        assert_eq!(polarity_from_byte(2), None);
        assert_eq!(polarity_from_byte(255), None);
    }

    /// A tier decides resolutions outright, so a byte the engine cannot name
    /// is never substituted with one it can.
    #[test]
    fn every_tier_round_trips_and_an_unknown_byte_is_refused() {
        for t in [
            TrustTier::Reported,
            TrustTier::Observed,
            TrustTier::Asserted,
            TrustTier::Curated,
        ] {
            assert_eq!(tier_from_byte(tier_to_byte(t)), Some(t));
        }
        assert_eq!(tier_from_byte(4), None);
        assert_eq!(tier_from_byte(255), None);
    }

    /// The stored bytes are ordered the way the tiers are, because the tier
    /// rung compares them and a reordering would invert every resolution.
    #[test]
    fn the_stored_tier_bytes_keep_the_tier_order() {
        assert!(tier_to_byte(TrustTier::Reported) < tier_to_byte(TrustTier::Observed));
        assert!(tier_to_byte(TrustTier::Observed) < tier_to_byte(TrustTier::Asserted));
        assert!(tier_to_byte(TrustTier::Asserted) < tier_to_byte(TrustTier::Curated));
    }

    /// The conflict id is a pure function of the opening write, so the same
    /// write yields the same id and a different write does not.
    ///
    /// This is what makes the handle survive a restore: replay re-executes
    /// the opening write with the same four inputs, all of them carried by
    /// the record that journalled it.
    #[test]
    fn the_conflict_id_is_a_function_of_the_opening_write() {
        let (subject, other_subject) = (EntityId::new(), EntityId::new());
        let (p, other_p) = (PredicateId(7), PredicateId(8));
        let (claim, other_claim) = (StatementId::new(), StatementId::new());

        let id = contest_audit_id(subject, p, claim, T0);
        assert_eq!(
            id,
            contest_audit_id(subject, p, claim, T0),
            "the same opening write must yield the same conflict id"
        );
        for (label, other) in [
            ("the subject", contest_audit_id(other_subject, p, claim, T0)),
            (
                "the predicate",
                contest_audit_id(subject, other_p, claim, T0),
            ),
            (
                "the opening claim",
                contest_audit_id(subject, p, other_claim, T0),
            ),
            (
                "the detection instant",
                contest_audit_id(subject, p, claim, T0 + DAY),
            ),
        ] {
            assert_ne!(id, other, "{label} must change the conflict id");
        }
    }

    /// The conflict id is in neither the statement id space nor the raw
    /// timestamp, and it is shaped like the UUIDv7 the contest row says it
    /// is.
    ///
    /// **I1** makes each id space a separate handle, so a caller must not be
    /// able to pass a conflict id where a statement id is expected and reach
    /// a row. Deriving FROM the opening claim is only safe because the digest
    /// stands between the two.
    fn create(db: &crate::MetadataDb, s: &Statement, now: u64) -> CellEnding {
        let wtxn = db.statement_write_txn().unwrap();
        let ending = crate::statement::crud::statement_create_resolved(
            &wtxn,
            test_scope(),
            SessionId::NONE,
            s,
            now,
        )
        .unwrap();
        wtxn.commit().unwrap();
        ending
    }

    /// One single-valued cell walked through every ending a write can have,
    /// each reported with the ids it names and stored as it reports.
    #[test]
    fn create_resolved_reports_each_ending() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "ada");
        let pred = intern_single(&db, "home_city");

        let first = claim(subj, pred, "berlin", TrustTier::Observed, backend());
        assert_eq!(create(&db, &first, T0), CellEnding::Admitted);
        assert_eq!(load(&db, first.id).currency, Currency::Current);

        let again = claim(
            subj,
            pred,
            "berlin",
            TrustTier::Observed,
            WriterChannel::first_party(2),
        );
        let folded = create(&db, &again, T0 + 1);
        assert_eq!(folded, CellEnding::Folded { into: first.id });
        assert_eq!(folded.stored_id(again.id), first.id);
        assert!(statement_get(&db.read_txn().unwrap(), again.id)
            .unwrap()
            .is_none());

        let correction = claim(subj, pred, "lisbon", TrustTier::Asserted, backend());
        let won = create(&db, &correction, T0 + 2);
        assert_eq!(
            won,
            CellEnding::Won {
                superseded: vec![first.id],
                chain_root: first.chain_root,
            }
        );
        assert_eq!(won.stored_id(correction.id), correction.id);
        assert_eq!(load(&db, first.id).superseded_by, Some(correction.id));
        assert_eq!(load(&db, correction.id).chain_root, first.chain_root);

        let weaker = claim(subj, pred, "porto", TrustTier::Observed, backend());
        assert_eq!(
            create(&db, &weaker, T0 + 3),
            CellEnding::Lost {
                winner: correction.id
            }
        );
        assert_eq!(load(&db, weaker.id).currency, Currency::Superseded);

        let own = claim(subj, pred, "madrid", TrustTier::Observed, own_channel(subj));
        let contested = create(&db, &own, T0 + 4);
        assert_eq!(
            contested,
            CellEnding::Contested {
                conflict_id: contest_audit_id(subj, pred, own.id, T0 + 4),
                with: vec![correction.id],
            }
        );
        assert_eq!(load(&db, own.id).currency, Currency::Contested);
        assert_eq!(load(&db, correction.id).currency, Currency::Contested);

        let joiner = claim(subj, pred, "rome", TrustTier::Observed, backend());
        assert_eq!(
            create(&db, &joiner, T0 + 5),
            CellEnding::Contested {
                conflict_id: contest_audit_id(subj, pred, own.id, T0 + 4),
                with: vec![correction.id, own.id],
            },
            "a write into an open contest joins it under the contest's own id"
        );
    }

    #[test]
    fn the_conflict_id_is_its_own_handle_and_is_uuidv7_shaped() {
        let subject = EntityId::new();
        let claim = StatementId::new();
        let b = contest_audit_id(subject, PredicateId(7), claim, T0).to_bytes();

        assert_ne!(
            b,
            claim.to_bytes(),
            "a conflict id must not be the opening claim's id wearing another name"
        );
        assert_eq!(b[6] >> 4, 0x7, "UUID version 7");
        assert_eq!(b[8] >> 6, 0b10, "RFC 4122 variant");
        let mut millis = [0u8; 8];
        millis[2..].copy_from_slice(&b[..6]);
        assert_eq!(
            u64::from_be_bytes(millis),
            T0 / 1_000_000,
            "the timestamp prefix must be the detection instant, so audit rows \
             still sort by when the disagreement was found"
        );
    }
}
