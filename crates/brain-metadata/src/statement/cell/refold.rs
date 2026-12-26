//! Re-folding a cell in origin order.
//!
//! A claim that sorts before a claim already logged in its cell settles as if
//! every logged claim had arrived in origin order: the ladder is run again
//! over the log, each claim at its own derivation time, and the cell's rows,
//! folded evidence, citations and contest row are rewritten to the result. A
//! claim the fold makes evidence but that already has a row keeps it,
//! superseded by the claim it folds into, with its world-time interval open.
//!
//! A withdrawn write leaves its cells as if it had never been written: its
//! claims leave the log, the remaining claims are folded again in origin
//! order, and every row the write's claims held is retired.

use std::collections::BTreeMap;

use brain_core::derivation_order::{ClaimOrigin, OriginKey};
use brain_core::nodes::relation::ValidityInterval;
use brain_core::{
    AuditId, Currency, EntityId, EvidenceEntry, EvidenceRef, MemoryId, NoHierarchy, Predicate,
    PredicateFacts, Refinement, SessionId, Statement, StatementId, StatementKind, TombstoneReason,
};
use redb::ReadableTable;

use crate::statement::cell_log::{self, CellLogEntry, LoggedClaim};
use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, ContradictionAudit,
    STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    cell_index_bounds, statement_from_metadata, OpenStatementRows, StatementMetadata,
    STATEMENTS_BY_CELL_TABLE, STATEMENT_CHAIN_TABLE,
};
use crate::StatementWriteTransaction;

use super::super::crud::{
    add_to_predicate_index, flip_by_subject_to_current, rekey_predicate_index,
    remove_from_predicate_index, write_statement_rows,
};
use super::super::resolve::{contest_audit_id, currency_to_byte, CellEnding};
use super::super::row_write::{flip_by_subject_to_noncurrent, recompute_confidence_from_evidence};
use super::super::StatementOpError;
use super::{decide, fact_intervals_overlap, plan_succession, predicate_facts, CellVerdict};

/// The incoming claim of a re-fold.
pub struct Arriving<'a> {
    pub claim: ClaimOrigin,
    pub at_unix_nanos: u64,
    pub entered: StatementMetadata,
    pub statement: &'a Statement,
}

/// How the incoming claim ended, and the log entry it takes.
pub struct Refolded {
    pub ending: CellEnding,
    pub folded_into: Option<StatementId>,
}

/// What withdrawing one write's claims did to a cell.
#[derive(Default)]
pub struct CellWithdrawn {
    /// Each live row a withdrawn claim held, as it stood with its evidence
    /// before it was retired.
    pub retired: Vec<(StatementMetadata, Vec<EvidenceEntry>)>,
    /// Cells folded again without the write's claims; the others only lost
    /// the write's log entries.
    pub refolded: u32,
}

/// One claim of the fold.
struct Step {
    claim: ClaimOrigin,
    at: u64,
    entered: StatementMetadata,
    state: Statement,
    before_displacement: Option<ValidityInterval>,
    row: bool,
    folded_into: Option<usize>,
    ending: Option<CellEnding>,
}

#[derive(Default)]
struct Contest {
    audit: Option<AuditId>,
    members: Vec<StatementId>,
    detected_at: u64,
}

/// Re-fold the cell `(subject, predicate)` with `arriving` in origin order.
/// `None` when the cell is no longer a fold of its log, and the claim settles
/// in arrival order.
pub fn refold(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    pred: &Predicate,
    arriving: Arriving<'_>,
) -> Result<Option<Refolded>, StatementOpError> {
    let predicate = arriving.statement.predicate;
    let logged = cell_log::cell_claims(wtxn, scope, subject, predicate)?;
    let contest_key = contest_index_key(scope, subject, predicate);
    let contest_before: Option<ContradictionAudit> = {
        let t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        let found = t.get(&contest_key)?.map(|g| g.value());
        found
    };
    let rows = cell_rows(wtxn, scope, subject, predicate)?;
    if !is_fold_of_log(wtxn, scope, &logged, &rows, contest_before.as_ref())? {
        return Ok(None);
    }

    let mut steps = Vec::with_capacity(logged.len() + 1);
    for logged in &logged {
        steps.push(step_of(
            logged.claim,
            logged.entry.at_unix_nanos,
            logged.entry.entered.clone(),
        )?);
    }
    let incoming_at = steps.partition_point(|s| s.claim < arriving.claim);
    steps.insert(
        incoming_at,
        Step {
            state: arriving.statement.clone(),
            ..step_of(
                arriving.claim,
                arriving.at_unix_nanos,
                arriving.entered.clone(),
            )?
        },
    );

    let contest = fold(wtxn, scope, subject, pred, &mut steps)?;

    if contest_before.is_some() {
        wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?
            .remove(&contest_key)?;
    }
    for i in 0..steps.len() {
        write_step(wtxn, scope, &steps, i, rows.get(&steps[i].state.id))?;
    }
    if let Some(audit) = contest.audit {
        let row = ContradictionAudit {
            audit_id_bytes: audit.to_bytes(),
            subject_bytes: subject.to_bytes(),
            predicate_id: predicate.raw(),
            contradicting_statement_ids: contest.members.iter().map(|id| id.to_bytes()).collect(),
            detected_at_unix_nanos: contest.detected_at,
            resolved_at_unix_nanos: None,
            outcome: contradiction_outcome::PENDING,
        };
        wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?
            .insert(&contest_key, &row)?;
    }
    for (i, step) in steps.iter().enumerate() {
        if i == incoming_at {
            continue;
        }
        let folded_into = step.folded_into.map(|into| steps[into].state.id.to_bytes());
        let was = logged
            .iter()
            .find(|l| l.claim == step.claim)
            .and_then(|l| l.entry.folded_into_bytes);
        if was != folded_into {
            cell_log::put(
                wtxn,
                scope,
                subject,
                step.claim,
                &CellLogEntry {
                    entered: step.entered.clone(),
                    at_unix_nanos: step.at,
                    folded_into_bytes: folded_into,
                },
            )?;
        }
    }
    tracing::debug!(
        target: "brain_metadata::statement",
        claims = steps.len(),
        position = incoming_at,
        "cell re-folded in origin order",
    );
    let incoming = &steps[incoming_at];
    let ending = match &incoming.ending {
        Some(CellEnding::Contested { .. }) => CellEnding::Contested {
            conflict_id: contest.audit.ok_or(StatementOpError::DecodeFailed)?,
            with: contest
                .members
                .iter()
                .copied()
                .filter(|id| *id != incoming.state.id)
                .collect(),
        },
        Some(ending) => ending.clone(),
        None => return Err(StatementOpError::DecodeFailed),
    };
    Ok(Some(Refolded {
        ending,
        folded_into: incoming.folded_into.map(|into| steps[into].state.id),
    }))
}

/// Withdraw the claims a memory, derived from the write at an origin, logged
/// in the cell `(subject, predicate)`, after the memory's evidence was withdrawn from the
/// cell's rows. When the remaining claims' rows are a fold of the remaining
/// log, those claims are folded again in origin order and their rows,
/// evidence, chain links and contest are rewritten to the result, and every
/// live row of a withdrawn claim is retired with `reason` at `at_unix_nanos`,
/// holding only its own evidence. Otherwise the claims only leave the log.
pub fn withdraw(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    pred: &Predicate,
    (origin, memory): (OriginKey, MemoryId),
    reason: TombstoneReason,
    at_unix_nanos: u64,
) -> Result<CellWithdrawn, StatementOpError> {
    let predicate = pred.id;
    let logged = cell_log::cell_claims(wtxn, scope, subject, predicate)?;
    let is_write = |l: &LoggedClaim| l.claim.origin() == origin && l.derived_from(memory);
    if !logged.iter().any(is_write) {
        return Ok(CellWithdrawn::default());
    }
    let contest_key = contest_index_key(scope, subject, predicate);
    let contest_before: Option<ContradictionAudit> = {
        let t = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        let found = t.get(&contest_key)?.map(|g| g.value());
        found
    };
    let rows = cell_rows(wtxn, scope, subject, predicate)?;
    let withdrawn = cell_log::take_origin(wtxn, scope, subject, predicate, origin, memory)?;
    let mut remaining: Vec<LoggedClaim> = logged.into_iter().filter(|l| !is_write(l)).collect();
    let heirs = inherit_rows(&mut remaining, &withdrawn, &rows);
    for (claim, own) in &heirs {
        cell_log::remove(wtxn, scope, subject, predicate, *claim, *own)?;
    }
    // A statement id names a claim's content, so a remaining claim may enter
    // the same id as a withdrawn one; that row is the remaining claim's.
    let is_withdrawn = |id: &StatementId| {
        withdrawn.iter().any(|w| w.statement_id() == *id)
            && !remaining.iter().any(|r| r.statement_id() == *id)
    };
    let standing: BTreeMap<StatementId, StatementMetadata> = rows
        .iter()
        .filter(|(id, _)| !is_withdrawn(id))
        .map(|(id, row)| (*id, row.clone()))
        .collect();
    let contest_standing = contest_before.clone().map(|mut contest| {
        contest
            .contradicting_statement_ids
            .retain(|id| !is_withdrawn(&StatementId::from_bytes(*id)));
        contest
    });
    if !is_fold_of_log(
        wtxn,
        scope,
        &remaining,
        &standing,
        contest_standing.as_ref(),
    )? {
        return Ok(CellWithdrawn::default());
    }
    let mut steps = Vec::with_capacity(remaining.len());
    for logged in &remaining {
        steps.push(step_of(
            logged.claim,
            logged.entry.at_unix_nanos,
            logged.entry.entered.clone(),
        )?);
    }
    let contest = fold(wtxn, scope, subject, pred, &mut steps)?;
    if contest_before.is_some() {
        wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?
            .remove(&contest_key)?;
    }
    let mut out = CellWithdrawn {
        refolded: 1,
        ..CellWithdrawn::default()
    };
    for i in 0..steps.len() {
        let stored = rows.get(&steps[i].state.id);
        write_step(wtxn, scope, &steps, i, stored)?;
    }
    if let Some(audit) = contest.audit {
        let row = ContradictionAudit {
            audit_id_bytes: audit.to_bytes(),
            subject_bytes: subject.to_bytes(),
            predicate_id: predicate.raw(),
            contradicting_statement_ids: contest.members.iter().map(|id| id.to_bytes()).collect(),
            detected_at_unix_nanos: contest.detected_at,
            resolved_at_unix_nanos: None,
            outcome: contradiction_outcome::PENDING,
        };
        wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?
            .insert(&contest_key, &row)?;
    }
    for (step, logged) in steps.iter().zip(&remaining) {
        let folded_into = step.folded_into.map(|into| steps[into].state.id.to_bytes());
        if logged.entry.folded_into_bytes != folded_into
            || heirs.iter().any(|(claim, _)| *claim == step.claim)
        {
            cell_log::put(
                wtxn,
                scope,
                subject,
                step.claim,
                &CellLogEntry {
                    entered: step.entered.clone(),
                    at_unix_nanos: step.at,
                    folded_into_bytes: folded_into,
                },
            )?;
        }
    }
    for claim in &withdrawn {
        if !is_withdrawn(&claim.statement_id()) {
            continue;
        }
        let Some(row) = rows.get(&claim.statement_id()) else {
            continue;
        };
        if row.is_tombstoned() {
            continue;
        }
        out.retired.push(retire_withdrawn(
            wtxn,
            scope,
            row,
            &claim.entry.entered,
            reason,
            at_unix_nanos,
        )?);
    }
    tracing::debug!(
        target: "brain_metadata::statement",
        claims = steps.len(),
        withdrawn = withdrawn.len(),
        "cell re-folded without a withdrawn write",
    );
    Ok(out)
}

/// Hand each live row a withdrawn claim held to its heir: the earliest
/// remaining claim folded into it that has no row of its own. The heir enters
/// under the row's id, so the row, and every reference to it, carries on as
/// the heir's. Returns each heir and its own id.
fn inherit_rows(
    remaining: &mut [LoggedClaim],
    withdrawn: &[LoggedClaim],
    rows: &BTreeMap<StatementId, StatementMetadata>,
) -> Vec<(ClaimOrigin, StatementId)> {
    let mut heirs = Vec::new();
    for claim in withdrawn {
        let held = claim.statement_id();
        if rows.get(&held).is_none_or(StatementMetadata::is_tombstoned)
            || remaining.iter().any(|r| r.statement_id() == held)
        {
            continue;
        }
        let Some(heir) = remaining.iter_mut().find(|r| {
            r.entry.folded_into_bytes == Some(held.to_bytes())
                && !rows.contains_key(&r.statement_id())
        }) else {
            continue;
        };
        let own = heir.entry.entered.statement_id_bytes;
        heir.entry.entered.statement_id_bytes = held.to_bytes();
        if heir.entry.entered.chain_root_bytes == own {
            heir.entry.entered.chain_root_bytes = held.to_bytes();
        }
        heir.entry.folded_into_bytes = None;
        heirs.push((heir.claim, StatementId::from_bytes(own)));
    }
    heirs
}

/// Retire the live row of a withdrawn claim: it keeps only its own evidence,
/// leaves the indexes a current claim is listed in and is tombstoned. Returns
/// the row and its evidence as they stood before.
fn retire_withdrawn(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    row: &StatementMetadata,
    entered: &StatementMetadata,
    reason: TombstoneReason,
    at_unix_nanos: u64,
) -> Result<(StatementMetadata, Vec<EvidenceEntry>), StatementOpError> {
    let reference = statement_from_metadata(row)
        .ok_or(StatementOpError::DecodeFailed)?
        .evidence;
    let had = super::super::evidence::read_evidence_entries_w(wtxn, scope, &reference)?;
    let own = own_entries(entered)?;
    let mut m = row.clone();
    let mut restored =
        super::restore_evidence(wtxn, &mut m, own.clone(), &reference, at_unix_nanos)?;
    restored.confidence = m.confidence;
    wtxn.open_statement_rows_mut()?
        .put_graph_row(&m.statement_id_bytes, &m)?;
    for entry in &had {
        if !own.iter().any(|e| e.memory_id == entry.memory_id) {
            wtxn.set_statement_evidence(&m, entry.memory_id.to_be_bytes(), false)?;
        }
    }
    super::super::tombstone::statement_tombstone(
        wtxn,
        StatementId::from_bytes(m.statement_id_bytes),
        reason,
        at_unix_nanos,
    )?;
    Ok((row.clone(), had))
}

/// Run the fold over `steps` in origin order with each claim kind's facts
/// and the scope's declared hierarchy, and return its contest.
fn fold(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    pred: &Predicate,
    steps: &mut [Step],
) -> Result<Contest, StatementOpError> {
    let mut kinds: BTreeMap<u8, PredicateFacts> = BTreeMap::new();
    for step in steps.iter() {
        if let std::collections::btree_map::Entry::Vacant(slot) = kinds.entry(step.entered.kind) {
            let single = crate::schema::kind::kind_supersedes_w(
                wtxn,
                StatementKind::from_u8(step.entered.kind),
            )?;
            slot.insert(predicate_facts(single, pred));
        }
    }
    Ok(
        match crate::schema::hierarchy::DeclaredHierarchyW::open(wtxn, scope) {
            Ok(h) => run(steps, &kinds, &h, subject),
            Err(_) => run(steps, &kinds, &NoHierarchy, subject),
        },
    )
}

fn step_of(
    claim: ClaimOrigin,
    at: u64,
    entered: StatementMetadata,
) -> Result<Step, StatementOpError> {
    let state = statement_from_metadata(&entered).ok_or(StatementOpError::DecodeFailed)?;
    Ok(Step {
        claim,
        at,
        entered,
        state,
        before_displacement: None,
        row: false,
        folded_into: None,
        ending: None,
    })
}

/// Every row in the cell, by statement id.
fn cell_rows(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: brain_core::PredicateId,
) -> Result<BTreeMap<StatementId, StatementMetadata>, StatementOpError> {
    let (lo, hi) = cell_index_bounds(scope, subject.to_bytes(), predicate.raw());
    let mut ids: Vec<[u8; 16]> = Vec::new();
    {
        let by_cell = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
        for entry in by_cell.range(lo..=hi)? {
            ids.push(entry?.1.value());
        }
    }
    let st = wtxn.open_statement_rows()?;
    let mut out = BTreeMap::new();
    for id in ids {
        if let Some(m) = st.get(&id)?.map(|g| g.value()) {
            out.insert(StatementId::from_bytes(id), m);
        }
    }
    Ok(out)
}

/// Whether the cell's rows, evidence and contest are exactly what its logged
/// claims folded to: every live row logged, every logged row present and
/// live, any contest pending over logged claims only, and every row's
/// evidence its own entries and those of the claims folded into it. A
/// retired row no logged claim holds (a withdrawn write's) takes no part.
fn is_fold_of_log(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    logged: &[LoggedClaim],
    rows: &BTreeMap<StatementId, StatementMetadata>,
    contest: Option<&ContradictionAudit>,
) -> Result<bool, StatementOpError> {
    let is_logged = |id: StatementId| logged.iter().any(|l| l.statement_id() == id);
    if let Some(contest) = contest {
        if contest.outcome != contradiction_outcome::PENDING
            || !contest
                .contradicting_statement_ids
                .iter()
                .all(|id| is_logged(StatementId::from_bytes(*id)))
        {
            return Ok(false);
        }
    }
    for (id, row) in rows {
        if row.scope() != scope {
            return Ok(false);
        }
        match (is_logged(*id), row.is_tombstoned()) {
            (true, false) | (false, true) => {}
            (true, true) | (false, false) => return Ok(false),
        }
    }
    for claim in logged {
        let id = claim.statement_id();
        let Some(row) = rows.get(&id) else {
            if claim.folded_into().is_none() {
                return Ok(false);
            }
            continue;
        };
        let reference = statement_from_metadata(row)
            .ok_or(StatementOpError::DecodeFailed)?
            .evidence;
        let mut have: Vec<_> =
            super::super::evidence::read_evidence_entries_w(wtxn, scope, &reference)?
                .iter()
                .map(EvidenceEntry::key)
                .collect();
        let mut want: Vec<_> = own_entries(&claim.entry.entered)?
            .iter()
            .chain(
                logged
                    .iter()
                    .filter(|l| l.folded_into() == Some(id))
                    .map(|l| own_entries(&l.entry.entered))
                    .collect::<Result<Vec<_>, _>>()?
                    .iter()
                    .flatten(),
            )
            .map(EvidenceEntry::key)
            .collect();
        have.sort_unstable();
        have.dedup();
        want.sort_unstable();
        want.dedup();
        if have != want {
            return Ok(false);
        }
    }
    Ok(true)
}

fn own_entries(entered: &StatementMetadata) -> Result<Vec<EvidenceEntry>, StatementOpError> {
    match statement_from_metadata(entered)
        .ok_or(StatementOpError::DecodeFailed)?
        .evidence
    {
        EvidenceRef::Inline(entries) => Ok(entries.to_vec()),
        EvidenceRef::Overflow(_) => Err(StatementOpError::DecodeFailed),
    }
}

// ---------------------------------------------------------------------------
// The fold, in memory, with the write path's own verdicts.
// ---------------------------------------------------------------------------

fn run<H: Refinement>(
    steps: &mut [Step],
    kinds: &BTreeMap<u8, PredicateFacts>,
    hierarchy: &H,
    subject: EntityId,
) -> Contest {
    let mut contest = Contest::default();
    for k in 0..steps.len() {
        let facts = kinds[&steps[k].entered.kind];
        let ending = settle(steps, k, &facts, hierarchy, subject, &mut contest);
        steps[k].ending = Some(ending);
    }
    contest
}

/// Settle claim `k` against claims `..k`, as the write path settles an
/// incoming claim against the rows on record.
fn settle<H: Refinement>(
    steps: &mut [Step],
    k: usize,
    facts: &PredicateFacts,
    hierarchy: &H,
    subject: EntityId,
    contest: &mut Contest,
) -> CellEnding {
    let now = steps[k].at;
    if facts.single_valued() && contest.audit.is_some() {
        return contesting(steps, k, Vec::new(), now, subject, contest);
    }
    let incoming = steps[k].state.clone();
    let mut cell: Vec<Statement> = steps[..k]
        .iter()
        .filter(|s| {
            s.row
                && s.state.currency == Currency::Current
                && s.state.kind == incoming.kind
                && s.state.id != incoming.id
                && fact_intervals_overlap(&s.state, &incoming)
        })
        .map(|s| s.state.clone())
        .collect();
    cell.sort_by_key(|s| s.id.to_bytes());
    let succession = plan_succession(&incoming, &cell, facts, hierarchy, now);
    let mut incoming = incoming;
    if let Some(end) = succession.own_end {
        if incoming.valid_to_unix_nanos.is_none_or(|to| to > end) {
            incoming.valid_to_unix_nanos = Some(end);
        }
    }
    let verdict = decide(&incoming, &cell, facts, hierarchy, now);
    let index_of = |steps: &[Step], id: StatementId| steps.iter().position(|s| s.state.id == id);
    if matches!(verdict, CellVerdict::Admit | CellVerdict::Win { .. }) {
        let start = incoming
            .valid_from_unix_nanos
            .unwrap_or(incoming.extracted_at_unix_nanos);
        for id in &succession.closes {
            if let Some(j) = index_of(steps, *id) {
                let state = &mut steps[j].state;
                if state.valid_to_unix_nanos.is_none_or(|to| to > start) {
                    state.valid_to_unix_nanos = Some(start);
                }
            }
        }
    }
    match verdict {
        CellVerdict::Admit => {
            admit(&mut steps[k], incoming, now);
            if succession.closes.is_empty() {
                CellEnding::Admitted
            } else {
                CellEnding::Scheduled {
                    succeeds: succession.closes,
                }
            }
        }
        CellVerdict::Win { superseded, .. } => {
            let closed_at = incoming
                .valid_from_unix_nanos
                .unwrap_or(incoming.extracted_at_unix_nanos);
            let mut row = incoming;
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
                if let Some(j) = index_of(steps, *id) {
                    retire(
                        &mut steps[j],
                        Currency::Superseded,
                        Some(row.id),
                        Some(closed_at),
                        now,
                    );
                }
            }
            let chain_root = row.chain_root;
            admit(&mut steps[k], row, now);
            CellEnding::Won {
                superseded,
                chain_root,
            }
        }
        CellVerdict::Lose { winner, .. } => {
            let mut row = incoming;
            row.superseded_by = Some(winner);
            row.currency = Currency::Superseded;
            row.state_since_unix_nanos = now;
            row.record_invalidated_at_unix_nanos = Some(now);
            steps[k].state = row;
            steps[k].row = true;
            CellEnding::Lost { winner }
        }
        CellVerdict::Fold { into, .. } => {
            steps[k].state = incoming;
            steps[k].folded_into = index_of(steps, into);
            CellEnding::Folded { into }
        }
        CellVerdict::Contest { with, .. } => {
            for id in &with {
                if let Some(j) = index_of(steps, *id) {
                    retire(&mut steps[j], Currency::Contested, None, None, now);
                }
            }
            steps[k].state = incoming;
            contesting(steps, k, with, now, subject, contest)
        }
    }
}

fn admit(step: &mut Step, mut row: Statement, now: u64) {
    row.currency = Currency::Current;
    row.state_since_unix_nanos = now;
    step.state = row;
    step.row = true;
}

fn retire(
    step: &mut Step,
    currency: Currency,
    superseded_by: Option<StatementId>,
    valid_to: Option<u64>,
    now: u64,
) {
    let state = &mut step.state;
    state.currency = currency;
    state.state_since_unix_nanos = now;
    state.record_invalidated_at_unix_nanos = Some(now);
    if let Some(by) = superseded_by {
        state.superseded_by = Some(by);
    }
    if let Some(end) = valid_to.map(|end| end.max(state.valid_from_unix_nanos.unwrap_or_default()))
    {
        if state.valid_to_unix_nanos.is_none_or(|to| to > end) && state.kind != StatementKind::Event
        {
            step.before_displacement = Some(ValidityInterval::stored(
                state.valid_from_unix_nanos,
                state.valid_to_unix_nanos,
            ));
            state.valid_to_unix_nanos = Some(end);
        }
    }
}

fn contesting(
    steps: &mut [Step],
    k: usize,
    mut with: Vec<StatementId>,
    now: u64,
    subject: EntityId,
    contest: &mut Contest,
) -> CellEnding {
    let step = &mut steps[k];
    step.state.currency = Currency::Contested;
    step.state.state_since_unix_nanos = now;
    step.row = true;
    let id = step.state.id;
    let predicate = step.state.predicate;
    with.push(id);
    let audit = *contest
        .audit
        .get_or_insert_with(|| contest_audit_id(subject, predicate, id, now));
    for member in with {
        if !contest.members.contains(&member) {
            contest.members.push(member);
        }
    }
    contest.detected_at = now;
    CellEnding::Contested {
        conflict_id: audit,
        with: contest
            .members
            .iter()
            .copied()
            .filter(|m| *m != id)
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Writing the fold.
// ---------------------------------------------------------------------------

/// Bring claim `i`'s row to where the fold left it: its state, its evidence
/// and citations with those of every claim folded into it, and its indexes.
fn write_step(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    steps: &[Step],
    i: usize,
    stored: Option<&StatementMetadata>,
) -> Result<(), StatementOpError> {
    let step = &steps[i];
    let mut state = step.state.clone();
    let folds: Vec<&Step> = if step.row {
        steps.iter().filter(|s| s.folded_into == Some(i)).collect()
    } else {
        let Some(into) = step.folded_into else {
            return Ok(());
        };
        if stored.is_none() {
            return Ok(());
        }
        // A claim the fold makes evidence keeps the row it already has,
        // superseded by the claim it restates.
        state.currency = Currency::Superseded;
        state.superseded_by = Some(steps[into].state.id);
        state.state_since_unix_nanos = step.at;
        state.record_invalidated_at_unix_nanos = Some(step.at);
        Vec::new()
    };

    let before = match stored {
        Some(row) => row.clone(),
        None => {
            let mut fresh = state.clone();
            fresh.evidence = statement_from_metadata(&step.entered)
                .ok_or(StatementOpError::DecodeFailed)?
                .evidence;
            fresh.confidence = step.entered.confidence;
            write_statement_rows(
                wtxn,
                scope,
                SessionId::from(step.entered.session_id),
                &fresh,
            )?;
            let found = wtxn
                .open_statement_rows()?
                .get(&state.id.to_bytes())?
                .map(|g| g.value());
            found.ok_or(StatementOpError::NotFound(state.id))?
        }
    };

    let mut entries = own_entries(&step.entered)?;
    let mut pack_at = None;
    for fold in &folds {
        let mut added = false;
        for entry in own_entries(&fold.entered)? {
            if !entries.iter().any(|e| e.key() == entry.key()) {
                entries.push(entry);
                added = true;
            }
        }
        if added {
            pack_at = Some(fold.at);
        }
    }

    let mut m = before.clone();
    m.currency = currency_to_byte(state.currency);
    m.is_current = u8::from(state.currency == Currency::Current);
    m.superseded_by_bytes = state.superseded_by.map(|id| id.to_bytes());
    m.supersedes_bytes = state.supersedes.map(|id| id.to_bytes());
    m.chain_root_bytes = state.chain_root.to_bytes();
    m.version = state.version;
    m.valid_to_unix_nanos = state.valid_to_unix_nanos;
    if let Some(before) = step.before_displacement {
        m.record_displaced_end(before.to());
    } else {
        m.clear_displaced_end();
    }
    m.state_since_unix_nanos = state.state_since_unix_nanos;
    m.record_invalidated_at_unix_nanos = state.record_invalidated_at_unix_nanos;

    let prior_reference = statement_from_metadata(&before)
        .ok_or(StatementOpError::DecodeFailed)?
        .evidence;
    let had = super::super::evidence::read_evidence_entries_w(wtxn, scope, &prior_reference)?;
    let mut restored = super::restore_evidence(
        wtxn,
        &mut m,
        entries.clone(),
        &prior_reference,
        pack_at.unwrap_or(step.at),
    )?;
    m.confidence = match pack_at {
        Some(at) => {
            recompute_confidence_from_evidence(wtxn, scope, &mut restored, at)?;
            restored.confidence
        }
        None => step.entered.confidence,
    };
    let sources: Vec<&StatementMetadata> = std::iter::once(&step.entered)
        .chain(folds.iter().map(|f| &f.entered))
        .collect();
    m.set_citations_from(&sources);

    if (before.chain_root_bytes, before.version) != (m.chain_root_bytes, m.version) {
        let mut chain = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
        let old = (
            scope.namespace_id,
            scope.space_id_bytes,
            before.chain_root_bytes,
            before.version,
        );
        let names_this = chain
            .get(&old)?
            .is_some_and(|id| id.value() == m.statement_id_bytes);
        if names_this {
            chain.remove(&old)?;
        }
        chain.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                m.chain_root_bytes,
                m.version,
            ),
            &m.statement_id_bytes,
        )?;
    }
    let (was_current, is_current) = (before.is_current(), m.is_current());
    if was_current && !is_current {
        flip_by_subject_to_noncurrent(
            wtxn,
            scope,
            m.subject_entity_bytes,
            m.kind,
            m.predicate_id,
            &m.statement_id_bytes,
        )?;
        remove_from_predicate_index(
            wtxn,
            scope,
            m.predicate_id,
            m.kind,
            before.confidence,
            &m.statement_id_bytes,
        )?;
    } else if !was_current && is_current {
        flip_by_subject_to_current(
            wtxn,
            scope,
            m.subject_entity_bytes,
            m.kind,
            m.predicate_id,
            &m.statement_id_bytes,
        )?;
        add_to_predicate_index(
            wtxn,
            scope,
            m.predicate_id,
            m.kind,
            m.confidence,
            &m.statement_id_bytes,
        )?;
    } else if is_current && before.confidence.to_bits() != m.confidence.to_bits() {
        rekey_predicate_index(
            wtxn,
            scope,
            m.predicate_id,
            m.kind,
            before.confidence,
            m.confidence,
            &m.statement_id_bytes,
        )?;
    }
    wtxn.open_statement_rows_mut()?
        .put_graph_row(&m.statement_id_bytes, &m)?;
    for entry in &had {
        if !entries.iter().any(|e| e.memory_id == entry.memory_id) {
            wtxn.set_statement_evidence(&m, entry.memory_id.to_be_bytes(), false)?;
        }
    }
    for entry in &entries {
        wtxn.set_statement_evidence(&m, entry.memory_id.to_be_bytes(), true)?;
    }
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod tests;
