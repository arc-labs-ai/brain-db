//! The stored half of two of §6c's currency-moving operations:
//! **retroactive invalidation** and **re-tier**.
//!
//! §6c names four operations that move a claim's currency. Two of them
//! already had a brain-metadata primitive the write path and recovery share
//! — `contest_resolve` for `resolve_conflict`, `statement_tombstone` for
//! `retract`. These two did not: their mutations lived only in the ops
//! apply path, which is why a restart lost them.
//!
//! **One implementation, two callers.** §4b makes replay a *re-execution*,
//! not a state patch, and the only way a re-execution converges on the
//! state the live apply produced is for both to run the same code over the
//! same inputs. So each function here takes every input from its caller —
//! nothing is read from live rows that the WAL record does not carry — and
//! the live apply path and the recovery arm call it with the same arguments.
//!
//! Each function reports whether it changed anything. A second application
//! of the same operation is **not** an error here: the live apply turns
//! `Already*` into a conflict for its caller, while recovery treats it as
//! the record having already landed. That split is what makes replaying a
//! record twice indistinguishable from replaying it once — the reverts in
//! particular must never run a second time.

use crate::StatementWriteTransaction;
use brain_core::{StatementId, TrustTier};
use redb::{ReadableTable, WriteTransaction};

use crate::statement::crud::{
    add_to_predicate_index, cell_index_set_current, remove_from_predicate_index,
};
use crate::statement::resolve::{
    currency_to_byte, settle_contest_after_withdrawal, tier_from_byte, tier_to_byte,
};
use crate::statement::StatementOpError;
use crate::tables::scope::RowScope;
use crate::tables::statement::{OpenStatementRows, StatementMetadata, STATEMENTS_BY_SUBJECT_TABLE};

/// A claim whose interval was retroactively voided: it was never true, as
/// opposed to having stopped being true.
///
/// §7a keeps the two ends apart — "'Stopped being true' and 'was never true'
/// are different ends" — and a world-time read must **exclude** a voided
/// interval rather than report it. `brain_core::Currency` has no `Voided`
/// state and `tables::statement::statement_flags` has no bit for it, so the
/// marker is the stored state itself: `Currency::Voided`, which exists for this
/// purpose. The flag bit remains as the idempotency guard — the void must not
/// re-run its reverts — but it is no longer what carries the distinction, so a
/// world-time read does not depend on a flag to tell "was never true" from
/// "withdrawn by an operation naming it".
///
/// Bit 2, continuing `statement_flags`' bits 0 and 1.
pub const RETROACTIVELY_VOIDED: u32 = 1 << 2;

/// What a [`void_statement`] call did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoidOutcome {
    /// The void ran. `reverted_valid_to_count` is how many displaced rows
    /// got their `valid_to` back.
    Voided { reverted_valid_to_count: u32 },
    /// The row already carries [`RETROACTIVELY_VOIDED`]. Nothing was
    /// touched — in particular the reverts did not run again.
    AlreadyVoided,
}

/// What a [`retier_statement`] call did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetierOutcome {
    /// The tier moved.
    Retiered { previous_tier: TrustTier },
    /// The row already sits at the requested tier; nothing was written.
    AlreadyAtTier(TrustTier),
}

/// Retroactive invalidation: record that `id`'s interval was never valid,
/// and revert every `valid_to` it caused.
///
/// Two mutations, both required, in this order.
///
/// **The reverts first.** §7 sets a displaced row's `valid_to` from the
/// winner's `valid_from`, so voiding the winner leaves each row it displaced
/// truncated by an interval that never existed, and both ends of the cell
/// then read as not current. Each row in `displaced` therefore gets back the
/// `valid_to` the target wrote — but only when it still carries exactly
/// `caused_end_unix_nanos`, so an end that came from elsewhere is left
/// alone — has its `superseded_by` cleared, and returns to `Current`.
///
/// **Then the void.** The target's interval collapses to `[valid_from,
/// valid_from)`, which is reportable at no `world_t` at all, the
/// never-valid marker is set, and the row leaves the cell index's current
/// prefix and the predicate index. A pending contest with fewer than two
/// live contestants settles.
///
/// `displaced` and `caused_end_unix_nanos` come from the caller, never from
/// a scan here: the WAL record carries them, and the void's own first step
/// erases the `superseded_by` pointers a scan would have to read.
///
/// # Errors
///
/// [`StatementOpError::NotFound`] when `id` names no row, or names one
/// outside `scope`.
pub fn void_statement(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    id: StatementId,
    caused_end_unix_nanos: Option<u64>,
    displaced: &[[u8; 16]],
    now_unix_nanos: u64,
) -> Result<VoidOutcome, StatementOpError> {
    let target_bytes = id.to_bytes();
    let before = load_in_scope(wtxn, scope, target_bytes)?.ok_or(StatementOpError::NotFound(id))?;
    if before.flags & RETROACTIVELY_VOIDED != 0 {
        return Ok(VoidOutcome::AlreadyVoided);
    }

    let mut reverted_valid_to_count: u32 = 0;
    for member_bytes in displaced {
        if *member_bytes == target_bytes {
            continue;
        }
        let Some(mut member) = load_in_scope(wtxn, scope, *member_bytes)? else {
            continue;
        };
        // Only a row THIS claim displaced is the void's to restore.
        if member.superseded_by_bytes != Some(target_bytes) {
            continue;
        }
        if caused_end_unix_nanos.is_some() && member.valid_to_unix_nanos == caused_end_unix_nanos {
            member.valid_to_unix_nanos = None;
            reverted_valid_to_count = reverted_valid_to_count.saturating_add(1);
        }
        member.superseded_by_bytes = None;
        restore_to_current(wtxn, scope, member, now_unix_nanos)?;
    }

    // Re-read: a displaced row's restore may have touched indexes the target
    // also sits in.
    let mut target =
        load_in_scope(wtxn, scope, target_bytes)?.ok_or(StatementOpError::NotFound(id))?;
    let was_current = target.is_current();
    target.valid_to_unix_nanos = caused_end_unix_nanos;
    target.flags |= RETROACTIVELY_VOIDED;
    target.currency = currency_to_byte(brain_core::Currency::Voided);
    target.state_since_unix_nanos = now_unix_nanos;
    target.record_invalidated_at_unix_nanos = Some(now_unix_nanos);
    target.is_current = 0;
    let (kind_byte, predicate_id, confidence) =
        (target.kind, target.predicate_id, target.confidence);
    put_row(wtxn, &target)?;
    crate::space_occurrence::forget_event_fact(wtxn, id, None).map_err(|error| {
        StatementOpError::Storage(redb::StorageError::Io(std::io::Error::other(error)))
    })?;
    if was_current {
        flip_by_subject(wtxn, scope, &target, 1, 0)?;
        remove_from_predicate_index(
            wtxn,
            scope,
            predicate_id,
            kind_byte,
            confidence,
            &target_bytes,
        )?;
    }

    settle_contest_after_withdrawal(wtxn, &before, now_unix_nanos)?;

    Ok(VoidOutcome::Voided {
        reverted_valid_to_count,
    })
}

/// Move `id`'s provenance tier to `new_tier`.
///
/// §12a makes a tier immutable after write; this is the one audited path
/// that moves one, so a later write never becomes an upgrade path. The two
/// bounds on *who* may move it — `RESOLVE`, and the highest tier present in
/// the contest (§6c) — belong to the caller: they are authorisation, taken
/// before the record exists.
///
/// `now_unix_nanos` is accepted and deliberately not written: a tier is
/// provenance, not currency, so moving one does not re-stamp `state_since`
/// (**I6**) and does not change which state (**I7**) the claim is in.
///
/// # Errors
///
/// [`StatementOpError::NotFound`] when `id` names no row, or names one
/// outside `scope`. [`StatementOpError::InvalidArgument`] when the stored
/// tier byte names no tier.
pub fn retier_statement(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    id: StatementId,
    new_tier: TrustTier,
    now_unix_nanos: u64,
) -> Result<RetierOutcome, StatementOpError> {
    let _ = now_unix_nanos;
    let mut row =
        load_in_scope(wtxn, scope, id.to_bytes())?.ok_or(StatementOpError::NotFound(id))?;
    let previous_tier = tier_from_byte(row.tier).ok_or(StatementOpError::InvalidArgument(
        "the stored trust tier byte names no tier",
    ))?;
    if previous_tier == new_tier {
        return Ok(RetierOutcome::AlreadyAtTier(previous_tier));
    }
    row.tier = tier_to_byte(new_tier);
    put_row(wtxn, &row)?;
    Ok(RetierOutcome::Retiered { previous_tier })
}

// ---------------------------------------------------------------------------
// Row and index mechanics.
// ---------------------------------------------------------------------------

/// The row `id_bytes` names, when it belongs to `scope`.
///
/// A row outside the scope reads as absent — the tenant wall, and **I5**'s
/// one code for an authorisation-or-existence failure.
fn load_in_scope(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id_bytes: [u8; 16],
) -> Result<Option<StatementMetadata>, StatementOpError> {
    let t = wtxn.open_statement_rows()?;
    let row: Option<StatementMetadata> = t.get(&id_bytes)?.map(|g| g.value());
    Ok(row.filter(|r| r.scope() == scope))
}

fn put_row(
    wtxn: &StatementWriteTransaction,
    row: &StatementMetadata,
) -> Result<(), StatementOpError> {
    let mut t = wtxn.open_statement_rows_mut()?;
    t.put_graph_row(&row.statement_id_bytes, row)?;
    Ok(())
}

/// Return a row to `Current` and to the cell index's current prefix.
///
/// A tombstoned row is written back unchanged apart from the caller's field
/// edits: a retraction outranks the revert, because the claim was already
/// not current for a reason the void does not undo (**I7**).
fn restore_to_current(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    mut row: StatementMetadata,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    if row.is_tombstoned() {
        put_row(wtxn, &row)?;
        return Ok(());
    }
    let was_current = row.is_current();
    row.currency = currency_to_byte(brain_core::Currency::Current);
    row.state_since_unix_nanos = now_unix_nanos;
    row.record_invalidated_at_unix_nanos = None;
    row.is_current = 1;
    let (kind_byte, predicate_id, confidence, id_bytes) = (
        row.kind,
        row.predicate_id,
        row.confidence,
        row.statement_id_bytes,
    );
    put_row(wtxn, &row)?;
    if !was_current {
        flip_by_subject(wtxn, scope, &row, 0, 1)?;
        add_to_predicate_index(wtxn, scope, predicate_id, kind_byte, confidence, &id_bytes)?;
    }
    Ok(())
}

/// Move a row's `by_subject` index entry between the current (`1`) and
/// non-current (`0`) prefixes, and move its cell row with it.
///
/// The cell row's `is_current` bit is a pre-filter: every cell reader ranges
/// both halves and takes currency from the primary row, so a stale bit
/// cannot change an answer. It is kept truthful anyway, because a reader
/// that pays for the pre-filter must get the narrowing it paid for.
fn flip_by_subject(
    wtxn: &WriteTransaction,
    scope: RowScope,
    row: &StatementMetadata,
    from: u8,
    to: u8,
) -> Result<(), StatementOpError> {
    let key = |current: u8| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            row.subject_entity_bytes,
            row.kind,
            row.predicate_id,
            current,
            row.statement_id_bytes,
        )
    };
    {
        let mut t = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        t.remove(&key(from))?;
        t.insert(&key(to), &row.statement_id_bytes)?;
    }
    cell_index_set_current(
        wtxn,
        scope,
        row.subject_entity_bytes,
        row.predicate_id,
        to,
        &row.statement_id_bytes,
    )?;
    Ok(())
}
