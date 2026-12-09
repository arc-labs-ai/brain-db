//! The one gate every operation that moves a claim's currency passes
//! through: `resolve_conflict`, `retract`, retroactive invalidation and
//! `re-tier`.
//!
//! Two conditions, stated once. The identity holds `RESOLVE` — enforced by
//! `dispatch::enforce_permission` with every other capability bit — and its
//! own trust tier is at least **the highest tier present in the contest**.
//!
//! The maximum over the contest is what binds, not the survivor's tier and
//! not the loser's. Requiring the survivor's lets an `ENCODE` key resolve in
//! favour of its own `Observed` claim and defeat a `Curated` one; requiring
//! the loser's is vacuous. Taking the maximum means defeating a `Curated`
//! claim needs `Curated`, whichever side of the contest that claim is on.
//!
//! The contest a claim belongs to is read from storage, never from the
//! request: the open conflict row over the claim's cell, plus the claim
//! itself, plus every claim it displaced. A contest row stores only statement
//! ids, so the tiers are loaded from the rows.

use brain_core::{StatementId, TrustTier};
use brain_metadata::statement::resolve::tier_from_byte;
use brain_metadata::tables::contradiction::{
    contradiction_outcome, ContradictionAudit, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use brain_metadata::tables::statement::{
    cell_index_bounds, StatementMetadata, STATEMENTS_BY_CELL_TABLE, STATEMENTS_TABLE,
};
use brain_metadata::RowScope;
use brain_planner::resolution::CELL_ROW_CAP;
use redb::{ReadTransaction, ReadableTable};

use crate::context::OpsContext;
use crate::error::OpError;

/// The claims one currency-moving operation on `target` affects, and their
/// tiers.
///
/// Three sources, unioned: the target itself, every claim in the open
/// conflict row over the target's `(subject, predicate)` cell, and every
/// claim in that cell the target displaced. The third is what makes a void's
/// gate bind: voiding a winner reverts the `valid_to` it wrote onto the rows
/// it beat, so those rows are part of what the operation moves.
///
/// The gate is the maximum over the tiers. The displaced claims are also
/// named, because they are exactly the rows a void of the target restores.
///
/// Rows outside the caller's `(namespace, space)` are not in the contest, and
/// a target outside it reads as absent. A cell holding more than
/// [`CELL_ROW_CAP`] claims is refused, never read in part.
pub struct Contest {
    /// Every tier present, the target's included. Never empty.
    tiers: Vec<TrustTier>,
    /// The claims of the target's cell whose `superseded_by` is the target.
    displaced: Vec<StatementId>,
}

impl Contest {
    /// The highest tier present. This is what the gate is taken against.
    #[must_use]
    pub fn highest_tier(&self) -> TrustTier {
        self.tiers
            .iter()
            .copied()
            .max()
            .unwrap_or(TrustTier::Curated)
    }

    /// The claims of the target's cell the target displaced, in cell order.
    #[must_use]
    pub fn displaced(&self) -> &[StatementId] {
        &self.displaced
    }
}

/// Load the contest over `target`'s cell from the caller's tenant store.
///
/// `Err(NotFound)` when the target does not exist or belongs to another
/// tenant — a caller never learns which (**I5**).
pub fn load_contest(ctx: &OpsContext, target: StatementId) -> Result<Contest, OpError> {
    let store = ctx
        .executor
        .tenant_store()
        .map_err(|e| OpError::Internal(format!("tenant store: {e}")))?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read txn: {e}")))?;
    let scope = RowScope::from_bytes(
        ctx.executor.caller_namespace.raw(),
        <[u8; 16]>::from(ctx.executor.caller_space),
    );
    contest_in(&rtxn, scope, target)
}

/// Load the contest over `target`'s cell as `rtxn` sees it, inside `scope`.
/// A space's write lane reads it from the snapshot it stages an edit on.
///
/// `Err(NotFound)` when the target does not exist or belongs to another
/// scope — a caller never learns which (**I5**). `Err(QuotaExceeded)` when
/// the target's cell holds more than [`CELL_ROW_CAP`] claims.
pub fn contest_in(
    rtxn: &ReadTransaction,
    scope: RowScope,
    target: StatementId,
) -> Result<Contest, OpError> {
    let absent = || OpError::NotFound {
        what: "statement",
        detail: format!("{target:?}"),
    };
    let RowScope {
        namespace_id,
        space_id_bytes,
    } = scope;

    let row = {
        let t = rtxn
            .open_table(STATEMENTS_TABLE)
            .map_err(|e| OpError::Internal(format!("statements table: {e}")))?;
        let found: Option<StatementMetadata> = t
            .get(&target.to_bytes())
            .map_err(|e| OpError::Internal(format!("statement read: {e}")))?
            .map(|g| g.value());
        found.ok_or_else(absent)?
    };
    if row.namespace_id != namespace_id || row.space_id_bytes != space_id_bytes {
        return Err(absent());
    }
    let target_tier = tier_from_byte(row.tier).ok_or_else(|| {
        OpError::PermanentFault(format!(
            "statement {target:?} carries an unnameable trust tier byte {}",
            row.tier
        ))
    })?;

    let mut tiers = vec![target_tier];
    let mut displaced = Vec::new();

    // The claims the open conflict row names, and the claims the target
    // displaced. Both are read out of the target's own cell.
    let contesting: Vec<[u8; 16]> = {
        let t = rtxn
            .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
            .map_err(|e| OpError::Internal(format!("contest table: {e}")))?;
        // The contest row is scoped: the same cell can be contested in two
        // spaces at once and the two disagreements are different rows.
        let found: Option<ContradictionAudit> = t
            .get(&brain_metadata::tables::contradiction::contest_index_key(
                scope,
                brain_core::EntityId::from(row.subject_entity_bytes),
                brain_core::PredicateId::from(row.predicate_id),
            ))
            .map_err(|e| OpError::Internal(format!("contest read: {e}")))?
            .map(|g| g.value());
        match found {
            Some(c) if c.outcome == contradiction_outcome::PENDING => c.contradicting_statement_ids,
            _ => Vec::new(),
        }
    };

    let cell = cell_members(rtxn, namespace_id, space_id_bytes, &row)?;
    let statements = rtxn
        .open_table(STATEMENTS_TABLE)
        .map_err(|e| OpError::Internal(format!("statements table: {e}")))?;

    let target_bytes = target.to_bytes();
    for id in cell.into_iter().chain(contesting.iter().copied()) {
        if id == target_bytes {
            continue;
        }
        let Some(m): Option<StatementMetadata> = statements
            .get(&id)
            .map_err(|e| OpError::Internal(format!("statement read: {e}")))?
            .map(|g| g.value())
        else {
            continue;
        };
        if m.namespace_id != namespace_id || m.space_id_bytes != space_id_bytes {
            continue;
        }
        let member_is_displaced = m.superseded_by_bytes == Some(target_bytes);
        let member_is_contesting = contesting_ids_contains(&contesting, &id);
        if !member_is_displaced && !member_is_contesting {
            continue;
        }
        let tier = tier_from_byte(m.tier).ok_or_else(|| {
            OpError::PermanentFault(format!(
                "statement {id:?} carries an unnameable trust tier byte {}",
                m.tier
            ))
        })?;
        tiers.push(tier);
        let member = StatementId::from_bytes(id);
        if member_is_displaced && !displaced.contains(&member) {
            displaced.push(member);
        }
    }

    Ok(Contest { tiers, displaced })
}

fn contesting_ids_contains(contesting: &[[u8; 16]], id: &[u8; 16]) -> bool {
    contesting.iter().any(|c| c == id)
}

/// Every statement id in the target's cell, current and displaced, inside the
/// caller's scope.
///
/// A cell is one **`(subject, predicate)`** — kind is not part of it. §6c and
/// `contest_record` key a contest on that pair, so scoping the membership any
/// narrower makes the gate read a different set from the one the contest row
/// holds: two kinds on one predicate would open two independent contests that
/// the contest table then unions into one row, and the tier the gate demands
/// would be the maximum over half the contest. Kind is a row filter, never an
/// addressable column — `StatementKind::Custom(u8)` is open-ended.
///
/// Both `is_current` halves are ranged: a displaced claim is still a member of
/// the contest its displacement opened, and the bit is only a pre-filter.
///
/// A cell over [`CELL_ROW_CAP`] claims is refused as `QuotaExceeded`: a gate
/// taken over part of a cell could miss its highest tier.
fn cell_members(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    row: &StatementMetadata,
) -> Result<Vec<[u8; 16]>, OpError> {
    let scope = RowScope::from_bytes(namespace_id, space_id_bytes);
    let (lo, hi) = cell_index_bounds(scope, row.subject_entity_bytes, row.predicate_id);
    let t = rtxn
        .open_table(STATEMENTS_BY_CELL_TABLE)
        .map_err(|e| OpError::Internal(format!("cell table: {e}")))?;
    let mut out = Vec::new();
    for entry in t
        .range(lo..=hi)
        .map_err(|e| OpError::Internal(format!("cell range: {e}")))?
    {
        let (_, v) = entry.map_err(|e| OpError::Internal(format!("cell scan: {e}")))?;
        if out.len() == CELL_ROW_CAP {
            return Err(OpError::QuotaExceeded(format!(
                "the cell holds more than {CELL_ROW_CAP} claims; a currency move reads at most \
                 {CELL_ROW_CAP}"
            )));
        }
        out.push(v.value());
    }
    Ok(out)
}

/// Refuse unless the caller may move this contest's currency.
///
/// `RESOLVE` is checked here as well as at dispatch: this is the only place
/// that knows the contest, so a future call site that reaches a handler
/// directly still cannot skip the whole gate.
pub fn require_currency_move(
    ctx: &OpsContext,
    op: &'static str,
    permissions: u32,
    contest: &Contest,
) -> Result<(), OpError> {
    require_currency_move_as(ctx.caller_trust_tier, op, permissions, contest)
}

/// [`require_currency_move`] for an acting identity of tier `actor`.
pub fn require_currency_move_as(
    actor: TrustTier,
    op: &'static str,
    permissions: u32,
    contest: &Contest,
) -> Result<(), OpError> {
    let highest = contest.highest_tier();
    if brain_metadata::api_keys::bits::may_move_currency(permissions, actor, highest) {
        return Ok(());
    }
    if permissions & brain_metadata::api_keys::bits::RESOLVE == 0 {
        return Err(OpError::Unauthorized(format!(
            "API key lacks permission: {op} requires RESOLVE"
        )));
    }
    Err(below_contest(op, actor, highest))
}

/// The tier half of the gate alone: the acting identity's tier is at least
/// the highest tier present in the contest. A space SUPERSEDE needs this and
/// not `RESOLVE`, because it replaces a claim rather than withdrawing one.
pub fn require_tier_over(
    actor: TrustTier,
    op: &'static str,
    contest: &Contest,
) -> Result<(), OpError> {
    let highest = contest.highest_tier();
    if actor >= highest {
        return Ok(());
    }
    Err(below_contest(op, actor, highest))
}

fn below_contest(op: &str, actor: TrustTier, highest: TrustTier) -> OpError {
    OpError::Unauthorized(format!(
        "{op}: the acting identity's trust tier ({actor:?}) is below the highest tier \
         present in the contest ({highest:?})"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::api_keys::bits;

    fn contest(tiers: &[TrustTier]) -> Contest {
        Contest {
            tiers: tiers.to_vec(),
            displaced: Vec::new(),
        }
    }

    /// The gate is taken against the maximum, so which side of the contest
    /// the high-tier claim sits on makes no difference.
    #[test]
    fn the_gate_is_the_maximum_over_the_contest_not_either_single_claim() {
        let survivor_high = contest(&[TrustTier::Curated, TrustTier::Observed]);
        let loser_high = contest(&[TrustTier::Observed, TrustTier::Curated]);
        for c in [&survivor_high, &loser_high] {
            assert_eq!(c.highest_tier(), TrustTier::Curated);
            assert!(
                !bits::may_move_currency(bits::RESOLVE, TrustTier::Asserted, c.highest_tier()),
                "an Asserted identity must not defeat a Curated claim on either side"
            );
            assert!(bits::may_move_currency(
                bits::RESOLVE,
                TrustTier::Curated,
                c.highest_tier()
            ));
        }
    }

    /// An empty tier list cannot arise from `load_contest` (the target's own
    /// tier is always present), and if it ever did the gate refuses rather
    /// than admitting anyone.
    #[test]
    fn an_empty_contest_fails_closed_at_the_top_tier() {
        let empty = Contest {
            tiers: Vec::new(),
            displaced: Vec::new(),
        };
        assert_eq!(empty.highest_tier(), TrustTier::Curated);
    }

    /// `RESOLVE` is necessary and never sufficient.
    #[test]
    fn resolve_is_necessary_and_never_sufficient() {
        let c = contest(&[TrustTier::Curated]);
        assert!(!bits::may_move_currency(
            bits::ALL & !bits::RESOLVE,
            TrustTier::Curated,
            c.highest_tier()
        ));
        assert!(!bits::may_move_currency(
            bits::RESOLVE,
            TrustTier::Observed,
            c.highest_tier()
        ));
        assert!(bits::may_move_currency(
            bits::RESOLVE,
            TrustTier::Curated,
            c.highest_tier()
        ));
    }

    /// The tier half alone admits an identity at or above the contest's
    /// highest tier, and needs no capability bit.
    #[test]
    fn the_tier_gate_alone_needs_the_highest_tier_and_no_resolve() {
        let c = contest(&[TrustTier::Observed, TrustTier::Asserted]);
        assert!(require_tier_over(TrustTier::Asserted, "STATEMENT_SUPERSEDE", &c).is_ok());
        assert!(matches!(
            require_tier_over(TrustTier::Observed, "STATEMENT_SUPERSEDE", &c),
            Err(OpError::Unauthorized(_))
        ));
        assert!(matches!(
            require_currency_move_as(TrustTier::Asserted, "STATEMENT_VOID", bits::ENCODE, &c),
            Err(OpError::Unauthorized(reason)) if reason.contains("RESOLVE")
        ));
        assert!(
            require_currency_move_as(TrustTier::Asserted, "STATEMENT_VOID", bits::RESOLVE, &c)
                .is_ok()
        );
    }
}
