//! §8c's per-shard residency manager: what it charges, what it refuses, and
//! the transaction rule it keeps. The namespace's allowance, charges, and
//! Active-space rows are read and changed in one transaction against the
//! namespace's own metadata store. There is no activating state: a space is
//! Inactive until the complete activation commits, then it is Active.

pub mod cost;
pub mod gate;
pub mod policy;

use brain_metadata::legal_hold::{LegalHoldRow, LEGAL_HOLDS_TABLE};
use brain_metadata::tables::residency::{
    budget_get, budget_get_in_write, budget_provision, budget_write, residency_get_in_write,
    residency_view_in_write, residency_write, ResidencyError, ResidencyRow,
};
use brain_metadata::tables::space::{space_range_bounds, SpaceActivity, SPACES_TABLE};
use redb::{ReadableTable, TableError};

/// Errors returned by residency-manager operations.
#[derive(Debug, thiserror::Error)]
pub enum ResidencyManagerError {
    #[error("resident budget: {0}")]
    Budget(#[from] ResidencyError),
    #[error("space state: {0}")]
    SpaceState(#[from] brain_metadata::SpaceOpError),
    #[error("redb transaction error: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("redb commit error: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("legal hold table unreadable: {0}")]
    LegalHold(String),
    /// Refuses an operation naming a space with no registry row.
    #[error("unknown space: namespace {namespace_id}, space {space_id:x?}")]
    UnknownSpace {
        namespace_id: u32,
        space_id: [u8; 16],
    },
    /// Refuses an activation whose charge exceeds current byte headroom.
    #[error("namespace {namespace_id}: activation of {bytes} bytes exceeds {headroom} bytes of headroom")]
    BudgetExceeded {
        namespace_id: u32,
        bytes: u64,
        headroom: u64,
    },
    /// Refuses an eviction the policy does not permit now.
    #[error("eviction refused for space {space_id:x?}: {why}")]
    EvictionRefused { space_id: [u8; 16], why: String },
}

/// What reconciliation found and corrected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reconciliation {
    pub namespace_id: u32,
    pub charged_bytes_before: u64,
    pub charged_bytes_after: u64,
    pub charged_spaces_before: u32,
    pub charged_spaces_after: u32,
    pub active_but_uncharged: Vec<[u8; 16]>,
    pub charged_but_inactive: Vec<[u8; 16]>,
}

impl Reconciliation {
    /// Returns whether budget charges moved.
    #[must_use]
    pub fn drifted(&self) -> bool {
        self.charged_bytes_before != self.charged_bytes_after
            || self.charged_spaces_before != self.charged_spaces_after
    }
}

/// Reconciles one namespace in the `MetadataDb` holding its rows.
///
/// Active rows without accounting remain uncharged because this operation does
/// not know their vector counts; only activation can establish that charge.
///
/// # Errors
/// Returns a manager error when the namespace budget, tables, or transaction fails.
pub fn reconcile(
    db: &brain_metadata::MetadataDb,
    namespace_id: u32,
) -> Result<Reconciliation, ResidencyManagerError> {
    let wtxn = db.write_txn()?;
    let mut budget = budget_get_in_write(&wtxn, namespace_id)?.require(namespace_id)?;
    let before = budget;
    let mut rows = Vec::new();
    let (start, end) = space_range_bounds(namespace_id);
    {
        let table = wtxn.open_table(SPACES_TABLE)?;
        for item in table.range(start..=end)? {
            let (key, value) = item?;
            let mut id = [0u8; 16];
            id.copy_from_slice(&key.value()[4..20]);
            rows.push((id, value.value()));
        }
    }
    let mut active_but_uncharged = Vec::new();
    let mut charged_but_inactive = Vec::new();
    let mut after_rows = Vec::new();
    for (id, metadata) in rows {
        let accounting = residency_get_in_write(&wtxn, namespace_id, id)?;
        match (metadata.activity, accounting) {
            (SpaceActivity::Active, Some(row)) if row.charged_bytes > 0 => {
                after_rows.push((id, row))
            }
            (SpaceActivity::Active, _) => {
                active_but_uncharged.push(id);
                after_rows.push((id, ResidencyRow::default()));
            }
            (_, Some(mut row)) if row.charged_bytes > 0 => {
                charged_but_inactive.push(id);
                row.charged_bytes = 0;
                residency_write(&wtxn, namespace_id, id, &row)?;
            }
            _ => {}
        }
    }
    budget.charged_bytes = after_rows.iter().map(|(_, row)| row.charged_bytes).sum();
    budget.charged_spaces = after_rows.len().try_into().unwrap_or(u32::MAX);
    budget_write(&wtxn, namespace_id, &budget)?;
    wtxn.commit()?;
    Ok(Reconciliation {
        namespace_id,
        charged_bytes_before: before.charged_bytes,
        charged_bytes_after: budget.charged_bytes,
        charged_spaces_before: before.charged_spaces,
        charged_spaces_after: budget.charged_spaces,
        active_but_uncharged,
        charged_but_inactive,
    })
}

/// Records a recall in the `MetadataDb` holding the namespace's rows.
///
/// # Errors
/// Returns [`ResidencyManagerError::UnknownSpace`] for a missing registry row,
/// or a manager error for storage and transaction failures.
pub fn note_recall(
    db: &brain_metadata::MetadataDb,
    namespace_id: u32,
    space_id: [u8; 16],
    at_unix_nanos: u64,
) -> Result<(), ResidencyManagerError> {
    let wtxn = db.write_txn()?;
    if residency_view_in_write(&wtxn, namespace_id, space_id)?
        .activity
        .is_none()
    {
        return Err(ResidencyManagerError::UnknownSpace {
            namespace_id,
            space_id,
        });
    }
    let mut row = residency_get_in_write(&wtxn, namespace_id, space_id)?.unwrap_or_default();
    row.note_recall(at_unix_nanos);
    residency_write(&wtxn, namespace_id, space_id, &row)?;
    wtxn.commit()?;
    Ok(())
}

/// Plans activation against a read of the namespace's own `MetadataDb`.
///
/// Legal holds are read as exclusions and runtime exclusions override only an
/// absent hold. The returned plan is advice until [`commit_activation`] rechecks it.
///
/// # Errors
/// Returns a manager error when the budget, tables, or read transaction fails.
/// Fold `count` recalls, the latest at `last_at_unix_nanos`, into a space's
/// recency pair in one write. The read path counts recalls in RAM and the
/// residency pass flushes them here, so a read never pays a commit.
///
/// # Errors
/// [`ResidencyManagerError::UnknownSpace`] for a space with no registry row,
/// or a storage failure.
pub fn note_recalls(
    db: &brain_metadata::MetadataDb,
    namespace_id: u32,
    space_id: [u8; 16],
    last_at_unix_nanos: u64,
    count: u64,
) -> Result<(), ResidencyManagerError> {
    let wtxn = db.write_txn()?;
    if residency_view_in_write(&wtxn, namespace_id, space_id)?
        .activity
        .is_none()
    {
        return Err(ResidencyManagerError::UnknownSpace {
            namespace_id,
            space_id,
        });
    }
    let mut row = residency_get_in_write(&wtxn, namespace_id, space_id)?.unwrap_or_default();
    row.last_recalled_at_unix_nanos = row.last_recalled_at_unix_nanos.max(last_at_unix_nanos);
    row.recall_count = row.recall_count.saturating_add(count);
    residency_write(&wtxn, namespace_id, space_id, &row)?;
    wtxn.commit()?;
    Ok(())
}

pub fn plan_activation(
    db: &brain_metadata::MetadataDb,
    namespace_id: u32,
    space_id: [u8; 16],
    vector_count: u64,
    now_unix_nanos: u64,
    runtime_exclusions: &[([u8; 16], policy::Exclusion)],
) -> Result<policy::Plan, ResidencyManagerError> {
    let rtxn = db.read_txn()?;
    let budget = budget_get(&rtxn, namespace_id)?.require(namespace_id)?;
    let candidates = active_candidates(&rtxn, namespace_id, Some(space_id), runtime_exclusions)?;
    Ok(policy::plan(
        &budget,
        cost::space_resident_bytes(vector_count),
        &candidates,
        now_unix_nanos,
    ))
}

/// The Active spaces of `namespace_id` an eviction may consider, less
/// `skip`, each carrying its charge, recency and any exclusion.
fn active_candidates(
    rtxn: &redb::ReadTransaction,
    namespace_id: u32,
    skip: Option<[u8; 16]>,
    runtime_exclusions: &[([u8; 16], policy::Exclusion)],
) -> Result<Vec<policy::Candidate>, ResidencyManagerError> {
    let mut candidates = Vec::new();
    let (start, end) = space_range_bounds(namespace_id);
    let table = match rtxn.open_table(SPACES_TABLE) {
        Ok(t) => t,
        Err(TableError::TableDoesNotExist(_)) => return Ok(candidates),
        Err(e) => return Err(e.into()),
    };
    for item in table.range(start..=end)? {
        let (key, value) = item?;
        let id = id_from_key(&key.value());
        let metadata = value.value();
        // The knowledge base is resident while its namespace is (§2): it is
        // never an eviction candidate.
        if Some(id) == skip
            || id == <[u8; 16]>::from(brain_core::SpaceId::KB)
            || metadata.activity != SpaceActivity::Active
        {
            continue;
        }
        let row = brain_metadata::tables::residency::residency_get(rtxn, namespace_id, id)?
            .unwrap_or_default();
        let excluded = if has_hold_read(rtxn, namespace_id, id)? {
            Some(policy::Exclusion::LegalHold)
        } else if brain_metadata::tables::residency::phase2_pending_get(rtxn, namespace_id, id)?
            .is_some()
        {
            Some(policy::Exclusion::ErasurePhaseTwoOutstanding)
        } else {
            runtime_exclusion_for(runtime_exclusions, id)
        };
        candidates.push(policy::Candidate {
            space_id: id,
            charged_bytes: row.charged_bytes,
            last_recalled_at_unix_nanos: row.last_recalled_at_unix_nanos,
            activated_at_unix_nanos: row.activated_at_unix_nanos,
            excluded,
        });
    }
    Ok(candidates)
}

/// The spaces to evict, coldest first, to bring `namespace_id` back inside
/// both of its ceilings — empty when it is inside them. Excluded spaces and
/// spaces inside their minimum residency are never chosen, so the result
/// may leave the namespace over budget; the next pass tries again.
///
/// # Errors
/// The budget or the registry could not be read.
pub fn over_budget_victims(
    db: &brain_metadata::MetadataDb,
    namespace_id: u32,
    now_unix_nanos: u64,
    runtime_exclusions: &[([u8; 16], policy::Exclusion)],
) -> Result<Vec<[u8; 16]>, ResidencyManagerError> {
    let rtxn = db.read_txn()?;
    let budget = budget_get(&rtxn, namespace_id)?.require(namespace_id)?;
    let mut bytes = budget.charged_bytes;
    let mut spaces = budget.charged_spaces;
    if bytes <= budget.bytes_limit && spaces <= budget.space_limit {
        return Ok(Vec::new());
    }
    let candidates = active_candidates(&rtxn, namespace_id, None, runtime_exclusions)?;
    let mut victims = Vec::new();
    for candidate in
        policy::eviction_order(&candidates, now_unix_nanos, budget.minimum_residency_nanos)
    {
        if bytes <= budget.bytes_limit && spaces <= budget.space_limit {
            break;
        }
        bytes = bytes.saturating_sub(candidate.charged_bytes);
        spaces = spaces.saturating_sub(1);
        victims.push(candidate.space_id);
    }
    Ok(victims)
}

/// Commits activation in the `MetadataDb` holding the namespace's rows.
///
/// An already Active space is a no-op and does not restart its minimum-residency clock.
///
/// # Errors
/// Returns a manager error when the space is unknown, the budget has no room,
/// or storage/state transitions fail.
pub fn commit_activation(
    db: &brain_metadata::MetadataDb,
    namespace_id: u32,
    space_id: [u8; 16],
    vector_count: u64,
    now_unix_nanos: u64,
) -> Result<cost::ActivationEstimate, ResidencyManagerError> {
    let wtxn = db.write_txn()?;
    let mut budget = budget_get_in_write(&wtxn, namespace_id)?.require(namespace_id)?;
    let view = residency_view_in_write(&wtxn, namespace_id, space_id)?;
    let activity = view.activity.ok_or(ResidencyManagerError::UnknownSpace {
        namespace_id,
        space_id,
    });
    let estimate = cost::ActivationEstimate::for_space(vector_count);
    let already_active = activity? == SpaceActivity::Active;
    if already_active && view.accounting.is_some_and(|row| row.charged_bytes > 0) {
        wtxn.commit()?;
        return Ok(estimate);
    }
    // An Active space that was never charged — every space is created Active
    // — is charged now without an admission check: it is already resident,
    // and refusing to account for it would only hide it from eviction.
    if !already_active && !budget.admits(estimate.bytes) {
        return Err(ResidencyManagerError::BudgetExceeded {
            namespace_id,
            bytes: estimate.bytes,
            headroom: budget.bytes_headroom(),
        });
    }
    if !already_active {
        brain_metadata::space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Active)?;
    }
    let old = view.accounting.unwrap_or_default();
    let row = ResidencyRow {
        charged_bytes: estimate.bytes,
        cost_model: cost::COST_MODEL,
        activated_at_unix_nanos: now_unix_nanos,
        last_recalled_at_unix_nanos: old.last_recalled_at_unix_nanos,
        recall_count: old.recall_count,
        evictions: old.evictions,
    };
    residency_write(&wtxn, namespace_id, space_id, &row)?;
    budget.charged_bytes = budget.charged_bytes.saturating_add(estimate.bytes);
    // An already-Active space is in the count already: reconciliation counts
    // every Active space, charged or not, so only its bytes are new here.
    if !already_active {
        budget.charged_spaces = budget.charged_spaces.saturating_add(1);
    }
    budget_write(&wtxn, namespace_id, &budget)?;
    wtxn.commit()?;
    Ok(estimate)
}

/// What one eviction freed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eviction {
    pub space_id: [u8; 16],
    pub freed_bytes: u64,
    pub dropped: &'static [policy::SpaceArtifact],
}

/// Evicts one Active space in the `MetadataDb` holding the namespace's rows.
///
/// The legal-hold check and state change share the write transaction.
///
/// # Errors
/// Returns a manager error when the space is unknown, held, guarded, excluded,
/// or storage/state transitions fail.
pub fn evict(
    db: &brain_metadata::MetadataDb,
    namespace_id: u32,
    space_id: [u8; 16],
    now_unix_nanos: u64,
    runtime_exclusion: Option<policy::Exclusion>,
) -> Result<Eviction, ResidencyManagerError> {
    let wtxn = db.write_txn()?;
    let mut budget = budget_get_in_write(&wtxn, namespace_id)?.require(namespace_id)?;
    let view = residency_view_in_write(&wtxn, namespace_id, space_id)?;
    match view.activity {
        None => {
            return Err(ResidencyManagerError::UnknownSpace {
                namespace_id,
                space_id,
            })
        }
        Some(SpaceActivity::Active) => {}
        Some(state) => return Err(refused(space_id, format!("state is {state:?}"))),
    }
    if has_hold_write(&wtxn, namespace_id, space_id)? {
        return Err(refused(space_id, "legal hold"));
    }
    {
        use redb::ReadableTable as _;
        let pending = wtxn.open_table(brain_metadata::tables::residency::PHASE2_PENDING_TABLE)?;
        if pending
            .get(&brain_metadata::tables::space::space_key(
                namespace_id,
                space_id,
            ))?
            .is_some()
        {
            return Err(refused(space_id, "erasure phase 2 outstanding"));
        }
    }
    if let Some(exclusion) = runtime_exclusion {
        return Err(refused(space_id, format!("{exclusion:?}")));
    }
    let old = view.accounting.unwrap_or_default();
    let candidate = policy::Candidate {
        space_id,
        charged_bytes: old.charged_bytes,
        last_recalled_at_unix_nanos: old.last_recalled_at_unix_nanos,
        activated_at_unix_nanos: old.activated_at_unix_nanos,
        excluded: None,
    };
    match policy::evictability(&candidate, now_unix_nanos, budget.minimum_residency_nanos) {
        policy::Evictability::Evictable => {}
        other => return Err(refused(space_id, format!("{other:?}"))),
    }
    brain_metadata::space_set_activity(&wtxn, namespace_id, space_id, SpaceActivity::Inactive)?;
    let row = ResidencyRow {
        charged_bytes: 0,
        activated_at_unix_nanos: 0,
        evictions: old.evictions.saturating_add(1),
        ..old
    };
    residency_write(&wtxn, namespace_id, space_id, &row)?;
    budget.charged_bytes = budget.charged_bytes.saturating_sub(old.charged_bytes);
    budget.charged_spaces = budget.charged_spaces.saturating_sub(1);
    budget_write(&wtxn, namespace_id, &budget)?;
    wtxn.commit()?;
    Ok(Eviction {
        space_id,
        freed_bytes: old.charged_bytes,
        dropped: policy::EVICTION_DROPS,
    })
}

/// Provisions a namespace's allowance in its own `MetadataDb`.
///
/// Without this call the namespace has no resident allowance and activation refuses.
///
/// # Errors
/// Returns a manager error when the budget table or transaction fails.
pub fn provision(
    db: &brain_metadata::MetadataDb,
    namespace_id: u32,
    bytes_limit: u64,
    space_limit: u32,
    minimum_residency_nanos: u64,
) -> Result<bool, ResidencyManagerError> {
    let wtxn = db.write_txn()?;
    let result = budget_provision(
        &wtxn,
        namespace_id,
        bytes_limit,
        space_limit,
        minimum_residency_nanos,
    )?;
    wtxn.commit()?;
    Ok(result)
}

fn id_from_key(key: &[u8; 20]) -> [u8; 16] {
    let mut id = [0u8; 16];
    id.copy_from_slice(&key[4..20]);
    id
}
fn runtime_exclusion_for(
    items: &[([u8; 16], policy::Exclusion)],
    id: [u8; 16],
) -> Option<policy::Exclusion> {
    items
        .iter()
        .find(|(candidate, _)| *candidate == id)
        .map(|(_, exclusion)| *exclusion)
}
fn refused(space_id: [u8; 16], why: impl Into<String>) -> ResidencyManagerError {
    ResidencyManagerError::EvictionRefused {
        space_id,
        why: why.into(),
    }
}
fn has_hold<T: ReadableTable<(u32, [u8; 16], [u8; 17]), LegalHoldRow>>(
    table: &T,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<bool, ResidencyManagerError> {
    let start = (namespace_id, space_id, [0u8; 17]);
    let end = (namespace_id, space_id, [0xFFu8; 17]);
    Ok(table
        .range(start..=end)
        .map_err(|e| ResidencyManagerError::LegalHold(e.to_string()))?
        .next()
        .is_some())
}
fn has_hold_read(
    txn: &redb::ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<bool, ResidencyManagerError> {
    match txn.open_table(LEGAL_HOLDS_TABLE) {
        Ok(table) => has_hold(&table, namespace_id, space_id),
        Err(TableError::TableDoesNotExist(_)) => Ok(false),
        Err(e) => Err(ResidencyManagerError::LegalHold(e.to_string())),
    }
}
fn has_hold_write(
    txn: &redb::WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<bool, ResidencyManagerError> {
    match txn.open_table(LEGAL_HOLDS_TABLE) {
        Ok(table) => has_hold(&table, namespace_id, space_id),
        Err(TableError::TableDoesNotExist(_)) => Ok(false),
        Err(e) => Err(ResidencyManagerError::LegalHold(e.to_string())),
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_metadata::tables::residency::residency_get;
    use brain_metadata::tables::space::{space_key, SpaceMetadata};

    fn store(dir: &tempfile::TempDir, name: &str) -> brain_metadata::MetadataDb {
        brain_metadata::MetadataDb::open(dir.path().join(name)).unwrap()
    }
    fn seed_space(
        db: &brain_metadata::MetadataDb,
        namespace_id: u32,
        space_id: [u8; 16],
        activity: SpaceActivity,
    ) {
        let wtxn = db.write_txn().unwrap();
        let mut row = SpaceMetadata::new(1, String::new(), None);
        row.activity = activity;
        {
            let mut table = wtxn.open_table(SPACES_TABLE).unwrap();
            table
                .insert(&space_key(namespace_id, space_id), &row)
                .unwrap();
        }
        wtxn.commit().unwrap();
    }

    #[test]
    fn a_spaces_state_and_its_charge_survive_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("one");
        let db = brain_metadata::MetadataDb::open(&path).unwrap();
        let id = [1; 16];
        provision(&db, 1, 100_000, 2, 0).unwrap();
        seed_space(&db, 1, id, SpaceActivity::Inactive);
        let estimate = commit_activation(&db, 1, id, 2, 4).unwrap();
        drop(db);
        let db = brain_metadata::MetadataDb::open(path).unwrap();
        let rtxn = db.read_txn().unwrap();
        let space = rtxn
            .open_table(SPACES_TABLE)
            .unwrap()
            .get(&space_key(1, id))
            .unwrap()
            .unwrap()
            .value();
        let row = residency_get(&rtxn, 1, id).unwrap().unwrap();
        let budget = budget_get(&rtxn, 1).unwrap().require(1).unwrap();
        assert_eq!(space.activity, SpaceActivity::Active);
        assert_eq!(row.charged_bytes, estimate.bytes);
        assert_eq!(row.cost_model, cost::COST_MODEL);
        assert_eq!(budget.charged_bytes, estimate.bytes);
        assert_eq!(budget.charged_spaces, 1);
    }

    #[test]
    fn an_unknown_space_is_not_silently_active() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        provision(&db, 1, 100, 1, 0).unwrap();
        let id = [2; 16];
        assert!(matches!(
            commit_activation(&db, 1, id, 1, 1),
            Err(ResidencyManagerError::UnknownSpace { .. })
        ));
        assert!(matches!(
            evict(&db, 1, id, 1, None),
            Err(ResidencyManagerError::UnknownSpace { .. })
        ));
    }

    /// An absent budget is not an unlimited one.
    #[test]
    fn a_namespace_with_no_budget_refuses_every_activation() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        let id = [3; 16];
        seed_space(&db, 1, id, SpaceActivity::Inactive);
        assert!(matches!(
            commit_activation(&db, 1, id, 1, 1),
            Err(ResidencyManagerError::Budget(
                ResidencyError::BudgetUnprovisioned { namespace_id: 1 }
            ))
        ));
    }

    #[test]
    fn one_namespaces_budget_is_not_consumed_by_anothers_spaces() {
        let d1 = tempfile::tempdir().unwrap();
        let d2 = tempfile::tempdir().unwrap();
        let db1 = store(&d1, "one");
        let db2 = store(&d2, "two");
        let a = [4; 16];
        let b = [5; 16];
        let n = 1;
        provision(&db1, 1, cost::space_resident_bytes(n), 1, 1_000).unwrap();
        provision(&db2, 2, cost::space_resident_bytes(n), 1, 1_000).unwrap();
        seed_space(&db1, 1, a, SpaceActivity::Inactive);
        seed_space(&db2, 2, b, SpaceActivity::Inactive);
        commit_activation(&db1, 1, a, n, 1).unwrap();
        commit_activation(&db2, 2, b, n, 1).unwrap();
        let r1 = db1.read_txn().unwrap();
        let x1 = budget_get(&r1, 1).unwrap().require(1).unwrap();
        let r2 = db2.read_txn().unwrap();
        let x2 = budget_get(&r2, 2).unwrap().require(2).unwrap();
        assert_eq!(
            (x1.charged_bytes, x1.charged_spaces),
            (cost::space_resident_bytes(n), 1)
        );
        assert_eq!(
            (x2.charged_bytes, x2.charged_spaces),
            (cost::space_resident_bytes(n), 1)
        );
        assert!(matches!(
            plan_activation(&db1, 1, [6; 16], n, 1, &[]),
            Ok(policy::Plan::Refused(_))
        ));
        assert!(matches!(
            plan_activation(&db2, 2, [7; 16], n, 1, &[]),
            Ok(policy::Plan::Refused(_))
        ));
    }

    #[test]
    fn eviction_returns_the_charge_to_the_budget_and_leaves_the_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        let id = [8; 16];
        provision(&db, 1, 100_000, 1, 0).unwrap();
        seed_space(&db, 1, id, SpaceActivity::Inactive);
        commit_activation(&db, 1, id, 1, 10).unwrap();
        note_recall(&db, 1, id, 20).unwrap();
        let e = evict(&db, 1, id, 20, None).unwrap();
        assert_eq!(e.freed_bytes, cost::space_resident_bytes(1));
        assert_eq!(e.dropped, policy::EVICTION_DROPS);
        let r = db.read_txn().unwrap();
        let row = residency_get(&r, 1, id).unwrap().unwrap();
        let b = budget_get(&r, 1).unwrap().require(1).unwrap();
        assert_eq!((b.charged_bytes, b.charged_spaces), (0, 0));
        assert_eq!(row.charged_bytes, 0);
        assert_eq!(row.evictions, 1);
        assert_eq!(row.last_recalled_at_unix_nanos, 20);
        assert!(r
            .open_table(SPACES_TABLE)
            .unwrap()
            .get(&space_key(1, id))
            .unwrap()
            .is_some());
    }

    /// The hold is read inside eviction's transaction, so a hold placed after a plan still refuses.
    #[test]
    fn eviction_refuses_a_space_under_a_legal_hold() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        let id = [9; 16];
        provision(&db, 1, 100_000, 1, 0).unwrap();
        seed_space(&db, 1, id, SpaceActivity::Inactive);
        commit_activation(&db, 1, id, 1, 1).unwrap();
        let w = db.write_txn().unwrap();
        {
            let mut t = w.open_table(LEGAL_HOLDS_TABLE).unwrap();
            t.insert(
                &(1, id, [0; 17]),
                &LegalHoldRow {
                    set_by: "test".into(),
                    set_at_unix_ms: 1,
                    reason: "test".into(),
                },
            )
            .unwrap();
        }
        w.commit().unwrap();
        assert!(matches!(
            evict(&db, 1, id, 1, None),
            Err(ResidencyManagerError::EvictionRefused { .. })
        ));
    }

    #[test]
    fn eviction_refuses_a_space_inside_its_minimum_residency_window() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        let id = [10; 16];
        provision(&db, 1, 100_000, 1, 1_000).unwrap();
        seed_space(&db, 1, id, SpaceActivity::Inactive);
        commit_activation(&db, 1, id, 1, 1_000_000).unwrap();
        assert!(matches!(
            evict(&db, 1, id, 1_000_500, None),
            Err(ResidencyManagerError::EvictionRefused { .. })
        ));
    }

    #[test]
    fn a_recall_moves_the_eviction_signal_and_a_write_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        let id = [11; 16];
        provision(&db, 1, 100_000, 1, 0).unwrap();
        seed_space(&db, 1, id, SpaceActivity::Inactive);
        commit_activation(&db, 1, id, 1, 1).unwrap();
        note_recall(&db, 1, id, 99).unwrap();
        let r = db.read_txn().unwrap();
        let row = residency_get(&r, 1, id).unwrap().unwrap();
        let space = r
            .open_table(SPACES_TABLE)
            .unwrap()
            .get(&space_key(1, id))
            .unwrap()
            .unwrap()
            .value();
        assert_eq!((row.last_recalled_at_unix_nanos, row.recall_count), (99, 1));
        assert_eq!(space.last_active_unix_nanos, 1);
    }

    /// Reconciliation does not invent a charge without a vector count.
    #[test]
    fn reconciliation_reports_an_active_space_it_cannot_charge() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        let id = [12; 16];
        provision(&db, 100, 100, 1, 0).unwrap();
        seed_space(&db, 100, id, SpaceActivity::Active);
        let found = reconcile(&db, 100).unwrap();
        assert_eq!(found.active_but_uncharged, vec![id]);
        assert_eq!(found.charged_bytes_after, 0);
    }

    #[test]
    fn reconciliation_clears_a_charge_on_a_space_that_no_longer_serves() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        let id = [13; 16];
        provision(&db, 1, 100_000, 1, 0).unwrap();
        seed_space(&db, 1, id, SpaceActivity::Inactive);
        commit_activation(&db, 1, id, 1, 1).unwrap();
        let w = db.write_txn().unwrap();
        brain_metadata::space_set_activity(&w, 1, id, SpaceActivity::Inactive).unwrap();
        w.commit().unwrap();
        let found = reconcile(&db, 1).unwrap();
        assert_eq!(found.charged_but_inactive, vec![id]);
        assert!(found.drifted());
        assert_eq!(found.charged_bytes_after, 0);
    }

    /// §8c promises an activating response with an estimate, but no such state exists: the space is Inactive until activation commits.
    #[test]
    fn there_is_no_activating_state_to_report() {
        let dir = tempfile::tempdir().unwrap();
        let db = store(&dir, "one");
        let id = [14; 16];
        seed_space(&db, 1, id, SpaceActivity::Active);
        let w = db.write_txn().unwrap();
        assert!(matches!(
            brain_metadata::space_set_activity(&w, 1, id, SpaceActivity::Offloaded),
            Err(brain_metadata::SpaceOpError::ActivityTransitionRefused { .. })
        ));
    }
}
