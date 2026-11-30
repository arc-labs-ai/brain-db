//! §8c's resident budget and the per-space accounting charged against it.
//!
//! Both tables live in the per-namespace metadata store (`ns/<id>/metadata.redb`),
//! the same store that holds the `spaces` registry. A residency row read from the
//! shard-root store finds nothing, and nothing is indistinguishable from a space
//! that was never resident — the most expensive wrong default available, because
//! it makes every space look Inactive. The residency row therefore lives in the
//! same store, and is read in the same transaction, as the `spaces` row that would
//! contradict it.
//!
//! These tables are not the authority on a space's state. `SpaceMetadata.activity`
//! in the `spaces` table is. These tables carry only the accounting and the access
//! signals. Two rows carrying one state are how two writers come to disagree.
//!
//! An absent budget row is not an unlimited budget and not a zero budget. It is an
//! unprovisioned namespace, and the allocator refuses.

use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::tables::space::{SpaceActivity, SPACES_TABLE};

/// Key builders shared with the `spaces` registry.
///
/// A residency row is keyed identically to its `spaces` row, so one range scan
/// over the 4-byte big-endian namespace prefix reads every residency row a
/// namespace owns, and a row under another namespace is never reached.
pub use crate::tables::space::{
    space_key as residency_key, space_range_bounds as residency_range_bounds,
};

/// Per-space accounting charged against the namespace's resident budget.
pub const SPACE_RESIDENCY_TABLE: TableDefinition<'static, [u8; 20], ResidencyRow> =
    TableDefinition::new("space_residency");

/// Per-space "replay pending from LSN" (§4b lazy replay), keyed like
/// [`SPACE_RESIDENCY_TABLE`]. A row names the first WAL record of the space a
/// boot deferred instead of applying; the space replays from there when it is
/// activated, and the row is removed once it has. While any row exists the
/// WAL keeps every segment from its LSN on. Created by its first write.
pub const REPLAY_PENDING_TABLE: TableDefinition<'static, [u8; 20], u64> =
    TableDefinition::new("replay_pending");

/// One namespace's resident budget, keyed by `namespace_id`.
///
/// Although a per-namespace store holds exactly one namespace's budget, the key
/// names its namespace so a row read out of the wrong store is detectable instead
/// of plausible.
pub const RESIDENT_BUDGET_TABLE: TableDefinition<'static, u32, ResidentBudget> =
    TableDefinition::new("resident_budget");

/// Per-space resident accounting.
#[derive(
    rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default,
)]
pub struct ResidencyRow {
    /// What this space is charged against its namespace's resident budget right
    /// now. Zero while the space is not Active. The budget's `charged_bytes` is
    /// the sum of this field over the namespace's Active spaces.
    pub charged_bytes: u64,
    /// Which cost model produced `charged_bytes`. A charge computed under one
    /// model and a limit set under another are not comparable, so the model
    /// travels with the number.
    pub cost_model: u16,
    /// When the current Active period began. Zero means the space has never been
    /// Active. The minimum-residency guard reads this field and nothing else.
    pub activated_at_unix_nanos: u64,
    /// The last time this space was recalled for access ordering.
    pub last_recalled_at_unix_nanos: u64,
    /// The number of recalls used with `last_recalled_at_unix_nanos` to order
    /// eviction candidates. A write does not move this pair: §8's eviction is
    /// access-driven, and what is never recalled is the candidate.
    pub recall_count: u64,
    /// How many times this space has been evicted. An eviction count rising
    /// while the access pair stays warm is thrash.
    pub evictions: u32,
}

crate::impl_redb_rkyv_value!(ResidencyRow, "brain_metadata::ResidencyRow");

impl ResidencyRow {
    /// Records a recall against this space, advancing the recency pair
    /// monotonically. An out-of-order timestamp never moves the pair backwards.
    pub fn note_recall(&mut self, at_unix_nanos: u64) {
        self.last_recalled_at_unix_nanos = self.last_recalled_at_unix_nanos.max(at_unix_nanos);
        self.recall_count = self.recall_count.saturating_add(1);
    }
}

/// A namespace's resident byte and active-space allowance.
///
/// This type has no default budget: a default budget is a budget nobody set,
/// and a budget nobody set must refuse rather than admit.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentBudget {
    /// The namespace's resident byte ceiling.
    pub bytes_limit: u64,
    /// The namespace's active-space count ceiling.
    pub space_limit: u32,
    /// Bytes currently charged to active spaces.
    pub charged_bytes: u64,
    /// Active spaces currently charged to the budget.
    pub charged_spaces: u32,
    /// Minimum time a space must remain resident after activation.
    pub minimum_residency_nanos: u64,
}

impl ResidentBudget {
    /// A freshly provisioned budget: the operator's two ceilings and the
    /// eviction guard, with nothing charged against it yet.
    #[must_use]
    pub const fn provisioned(
        bytes_limit: u64,
        space_limit: u32,
        minimum_residency_nanos: u64,
    ) -> Self {
        Self {
            bytes_limit,
            space_limit,
            charged_bytes: 0,
            charged_spaces: 0,
            minimum_residency_nanos,
        }
    }

    /// Bytes still available before the budget's byte ceiling.
    #[must_use]
    pub const fn bytes_headroom(&self) -> u64 {
        self.bytes_limit.saturating_sub(self.charged_bytes)
    }

    /// Active spaces still available before the budget's count ceiling.
    #[must_use]
    pub const fn space_headroom(&self) -> u32 {
        self.space_limit.saturating_sub(self.charged_spaces)
    }

    /// Whether a space of `bytes` fits without evicting anything. Both ceilings
    /// bind: a namespace of tiny spaces exhausts the count ceiling long before
    /// it exhausts the byte one.
    #[must_use]
    pub const fn admits(&self, bytes: u64) -> bool {
        bytes <= self.bytes_headroom() && self.space_headroom() > 0
    }

    /// Whether `bytes` could ever fit in this budget with every evictable space
    /// evicted. A space larger than the whole budget has no residency that fits,
    /// and that is a refusal rather than a wait.
    #[must_use]
    pub const fn could_ever_admit(&self, bytes: u64) -> bool {
        bytes <= self.bytes_limit && self.space_limit > 0
    }
}

crate::impl_redb_rkyv_value!(ResidentBudget, "brain_metadata::ResidentBudget");

/// The result of reading a namespace's resident budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetRead {
    /// A budget row exists for the namespace.
    Provisioned(ResidentBudget),
    /// No budget row. The namespace has no resident allowance, which is neither
    /// an unlimited one nor an empty one.
    Unprovisioned,
}

impl BudgetRead {
    /// The budget, or a refusal naming the namespace.
    ///
    /// # Errors
    /// [`ResidencyError::BudgetUnprovisioned`] when no budget row exists.
    pub fn require(self, namespace_id: u32) -> Result<ResidentBudget, ResidencyError> {
        match self {
            Self::Provisioned(budget) => Ok(budget),
            Self::Unprovisioned => Err(ResidencyError::BudgetUnprovisioned { namespace_id }),
        }
    }

    /// The provisioned budget, or `None` when the namespace has no allowance.
    #[must_use]
    pub const fn provisioned(self) -> Option<ResidentBudget> {
        match self {
            Self::Provisioned(budget) => Some(budget),
            Self::Unprovisioned => None,
        }
    }
}

/// Errors returned by resident-budget and residency-table operations.
#[derive(thiserror::Error, Debug, PartialEq)]
pub enum ResidencyError {
    /// A redb storage operation failed.
    #[error("redb storage error: {0}")]
    Storage(String),
    /// A redb table operation failed.
    #[error("redb table error: {0}")]
    Table(String),
    /// Refuses an allocation against a namespace with no resident budget. An
    /// absent budget row is not an unlimited allowance and not an empty one;
    /// nothing here invents a limit for a namespace that was given none.
    #[error("namespace {namespace_id} has no resident budget; residency refused")]
    BudgetUnprovisioned { namespace_id: u32 },
}

impl From<redb::StorageError> for ResidencyError {
    fn from(error: redb::StorageError) -> Self {
        Self::Storage(error.to_string())
    }
}

impl From<redb::TableError> for ResidencyError {
    fn from(error: redb::TableError) -> Self {
        Self::Table(error.to_string())
    }
}

/// Read a namespace's resident budget.
///
/// # Errors
/// Returns [`ResidencyError::Table`] for table failures other than a missing
/// table, and [`ResidencyError::Storage`] for redb storage failures.
pub fn budget_get(rtxn: &ReadTransaction, namespace_id: u32) -> Result<BudgetRead, ResidencyError> {
    let table = match rtxn.open_table(RESIDENT_BUDGET_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(BudgetRead::Unprovisioned),
        Err(error) => return Err(error.into()),
    };
    let found = match table.get(&namespace_id)? {
        Some(value) => BudgetRead::Provisioned(value.value()),
        None => BudgetRead::Unprovisioned,
    };
    Ok(found)
}

/// Read a namespace's resident budget inside a write transaction.
///
/// # Errors
/// Returns [`ResidencyError::Table`] for table failures other than a missing
/// table, and [`ResidencyError::Storage`] for redb storage failures.
pub fn budget_get_in_write(
    wtxn: &WriteTransaction,
    namespace_id: u32,
) -> Result<BudgetRead, ResidencyError> {
    let table = match wtxn.open_table(RESIDENT_BUDGET_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(BudgetRead::Unprovisioned),
        Err(error) => return Err(error.into()),
    };
    let found = match table.get(&namespace_id)? {
        Some(value) => BudgetRead::Provisioned(value.value()),
        None => BudgetRead::Unprovisioned,
    };
    Ok(found)
}

/// Write a namespace's resident budget, including its current charges.
///
/// # Errors
/// Returns a redb table or storage error when the row cannot be written.
pub fn budget_write(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    budget: &ResidentBudget,
) -> Result<(), ResidencyError> {
    let mut table = wtxn.open_table(RESIDENT_BUDGET_TABLE)?;
    table.insert(&namespace_id, budget)?;
    Ok(())
}

/// Provision a namespace's resident allowance. Idempotent: a second call for a
/// namespace that already has a budget leaves the existing row and its charges
/// alone and returns `false`. Re-provisioning would zero the charges while the
/// spaces they describe are still Active.
///
/// # Errors
/// Returns a redb table or storage error when the budget cannot be read or written.
pub fn budget_provision(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    bytes_limit: u64,
    space_limit: u32,
    minimum_residency_nanos: u64,
) -> Result<bool, ResidencyError> {
    if budget_get_in_write(wtxn, namespace_id)?
        .provisioned()
        .is_some()
    {
        return Ok(false);
    }
    let budget = ResidentBudget::provisioned(bytes_limit, space_limit, minimum_residency_nanos);
    budget_write(wtxn, namespace_id, &budget)?;
    Ok(true)
}

/// Change a provisioned budget's ceilings and its eviction guard, preserving
/// its charges.
/// Refuses a namespace with no budget: there is nothing to re-limit.
///
/// # Errors
/// Returns [`ResidencyError::BudgetUnprovisioned`] when no budget exists, or a
/// redb table or storage error when the row cannot be read or written.
pub fn budget_set_limits(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    bytes_limit: u64,
    space_limit: u32,
    minimum_residency_nanos: u64,
) -> Result<(), ResidencyError> {
    let mut budget = budget_get_in_write(wtxn, namespace_id)?.require(namespace_id)?;
    budget.bytes_limit = bytes_limit;
    budget.space_limit = space_limit;
    budget.minimum_residency_nanos = minimum_residency_nanos;
    budget_write(wtxn, namespace_id, &budget)
}

/// Read one space's residency accounting.
///
/// # Errors
/// Returns [`ResidencyError::Table`] for table failures other than a missing
/// table, and [`ResidencyError::Storage`] for redb storage failures.
pub fn residency_get(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<Option<ResidencyRow>, ResidencyError> {
    let table = match rtxn.open_table(SPACE_RESIDENCY_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let found = table
        .get(&residency_key(namespace_id, space_id))?
        .map(|value| value.value());
    Ok(found)
}

/// Read one space's residency accounting inside a write transaction.
///
/// # Errors
/// Returns [`ResidencyError::Table`] for table failures other than a missing
/// table, and [`ResidencyError::Storage`] for redb storage failures.
pub fn residency_get_in_write(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<Option<ResidencyRow>, ResidencyError> {
    let table = match wtxn.open_table(SPACE_RESIDENCY_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let found = table
        .get(&residency_key(namespace_id, space_id))?
        .map(|value| value.value());
    Ok(found)
}

/// Write one space's residency accounting.
///
/// # Errors
/// Returns a redb table or storage error when the row cannot be written.
pub fn residency_write(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    row: &ResidencyRow,
) -> Result<(), ResidencyError> {
    let mut table = wtxn.open_table(SPACE_RESIDENCY_TABLE)?;
    table.insert(&residency_key(namespace_id, space_id), row)?;
    Ok(())
}

/// Remove one space's residency accounting.
///
/// # Errors
/// Returns [`ResidencyError::Table`] for table failures other than a missing
/// table, and [`ResidencyError::Storage`] for redb storage failures.
pub fn residency_remove(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<bool, ResidencyError> {
    let mut table = match wtxn.open_table(SPACE_RESIDENCY_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let removed = table
        .remove(&residency_key(namespace_id, space_id))?
        .is_some();
    Ok(removed)
}

/// A space's residency, read from both tables in one transaction.
///
/// The two halves are read together because either alone defaults wrongly: a
/// residency row with no `spaces` row describes a space that does not exist, and
/// a `spaces` row saying Active with no residency row is a space whose residency
/// has not been charged. Both are representable here, and neither reads as a
/// fresh, Inactive, zero-cost space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyView {
    /// The space's state, from the `spaces` registry. `None` when the space has
    /// no registry row at all — an unknown space, which is not Inactive and is
    /// not Active.
    pub activity: Option<SpaceActivity>,
    /// The space's accounting. `None` when no residency row has been written.
    pub accounting: Option<ResidencyRow>,
}

impl ResidencyView {
    /// Whether the space serves and its residency has not been charged. The
    /// budget is understating what is resident by this space's cost, and a
    /// reconciliation must recompute it.
    #[must_use]
    pub fn active_but_uncharged(&self) -> bool {
        matches!(self.activity, Some(SpaceActivity::Active))
            && self.accounting.is_none_or(|row| row.charged_bytes == 0)
    }

    /// Whether a non-Active space is still charged against the budget. The
    /// budget is overstating what is resident, and an activation that would have
    /// fit may be refused.
    #[must_use]
    pub fn charged_but_inactive(&self) -> bool {
        matches!(
            self.activity,
            Some(SpaceActivity::Inactive | SpaceActivity::Offloaded)
        ) && self.accounting.is_some_and(|row| row.charged_bytes > 0)
    }

    /// Whether the space has a registry row at all.
    #[must_use]
    pub fn known(&self) -> bool {
        self.activity.is_some()
    }
}

/// Read a space's state and residency accounting in one write transaction.
///
/// # Errors
/// Returns a redb table or storage error when either registry or accounting row
/// cannot be read.
pub fn residency_view_in_write(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<ResidencyView, ResidencyError> {
    let key = residency_key(namespace_id, space_id);
    let activity = match wtxn.open_table(SPACES_TABLE) {
        Ok(table) => table.get(&key)?.map(|value| value.value().activity),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    let accounting = match wtxn.open_table(SPACE_RESIDENCY_TABLE) {
        Ok(table) => table.get(&key)?.map(|value| value.value()),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    Ok(ResidencyView {
        activity,
        accounting,
    })
}

/// Read a space's state and residency accounting in one read transaction.
///
/// # Errors
/// Returns a redb table or storage error when either registry or accounting row
/// cannot be read.
pub fn residency_view(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<ResidencyView, ResidencyError> {
    let key = residency_key(namespace_id, space_id);
    let activity = match crate::schema::source::open_read(rtxn, SPACES_TABLE) {
        Ok(table) => table.get(&key)?.map(|value| value.value().activity),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    let accounting = match rtxn.open_table(SPACE_RESIDENCY_TABLE) {
        Ok(table) => table.get(&key)?.map(|value| value.value()),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    Ok(ResidencyView {
        activity,
        accounting,
    })
}

/// The LSN `space` has replay pending from, if any.
///
/// # Errors
/// A redb failure other than a missing table.
pub fn replay_pending_get(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<Option<u64>, ResidencyError> {
    let table = match rtxn.open_table(REPLAY_PENDING_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    Ok(table
        .get(&residency_key(namespace_id, space_id))?
        .map(|v| v.value()))
}

/// Every space of this store with replay pending: `(space, from_lsn)`.
///
/// # Errors
/// A redb failure other than a missing table.
pub fn replay_pending_all(
    rtxn: &ReadTransaction,
    namespace_id: u32,
) -> Result<Vec<([u8; 16], u64)>, ResidencyError> {
    let table = match rtxn.open_table(REPLAY_PENDING_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let (start, end) = residency_range_bounds(namespace_id);
    let mut out = Vec::new();
    for item in table.range(start..=end)? {
        let (key, value) = item?;
        let mut space = [0u8; 16];
        space.copy_from_slice(&key.value()[4..20]);
        out.push((space, value.value()));
    }
    Ok(out)
}

/// Record that `space` has replay pending from `lsn`, keeping the lower of
/// this and any LSN already recorded.
///
/// # Errors
/// A redb failure.
pub fn replay_pending_note(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    lsn: u64,
) -> Result<(), ResidencyError> {
    let mut table = wtxn.open_table(REPLAY_PENDING_TABLE)?;
    let key = residency_key(namespace_id, space_id);
    let from = table.get(&key)?.map_or(lsn, |v| v.value().min(lsn));
    table.insert(&key, from)?;
    Ok(())
}

/// Clear `space`'s pending replay once it has replayed.
///
/// # Errors
/// A redb failure other than a missing table.
pub fn replay_pending_clear(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<bool, ResidencyError> {
    let mut table = match wtxn.open_table(REPLAY_PENDING_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let removed = table
        .remove(&residency_key(namespace_id, space_id))?
        .is_some();
    Ok(removed)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::space::{space_key, SpaceMetadata};
    use redb::{Database, ReadableDatabase};

    fn materialize_tables(db: &Database) {
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(SPACE_RESIDENCY_TABLE).unwrap();
        wtxn.open_table(RESIDENT_BUDGET_TABLE).unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn a_residency_row_and_its_budget_survive_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.redb");
        let db = Database::create(&path).unwrap();
        let budget = ResidentBudget {
            bytes_limit: 987_654,
            space_limit: 17,
            charged_bytes: 12_345,
            charged_spaces: 3,
            minimum_residency_nanos: 777,
        };
        let row = ResidencyRow {
            charged_bytes: 12_345,
            cost_model: 9,
            activated_at_unix_nanos: 111,
            last_recalled_at_unix_nanos: 222,
            recall_count: 333,
            evictions: 4,
        };
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(SPACES_TABLE).unwrap();
        budget_write(&wtxn, 7, &budget).unwrap();
        residency_write(&wtxn, 7, [0x42; 16], &row).unwrap();
        wtxn.commit().unwrap();
        drop(db);

        let db = Database::open(&path).unwrap();
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            budget_get(&rtxn, 7).unwrap(),
            BudgetRead::Provisioned(budget)
        );
        assert_eq!(residency_get(&rtxn, 7, [0x42; 16]).unwrap(), Some(row));
    }

    #[test]
    fn an_absent_budget_refuses_rather_than_reading_as_fresh() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        materialize_tables(&db);
        let rtxn = db.begin_read().unwrap();
        let read = budget_get(&rtxn, 7).unwrap();
        assert_eq!(read, BudgetRead::Unprovisioned);
        assert_eq!(
            read.require(7),
            Err(ResidencyError::BudgetUnprovisioned { namespace_id: 7 })
        );
    }

    #[test]
    fn an_unprovisioned_budget_is_distinguishable_from_a_zero_budget() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        budget_provision(&wtxn, 1, 0, 0, 2).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let read = budget_get(&rtxn, 1).unwrap();
        assert_eq!(
            read,
            BudgetRead::Provisioned(ResidentBudget::provisioned(0, 0, 2))
        );
        assert!(read.require(1).is_ok());
        assert_ne!(read, BudgetRead::Unprovisioned);
    }

    #[test]
    fn an_unknown_space_is_not_silently_active() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        let view = residency_view(&rtxn, 1, [1; 16]).unwrap();
        assert_eq!(view.activity, None);
        assert!(!view.known());
        assert_ne!(view.activity, Some(SpaceActivity::Active));
        assert_ne!(view.activity, Some(SpaceActivity::Inactive));
    }

    #[test]
    fn an_active_space_with_no_residency_row_is_not_zero_cost() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(SPACES_TABLE).unwrap();
            table
                .insert(
                    &space_key(1, [2; 16]),
                    &SpaceMetadata::new(1, String::new(), None),
                )
                .unwrap();
        }
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let view = residency_view(&rtxn, 1, [2; 16]).unwrap();
        assert_eq!(view.accounting, None);
        assert!(view.active_but_uncharged());
        assert_ne!(view.accounting, Some(ResidencyRow::default()));
    }

    #[test]
    fn an_inactive_space_still_charged_is_reported_as_overstating_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(SPACES_TABLE).unwrap();
            let mut metadata = SpaceMetadata::new(1, String::new(), None);
            metadata.activity = SpaceActivity::Inactive;
            table.insert(&space_key(1, [3; 16]), &metadata).unwrap();
        }
        let row = ResidencyRow {
            charged_bytes: 4096,
            ..ResidencyRow::default()
        };
        residency_write(&wtxn, 1, [3; 16], &row).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert!(residency_view(&rtxn, 1, [3; 16])
            .unwrap()
            .charged_but_inactive());
    }

    #[test]
    fn one_namespaces_residency_rows_are_unreachable_from_anothers_range() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        residency_write(&wtxn, 1, [1; 16], &ResidencyRow::default()).unwrap();
        residency_write(&wtxn, 1, [2; 16], &ResidencyRow::default()).unwrap();
        residency_write(&wtxn, 2, [3; 16], &ResidencyRow::default()).unwrap();
        budget_provision(&wtxn, 1, 10, 1, 2).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SPACE_RESIDENCY_TABLE).unwrap();
        let (start, end) = residency_range_bounds(1);
        assert_eq!(table.range(start..=end).unwrap().count(), 2);
        let (start, end) = residency_range_bounds(2);
        assert_eq!(table.range(start..=end).unwrap().count(), 1);
        assert_eq!(budget_get(&rtxn, 2).unwrap(), BudgetRead::Unprovisioned);
    }

    #[test]
    fn a_residency_row_is_keyed_identically_to_its_space_row() {
        for (namespace_id, space_id) in [(0, [0u8; 16]), (7, [0x42; 16]), (u32::MAX, [0xFF; 16])] {
            assert_eq!(
                residency_key(namespace_id, space_id),
                space_key(namespace_id, space_id)
            );
        }
    }

    #[test]
    fn recording_a_recall_never_moves_the_recency_pair_backwards() {
        let mut row = ResidencyRow::default();
        row.note_recall(100);
        row.note_recall(50);
        assert_eq!(row.last_recalled_at_unix_nanos, 100);
        assert_eq!(row.recall_count, 2);
    }
}

/// Per-space "erasure phase 2 outstanding" (§9a, §8c), keyed like
/// [`SPACE_RESIDENCY_TABLE`]: the sequence of the phase 1 receipt whose
/// structural rebuild has not completed. Set when a phase 1 receipt naming the
/// space is appended, cleared when the phase 2 completion naming that receipt
/// is. While a row exists the space is never evicted — an eviction mid-rebuild
/// would drop the half-rebuilt structures and rebuild them from rows later,
/// leaving the receipt's completion claim ahead of the structures it covers.
/// Kept here, beside the residency rows eviction reads, because the receipt
/// chain is a separate file the eraser holds open.
pub const PHASE2_PENDING_TABLE: TableDefinition<'static, [u8; 20], u64> =
    TableDefinition::new("erasure_phase2_pending");

/// The phase 1 receipt `space` has phase 2 outstanding for, if any.
///
/// # Errors
/// A redb failure other than a missing table.
pub fn phase2_pending_get(
    rtxn: &ReadTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<Option<u64>, ResidencyError> {
    let table = match rtxn.open_table(PHASE2_PENDING_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    Ok(table
        .get(&residency_key(namespace_id, space_id))?
        .map(|v| v.value()))
}

/// Record that `space` has phase 2 outstanding for phase 1 receipt `seq`.
/// An earlier outstanding receipt is kept: the space stays pinned until the
/// oldest one completes.
///
/// # Errors
/// A redb failure.
pub fn phase2_pending_note(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
    seq: u64,
) -> Result<(), ResidencyError> {
    let mut table = wtxn.open_table(PHASE2_PENDING_TABLE)?;
    let key = residency_key(namespace_id, space_id);
    let keep = table.get(&key)?.map_or(seq, |v| v.value().min(seq));
    table.insert(&key, keep)?;
    Ok(())
}

/// Clear every space of `namespace_id` whose outstanding phase 2 is the one
/// phase 1 receipt `seq` names. Returns how many were cleared.
///
/// # Errors
/// A redb failure other than a missing table.
pub fn phase2_pending_complete(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    seq: u64,
) -> Result<usize, ResidencyError> {
    let mut table = match wtxn.open_table(PHASE2_PENDING_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(0),
        Err(error) => return Err(error.into()),
    };
    let (start, end) = residency_range_bounds(namespace_id);
    let done: Vec<[u8; 20]> = table
        .range(start..=end)?
        .filter_map(Result::ok)
        .filter(|(_, v)| v.value() == seq)
        .map(|(k, _)| k.value())
        .collect();
    for key in &done {
        table.remove(key)?;
    }
    Ok(done.len())
}
