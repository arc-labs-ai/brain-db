//! Review verdicts that two entities are distinct.
//!
//! An unmerge, and a rejected reference proposal, are review's verdict that
//! one entity is not the other. The verdict is durable: no automatic path
//! merges one of the pair into the other or proposes them for review again
//! ([`crate::entity::merge::candidate_holders`] leaves a judged-distinct
//! entity out of every automatic candidate set, and an automatic
//! [`crate::entity::merge::merge_entity`] of the pair is refused). Only a
//! reviewer's merge ([`crate::entity::merge::MergeAuthority::Reviewer`])
//! overrides the verdict, and it clears it.
//!
//! A verdict holds between merge classes. An entity's merge class is its
//! canonical root (the end of its `merged_into` chain) and every entity
//! merged into that root, directly or through a chain. Two entities are
//! judged distinct when a verdict row names a member of the one's class and
//! a member of the other's ([`judged_distinct`]). No row moves on a merge
//! or an unmerge: a merge makes a verdict hold for everything merged with
//! either side, and an unmerge returns each entity to the verdicts its own
//! class carries. A reviewer's merge of two classes clears exactly the rows
//! linking them ([`linking_verdicts`]).
//!
//! A merge bounds a class to [`MERGE_FAN_IN_MAX`] merged entities at most
//! [`MERGE_REDIRECT_MAX_HOPS`] levels deep, so a decision reads at most that
//! many members' rows; a class beyond either bound is refused with
//! [`EntityOpError::MergeRedirectCycle`].
//!
//! A verdict belongs to the `(namespace, space)` that reached it: it is
//! purged with the space and removed when either entity is collected. A
//! soft FORGET removes neither entity, so a restore finds the verdict where
//! review left it.
//!
//! The verdict is symmetric and stored as two rows, one led by each entity,
//! so a class's verdicts are a prefix scan per member and removing an entity
//! reads only its own rows.

use std::ops::RangeInclusive;

use brain_core::EntityId;
use redb::{ReadableTable, TableDefinition, TableError, WriteTransaction};

use crate::entity::ops::{
    entity_identity_get_inside_wtxn, entity_merged_from_inside_wtxn, EntityOpError,
    MERGE_FAN_IN_MAX, MERGE_REDIRECT_MAX_HOPS,
};
use crate::tables::scope::RowScope;

/// `(namespace_id, space_id_bytes, entity, other entity)`.
type DistinctRow = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// One row per direction of each pair review judged distinct.
pub const ENTITY_DISTINCT_TABLE: TableDefinition<'static, DistinctRow, ()> =
    TableDefinition::new("entity_distinct");

/// Create the table so a reader of a fresh store finds it.
///
/// # Errors
/// The storage error redb reports.
pub fn materialize(wtxn: &WriteTransaction) -> Result<(), TableError> {
    drop(wtxn.open_table(ENTITY_DISTINCT_TABLE)?);
    Ok(())
}

/// Records review's verdict that `a` and `b` of `scope` are distinct. A pair
/// already judged changes nothing; an entity is never distinct from itself.
///
/// # Errors
/// The storage error redb reports.
pub fn judge_distinct(
    wtxn: &WriteTransaction,
    scope: RowScope,
    a: EntityId,
    b: EntityId,
) -> Result<(), EntityOpError> {
    if a == b {
        return Ok(());
    }
    let mut table = wtxn.open_table(ENTITY_DISTINCT_TABLE)?;
    table.insert(row(scope, a, b), ())?;
    table.insert(row(scope, b, a), ())?;
    Ok(())
}

/// Whether review judged the merge classes of `a` and `b` of `scope`
/// distinct: a verdict row names a member of each. Two entities of one
/// class are never distinct. The one decision every automatic merge and
/// review proposal consults.
///
/// # Errors
/// [`EntityOpError::MergeRedirectCycle`] for a class beyond the merge
/// bounds, or the storage error redb reports.
pub fn judged_distinct(
    wtxn: &WriteTransaction,
    scope: RowScope,
    a: EntityId,
    b: EntityId,
) -> Result<bool, EntityOpError> {
    let mut linked = false;
    scan_links(wtxn, scope, a, b, |_| {
        linked = true;
        false
    })?;
    Ok(linked)
}

/// The verdict rows linking two merge classes, read before a reviewer's
/// merge of the two so the merge clears exactly them once it has succeeded.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LinkingVerdicts {
    pairs: Vec<(EntityId, EntityId)>,
}

impl LinkingVerdicts {
    /// The judged pairs, each once, led by the member of the smaller class.
    #[must_use]
    pub fn pairs(&self) -> &[(EntityId, EntityId)] {
        &self.pairs
    }

    /// Removes both rows of every pair: the classes were merged by hand.
    /// Returns how many pairs were removed.
    ///
    /// # Errors
    /// The storage error redb reports.
    pub fn clear(self, wtxn: &WriteTransaction, scope: RowScope) -> Result<usize, EntityOpError> {
        let mut table = wtxn.open_table(ENTITY_DISTINCT_TABLE)?;
        for &(entity, other) in &self.pairs {
            table.remove(row(scope, entity, other))?;
            table.remove(row(scope, other, entity))?;
        }
        Ok(self.pairs.len())
    }
}

/// Every verdict row linking the merge classes of `a` and `b` of `scope`.
///
/// # Errors
/// As [`judged_distinct`].
pub fn linking_verdicts(
    wtxn: &WriteTransaction,
    scope: RowScope,
    a: EntityId,
    b: EntityId,
) -> Result<LinkingVerdicts, EntityOpError> {
    let mut pairs = Vec::new();
    scan_links(wtxn, scope, a, b, |pair| {
        pairs.push(pair);
        true
    })?;
    Ok(LinkingVerdicts { pairs })
}

/// An entity's merge class: its canonical root and every entity merged into
/// it, sorted by id.
struct MergeClass {
    root: EntityId,
    members: Vec<EntityId>,
}

impl MergeClass {
    fn of(
        wtxn: &WriteTransaction,
        scope: RowScope,
        entity: EntityId,
    ) -> Result<Self, EntityOpError> {
        let root = canonical_root(wtxn, entity)?;
        let mut members = entity_merged_from_inside_wtxn(wtxn, scope, root)?.entities;
        members.push(root);
        members.sort_unstable();
        Ok(Self { root, members })
    }

    fn holds(&self, entity: EntityId) -> bool {
        self.members.binary_search(&entity).is_ok()
    }
}

/// The end of `entity`'s `merged_into` chain; `entity` itself when its row
/// is absent.
fn canonical_root(wtxn: &WriteTransaction, entity: EntityId) -> Result<EntityId, EntityOpError> {
    let mut current = entity;
    for _ in 0..=MERGE_REDIRECT_MAX_HOPS {
        let next =
            entity_identity_get_inside_wtxn(wtxn, current)?.and_then(|row| row.merged_into());
        match next {
            Some(next) => current = next,
            None => return Ok(current),
        }
    }
    Err(EntityOpError::MergeRedirectCycle(entity))
}

/// Calls `visit` with each verdict pair linking the classes of `a` and `b`,
/// reading the rows of the smaller class's members, until `visit` returns
/// `false`. A class holds at most `MERGE_FAN_IN_MAX + 1` members.
fn scan_links(
    wtxn: &WriteTransaction,
    scope: RowScope,
    a: EntityId,
    b: EntityId,
    mut visit: impl FnMut((EntityId, EntityId)) -> bool,
) -> Result<(), EntityOpError> {
    let (left, right) = (
        MergeClass::of(wtxn, scope, a)?,
        MergeClass::of(wtxn, scope, b)?,
    );
    if left.root == right.root {
        return Ok(());
    }
    let (small, large) = if left.members.len() <= right.members.len() {
        (left, right)
    } else {
        (right, left)
    };
    debug_assert!(small.members.len() <= MERGE_FAN_IN_MAX + 1);
    let table = wtxn.open_table(ENTITY_DISTINCT_TABLE)?;
    for &member in &small.members {
        for entry in table.range(entity_bounds(scope, member))? {
            let other = EntityId::from_bytes(entry?.0.value().3);
            if large.holds(other) && !visit((member, other)) {
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Removes every verdict naming `entity` in `scope`: it was collected.
/// Returns how many pairs were removed.
///
/// # Errors
/// The storage error redb reports.
pub fn remove_entity(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<usize, EntityOpError> {
    let mut table = wtxn.open_table(ENTITY_DISTINCT_TABLE)?;
    let mut others = Vec::new();
    for entry in table.extract_if(entity_bounds(scope, entity), |_, _| true)? {
        others.push(entry?.0.value().3);
    }
    for &other in &others {
        table.remove((
            scope.namespace_id,
            scope.space_id_bytes,
            other,
            entity.to_bytes(),
        ))?;
    }
    Ok(others.len())
}

/// Removes every verdict of `scope`, for a space purge. Returns the rows
/// removed.
///
/// # Errors
/// The storage error redb reports.
pub fn purge_scope(wtxn: &WriteTransaction, scope: RowScope) -> Result<u64, EntityOpError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut table = wtxn.open_table(ENTITY_DISTINCT_TABLE)?;
    let mut removed = 0;
    for entry in table.extract_if(
        (ns, space, [0; 16], [0; 16])..=(ns, space, [0xFF; 16], [0xFF; 16]),
        |_, _| true,
    )? {
        entry?;
        removed += 1;
    }
    Ok(removed)
}

fn row(scope: RowScope, entity: EntityId, other: EntityId) -> DistinctRow {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        entity.to_bytes(),
        other.to_bytes(),
    )
}

fn entity_bounds(scope: RowScope, entity: EntityId) -> RangeInclusive<DistinctRow> {
    let (ns, space, entity) = (scope.namespace_id, scope.space_id_bytes, entity.to_bytes());
    (ns, space, entity, [0; 16])..=(ns, space, entity, [0xFF; 16])
}
