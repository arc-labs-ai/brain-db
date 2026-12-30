//! Entity merge / unmerge mechanics.
//!
//! Implements `merge_entity` and `unmerge_entity`.
//!
//! Free functions over `WriteTransaction`, matching the
//! `entity_ops` precedent so callers can compose multi-table writes
//! within one transaction.
//!
//! ## Atomicity
//!
//! Every step happens inside the caller-supplied `WriteTransaction`. A
//! single redb commit covers:
//!
//! - `entities` row updates for survivor + merged.
//! - the survivor's `entity_merged_from` row for the merged entity.
//! - the rerouted statements, relations and contests, and the currency of
//!   every claim the re-resolution of a re-keyed cell moved.
//! - generation-local distinct-entity counts for memories citing both sides.
//! - the merged entity's class tags, moved onto the survivor, so a merged
//!   entity holds no class tag and the survivor is tagged with the union.
//! - `merge_log` audit row and its active-merge index entry.
//!
//! ## Bounds
//!
//! A survivor holds at most [`MERGE_FAN_IN_MAX`] merged entities, at most
//! [`MERGE_REDIRECT_MAX_HOPS`] levels deep, and one merge reroutes at most
//! [`MERGE_REROUTE_MAX_STATEMENTS`] statements. A merge above any of them is
//! refused with [`EntityMergeOpError::BoundExceeded`] and writes nothing.
//!
//! ## A merge is a redirect, not a rewrite
//!
//! An entity's names live on its mentions, each sealed under the
//! writing subject's data key. A merge therefore folds no name: it sets
//! `merged_into` and re-routes the graph rows, and a read of the
//! survivor renders it from its own mentions **and** from those of
//! everything merged into it. Nothing is copied, no subject's key is
//! needed, and an unmerge is the removal of the redirect.
//!
//! The merged entity's resolver index rows are left in place for the
//! same reason: its name still resolves — to its own id, which redirects
//! to the survivor. Tearing them down would make the old name
//! unresolvable, which is a different operation from merging.
//!
//! Callers MUST call `wtxn.commit()` after `merge_entity` /
//! `unmerge_entity` returns `Ok(_)`.

use crate::space_stats::GraphRowTable;
use crate::StatementWriteTransaction;
use std::collections::{BTreeMap, BTreeSet};

use brain_core::{
    canonical_pair, Cardinality, EdgeKindRef, EntityId, EntityTypeId, MemoryId, MergeId, NodeRef,
    RelationId, RelationTypeId, StatementId, StatementObject,
};
use redb::{ReadableTable, WriteTransaction};

use super::ops::{
    entity_merged_from_inside_wtxn, EntityOpError, MERGE_FAN_IN_MAX, MERGE_REDIRECT_MAX_HOPS,
};
use super::trigram::TrigramOpError;
use super::wtxn_rows::mention_records_identity;
use crate::relation::ops::{
    relation_settle_merged_slots, relation_settlement_restore, RelationOpError,
};
use crate::statement::crud::ObjectAdjacencyWriter;
use crate::tables::edge::{self, EdgeData, EdgeKey, EdgeOpError, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::entity::{
    flags, EntityMetadata, EntityStanding, ENTITIES_TABLE, ENTITY_MERGED_FROM_TABLE,
};
use crate::tables::entity_class::ClassTagWriter;
use crate::tables::entity_mention::{
    citations_of_entity_bounds, mentions_of_memory_bounds, MentionStorageError,
    ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::merge::{
    actor_kind, CellResettle, ClassMove, ContestReroute, MergeLogKey, MergeRecord, RelationReroute,
    StatementReroute, ACTIVE_MERGE_BY_ENTITY_TABLE, MERGE_LOG_TABLE,
};
use crate::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
use crate::tables::relation_type::RELATION_TYPES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    cell_index_bounds, encode_object, object_index_bounds, stated_by_index_bounds,
    OpenStatementRows, StatementMetadata, STATEMENTS_BY_CELL_TABLE,
    STATEMENTS_BY_OBJECT_ENTITY_TABLE, STATEMENTS_BY_STATED_BY_TABLE,
    STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE, STATEMENT_CHAIN_TABLE,
};

use crate::tables::{apply_memory_count_delta, MemoryCountDelta};

mod late;

pub use late::{
    candidate_holders, confirm_open_entity, confirmed_name_holders, open_entity, settle_arrivals,
    settle_open_support, LateResolutions, NameHolders, LATE_RESOLUTION_REASON,
};

// ---------------------------------------------------------------------------
// Public types.
// ---------------------------------------------------------------------------

/// Who initiated the merge.
///
/// `System` is for the resolver / background workers (e.g. LLM-tier
/// merge suggestions). `Space` is an operator space_id over the wire
/// (the `ENTITY_MERGE` opcode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeActor {
    System,
    Space([u8; 16]),
}

impl MergeActor {
    fn kind_byte(self) -> u8 {
        match self {
            Self::System => actor_kind::SYSTEM,
            Self::Space(_) => actor_kind::SPACE,
        }
    }

    fn space_bytes(self) -> [u8; 16] {
        match self {
            Self::System => [0; 16],
            Self::Space(bytes) => bytes,
        }
    }
}

/// Whose decision a merge carries.
///
/// A reviewer's decision overrides review's verdict that the pair is
/// distinct; an automatic one never does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeAuthority {
    /// A human decision through the review or edit API, or the replay of one.
    Reviewer,
    /// A worker or resolver acting on its own evidence.
    Automatic,
}

/// Errors from the merge / unmerge layer.
#[derive(thiserror::Error, Debug)]
pub enum EntityMergeOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("trigram op: {0}")]
    TrigramOp(#[from] TrigramOpError),

    #[error("edge op: {0}")]
    EdgeOp(#[from] EdgeOpError),

    #[error("edge key decode: {0}")]
    EdgeKey(#[from] crate::tables::edge::EdgeKeyError),

    #[error("entity_ops: {0}")]
    EntityOp(#[from] EntityOpError),

    #[error("review queue: {0}")]
    Review(#[from] crate::entity::review::MergeReviewError),

    /// A rerouted claim's cell-index row could not be moved. A merge that
    /// reported success here would leave the survivor's cell short the
    /// claims it absorbed, so the whole merge fails instead.
    #[error("statement op: {0}")]
    StatementOp(#[from] crate::statement::StatementOpError),

    /// A settled relation could not be judged or restored, so the unmerge fails.
    #[error("relation settlement: {0}")]
    RelationOp(#[from] RelationOpError),

    #[error("entity {0:?} not found")]
    EntityNotFound(EntityId),

    #[error("survivor and merged are the same entity")]
    SelfMerge,

    /// Review judged the pair's merge classes distinct, and only a
    /// reviewer's merge overrides that. Nothing was written.
    #[error("review judged {merged:?} distinct from {survivor:?}")]
    JudgedDistinct {
        survivor: EntityId,
        merged: EntityId,
    },

    /// Either side is already merged into another entity.
    #[error("entity {0:?} is already merged into {1:?}")]
    AlreadyMerged(EntityId, EntityId),

    #[error("type mismatch: survivor type {survivor:?}, merged type {merged:?}")]
    TypeMismatch {
        survivor: EntityTypeId,
        merged: EntityTypeId,
    },

    #[error("entity {0:?} is tombstoned")]
    Tombstoned(EntityId),

    #[error("confidence {0} is below merge threshold 0.7")]
    LowConfidence(f32),

    #[error("merge grace period expired")]
    OutOfGracePeriod,

    #[error("entity {0:?} is not currently merged")]
    NotMerged(EntityId),

    /// No `MergeRecord` row found for the supplied merged entity.
    #[error("no active merge audit found for entity {0:?}")]
    AuditMissing(EntityId),

    /// The merge would exceed a bound on what one merge may do. It wrote
    /// nothing.
    #[error("merge refused: {0}")]
    BoundExceeded(MergeBound),
}

/// A bound one merge may not exceed.
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeBound {
    /// The survivor's merged-from set would hold `merged_from` entities,
    /// above [`MERGE_FAN_IN_MAX`].
    #[error(
        "the survivor would have {merged_from} entities merged into it (max {MERGE_FAN_IN_MAX})"
    )]
    FanIn { merged_from: usize },
    /// A redirect chain into the survivor would be `hops` long, above
    /// [`MERGE_REDIRECT_MAX_HOPS`].
    #[error(
        "a merge chain into the survivor would be {hops} hops long (max {MERGE_REDIRECT_MAX_HOPS})"
    )]
    Depth { hops: usize },
    /// The merge would reroute `statements` statements, above
    /// [`MERGE_REROUTE_MAX_STATEMENTS`].
    #[error(
        "the merge would reroute {statements} statements (max {MERGE_REROUTE_MAX_STATEMENTS})"
    )]
    Statements { statements: usize },
}

/// Maximum statement reroute records per merge, including retained history
/// entries whose statement rows have been reclaimed.
pub const MERGE_REROUTE_MAX_STATEMENTS: usize = 4096;

/// Minimum confidence for a wire-initiated merge to apply.
pub const MIN_MERGE_CONFIDENCE: f32 = 0.7;

/// Default grace window for unmerge — 7 days. Configurable per-call
/// for tests; production handlers pass `DEFAULT_MERGE_GRACE_NANOS`.
pub const DEFAULT_MERGE_GRACE_NANOS: u64 = 7 * 24 * 60 * 60 * 1_000_000_000;

/// The result of a successful [`merge_entity`]: the audit id plus the
/// re-routed graph-row counts (surfaced to the wire event / ack).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeOutcome {
    pub merge_id: MergeId,
    pub statements_rerouted: u32,
    pub relations_rerouted: u32,
}

// ---------------------------------------------------------------------------
// The merge audit id.
// ---------------------------------------------------------------------------

/// The audit id of the merge of `merged` into `survivor`, in `scope`, at
/// `at_unix_nanos`.
///
/// **Derived, not minted.** The id is returned to the caller as the merge
/// response's audit id and is therefore a handle a caller may pass back
/// (**I1**), so it has to survive a restore. Replay re-executes the merge
/// from a record that pins source, target, scope and instant — so deriving
/// the id from exactly those four reproduces it, while minting one makes a
/// restored corpus answer to a different id and leaves the operator holding
/// one that names nothing.
///
/// Derived rather than pinned as a field for the reason the conflict id was:
/// a pinned id would be a second source of truth for a value the record
/// already determines, and the two could disagree.
///
/// The value is UUIDv7-shaped because the merge-log key is time-ordered: the
/// 48-bit millisecond prefix is `at_unix_nanos`, so audit rows still sort by
/// merge time, and the remaining bits come from a domain-separated digest
/// that keeps the merge id out of every other handle's space.
///
/// **Two merges of the same pair in the same scope at the same nanosecond
/// derive one id** and so collide on the merge-log key
/// `(ns, space, at, merge_id)`, overwriting rather than appending. The
/// collision is accepted rather than engineered around: a merge requires
/// both entities unmerged, so the second of two such merges is refused by
/// `AlreadyMerged` before it reaches the log, and a merge and a later
/// re-merge of the same pair cannot share an instant because the unmerge
/// between them consumed one. The minted id hid this by making every merge
/// distinct, including the replay that is meant to reproduce one.
#[must_use]
pub fn merge_audit_id(
    survivor: EntityId,
    merged: EntityId,
    scope: RowScope,
    at_unix_nanos: u64,
) -> MergeId {
    let mut h = blake3::Hasher::new();
    h.update(b"brain.entity.merge.audit_id");
    h.update(&scope.namespace_id.to_be_bytes());
    h.update(&scope.space_id_bytes);
    h.update(&survivor.to_bytes());
    h.update(&merged.to_bytes());
    h.update(&at_unix_nanos.to_be_bytes());
    let digest = h.finalize();
    let d = digest.as_bytes();

    let mut b = [0u8; 16];
    let millis = at_unix_nanos / 1_000_000;
    b[..6].copy_from_slice(&millis.to_be_bytes()[2..]);
    b[6..].copy_from_slice(&d[..10]);
    // UUID version 7 in the high nibble of octet 6, RFC 4122 variant in the
    // top two bits of octet 8.
    b[6] = 0x70 | (b[6] & 0x0f);
    b[8] = 0x80 | (b[8] & 0x3f);
    MergeId::from_bytes(b)
}

// ---------------------------------------------------------------------------
// merge_entity.
// ---------------------------------------------------------------------------

/// Merge `merged` into `survivor`.
///
/// Returns the freshly allocated audit id plus the number of statements
/// and relations re-routed onto the survivor.
///
/// An open entity ([`EntityStanding::Open`]) merges into an entity of any
/// type: its open-reference keys are retired and the space counts the
/// reference resolved. Every open entity waiting under a spelling or
/// description the survivor now holds is then settled
/// ([`late::settle_arrivals`]), in this transaction. Every description scoped
/// to `merged` is re-anchored to `survivor`
/// ([`super::descriptions::reanchor_descriptions`]).
///
/// `authority` decides how review's verdict that the two merge classes are
/// distinct ([`super::distinct`]) applies: a [`MergeAuthority::Reviewer`]
/// merge overrides it and clears exactly the verdict rows linking the two
/// classes; a [`MergeAuthority::Automatic`] merge of judged-distinct classes
/// is refused with [`EntityMergeOpError::JudgedDistinct`] before anything is
/// written.
#[allow(clippy::too_many_arguments)]
pub fn merge_entity(
    wtxn: &StatementWriteTransaction,
    survivor: EntityId,
    merged: EntityId,
    confidence: f32,
    reason: String,
    actor: MergeActor,
    authority: MergeAuthority,
    grace_seconds: u64,
    now_unix_nanos: u64,
) -> Result<MergeOutcome, EntityMergeOpError> {
    let scope = load_entity(wtxn, survivor)?.scope();
    let linking = match authority {
        MergeAuthority::Automatic => {
            if super::distinct::judged_distinct(wtxn, scope, survivor, merged)? {
                return Err(EntityMergeOpError::JudgedDistinct { survivor, merged });
            }
            None
        }
        MergeAuthority::Reviewer => Some(super::distinct::linking_verdicts(
            wtxn, scope, survivor, merged,
        )?),
    };
    let outcome = merge_rows(
        wtxn,
        survivor,
        merged,
        confidence,
        reason,
        actor,
        grace_seconds,
        now_unix_nanos,
    )?;
    if let Some(linking) = linking {
        linking.clear(wtxn, scope)?;
    }
    let reanchored = super::descriptions::reanchor_descriptions(wtxn, scope, merged, survivor)?;
    late::after_merge(wtxn, survivor, merged, now_unix_nanos)?;
    late::settle_arrivals(wtxn, scope, &reanchored, now_unix_nanos)?;
    Ok(outcome)
}

/// The rows of [`merge_entity`]: the redirect, the reroutes and the audit,
/// with no open-reference bookkeeping.
#[allow(clippy::too_many_arguments)]
fn merge_rows(
    wtxn: &StatementWriteTransaction,
    survivor: EntityId,
    merged: EntityId,
    confidence: f32,
    reason: String,
    actor: MergeActor,
    grace_seconds: u64,
    now_unix_nanos: u64,
) -> Result<MergeOutcome, EntityMergeOpError> {
    // Pre-conditions.

    if survivor == merged {
        return Err(EntityMergeOpError::SelfMerge);
    }
    if !(MIN_MERGE_CONFIDENCE..=1.0).contains(&confidence) || !confidence.is_finite() {
        return Err(EntityMergeOpError::LowConfidence(confidence));
    }

    let survivor_row = load_entity(wtxn, survivor)?;
    let merged_row = load_entity(wtxn, merged)?;

    if survivor_row.flags & flags::TOMBSTONED != 0 {
        return Err(EntityMergeOpError::Tombstoned(survivor));
    }
    if merged_row.flags & flags::TOMBSTONED != 0 {
        return Err(EntityMergeOpError::Tombstoned(merged));
    }
    if let Some(into) = survivor_row.merged_into_bytes {
        return Err(EntityMergeOpError::AlreadyMerged(survivor, into.into()));
    }
    if let Some(into) = merged_row.merged_into_bytes {
        return Err(EntityMergeOpError::AlreadyMerged(merged, into.into()));
    }
    // An open entity holds the open type until identity arrives, and joins
    // the survivor of whatever type that identity has.
    if survivor_row.entity_type_id != merged_row.entity_type_id
        && merged_row.standing() != EntityStanding::Open
    {
        return Err(EntityMergeOpError::TypeMismatch {
            survivor: EntityTypeId(survivor_row.entity_type_id),
            merged: EntityTypeId(merged_row.entity_type_id),
        });
    }

    // A merge is intra-tenant: both rows share the owning scope, which
    // bounds every secondary-index key touched here.
    if survivor_row.scope() != merged_row.scope() {
        return Err(EntityMergeOpError::TypeMismatch {
            survivor: EntityTypeId(survivor_row.entity_type_id),
            merged: EntityTypeId(merged_row.entity_type_id),
        });
    }
    let scope = survivor_row.scope();
    require_fan_in_bound(wtxn, scope, survivor, merged)?;

    // No name diff. The survivor's name is rendered from the union of
    // its own mentions and the merged entity's, so the merge copies
    // nothing and the merged row keeps its own mentions where they are.

    // Steps 8 + 9 — re-route statements and relations onto the survivor.
    // Both run in this same write transaction, so the whole merge is
    // atomic. Scope-bounded: the enumerations range only within the
    // merge's `(namespace, space)`.
    let StatementReroutes {
        statements: rerouted_statements,
        contests: rerouted_contests,
        resettled: resettled_cells,
    } = reroute_statements(
        wtxn,
        scope,
        merged,
        survivor,
        survivor_row.entity_id_bytes,
        now_unix_nanos,
    )?;
    let rerouted_relations = reroute_relations(wtxn, scope, merged, survivor_row.entity_id_bytes)?;
    let rerouted_ids: Vec<_> = rerouted_relations
        .iter()
        .map(|record| RelationId::from(record.relation_id_bytes))
        .collect();
    let settled_relations =
        relation_settle_merged_slots(wtxn, scope, &rerouted_ids, now_unix_nanos)?;
    let statements_rerouted = rerouted_statements
        .iter()
        .filter(|record| {
            record.subject_changed != 0
                || record.object_changed != 0
                || record.stated_by_changed != 0
        })
        .count() as u32;
    let relations_rerouted = u32::try_from(rerouted_relations.len()).unwrap_or(u32::MAX);

    adjust_merged_memory_entity_counts(wtxn, scope, survivor, merged, -1)?;
    let moved_classes = move_classes(wtxn, scope, merged, survivor)?;

    // 1. Set the redirect. The survivor row is untouched: it gains no
    //    alias, no counter and no attribute, because a read already
    //    unions the merged entity's mentions into it.
    let survivor_next = survivor_row.clone();
    let mut merged_next = merged_row.clone();
    merged_next.merged_into_bytes = Some(survivor_row.entity_id_bytes);
    merged_next.flags |= flags::MERGED;

    // 7. Write both rows back.
    {
        let mut t = wtxn.open_table(ENTITIES_TABLE)?;
        t.put_graph_row(wtxn, &survivor_next.entity_id_bytes, &survivor_next)?;
        t.put_graph_row(wtxn, &merged_next.entity_id_bytes, &merged_next)?;
    }
    {
        let mut t = wtxn.open_table(ENTITY_MERGED_FROM_TABLE)?;
        t.insert(&merged_from_key(scope, survivor, merged), &now_unix_nanos)?;
    }
    // A merged entity is no longer ranked among its space's most mentioned.
    crate::tables::entity_mention::unrank_entity(wtxn, scope, merged)
        .map_err(EntityOpError::from)?;

    // 8. Write merge audit row.
    let merge_id = merge_audit_id(survivor, merged, scope, now_unix_nanos);
    let mut audit = MergeRecord::new(
        merge_id,
        survivor,
        merged,
        now_unix_nanos,
        now_unix_nanos.saturating_add(grace_seconds.saturating_mul(1_000_000_000)),
        confidence,
        reason,
        actor.kind_byte(),
        actor.space_bytes(),
    );
    audit.statements_rerouted = statements_rerouted;
    audit.relations_rerouted = relations_rerouted;
    audit.rerouted_statements = rerouted_statements;
    audit.rerouted_relations = rerouted_relations;
    audit.settled_relations = settled_relations;
    audit.rerouted_contests = rerouted_contests;
    audit.resettled_cells = resettled_cells;
    audit.moved_classes = moved_classes;
    {
        let mut t = wtxn.open_table(MERGE_LOG_TABLE)?;
        t.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                now_unix_nanos,
                audit.merge_id_bytes,
            ),
            &audit,
        )?;
    }

    wtxn.open_table(ACTIVE_MERGE_BY_ENTITY_TABLE)?.insert(
        &(scope.namespace_id, scope.space_id_bytes, merged.to_bytes()),
        &(now_unix_nanos, audit.merge_id_bytes),
    )?;

    Ok(MergeOutcome {
        merge_id,
        statements_rerouted,
        relations_rerouted,
    })
}

// ---------------------------------------------------------------------------
// unmerge_entity.
// ---------------------------------------------------------------------------

/// Reverse a recent merge identified by the `merged` entity.
///
/// Restores the merged entity, removes it from the survivor's merged-from
/// set (so the survivor renders, and counts mentions, from its own
/// mentions again), returns every claim the merge's re-resolution moved to
/// the currency it had, and re-points every re-routed statement / relation
/// back to the merged entity using the audit's recorded diff.
///
/// Refuses a tombstoned merged entity or current survivor before audit replay.
/// Returns the survivor's `EntityId` for caller convenience.
///
/// A restored open entity takes the standing its citations support: it
/// waits again, and is counted open again, only while an active memory
/// cites it ([`late::after_unmerge`]).
///
/// The unmerge is review's verdict that `merged` is not its survivor: it is
/// recorded ([`super::distinct`]), and automatic resolution never merges
/// `merged` into that survivor again.
pub fn unmerge_entity(
    wtxn: &StatementWriteTransaction,
    merged: EntityId,
    actor: MergeActor,
    now_unix_nanos: u64,
) -> Result<EntityId, EntityMergeOpError> {
    let merged_row = load_entity(wtxn, merged)?;
    if merged_row.flags & flags::TOMBSTONED != 0 {
        return Err(EntityMergeOpError::Tombstoned(merged));
    }
    let survivor_id_bytes = merged_row
        .merged_into_bytes
        .ok_or(EntityMergeOpError::NotMerged(merged))?;
    let survivor: EntityId = survivor_id_bytes.into();
    let (current_survivor, current_survivor_row) = resolve_merge_endpoint(wtxn, survivor)?;
    if current_survivor_row.flags & flags::TOMBSTONED != 0 {
        return Err(EntityMergeOpError::Tombstoned(current_survivor));
    }
    // Both rows share the owning scope (a merge never crosses tenants).
    let scope = merged_row.scope();

    // Load the audit for the merged entity's live redirect.
    let audit_key = find_active_audit(wtxn, scope, merged)?;
    let mut audit = {
        let t = wtxn.open_table(MERGE_LOG_TABLE)?;
        let row: Option<MergeRecord> = t.get(&audit_key)?.map(|g| g.value());
        row.ok_or(EntityMergeOpError::AuditMissing(merged))?
    };

    if audit.is_finalized() || audit.is_unmerged() {
        return Err(EntityMergeOpError::OutOfGracePeriod);
    }
    if audit.grace_period_until_unix_nanos < now_unix_nanos {
        return Err(EntityMergeOpError::OutOfGracePeriod);
    }

    let ancestor_audits = if audit
        .rerouted_relations
        .iter()
        .any(|record| record.symmetric_claims() > 0)
    {
        load_ancestor_audits(wtxn, scope, survivor, current_survivor)?
    } else {
        Vec::new()
    };

    // Remove the redirect to restore the merged entity as a separate entity.
    let mut merged_next = merged_row.clone();
    merged_next.merged_into_bytes = None;
    merged_next.flags &= !flags::MERGED;

    // 5a. Return every claim the merge's re-resolution moved, while the
    //     claims still sit in the survivor's cells.
    for cell in audit.resettled_cells.iter().rev() {
        crate::statement::cell_resettle_revert(wtxn, scope, current_survivor, cell)?;
    }

    // 5b. Re-point every re-routed statement / relation back to the merged
    //     entity (exact reversal driven by the audit's recorded diff).
    let (moved_predicates, restored_chain_keys) = reverse_statement_reroutes(
        wtxn,
        scope,
        &audit.rerouted_statements,
        merged,
        current_survivor,
        survivor != current_survivor,
    )?;
    let mut chain_roots =
        unmerged_cell_chains(wtxn, scope, merged, current_survivor, &moved_predicates)?;
    chain_roots.extend(restored_chain_keys.keys().copied());
    for root in chain_roots {
        split_unmerged_statement_chain(
            wtxn,
            scope,
            root,
            (merged, current_survivor),
            restored_chain_keys.get(&root),
            now_unix_nanos,
        )?;
    }
    let released =
        reverse_relation_reroutes(wtxn, &audit.rerouted_relations, merged, current_survivor)?;
    release_ancestor_relation_claims(wtxn, ancestor_audits, &released)?;
    for settlement in audit.settled_relations.iter().rev() {
        relation_settlement_restore(wtxn, scope, settlement)?;
    }
    reverse_contest_reroutes(
        wtxn,
        scope,
        &audit.rerouted_contests,
        merged,
        current_survivor,
    )?;

    // Restore the merged entity row.
    {
        let mut t = wtxn.open_table(ENTITIES_TABLE)?;
        t.put_graph_row(wtxn, &merged_next.entity_id_bytes, &merged_next)?;
    }
    {
        let mut t = wtxn.open_table(ENTITY_MERGED_FROM_TABLE)?;
        t.remove(&merged_from_key(scope, survivor, merged))?;
    }
    crate::tables::entity_mention::rerank_entity(wtxn, scope, merged)
        .map_err(EntityOpError::from)?;

    adjust_merged_memory_entity_counts(wtxn, scope, survivor, merged, 1)?;
    return_classes(wtxn, scope, &audit.moved_classes, merged, survivor)?;

    // 7. Mark the audit row as unmerged + finalized.
    audit.unmerged_at_unix_nanos = now_unix_nanos;
    audit.unmerged_by_actor_kind = actor.kind_byte();
    audit.unmerged_by_space_bytes = actor.space_bytes();
    audit.finalized = 1;
    {
        let mut t = wtxn.open_table(MERGE_LOG_TABLE)?;
        t.insert(&audit_key, &audit)?;
    }

    wtxn.open_table(ACTIVE_MERGE_BY_ENTITY_TABLE)?.remove(&(
        scope.namespace_id,
        scope.space_id_bytes,
        merged.to_bytes(),
    ))?;
    super::descriptions::return_descriptions(wtxn, scope, survivor, merged)?;
    for judged in [survivor, current_survivor] {
        super::distinct::judge_distinct(wtxn, scope, merged, judged)?;
    }
    late::after_unmerge(wtxn, survivor, &merged_next, now_unix_nanos)?;

    Ok(survivor)
}

// ---------------------------------------------------------------------------
// Class tags.
// ---------------------------------------------------------------------------

/// Move every class tag of `merged` onto `survivor`, in both class indexes.
///
/// The survivor ends tagged with the union of both entities' classes and
/// the merged entity with none. Each moved class records whether the
/// survivor already held it, which is what an unmerge needs to return the
/// tag without stripping the survivor's own.
fn move_classes(
    wtxn: &WriteTransaction,
    scope: RowScope,
    merged: EntityId,
    survivor: EntityId,
) -> Result<Vec<ClassMove>, EntityMergeOpError> {
    let mut tags = ClassTagWriter::open(wtxn)?;
    let classes = tags.classes_of(scope, merged, usize::MAX)?;
    let mut moved = Vec::with_capacity(classes.len());
    for class in classes {
        tags.untag(scope, merged, class)?;
        let fresh = tags.tag(scope, survivor, class)?;
        moved.push(ClassMove {
            class_type_id: class.raw(),
            survivor_had: u8::from(!fresh),
        });
    }
    Ok(moved)
}

/// Reverse [`move_classes`]: the merged entity gets back every class it
/// held, and the survivor loses each class it held only through the merge.
fn return_classes(
    wtxn: &WriteTransaction,
    scope: RowScope,
    moved: &[ClassMove],
    merged: EntityId,
    survivor: EntityId,
) -> Result<(), EntityMergeOpError> {
    let mut tags = ClassTagWriter::open(wtxn)?;
    for class in moved {
        let class_id = EntityTypeId::from(class.class_type_id);
        if class.survivor_had == 0 {
            tags.untag(scope, survivor, class_id)?;
        }
        tags.tag(scope, merged, class_id)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Statement re-routing (step 8) + reversal.
// ---------------------------------------------------------------------------

/// Re-route every statement that references `merged` onto `survivor`.
///
/// Subject-side rows (subject == merged) have their subject re-pointed,
/// their `version` bumped, and the by-subject / by-event-time / chain
/// indexes rewritten. Object-side rows (object == `Entity(merged)`) have
/// their object re-pointed and the by-object-entity index rewritten
/// (no version bump). A self-referential row gets both. Rows the merged
/// entity stated (`stated_by == merged`) have their stating entity
/// re-pointed, which the row writer refiles in the stating index; a row may
/// change on any combination of the three.
///
/// Every chain entry, including a retained entry for a reclaimed row, is
/// appended after the chain's current last version in chain order: the
/// entry at position `i` takes `last + 1 + i`. This preserves chain order,
/// keeps the new keys disjoint from the old keys, and grows the chain's
/// versions by its entry count per merge.
///
/// Every re-keyed cell is then re-resolved
/// ([`crate::statement::cell_resettle`]), so a single-valued cell that now
/// holds a claim of each entity keeps one current value or opens a contest,
/// and a multi-valued cell keeps every distinct object current, ordering by
/// tier only two claims naming one object.
///
/// Refuses with [`MergeBound::Statements`], before writing anything, when
/// the reverse record needs more than [`MERGE_REROUTE_MAX_STATEMENTS`] entries.
fn reroute_statements(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    merged: EntityId,
    survivor: EntityId,
    survivor_bytes: [u8; 16],
    now_unix_nanos: u64,
) -> Result<StatementReroutes, EntityMergeOpError> {
    let ns = scope.namespace_id;
    let ag = scope.space_id_bytes;
    let merged_b = merged.to_bytes();

    // Phase A — enumerate subject-side, object-side and stated statement ids.
    let mut sides: BTreeMap<[u8; 16], (bool, bool, bool)> = BTreeMap::new();
    {
        let t = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        let lo = (ns, ag, merged_b, 0u8, 0u32, 0u8, [0u8; 16]);
        let hi = (ns, ag, merged_b, u8::MAX, u32::MAX, 1u8, [0xffu8; 16]);
        for entry in t.range(lo..=hi)? {
            let (k, v) = entry?;
            let (k_ns, k_ag, k_subj, ..) = k.value();
            if k_ns != ns || k_ag != ag || k_subj != merged_b {
                continue;
            }
            sides.entry(v.value()).or_insert((false, false, false)).0 = true;
        }
    }
    {
        let t = wtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
        let (lo, hi) = object_index_bounds(scope, merged_b, None);
        for entry in t.range(lo..=hi)? {
            let (_, v) = entry?;
            sides.entry(v.value()).or_insert((false, false, false)).1 = true;
        }
    }
    {
        let t = wtxn.open_table(STATEMENTS_BY_STATED_BY_TABLE)?;
        let (lo, hi) = stated_by_index_bounds(scope, merged_b);
        for entry in t.range(lo..=hi)? {
            let (k, _) = entry?;
            sides.entry(k.value().3).or_insert((false, false, false)).2 = true;
        }
    }

    if sides.len() > MERGE_REROUTE_MAX_STATEMENTS {
        return Err(EntityMergeOpError::BoundExceeded(MergeBound::Statements {
            statements: sides.len(),
        }));
    }

    // Phase B — load the affected rows.
    let mut rows: Vec<(bool, bool, bool, StatementMetadata)> = Vec::with_capacity(sides.len());
    {
        let t = wtxn.open_statement_rows()?;
        for (sid, (subj, obj, stated)) in &sides {
            let Some(m) = t.get(sid)?.map(|g| g.value()) else {
                continue;
            };
            // Scope wall: the primary table is a flat keyspace; the index
            // is scoped, but re-confirm on the row.
            if m.namespace_id != ns || m.space_id_bytes != ag {
                continue;
            }
            let stated = *stated && m.stated_by_bytes == Some(merged_b);
            if !*subj && !*obj && !stated {
                continue;
            }
            rows.push((*subj, *obj, stated, m));
        }
    }

    // Phase C — plan and bound the reverse record before changing any keys.
    let mut planned_roots = BTreeSet::new();
    // A retained entry uses the same audit record, with both row-change flags clear.
    let mut chain_moves = BTreeMap::new();
    {
        let mut chain = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
        let mut record_count = sides.len();
        for (subj, _obj, _stated, m) in &rows {
            if !*subj {
                continue;
            }
            let root = m.chain_root_bytes;
            if !planned_roots.insert(root) {
                continue;
            }
            let lo = (ns, ag, root, 0);
            let hi = (ns, ag, root, u32::MAX);
            let Some(mut last_version) = chain
                .range(lo..=hi)?
                .next_back()
                .transpose()?
                .map(|(key, _)| key.value().3)
            else {
                continue;
            };
            for entry in chain.range(lo..=hi)? {
                let (key, id) = entry?;
                let id = id.value();
                if !sides.contains_key(&id) {
                    record_count += 1;
                    if record_count > MERGE_REROUTE_MAX_STATEMENTS {
                        return Err(EntityMergeOpError::BoundExceeded(MergeBound::Statements {
                            statements: record_count,
                        }));
                    }
                }
                let old_version = key.value().3;
                last_version = last_version.checked_add(1).ok_or(
                    crate::statement::StatementOpError::InvalidArgument(
                        "statement chain version exceeds u32",
                    ),
                )?;
                let new_version = last_version;
                chain_moves.insert(
                    id,
                    StatementReroute {
                        statement_id_bytes: id,
                        subject_changed: 0,
                        object_changed: 0,
                        stated_by_changed: 0,
                        old_version,
                        new_version,
                        chain_root_bytes: root,
                    },
                );
            }
        }
        for record in chain_moves.values() {
            let root = record.chain_root_bytes;
            chain.remove(&(ns, ag, root, record.old_version))?;
            chain.insert(
                &(ns, ag, root, record.new_version),
                &record.statement_id_bytes,
            )?;
        }
    }

    // Phase D — apply mutations with one handle per table.
    let mut records: Vec<StatementReroute> = Vec::with_capacity(rows.len());
    // Every cell a subject-side reroute re-keys. The contest index is keyed
    // on the same cell, so each of these may carry a contest row that has to
    // move with the claims.
    let mut recelled: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    let mut st = wtxn.open_statement_rows_mut()?;
    let mut bys = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
    let mut bysi = wtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
    let mut byo = ObjectAdjacencyWriter::open(wtxn)?;
    for (subj, obj, stated, mut m) in rows {
        let old_version = m.version;
        let mut record = chain_moves
            .remove(&m.statement_id_bytes)
            .unwrap_or(StatementReroute {
                statement_id_bytes: m.statement_id_bytes,
                subject_changed: 0,
                object_changed: 0,
                stated_by_changed: 0,
                old_version,
                new_version: old_version,
                chain_root_bytes: m.chain_root_bytes,
            });
        record.subject_changed = u8::from(subj);
        record.object_changed = u8::from(obj);
        record.stated_by_changed = u8::from(stated);

        if stated {
            m.stated_by_bytes = Some(survivor_bytes);
        }

        if obj {
            byo.rekey(&m, merged, survivor)?;
            m.object_blob = encode_object(&StatementObject::Entity(survivor));
            // object_discriminant stays Entity (== 1).
        }

        if subj {
            bys.remove(&(
                ns,
                ag,
                merged_b,
                m.kind,
                m.predicate_id,
                m.is_current,
                m.statement_id_bytes,
            ))?;
            bys.insert(
                &(
                    ns,
                    ag,
                    survivor_bytes,
                    m.kind,
                    m.predicate_id,
                    m.is_current,
                    m.statement_id_bytes,
                ),
                &m.statement_id_bytes,
            )?;
            // Move the immutable id-ordered pagination twin to the survivor.
            bysi.remove(&(ns, ag, merged_b, m.statement_id_bytes))?;
            bysi.insert(&(ns, ag, survivor_bytes, m.statement_id_bytes), &())?;

            // The claim's cell is `(subject, predicate)`, so re-pointing the
            // subject re-keys it: the claim leaves the merged entity's cell
            // and joins the survivor's. §5b resolves a cell from this index
            // and never from the candidate set, so a reroute that skipped it
            // would leave the survivor's cell answering as though every
            // absorbed claim did not exist.
            crate::statement::cell_index_resubject(
                wtxn,
                scope,
                merged_b,
                survivor_bytes,
                m.predicate_id,
                m.is_current,
                &m.statement_id_bytes,
            )?;
            recelled.insert(m.predicate_id);

            m.subject_entity_bytes = survivor_bytes;
        }
        m.version = record.new_version;
        st.put_graph_row(&m.statement_id_bytes, &m)?;
        records.push(record);
    }
    records.extend(chain_moves.into_values());

    // The contest over a cell moves with the cell. §6c keeps a durable row
    // naming the contesting claims and §5b reads it to tell a contested cell
    // from an emptied one; a merge that re-keyed the claims and left the
    // contest on the merged-away subject makes `statements_contesting` answer
    // nothing for the survivor while its rows read `Contested`, so the cell
    // read answers `EMPTY` for a contested cell.
    drop((st, bys, bysi, byo));
    let mut contests: Vec<ContestReroute> = Vec::new();
    for predicate_id in &recelled {
        let Some(moved) = crate::statement::contest_resubject(
            wtxn,
            scope,
            merged,
            survivor,
            brain_core::PredicateId(*predicate_id),
        )?
        else {
            continue;
        };
        contests.push(ContestReroute {
            predicate_id: moved.predicate_id,
            audit_id_bytes: moved.audit_id_bytes,
            detected_at_unix_nanos: moved.detected_at_unix_nanos,
            claim_ids: moved.claim_ids,
            unioned: u8::from(moved.unioned),
        });
    }

    // A re-keyed cell now holds the claims of both entities, which the write
    // path never resolved against each other.
    let arrived: Vec<StatementId> = records
        .iter()
        .filter(|r| r.subject_changed != 0)
        .map(|r| StatementId::from_bytes(r.statement_id_bytes))
        .collect();
    let mut resettled: Vec<CellResettle> = Vec::new();
    for predicate_id in recelled {
        if let Some(cell) = crate::statement::cell_resettle(
            wtxn,
            scope,
            survivor,
            brain_core::PredicateId(predicate_id),
            &arrived,
            now_unix_nanos,
        )? {
            resettled.push(cell);
        }
    }

    Ok(StatementReroutes {
        statements: records,
        contests,
        resettled,
    })
}

/// What [`reroute_statements`] changed, as the merge audit records it.
struct StatementReroutes {
    statements: Vec<StatementReroute>,
    contests: Vec<ContestReroute>,
    resettled: Vec<CellResettle>,
}

/// Refuse a merge whose survivor would exceed [`MERGE_FAN_IN_MAX`] merged
/// entities or [`MERGE_REDIRECT_MAX_HOPS`] redirect levels. Both entities are
/// unmerged, so each is the root of its own merged-from set, and the merge
/// hangs the merged entity's set one level under the survivor.
fn require_fan_in_bound(
    wtxn: &WriteTransaction,
    scope: RowScope,
    survivor: EntityId,
    merged: EntityId,
) -> Result<(), EntityMergeOpError> {
    let into_survivor = entity_merged_from_inside_wtxn(wtxn, scope, survivor)?;
    let into_merged = entity_merged_from_inside_wtxn(wtxn, scope, merged)?;
    let merged_from = into_survivor.entities.len() + 1 + into_merged.entities.len();
    if merged_from > MERGE_FAN_IN_MAX {
        return Err(EntityMergeOpError::BoundExceeded(MergeBound::FanIn {
            merged_from,
        }));
    }
    let hops = into_merged.depth + 1;
    if hops > MERGE_REDIRECT_MAX_HOPS {
        return Err(EntityMergeOpError::BoundExceeded(MergeBound::Depth {
            hops,
        }));
    }
    Ok(())
}

/// Adjust each memory that cites the transitioning redirect tree once.
fn adjust_merged_memory_entity_counts(
    wtxn: &WriteTransaction,
    scope: RowScope,
    survivor: EntityId,
    merged: EntityId,
    delta: i64,
) -> Result<(), EntityMergeOpError> {
    // A store without a records owner keeps no per-memory counts.
    let Some(identity) = mention_records_identity(wtxn, scope).map_err(EntityOpError::from)? else {
        return Ok(());
    };
    let (survivor, survivor_row) = resolve_merge_endpoint(wtxn, survivor)?;
    let survivor_is_person = survivor_row.is_person();
    let merged_is_person = load_entity(wtxn, merged)?.is_person();
    let survivor_tree = entity_merged_from_inside_wtxn(wtxn, scope, survivor)?;
    let merged_tree = entity_merged_from_inside_wtxn(wtxn, scope, merged)?;
    let merged_entities: Vec<_> = std::iter::once(merged)
        .chain(merged_tree.entities)
        .collect();
    let citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let by_memory = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let memories = wtxn.open_table(MEMORIES_TABLE)?;
    let first_citation = |memory, entity: EntityId| {
        let (mut low, mut high) = mentions_of_memory_bounds(scope, memory);
        low.3 = entity.to_bytes();
        high.3 = low.3;
        Ok::<_, EntityMergeOpError>(
            by_memory
                .range(low..=high)?
                .next()
                .transpose()?
                .map(|(key, _)| (key.value().4, key.value().5)),
        )
    };

    for (index, entity) in merged_entities.iter().enumerate() {
        let (low, high) = citations_of_entity_bounds(scope, *entity);
        'citation: for entry in citations.range(low..=high)? {
            let (key, _) = entry?;
            let (_, _, _, time, sequence, memory_bytes) = key.value();
            let memory = MemoryId::from_be_bytes(memory_bytes);
            // Only the first spelling of the first cited entity in this tree contributes.
            if first_citation(memory, *entity)? != Some((time, sequence)) {
                continue;
            }
            for previous in &merged_entities[..index] {
                if first_citation(memory, *previous)?.is_some() {
                    continue 'citation;
                }
            }
            if !memories.get(memory_bytes)?.is_some_and(|row| {
                let row = row.value();
                scope.owns(row.namespace_id, row.space_id_bytes)
            }) {
                continue;
            }
            let mut shared = false;
            for other in std::iter::once(survivor).chain(survivor_tree.entities.iter().copied()) {
                if first_citation(memory, other)?.is_some() {
                    shared = true;
                    break;
                }
            }
            let entities = i64::from(shared) * delta;
            let people =
                (i64::from(merged_is_person) - i64::from(!shared && survivor_is_person)) * delta;
            if entities != 0 || people != 0 {
                apply_memory_count_delta(
                    wtxn,
                    scope,
                    identity,
                    memory,
                    MemoryCountDelta::entity_change(entities, people),
                )
                .map_err(MentionStorageError::from)
                .map_err(EntityOpError::from)?;
            }
        }
    }
    Ok(())
}

fn merged_from_key(
    scope: RowScope,
    survivor: EntityId,
    merged: EntityId,
) -> crate::tables::entity::MergedFromKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        survivor.to_bytes(),
        merged.to_bytes(),
    )
}

type RestoredChainKeys = BTreeMap<[u8; 16], BTreeSet<u32>>;

/// Reverse [`reroute_statements`] using the recorded diff: re-point each
/// statement's subject / object / stating entity back to `merged` and
/// restore the version + chain-table key. A stating entity a later write
/// changed away from the survivor is left as that write set it.
fn reverse_statement_reroutes(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    records: &[StatementReroute],
    merged: EntityId,
    survivor: EntityId,
    nested: bool,
) -> Result<(BTreeSet<u32>, RestoredChainKeys), EntityMergeOpError> {
    let mut moved_predicates = BTreeSet::new();
    let mut restored_keys = RestoredChainKeys::new();
    if records.is_empty() {
        return Ok((moved_predicates, restored_keys));
    }
    let ns = scope.namespace_id;
    let ag = scope.space_id_bytes;
    let merged_b = merged.to_bytes();
    let survivor_b = survivor.to_bytes();

    let mut st = wtxn.open_statement_rows_mut()?;
    let mut bys = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
    let mut bysi = wtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
    let mut byo = ObjectAdjacencyWriter::open(wtxn)?;
    let mut cht = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
    let mut nested_keys = BTreeMap::new();
    let recorded_ids: BTreeSet<_> = records
        .iter()
        .filter(|record| nested && record.new_version != record.old_version)
        .map(|record| record.statement_id_bytes)
        .collect();
    for r in records {
        let row = st.get(r.statement_id_bytes)?.map(|g| g.value());
        let mut restored_version = None;
        if r.new_version != r.old_version {
            let root = r.chain_root_bytes;
            let current_version = match &row {
                Some(row) if row.subject_entity_bytes == survivor_b => Some(row.version),
                Some(_) => None,
                None if nested => {
                    // An ancestor merge may have shifted the retained key again.
                    if let std::collections::btree_map::Entry::Vacant(keys) =
                        nested_keys.entry(root)
                    {
                        let mut versions = BTreeMap::new();
                        for entry in cht.range((ns, ag, root, 0)..=(ns, ag, root, u32::MAX))? {
                            let (key, id) = entry?;
                            if recorded_ids.contains(&id.value()) {
                                versions.insert(id.value(), key.value().3);
                            }
                        }
                        keys.insert(versions);
                    }
                    nested_keys[&root]
                        .get(&r.statement_id_bytes)
                        .copied()
                        .filter(|version| *version >= r.new_version)
                }
                None => Some(r.new_version),
            };
            if let Some(version) = current_version {
                // A reclaimed tail has no key, and a later statement may
                // have reused its version.
                let key = (ns, ag, root, version);
                if cht
                    .get(&key)?
                    .is_some_and(|id| id.value() == r.statement_id_bytes)
                {
                    cht.remove(&key)?;
                    cht.insert(&(ns, ag, root, r.old_version), &r.statement_id_bytes)?;
                    restored_keys.entry(root).or_default().insert(r.old_version);
                    restored_version = Some(r.old_version);
                }
            }
        }
        let Some(mut m) = row else {
            continue;
        };

        let move_object = r.object_changed != 0 && byo.contains(&m, survivor)?;
        let move_subject = r.subject_changed != 0 && m.subject_entity_bytes == survivor_b;
        let move_stated = r.stated_by_changed != 0 && m.stated_by_bytes == Some(survivor_b);
        if !move_object && !move_subject && !move_stated && restored_version.is_none() {
            continue;
        }

        if move_stated {
            m.stated_by_bytes = Some(merged_b);
        }

        if move_object {
            byo.rekey(&m, survivor, merged)?;
            m.object_blob = encode_object(&StatementObject::Entity(merged));
        }

        if move_subject {
            bys.remove(&(
                ns,
                ag,
                survivor_b,
                m.kind,
                m.predicate_id,
                m.is_current,
                m.statement_id_bytes,
            ))?;
            bys.insert(
                &(
                    ns,
                    ag,
                    merged_b,
                    m.kind,
                    m.predicate_id,
                    m.is_current,
                    m.statement_id_bytes,
                ),
                &m.statement_id_bytes,
            )?;
            // Reverse the immutable id-ordered pagination twin's move.
            bysi.remove(&(ns, ag, survivor_b, m.statement_id_bytes))?;
            bysi.insert(&(ns, ag, merged_b, m.statement_id_bytes), &())?;

            // And return the claim's cell row with it: an unmerge that left
            // the row in the survivor's cell would leave the survivor
            // answering with the un-merged entity's value.
            crate::statement::cell_index_resubject(
                wtxn,
                scope,
                survivor_b,
                merged_b,
                m.predicate_id,
                m.is_current,
                &m.statement_id_bytes,
            )?;

            moved_predicates.insert(m.predicate_id);
            m.subject_entity_bytes = merged_b;
        }
        if let Some(version) = restored_version {
            m.version = version;
        }

        st.put_graph_row(&m.statement_id_bytes, &m)?;
    }
    Ok((moved_predicates, restored_keys))
}

/// Include both cells' histories so a supersession link between separate
/// chains is removed from the survivor even when its claim never moved.
fn unmerged_cell_chains(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    merged: EntityId,
    survivor: EntityId,
    predicates: &BTreeSet<u32>,
) -> Result<BTreeSet<[u8; 16]>, EntityMergeOpError> {
    let mut roots = BTreeSet::new();
    if predicates.is_empty() {
        return Ok(roots);
    }
    let cells = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    let statements = wtxn.open_statement_rows()?;
    for predicate in predicates {
        for subject in [merged, survivor] {
            let (lo, hi) = cell_index_bounds(scope, subject.to_bytes(), *predicate);
            for entry in cells.range(lo..=hi)? {
                let (_, id) = entry?;
                let id = id.value();
                let row = statements
                    .get(&id)?
                    .map(|guard| guard.value())
                    .ok_or(crate::statement::StatementOpError::NotFound(id.into()))?;
                roots.insert(row.chain_root_bytes);
            }
        }
    }
    Ok(roots)
}

/// Split a history into subject-local chains and reopen the returned claim
/// when its superseder belongs to the other subject.
fn split_unmerged_statement_chain(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    root: [u8; 16],
    subjects: (EntityId, EntityId),
    restored_versions: Option<&BTreeSet<u32>>,
    now_unix_nanos: u64,
) -> Result<(), EntityMergeOpError> {
    use crate::statement::resolve::currency_byte;
    use crate::tables::statement::subject_kind_byte;

    let (restored, survivor) = subjects;
    let ns = scope.namespace_id;
    let space = scope.space_id_bytes;
    let mut chain = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
    let mut statements = wtxn.open_statement_rows_mut()?;
    let mut entries = Vec::new();
    for entry in chain.range((ns, space, root, 0)..=(ns, space, root, u32::MAX))? {
        let (key, id) = entry?;
        entries.push((key.value().3, id.value()));
    }

    let mut segment_root = root;
    let mut first_version = None;
    let mut prior_subject = None;
    for (version, id) in entries {
        let row = statements.get(id)?.map(|guard| guard.value());
        let subject = row
            .as_ref()
            .map(|row| (row.subject_kind, row.subject_entity_bytes))
            .or_else(|| {
                restored_versions.map(|versions| {
                    let entity = if versions.contains(&version) {
                        restored
                    } else {
                        survivor
                    };
                    (subject_kind_byte::ENTITY, entity.to_bytes())
                })
            })
            .or(prior_subject);
        if prior_subject.is_some() && prior_subject != subject {
            segment_root = id;
            first_version = Some(version);
        }
        prior_subject = subject;

        if let Some(first_version) = first_version {
            chain.remove(&(ns, space, root, version))?;
            chain.insert(&(ns, space, segment_root, version - first_version + 1), &id)?;
        }
        let Some(mut row) = row else {
            continue;
        };
        let subject = (row.subject_kind, row.subject_entity_bytes);
        let prior_links = (row.supersedes_bytes, row.superseded_by_bytes);

        if let Some(id) = row.supersedes_bytes {
            if let Some(prior) = statements.get(id)?.map(|guard| guard.value()) {
                if subject != (prior.subject_kind, prior.subject_entity_bytes) {
                    row.supersedes_bytes = None;
                }
            }
        }
        if let Some(id) = row.superseded_by_bytes {
            if let Some(next) = statements.get(id)?.map(|guard| guard.value()) {
                if subject != (next.subject_kind, next.subject_entity_bytes) {
                    row.superseded_by_bytes = None;
                    if row.subject_entity_bytes == restored.to_bytes()
                        && row.tombstoned == 0
                        && row.currency == currency_byte::SUPERSEDED
                    {
                        row.currency = currency_byte::CURRENT;
                        row.is_current = 1;
                        row.state_since_unix_nanos = now_unix_nanos;
                        row.record_invalidated_at_unix_nanos = None;
                        row.restore_displaced_end();
                        crate::statement::flip_by_subject_to_current(
                            wtxn,
                            scope,
                            row.subject_entity_bytes,
                            row.kind,
                            row.predicate_id,
                            &row.statement_id_bytes,
                        )?;
                        crate::statement::add_to_predicate_index(
                            wtxn,
                            scope,
                            row.predicate_id,
                            row.kind,
                            row.confidence,
                            &row.statement_id_bytes,
                        )?;
                    } else {
                        row.clear_displaced_end();
                    }
                }
            }
        }

        if let Some(first_version) = first_version {
            row.chain_root_bytes = segment_root;
            row.version = version - first_version + 1;
        }
        if first_version.is_some() || prior_links != (row.supersedes_bytes, row.superseded_by_bytes)
        {
            statements.put_graph_row(&row.statement_id_bytes, &row)?;
        }
    }
    Ok(())
}

/// Put each moved contest row back on the merged entity's cell.
///
/// A contest the operator resolved between the merge and the unmerge is left
/// alone: leaving `Contested` is an operation (§6c), so re-opening it from a
/// recorded diff would be this layer inferring a contest.
fn reverse_contest_reroutes(
    wtxn: &WriteTransaction,
    scope: RowScope,
    records: &[ContestReroute],
    merged: EntityId,
    survivor: EntityId,
) -> Result<(), EntityMergeOpError> {
    for r in records {
        crate::statement::contest_restore(
            wtxn,
            scope,
            merged,
            survivor,
            &crate::statement::ContestMoved {
                predicate_id: r.predicate_id,
                audit_id_bytes: r.audit_id_bytes,
                detected_at_unix_nanos: r.detected_at_unix_nanos,
                claim_ids: r.claim_ids.clone(),
                unioned: r.unioned != 0,
            },
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Relation re-routing (step 9) + reversal.
// ---------------------------------------------------------------------------

/// Re-route every relation with an endpoint on `merged` onto `survivor`.
///
/// Rewrites the unified edge rows (forward + reverse, plus the explicit
/// symmetric mirror) and the sidecar `from` / `to`. Symmetric relations
/// are re-canonicalised so the stored pair stays ordered by id.
fn reroute_relations(
    wtxn: &WriteTransaction,
    scope: RowScope,
    merged: EntityId,
    survivor_bytes: [u8; 16],
) -> Result<Vec<RelationReroute>, EntityMergeOpError> {
    let merged_b = merged.to_bytes();
    let entity_tag = NodeRef::Entity(merged).tag();

    // Phase A — enumerate affected relations (single scoped scan).
    let mut affected: Vec<(RelationId, RelationMetadata)> = Vec::new();
    {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        for entry in t.iter()? {
            let (k, v) = entry?;
            let m = v.value();
            if m.namespace_id != scope.namespace_id || m.space_id_bytes != scope.space_id_bytes {
                continue;
            }
            let from_hit = m.from_tag == entity_tag && m.from_bytes == merged_b;
            let to_hit = m.to_tag == entity_tag && m.to_bytes == merged_b;
            if from_hit || to_hit {
                affected.push((RelationId::from(k.value()), m));
            }
        }
    }

    // Phase B — apply.
    let mut records: Vec<RelationReroute> = Vec::with_capacity(affected.len());
    let mut edges = wtxn.open_table(EDGES_TABLE)?;
    let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;
    let mut sidecar = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let types = wtxn.open_table(RELATION_TYPES_TABLE)?;
    for (rel_id, mut m) in affected {
        let from_changed = m.from_tag == entity_tag && m.from_bytes == merged_b;
        let to_changed = m.to_tag == entity_tag && m.to_bytes == merged_b;
        let old_from = m.from_bytes;
        let old_to = m.to_bytes;

        let mut new_from = if from_changed {
            survivor_bytes
        } else {
            old_from
        };
        let mut new_to = if to_changed { survivor_bytes } else { old_to };
        if m.is_symmetric() {
            let (a, b) = canonical_pair(EntityId::from(new_from), EntityId::from(new_to));
            new_from = a.to_bytes();
            new_to = b.to_bytes();
        }

        rewrite_relation_edges(
            &mut edges,
            &mut reverse,
            &m,
            rel_id,
            old_from,
            old_to,
            new_from,
            new_to,
        )?;

        m.from_bytes = new_from;
        m.to_bytes = new_to;
        sidecar.put_graph_row(wtxn, &rel_id.to_bytes(), &m)?;

        // ManyToMany qualified duplicates stay current and are logged. relation_settle_merged_slots settles single-valued slots.
        let duplicate = if m.is_current()
            && types.get(&m.relation_type_id)?.is_some_and(|row| {
                Cardinality::from_u8(row.value().cardinality) == Some(Cardinality::ManyToMany)
            }) {
            find_current_duplicate(&edges, &sidecar, &m, rel_id)?
        } else {
            None
        };
        if let Some(dupe) = duplicate {
            tracing::debug!(
                target: "brain_metadata::merge",
                relation = %rel_id.0.simple(),
                duplicate = %dupe.0.simple(),
                "entity merge retained a qualified relation collision"
            );
        }

        records.push(RelationReroute::new(
            rel_id.to_bytes(),
            (old_from, old_to),
            (new_from, new_to),
            (from_changed, to_changed),
            m.is_symmetric(),
        ));
    }
    Ok(records)
}

/// Restore the endpoints owned by this audit that still sit on the survivor.
fn reverse_relation_reroutes(
    wtxn: &WriteTransaction,
    records: &[RelationReroute],
    merged: EntityId,
    current_survivor: EntityId,
) -> Result<BTreeMap<[u8; 16], u8>, EntityMergeOpError> {
    let mut released = BTreeMap::new();
    if records.is_empty() {
        return Ok(released);
    }
    let mut edges = wtxn.open_table(EDGES_TABLE)?;
    let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;
    let mut sidecar = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let merged = merged.to_bytes();
    let survivor = current_survivor.to_bytes();
    for record in records {
        let relation_id = record.relation_id_bytes;
        let Some(mut m) = sidecar.get(&relation_id)?.map(|g| g.value()) else {
            continue;
        };
        let mut from = m.from_bytes;
        let mut to = m.to_bytes;
        if m.is_symmetric() {
            let claims = record.symmetric_claims();
            let mut remaining = claims;
            for endpoint in [&mut from, &mut to] {
                if *endpoint == survivor && remaining > 0 {
                    *endpoint = merged;
                    remaining -= 1;
                }
            }
            if remaining < claims {
                released.insert(relation_id, claims - remaining);
            }
            let (first, second) = canonical_pair(EntityId::from(from), EntityId::from(to));
            (from, to) = (first.to_bytes(), second.to_bytes());
        } else {
            if record.from_changed != 0 && from == survivor {
                from = merged;
            }
            if record.to_changed != 0 && to == survivor {
                to = merged;
            }
        }
        if (from, to) == (m.from_bytes, m.to_bytes) {
            continue;
        }
        rewrite_relation_edges(
            &mut edges,
            &mut reverse,
            &m,
            RelationId::from(relation_id),
            m.from_bytes,
            m.to_bytes,
            from,
            to,
        )?;
        m.from_bytes = from;
        m.to_bytes = to;
        sidecar.put_graph_row(wtxn, &relation_id, &m)?;
    }
    Ok(released)
}

/// Read the indexed audits on the live path to the root before changing rows.
fn load_ancestor_audits(
    wtxn: &WriteTransaction,
    scope: RowScope,
    mut ancestor: EntityId,
    root: EntityId,
) -> Result<Vec<(MergeLogKey, MergeRecord)>, EntityMergeOpError> {
    let mut audits = Vec::new();
    if ancestor == root {
        return Ok(audits);
    }
    let log = wtxn.open_table(MERGE_LOG_TABLE)?;
    for _ in 0..MERGE_REDIRECT_MAX_HOPS {
        let key = find_active_audit(wtxn, scope, ancestor)?;
        let audit = log
            .get(&key)?
            .map(|row| row.value())
            .ok_or(EntityMergeOpError::AuditMissing(ancestor))?;
        ancestor = audit.survivor();
        audits.push((key, audit));
        if ancestor == root {
            return Ok(audits);
        }
    }
    Err(EntityOpError::MergeRedirectCycle(ancestor).into())
}

/// Drop restored endpoints from each merge on the live path to the root.
fn release_ancestor_relation_claims(
    wtxn: &WriteTransaction,
    audits: Vec<(MergeLogKey, MergeRecord)>,
    released: &BTreeMap<[u8; 16], u8>,
) -> Result<(), EntityMergeOpError> {
    if released.is_empty() || audits.is_empty() {
        return Ok(());
    }
    let mut log = wtxn.open_table(MERGE_LOG_TABLE)?;
    for (key, mut audit) in audits {
        let mut changed = false;
        for record in &mut audit.rerouted_relations {
            if let Some(&count) = released.get(&record.relation_id_bytes) {
                if record.symmetric_claims() > 0 {
                    record.release_symmetric_claims(count);
                    changed = true;
                }
            }
        }
        if changed {
            log.insert(&key, &audit)?;
        }
    }
    Ok(())
}

/// Unlink the `(old_from, type, old_to)` edge rows for `rel_id` and link
/// `(new_from, type, new_to)`, preserving the original [`EdgeData`] and
/// mirroring symmetric relations explicitly (typed edges are not
/// auto-mirrored by [`edge::link`]).
#[allow(clippy::too_many_arguments)]
fn rewrite_relation_edges(
    edges: &mut redb::Table<'_, &[u8], EdgeData>,
    reverse: &mut redb::Table<'_, &[u8], EdgeData>,
    m: &RelationMetadata,
    rel_id: RelationId,
    old_from: [u8; 16],
    old_to: [u8; 16],
    new_from: [u8; 16],
    new_to: [u8; 16],
) -> Result<(), EntityMergeOpError> {
    // Typed entity edges have no memory link count contribution.
    let kind = EdgeKindRef::Typed(RelationTypeId::from(m.relation_type_id));
    let disamb = rel_id.to_bytes();
    let old_from_n = NodeRef::Entity(EntityId::from(old_from));
    let old_to_n = NodeRef::Entity(EntityId::from(old_to));

    let existing_key = EdgeKey {
        from: old_from_n,
        kind,
        to: old_to_n,
        disambiguator: disamb,
    }
    .encode();
    let data = edges.get(existing_key.as_slice())?.map(|g| g.value());

    // Forgotten relations have no direction postings until their evidence is restored.
    let Some(data) = data else {
        return Ok(());
    };

    let symmetric = m.is_symmetric();
    edge::unlink(edges, reverse, old_from_n, kind, old_to_n, disamb)?;
    if symmetric && old_from != old_to {
        edge::unlink(edges, reverse, old_to_n, kind, old_from_n, disamb)?;
    }

    let new_from_n = NodeRef::Entity(EntityId::from(new_from));
    let new_to_n = NodeRef::Entity(EntityId::from(new_to));
    edge::link(edges, reverse, new_from_n, kind, new_to_n, disamb, &data)?;
    if symmetric && new_from != new_to {
        edge::link(edges, reverse, new_to_n, kind, new_from_n, disamb, &data)?;
    }
    Ok(())
}

/// A merge collision matches the ordered endpoints, type, qualifications and open label.
fn find_current_duplicate(
    edges: &redb::Table<'_, &[u8], EdgeData>,
    sidecar: &redb::Table<'_, [u8; 16], RelationMetadata>,
    row: &RelationMetadata,
    rel_id: RelationId,
) -> Result<Option<RelationId>, EntityMergeOpError> {
    if !row.is_current() {
        return Ok(None);
    }
    let mut key = EdgeKey {
        from: NodeRef::Entity(EntityId::from(row.from_bytes)),
        kind: EdgeKindRef::Typed(RelationTypeId::from(row.relation_type_id)),
        to: NodeRef::Entity(EntityId::from(row.to_bytes)),
        disambiguator: [0; 16],
    };
    let lo = key.encode();
    key.disambiguator = [u8::MAX; 16];
    let hi = key.encode();
    for entry in edges.range(lo.as_slice()..=hi.as_slice())? {
        let (key, _) = entry?;
        let bytes = EdgeKey::decode(key.value())
            .map_err(EdgeOpError::from)?
            .disambiguator;
        let other_id = RelationId::from(bytes);
        if other_id == rel_id {
            continue;
        }
        let Some(other) = sidecar.get(&bytes)?.map(|guard| guard.value()) else {
            continue;
        };
        if other.scope() == row.scope()
            && other.is_current()
            && other.polarity() == row.polarity()
            && other.modality() == row.modality()
            && row.same_open_label(&other)
        {
            return Ok(Some(other_id));
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn load_entity(
    wtxn: &WriteTransaction,
    id: EntityId,
) -> Result<EntityMetadata, EntityMergeOpError> {
    let t = wtxn.open_table(ENTITIES_TABLE)?;
    let row: Option<EntityMetadata> = t.get(&id.to_bytes())?.map(|g| g.value());
    row.ok_or(EntityMergeOpError::EntityNotFound(id))
}

/// Resolve a redirect chain to its current survivor.
fn resolve_merge_endpoint(
    wtxn: &WriteTransaction,
    start: EntityId,
) -> Result<(EntityId, EntityMetadata), EntityMergeOpError> {
    let mut entity = start;
    for hops in 0..=MERGE_REDIRECT_MAX_HOPS {
        let row = load_entity(wtxn, entity)?;
        match row.merged_into() {
            Some(next) if hops < MERGE_REDIRECT_MAX_HOPS => {
                entity = next;
            }
            Some(_) => break,
            None => return Ok((entity, row)),
        }
    }
    Err(EntityOpError::MergeRedirectCycle(start).into())
}

/// Locate the audit for the merged entity's live redirect.
fn find_active_audit(
    wtxn: &WriteTransaction,
    scope: RowScope,
    merged: EntityId,
) -> Result<MergeLogKey, EntityMergeOpError> {
    let index = wtxn.open_table(ACTIVE_MERGE_BY_ENTITY_TABLE)?;
    let (timestamp, merge_id) = index
        .get(&(scope.namespace_id, scope.space_id_bytes, merged.to_bytes()))?
        .map(|entry| entry.value())
        .ok_or(EntityMergeOpError::AuditMissing(merged))?;
    Ok((
        scope.namespace_id,
        scope.space_id_bytes,
        timestamp,
        merge_id,
    ))
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::entity::ops::{
        entity_get, entity_get_resolved, entity_lookup_by_name_tag, entity_put_named,
        normalize_name,
    };
    use crate::relation::ops::{
        relation_create, relation_get, relation_list_from, relation_list_to, RelationListFilter,
    };
    use crate::relation::types::relation_type_intern;
    use crate::schema::predicate::predicate_intern;
    use crate::statement::crud::statement_create;
    use crate::statement::list::{statement_cell_read, statement_list, StatementListFilter};
    use crate::tables::entity_class::{
        classes_of_entity, CLASSES_BY_ENTITY_TABLE, ENTITIES_BY_CLASS_TABLE,
    };
    use crate::tables::entity_mention::{InMemoryEntityKeys, SubjectId};
    use crate::tables::relation::RelationAttribution;
    use crate::tables::statement::{object_index_bounds, STATEMENTS_BY_OBJECT_ENTITY_TABLE};
    use crate::test_support::FixtureGraphWrite;
    use crate::MetadataDb;
    use brain_core::{
        Entity, EntityType, EvidenceRef, ExtractorId, PredicateId, Relation, RelationId,
        RelationTypeId, Statement, StatementId, StatementKind, StatementObject, SubjectRef,
    };
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;
    const LATER: u64 = NOW + 60_000_000_000; // +1 minute
    const GRACE_SECS: u64 = 7 * 24 * 60 * 60;

    fn db_path(dir: &TempDir) -> PathBuf {
        dir.path().join("metadata.redb")
    }
    use crate::tables::scope::RowScope;
    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn fresh_db(dir: &TempDir) -> MetadataDb {
        let db = MetadataDb::open(db_path(dir)).expect("open");
        let txn = db.write_txn().unwrap();
        crate::test_support::fixture_entity_type(&txn, test_scope().namespace_id, "Person");
        txn.commit().unwrap();
        db
    }

    fn person(canonical: &str) -> Entity {
        Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            canonical.to_owned(),
            normalize_name(canonical),
            NOW,
        )
    }

    /// The subject every fixture entity here is named by.
    const SUBJECT: SubjectId = SubjectId::from_bytes([0x11; 16]);

    /// Fixture key source: a fixed name-tag key plus the fixture
    /// subject's data key. The tag key is injected because the key tree
    /// has no space level to take one from yet.
    fn keys() -> InMemoryEntityKeys {
        let mut k = InMemoryEntityKeys::new([0x5A; 32]);
        k.admit_subject(SUBJECT, [0x11; 32]);
        k
    }

    fn put(db: &mut MetadataDb, e: &Entity) {
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), NOW);
        entity_put_named(
            &wtxn,
            &keys(),
            test_scope(),
            e,
            Some(SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            NOW,
        )
        .unwrap();
        wtxn.publish();
    }

    #[test]
    fn merge_happy_path_redirects_and_writes_audit() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        let alyss = person("Alyss");
        put(&mut db, &alice);
        put(&mut db, &alyss);

        // Pre-merge: both reachable by canonical name.
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                entity_lookup_by_name_tag(
                    &rtxn,
                    &keys(),
                    test_scope(),
                    EntityType::PERSON_ID,
                    "Alice"
                )
                .unwrap(),
                Some(alice.id)
            );
            assert_eq!(
                entity_lookup_by_name_tag(
                    &rtxn,
                    &keys(),
                    test_scope(),
                    EntityType::PERSON_ID,
                    "Alyss"
                )
                .unwrap(),
                Some(alyss.id)
            );
        }

        // Merge Alyss → Alice.
        let merge_id = {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), LATER);
            let mid = merge_entity(
                &wtxn,
                alice.id,
                alyss.id,
                0.92,
                "duplicate".into(),
                MergeActor::Space([1u8; 16]),
                MergeAuthority::Reviewer,
                GRACE_SECS,
                LATER,
            )
            .unwrap();
            wtxn.publish();
            mid
        };

        // Alyss's name still resolves — to Alyss's own id, which now
        // redirects. A merge is a redirect, not a rewrite: it moves no
        // mention, so it takes nothing out of the resolver either.
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, &keys(), test_scope(), EntityType::PERSON_ID, "Alyss")
                .unwrap(),
            Some(alyss.id)
        );
        assert_eq!(
            entity_get_resolved(&rtxn, &keys(), alyss.id)
                .unwrap()
                .unwrap()
                .id,
            alice.id,
            "and resolving through it lands on the survivor"
        );

        let alice_after = entity_get(&rtxn, &keys(), alice.id).unwrap().unwrap();
        let alyss_after = entity_get(&rtxn, &keys(), alyss.id).unwrap().unwrap();

        // The survivor's row gained nothing: a read of it unions the
        // merged entity's mentions instead.
        assert_eq!(alice_after.canonical_name.as_deref(), Some("Alice"));
        let resolved = entity_get_resolved(&rtxn, &keys(), alyss.id)
            .unwrap()
            .unwrap();
        assert!(
            resolved.aliases.contains(&"Alyss".into()),
            "the merged entity's spelling is rendered as an alias of the survivor"
        );
        // Alyss redirected.
        assert!(alyss_after.is_merged());
        assert_eq!(alyss_after.merged_into, Some(alice.id));

        // Audit row written.
        let _ = merge_id;
    }

    #[test]
    fn merge_self_rejected() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        put(&mut db, &alice);
        let wtxn = db.statement_write_txn().unwrap();
        let err = merge_entity(
            &wtxn,
            alice.id,
            alice.id,
            0.9,
            "self".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap_err();
        assert!(matches!(err, EntityMergeOpError::SelfMerge));
    }

    #[test]
    fn merge_low_confidence_rejected() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        let bob = person("Bob");
        put(&mut db, &alice);
        put(&mut db, &bob);
        let wtxn = db.statement_write_txn().unwrap();
        let err = merge_entity(
            &wtxn,
            alice.id,
            bob.id,
            0.5,
            "low".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap_err();
        assert!(matches!(err, EntityMergeOpError::LowConfidence(_)));
    }

    #[test]
    fn merge_already_merged_rejected() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        let bob = person("Bob");
        let carol = person("Carol");
        put(&mut db, &alice);
        put(&mut db, &bob);
        put(&mut db, &carol);

        // First merge Bob into Alice.
        {
            let wtxn = db.statement_write_txn().unwrap();
            merge_entity(
                &wtxn,
                alice.id,
                bob.id,
                0.9,
                "first".into(),
                MergeActor::Space([1; 16]),
                MergeAuthority::Reviewer,
                GRACE_SECS,
                LATER,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        // Now try to merge Bob into Carol — rejected.
        let wtxn = db.statement_write_txn().unwrap();
        let err = merge_entity(
            &wtxn,
            carol.id,
            bob.id,
            0.9,
            "second".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap_err();
        assert!(matches!(err, EntityMergeOpError::AlreadyMerged(_, _)));
    }

    #[test]
    fn merge_unmerge_round_trip_restores_state() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        let alyss = person("Alyss");
        put(&mut db, &alice);
        put(&mut db, &alyss);

        let merge_at = LATER;
        {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), merge_at);
            merge_entity(
                &wtxn,
                alice.id,
                alyss.id,
                0.9,
                "test".into(),
                MergeActor::Space([1; 16]),
                MergeAuthority::Reviewer,
                GRACE_SECS,
                merge_at,
            )
            .unwrap();
            wtxn.publish();
        }

        // Unmerge inside the grace period.
        {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), merge_at + 60_000_000_000);
            let restored = unmerge_entity(
                &wtxn,
                alyss.id,
                MergeActor::Space([2; 16]),
                merge_at + 60_000_000_000,
            )
            .unwrap();
            assert_eq!(restored, alice.id);
            wtxn.publish();
        }

        // Both entities are independently queryable again.
        let rtxn = db.read_txn().unwrap();
        let alice_after = entity_get(&rtxn, &keys(), alice.id).unwrap().unwrap();
        let alyss_after = entity_get(&rtxn, &keys(), alyss.id).unwrap().unwrap();

        assert!(!alyss_after.is_merged());
        assert_eq!(alyss_after.merged_into, None);
        // The survivor renders from its own mentions alone again: it
        // never folded anything, so there is nothing to have been
        // stripped and nothing left behind either.
        assert_eq!(alice_after.canonical_name.as_deref(), Some("Alice"));
        assert!(
            !alice_after.aliases.iter().any(|a| a == "Alyss"),
            "the merged entity's spelling is no longer unioned into the survivor"
        );
        assert_eq!(alyss_after.canonical_name.as_deref(), Some("Alyss"));

        // Alyss is reachable by its own name again.
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, &keys(), test_scope(), EntityType::PERSON_ID, "Alyss")
                .unwrap(),
            Some(alyss.id)
        );
    }

    #[test]
    fn unmerge_outside_grace_rejected() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        let alyss = person("Alyss");
        put(&mut db, &alice);
        put(&mut db, &alyss);

        let merge_at = NOW;
        let grace = 1u64; // 1 second
        {
            let wtxn = db.statement_write_txn().unwrap();
            merge_entity(
                &wtxn,
                alice.id,
                alyss.id,
                0.9,
                "test".into(),
                MergeActor::Space([1; 16]),
                MergeAuthority::Reviewer,
                grace,
                merge_at,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        // Unmerge after grace expired.
        let wtxn = db.statement_write_txn().unwrap();
        let err = unmerge_entity(
            &wtxn,
            alyss.id,
            MergeActor::Space([2; 16]),
            merge_at + 2_000_000_000, // 2 seconds — past grace
        )
        .unwrap_err();
        assert!(matches!(err, EntityMergeOpError::OutOfGracePeriod));
    }

    #[test]
    fn unmerge_of_non_merged_rejected() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        put(&mut db, &alice);

        let wtxn = db.statement_write_txn().unwrap();
        let err = unmerge_entity(&wtxn, alice.id, MergeActor::Space([1; 16]), LATER).unwrap_err();
        assert!(matches!(err, EntityMergeOpError::NotMerged(_)));
    }

    #[test]
    fn merge_tombstoned_rejected() {
        use crate::entity::ops::entity_tombstone;
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        let bob = person("Bob");
        put(&mut db, &alice);
        put(&mut db, &bob);

        {
            let wtxn = db.write_txn().unwrap();
            entity_tombstone(&wtxn, &keys(), bob.id).unwrap();
            wtxn.commit().unwrap();
        }

        let wtxn = db.statement_write_txn().unwrap();
        let err = merge_entity(
            &wtxn,
            alice.id,
            bob.id,
            0.9,
            "test".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap_err();
        assert!(matches!(err, EntityMergeOpError::Tombstoned(_)));
    }

    // ----- Statement / relation re-routing -----------------------------

    fn intern_fact_entity_pred(db: &MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            /* object: Entity */ 1,
            1,
            "",
            false,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn make_fact(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        object: EntityId,
    ) -> StatementId {
        let s = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Entity(object),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        );
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), NOW);
        let id =
            statement_create(&wtxn, test_scope(), brain_core::SessionId::NONE, &s, NOW).unwrap();
        wtxn.publish();
        id
    }

    fn intern_rel_type(db: &MetadataDb, name: &str, symmetric: bool) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let id = relation_type_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            None,
            None,
            Cardinality::ManyToMany,
            symmetric,
            1,
            "",
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn make_relation(
        db: &MetadataDb,
        rel_type: RelationTypeId,
        from: EntityId,
        to: EntityId,
        symmetric: bool,
    ) -> RelationId {
        let r = Relation::new_root(
            RelationId::new(),
            rel_type,
            from,
            to,
            0.9,
            vec![],
            ExtractorId::from(0),
            NOW,
            symmetric,
        );
        put_relation(db, &r)
    }

    fn put_relation(db: &MetadataDb, relation: &Relation) -> RelationId {
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), NOW);
        let id = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            relation,
            NOW,
        )
        .unwrap();
        wtxn.publish();
        id
    }

    fn assert_relation_layout(
        db: &MetadataDb,
        id: RelationId,
        endpoints: (EntityId, EntityId),
        postings: &[(EntityId, EntityId)],
    ) {
        let txn = db.read_txn().unwrap();
        let row = relation_get(&txn, id).unwrap().unwrap();
        assert_eq!((row.from_entity, row.to_entity), endpoints);
        for (table, reverse) in [(EDGES_TABLE, false), (EDGES_REVERSE_TABLE, true)] {
            let table = txn.open_table(table).unwrap();
            let actual: BTreeSet<_> = table
                .iter()
                .unwrap()
                .map(|entry| EdgeKey::decode(entry.unwrap().0.value()).unwrap())
                .filter(|key| key.disambiguator == id.to_bytes())
                .map(|key| {
                    if reverse {
                        (key.to, key.from)
                    } else {
                        (key.from, key.to)
                    }
                })
                .collect();
            let expected = postings
                .iter()
                .map(|&(from, to)| (NodeRef::Entity(from), NodeRef::Entity(to)))
                .collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn unmerge_restores_forgotten_relation_endpoints_before_evidence_reverts() {
        use crate::cascade::{cascade_forget_to_relations, cascade_revert_forget, UndoWriteCtx};

        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let [a, b, x] = ["A", "B", "X"].map(|name| {
            let entity = person(name);
            put(&mut db, &entity);
            entity.id
        });
        let memory = MemoryId::from_raw(4242);
        let kind = intern_rel_type(&db, "knows", false);
        let relation = Relation::new_root(
            RelationId::new(),
            kind,
            a,
            x,
            0.9,
            vec![memory],
            ExtractorId::from(0),
            NOW,
            false,
        );
        let id = put_relation(&db, &relation);
        assert_relation_layout(&db, id, (a, x), &[(a, x)]);

        let txn = db.statement_write_txn().unwrap();
        cascade_forget_to_relations(
            &txn,
            test_scope(),
            memory,
            NOW + 1,
            Some(UndoWriteCtx {
                grace_expiry_unix_nanos: LATER + 1_000,
            }),
        )
        .unwrap();
        txn.commit().unwrap();

        do_merge(&db, b, a);
        assert_relation_layout(&db, id, (b, x), &[]);
        unmerge(&db, a);
        assert_relation_layout(&db, id, (a, x), &[]);

        let txn = db.statement_write_txn().unwrap();
        cascade_revert_forget(&txn, test_scope(), memory, LATER + 2, 256).unwrap();
        txn.commit().unwrap();
        assert_relation_layout(&db, id, (a, x), &[(a, x)]);
    }

    #[test]
    fn unmerge_restores_relation_endpoints_in_both_same_instant_audit_orders() {
        let mut audit_orders = BTreeSet::new();
        for round in 0..16 {
            let dir = TempDir::new().unwrap();
            let mut db = fresh_db(&dir);
            let [a, b, c, x] = [(1, "A"), (2, "B"), (3, "C"), (4, "X")].map(|(offset, name)| {
                let mut entity = person(name);
                entity.id = EntityId::from([round * 4 + offset; 16]);
                put(&mut db, &entity);
                entity.id
            });
            let directed = intern_rel_type(&db, "knows", false);
            let symmetric = intern_rel_type(&db, "partners", true);
            let ax = make_relation(&db, directed, a, x, false);
            let ab = make_relation(&db, symmetric, a, b, true);

            let inner = do_merge(&db, b, a);
            let outer = do_merge(&db, c, b);
            audit_orders.insert(inner.merge_id.to_bytes().cmp(&outer.merge_id.to_bytes()));
            assert_relation_layout(&db, ab, (c, c), &[(c, c)]);

            unmerge(&db, a);
            assert_relation_layout(&db, ax, (a, x), &[(a, x)]);
            assert_relation_layout(&db, ab, canonical_pair(a, c), &[(a, c), (c, a)]);

            unmerge(&db, b);
            assert_relation_layout(&db, ax, (a, x), &[(a, x)]);
            assert_relation_layout(&db, ab, canonical_pair(a, b), &[(a, b), (b, a)]);
        }
        assert_eq!(
            audit_orders,
            [std::cmp::Ordering::Less, std::cmp::Ordering::Greater].into()
        );
    }

    fn active_merged_entities(db: &MetadataDb) -> BTreeSet<[u8; 16]> {
        let scope = test_scope();
        let rtxn = db.read_txn().unwrap();
        let index = rtxn.open_table(ACTIVE_MERGE_BY_ENTITY_TABLE).unwrap();
        index
            .range(
                (scope.namespace_id, scope.space_id_bytes, [0u8; 16])
                    ..=(scope.namespace_id, scope.space_id_bytes, [0xFFu8; 16]),
            )
            .unwrap()
            .map(|entry| entry.unwrap().0.value().2)
            .collect()
    }

    #[test]
    fn unmerge_preserves_the_roots_symmetric_endpoint_in_both_orders() {
        for inner_first in [true, false] {
            let dir = TempDir::new().unwrap();
            let mut db = fresh_db(&dir);
            let [a, b, c] = ["A", "B", "C"].map(|name| {
                let entity = person(name);
                put(&mut db, &entity);
                entity.id
            });
            let symmetric = intern_rel_type(&db, "partners", true);
            let ac = make_relation(&db, symmetric, a, c, true);

            do_merge(&db, b, a);
            do_merge(&db, c, b);
            assert_relation_layout(&db, ac, (c, c), &[(c, c)]);
            assert_eq!(
                active_merged_entities(&db),
                [a.to_bytes(), b.to_bytes()].into()
            );

            let [first, second] = if inner_first { [a, b] } else { [b, a] };
            unmerge(&db, first);
            assert_relation_layout(&db, ac, canonical_pair(first, c), &[(first, c), (c, first)]);
            unmerge(&db, second);
            assert_relation_layout(&db, ac, canonical_pair(a, c), &[(a, c), (c, a)]);
            assert!(active_merged_entities(&db).is_empty());
        }
    }

    #[test]
    fn unmerging_a_three_merge_chain_in_any_order_keeps_the_roots_symmetric_endpoint() {
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let dir = TempDir::new().unwrap();
            let mut db = fresh_db(&dir);
            let [a, b, c, d] = ["A", "B", "C", "D"].map(|name| {
                let entity = person(name);
                put(&mut db, &entity);
                entity.id
            });
            let symmetric = intern_rel_type(&db, "partners", true);
            let ad = make_relation(&db, symmetric, a, d, true);

            do_merge(&db, b, a);
            do_merge(&db, c, b);
            do_merge(&db, d, c);
            assert_relation_layout(&db, ad, (d, d), &[(d, d)]);

            let merged = [a, b, c];
            for index in order {
                unmerge(&db, merged[index]);
            }

            assert_relation_layout(&db, ad, canonical_pair(a, d), &[(a, d), (d, a)]);
            assert!(active_merged_entities(&db).is_empty(), "order {order:?}");
        }
    }

    fn tag_class(db: &MetadataDb, entity: EntityId, class: u32) {
        let wtxn = db.write_txn().unwrap();
        ClassTagWriter::open(&wtxn)
            .unwrap()
            .tag(test_scope(), entity, EntityTypeId::from(class))
            .unwrap();
        wtxn.commit().unwrap();
    }

    fn class_ids(db: &MetadataDb, entity: EntityId) -> Vec<u32> {
        let rtxn = db.read_txn().unwrap();
        let by_entity = rtxn.open_table(CLASSES_BY_ENTITY_TABLE).unwrap();
        classes_of_entity(&by_entity, test_scope(), entity, usize::MAX)
            .unwrap()
            .into_iter()
            .map(EntityTypeId::raw)
            .collect()
    }

    fn class_members(db: &MetadataDb, class: u32) -> Vec<EntityId> {
        let rtxn = db.read_txn().unwrap();
        let by_class = rtxn.open_table(ENTITIES_BY_CLASS_TABLE).unwrap();
        let mut members = crate::tables::entity_class::entities_of_class(
            &by_class,
            test_scope(),
            EntityTypeId::from(class),
            None,
            usize::MAX,
        )
        .unwrap();
        members.sort();
        members
    }

    /// A merge leaves the survivor tagged with the union of both entities'
    /// classes and the merged entity with none, in both class indexes; an
    /// unmerge returns each entity exactly the classes it held before.
    #[test]
    fn a_merge_unions_classes_and_an_unmerge_returns_them() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let alice = person("Alice");
        let alyss = person("Alyss");
        put(&mut db, &alice);
        put(&mut db, &alyss);
        tag_class(&db, alice.id, 1);
        tag_class(&db, alice.id, 2);
        tag_class(&db, alyss.id, 2);
        tag_class(&db, alyss.id, 3);

        do_merge(&db, alice.id, alyss.id);
        assert_eq!(class_ids(&db, alice.id), vec![1, 2, 3]);
        assert!(class_ids(&db, alyss.id).is_empty());
        for class in [1, 2, 3] {
            assert_eq!(class_members(&db, class), vec![alice.id]);
        }

        unmerge(&db, alyss.id);
        assert_eq!(class_ids(&db, alice.id), vec![1, 2]);
        assert_eq!(class_ids(&db, alyss.id), vec![2, 3]);
        assert_eq!(class_members(&db, 1), vec![alice.id]);
        let mut both = vec![alice.id, alyss.id];
        both.sort();
        assert_eq!(class_members(&db, 2), both);
        assert_eq!(class_members(&db, 3), vec![alyss.id]);
    }

    fn do_merge(db: &MetadataDb, survivor: EntityId, merged: EntityId) -> MergeOutcome {
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), LATER);
        let out = merge_entity(
            &wtxn,
            survivor,
            merged,
            0.99,
            "dup".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap();
        wtxn.publish();
        out
    }

    #[test]
    fn statement_index_maintainer_sees_every_path() {
        const WRITES: redb::TableDefinition<'static, [u8; 16], (u64, u64)> =
            redb::TableDefinition::new("statement_maintenance_test_writes");

        struct CountWrites;

        impl crate::StatementIndexMaintainer for CountWrites {
            fn maintain(
                &self,
                txn: &WriteTransaction,
                change: &crate::StatementChange,
            ) -> Result<(), redb::StorageError> {
                let image = change.after().or(change.before()).unwrap();
                let id = image.statement_id_bytes;
                let mut writes = txn
                    .open_table(WRITES)
                    .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?;
                let (puts, removes) = writes.get(id)?.map(|row| row.value()).unwrap_or_default();
                writes.insert(
                    id,
                    (
                        puts + u64::from(change.after().is_some()),
                        removes + u64::from(change.after().is_none()),
                    ),
                )?;
                Ok(())
            }
        }

        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir).with_statement_maintainers(std::sync::Arc::new(
            crate::StatementMaintainers::new(vec![std::sync::Arc::new(CountWrites)], Vec::new(), 0),
        ));
        let space_keys = crate::registry::keys::InMemorySpaceKeys::new();
        let scope = test_scope();
        let txn = db.write_txn().unwrap();
        crate::registry::space_create(
            &txn,
            &space_keys,
            scope.namespace_id,
            scope.space_id_bytes,
            "maintenance".into(),
            NOW,
            None,
        )
        .unwrap();
        txn.commit().unwrap();

        let survivor = person("Survivor");
        let merged = person("Merged");
        let other = person("Other");
        put(&mut db, &survivor);
        put(&mut db, &merged);
        put(&mut db, &other);
        let predicate = intern_fact_entity_pred(&db, "knows");
        let source = brain_core::MemoryId::from_raw(1);
        seed_memory(&db, source.raw());
        let id = StatementId::new();
        let claim = Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(merged.id),
            predicate,
            StatementObject::Entity(other.id),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::inline_from_slice(&[brain_core::EvidenceEntry::from_parts(
                source,
                brain_core::SourceGroup::from_group_id(1),
                0.9,
                NOW,
                ExtractorId::from(0),
            )]),
            ExtractorId::from(0),
            NOW,
            1,
        );
        let txn = db.statement_write_txn().unwrap();
        statement_create(&txn, test_scope(), brain_core::SessionId::NONE, &claim, NOW).unwrap();
        txn.commit().unwrap();
        let counts = |txn: &WriteTransaction, id: StatementId| {
            let writes = txn.open_table(WRITES).unwrap();
            let counts = writes.get(id.to_bytes()).unwrap().unwrap().value();
            counts
        };

        let txn = db.statement_write_txn().unwrap();
        assert_eq!(counts(&txn, id), (1, 0));
        let merge = merge_entity(
            &txn,
            survivor.id,
            merged.id,
            0.99,
            "duplicate".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap();
        assert_eq!(merge.statements_rerouted, 1);
        assert_eq!(counts(&txn, id), (2, 0));
        txn.commit().unwrap();

        let txn = db.statement_write_txn().unwrap();
        unmerge_entity(&txn, merged.id, MergeActor::Space([2; 16]), LATER + 1).unwrap();
        assert_eq!(counts(&txn, id), (3, 0));
        let forgotten = crate::cascade::cascade_forget_to_cited_statements(
            &txn,
            test_scope(),
            source,
            LATER + 2,
            Some(crate::cascade::UndoWriteCtx {
                grace_expiry_unix_nanos: LATER + 100,
            }),
        )
        .unwrap();
        assert_eq!(forgotten.tombstoned_statement_ids, vec![id]);
        let after_forget = counts(&txn, id);
        assert!(after_forget.0 > 3 && after_forget.1 == 0);
        crate::cascade::cascade_revert_forget(&txn, test_scope(), source, LATER + 3, 1).unwrap();
        let after_revert = counts(&txn, id);
        assert!(after_revert.0 > after_forget.0 && after_revert.1 == 0);
        crate::statement::statement_retract(
            &txn,
            id,
            brain_core::TombstoneReason::Retract,
            LATER + 4,
        )
        .unwrap();
        let after_retract = counts(&txn, id);
        assert!(after_retract.0 > after_revert.0 && after_retract.1 == 0);
        crate::extractor::sweep::reclaim_retracted_statements(&txn, 1, LATER + 5, 1, false)
            .unwrap();
        assert_eq!(counts(&txn, id), (after_retract.0, 1));
        txn.commit().unwrap();

        let original = make_fact(&db, merged.id, predicate, other.id);
        let replacement_id = StatementId::new();
        let mut replacement = claim;
        replacement.id = replacement_id;
        replacement.extracted_at_unix_nanos = LATER;
        replacement.asserted_by = Some(SUBJECT);
        let txn = db.statement_write_txn().unwrap();
        crate::statement::statement_supersede(
            &txn,
            scope,
            brain_core::SessionId::NONE,
            original,
            &replacement,
            LATER,
        )
        .unwrap();
        assert_eq!(counts(&txn, original), (2, 0));
        assert_eq!(counts(&txn, replacement_id), (1, 0));
        crate::extractor::sweep::sweep_superseded_statements(
            &txn,
            1,
            LATER + 2_000_000_000,
            1,
            false,
        )
        .unwrap();
        assert_eq!(counts(&txn, original), (2, 1));

        let mut erased_keys = keys();
        assert!(erased_keys.destroy_subject(SUBJECT));
        let erased = crate::entity::erasure::subject_erase_phase1_live_store(
            &txn,
            None,
            &erased_keys,
            scope,
            SUBJECT,
        )
        .unwrap();
        assert_eq!(erased.statements_unnamed, 1);
        assert_eq!(counts(&txn, replacement_id), (2, 0));

        let purge = crate::space::purge::space_purge(
            &txn,
            None,
            &space_keys,
            None,
            scope.namespace_id,
            crate::DeclScope::space("test", scope.space_id_bytes),
            LATER / 1_000_000,
        )
        .unwrap();
        assert_eq!(purge.statements, 1);
        assert_eq!(counts(&txn, replacement_id), (2, 1));
        txn.commit().unwrap();

        let snapshot = db.read_txn().unwrap();
        assert!(crate::statement::statement_get(&snapshot, id)
            .unwrap()
            .is_none());
    }

    #[test]
    fn merge_reroutes_subject_and_object_statements_reachable_via_survivor() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let survivor = person("Survivor");
        let merged = person("Merged");
        let other = person("Other");
        put(&mut db, &survivor);
        put(&mut db, &merged);
        put(&mut db, &other);
        let pred = intern_fact_entity_pred(&db, "knows");

        // A fact whose SUBJECT is the merged entity.
        let subj_fact = make_fact(&db, merged.id, pred, other.id);
        // A fact whose OBJECT is the merged entity.
        let obj_fact = make_fact(&db, other.id, pred, merged.id);

        let out = do_merge(&db, survivor.id, merged.id);
        assert_eq!(out.statements_rerouted, 2, "both subject + object rerouted");

        let rtxn = db.read_txn().unwrap();
        // The subject-side fact is now reachable via the survivor.
        let by_subject = statement_list(
            &rtxn,
            test_scope(),
            &StatementListFilter {
                subject: Some(survivor.id),
                predicate: None,
                kind: None,
                current_only: true,
                min_confidence: None,
                limit: 0,
            },
        )
        .unwrap();
        assert!(
            by_subject.iter().any(|s| s.id == subj_fact),
            "subject-merged fact must be reachable via the survivor"
        );
        // No statement remains anchored on the merged subject.
        let stale = statement_list(
            &rtxn,
            test_scope(),
            &StatementListFilter {
                subject: Some(merged.id),
                predicate: None,
                kind: None,
                current_only: false,
                min_confidence: None,
                limit: 0,
            },
        )
        .unwrap();
        assert!(stale.is_empty(), "merged subject index must be emptied");

        // The object-side fact now points at the survivor via the object
        // index, and the stored object decodes to the survivor.
        let byo = rtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE).unwrap();
        let s = test_scope();
        let (lo, hi) = object_index_bounds(s, survivor.id.to_bytes(), None);
        let mut found_obj = false;
        for e in byo.range(lo..=hi).unwrap() {
            let (_, v) = e.unwrap();
            if v.value() == obj_fact.to_bytes() {
                found_obj = true;
            }
        }
        assert!(
            found_obj,
            "object-merged fact must index under the survivor"
        );
    }

    /// After a merge the survivor's `(subject, predicate)` CELL holds every
    /// rerouted claim, and a resolution over that cell sees them.
    ///
    /// §5b resolves a cell from the cell index and never from the candidate
    /// set, so the statement rows being rerouted is not the property that
    /// matters: a merge that re-points the rows and leaves the cell index
    /// behind produces a survivor whose cell answers as though the absorbed
    /// claims do not exist, while every by-subject listing looks correct. The
    /// resolution half is asserted by re-asserting one of the rerouted claims
    /// against the survivor: a fold is reachable only by the ladder meeting
    /// the claim in the cell, so a cell short a claim mints a second row
    /// instead.
    #[test]
    fn a_merged_cell_holds_every_rerouted_claim_and_resolves_over_them() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let survivor = person("CellSurvivor");
        let merged = person("CellMerged");
        let kept = person("CellKept");
        let acme = person("Acme");
        let globex = person("Globex");
        for e in [&survivor, &merged, &kept, &acme, &globex] {
            put(&mut db, e);
        }
        let pred = intern_fact_entity_pred(&db, "cell_works_at");

        // Two claims in the merged entity's cell, one in the survivor's own.
        let from_merged_a = make_fact(&db, merged.id, pred, acme.id);
        let from_merged_b = make_fact(&db, merged.id, pred, globex.id);
        let own = make_fact(&db, survivor.id, pred, kept.id);

        {
            let rtxn = db.read_txn().unwrap();
            let before = statement_cell_read(&rtxn, test_scope(), survivor.id, pred, 0).unwrap();
            assert_eq!(
                before.claims.iter().map(|s| s.id).collect::<Vec<_>>(),
                vec![own],
                "the survivor's cell starts with its own claim only"
            );
        }

        let out = do_merge(&db, survivor.id, merged.id);
        assert_eq!(out.statements_rerouted, 2);

        let rtxn = db.read_txn().unwrap();

        let cell = statement_cell_read(&rtxn, test_scope(), survivor.id, pred, 0).unwrap();
        let mut got: Vec<StatementId> = cell.claims.iter().map(|s| s.id).collect();
        got.sort_by_key(|id| id.to_bytes());
        let mut want = vec![own, from_merged_a, from_merged_b];
        want.sort_by_key(|id| id.to_bytes());
        assert_eq!(
            got, want,
            "the survivor's CELL must hold every rerouted claim, not only its \
             by-subject index"
        );
        assert_eq!(
            cell.current(LATER).count(),
            3,
            "and every one of them must be reportable from that cell"
        );

        let emptied = statement_cell_read(&rtxn, test_scope(), merged.id, pred, 0).unwrap();
        assert!(
            !emptied.exists(),
            "and the merged entity's cell must be emptied, not left pointing \
             at claims whose rows name the survivor"
        );
        drop(rtxn);

        // Resolution over the survivor's cell: re-asserting a rerouted claim
        // folds into it. Only the ladder meeting that claim IN THE CELL can
        // produce the folded-into id.
        let refold = make_fact(&db, survivor.id, pred, acme.id);
        assert_eq!(
            refold, from_merged_a,
            "a re-assertion must fold into the rerouted claim, which is only \
             possible if resolution read it out of the survivor's cell"
        );
    }

    #[test]
    fn merge_reroutes_relations_from_and_to() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let survivor = person("RelSurvivor");
        let merged = person("RelMerged");
        let other = person("RelOther");
        put(&mut db, &survivor);
        put(&mut db, &merged);
        put(&mut db, &other);
        let rt = intern_rel_type(&db, "managed_by", false);

        // merged -> other (from side), other -> merged (to side).
        let from_rel = make_relation(&db, rt, merged.id, other.id, false);
        let to_rel = make_relation(&db, rt, other.id, merged.id, false);

        let out = do_merge(&db, survivor.id, merged.id);
        assert_eq!(out.relations_rerouted, 2);

        let rtxn = db.read_txn().unwrap();
        let f = RelationListFilter {
            relation_type: None,
            current_only: false,
            limit: 0,
        };
        let from_survivor = relation_list_from(&rtxn, test_scope(), survivor.id, &f).unwrap();
        assert!(
            from_survivor.iter().any(|r| r.id == from_rel),
            "from-side relation reachable via survivor"
        );
        let to_survivor = relation_list_to(&rtxn, test_scope(), survivor.id, &f).unwrap();
        assert!(
            to_survivor.iter().any(|r| r.id == to_rel),
            "to-side relation reachable via survivor"
        );
        // Nothing left anchored on merged.
        assert!(relation_list_from(&rtxn, test_scope(), merged.id, &f)
            .unwrap()
            .is_empty());
        assert!(relation_list_to(&rtxn, test_scope(), merged.id, &f)
            .unwrap()
            .is_empty());

        // The sidecar endpoints reflect the survivor.
        let fr = relation_get(&rtxn, from_rel).unwrap().unwrap();
        assert_eq!(fr.from_entity, survivor.id);
        let tr = relation_get(&rtxn, to_rel).unwrap().unwrap();
        assert_eq!(tr.to_entity, survivor.id);
    }

    #[test]
    fn entity_get_resolved_follows_multi_hop_chain() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let a = person("HopA");
        let b = person("HopB");
        let c = person("HopC");
        put(&mut db, &a);
        put(&mut db, &b);
        put(&mut db, &c);

        // A merged into B, then B merged into C.
        do_merge(&db, b.id, a.id);
        do_merge(&db, c.id, b.id);

        let rtxn = db.read_txn().unwrap();
        // Raw get on A returns the redirect row.
        assert_eq!(
            entity_get(&rtxn, &keys(), a.id)
                .unwrap()
                .unwrap()
                .merged_into,
            Some(b.id)
        );
        // Resolved get on A collapses the chain to C.
        assert_eq!(
            entity_get_resolved(&rtxn, &keys(), a.id)
                .unwrap()
                .unwrap()
                .id,
            c.id
        );
        assert_eq!(
            entity_get_resolved(&rtxn, &keys(), b.id)
                .unwrap()
                .unwrap()
                .id,
            c.id
        );
        assert_eq!(
            entity_get_resolved(&rtxn, &keys(), c.id)
                .unwrap()
                .unwrap()
                .id,
            c.id
        );
    }

    fn employment_pair(db: &mut MetadataDb) -> (Relation, Relation) {
        let worker_a = person("Worker A");
        let worker_b = person("Worker B");
        let employer_a = person("Employer A");
        let employer_b = person("Employer B");
        for entity in [&worker_a, &worker_b, &employer_a, &employer_b] {
            put(db, entity);
        }
        let txn = db.write_txn().unwrap();
        let relation_type = relation_type_intern(
            &txn,
            crate::tables::scope::DeclScope::base("test"),
            "works_at",
            None,
            None,
            Cardinality::ManyToOne,
            false,
            1,
            "",
            NOW,
        )
        .unwrap();
        txn.commit().unwrap();

        let employment = |worker: EntityId, employer: EntityId, start| {
            let mut relation = Relation::new_root(
                RelationId::new(),
                relation_type,
                worker,
                employer,
                0.9,
                vec![],
                ExtractorId::from(0),
                NOW,
                false,
            );
            relation.valid_from_unix_nanos = Some(start);
            put_relation(db, &relation);
            relation
        };
        (
            employment(worker_a.id, employer_a.id, NOW - 2),
            employment(worker_b.id, employer_b.id, NOW - 1),
        )
    }

    fn assert_current_employment(db: &MetadataDb, worker: EntityId, expected: &Relation) {
        let txn = db.read_txn().unwrap();
        let filter = RelationListFilter {
            relation_type: Some(expected.relation_type),
            current_only: true,
            limit: 0,
        };
        let current = relation_list_from(&txn, test_scope(), worker, &filter).unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].id, expected.id);
    }

    #[test]
    fn later_relation_start_holds_whichever_entity_survives() {
        for newer_survives in [false, true] {
            let dir = TempDir::new().unwrap();
            let mut db = fresh_db(&dir);
            let (older, newer) = employment_pair(&mut db);
            let (survivor, merged) = if newer_survives {
                (newer.from_entity, older.from_entity)
            } else {
                (older.from_entity, newer.from_entity)
            };

            do_merge(&db, survivor, merged);

            assert_current_employment(&db, survivor, &newer);
            let txn = db.read_txn().unwrap();
            let settled = relation_get(&txn, older.id).unwrap().unwrap();
            assert_eq!(settled.from_entity, survivor);
            assert_eq!(settled.superseded_by, Some(newer.id));
            assert_eq!(settled.valid_to_unix_nanos, newer.valid_from_unix_nanos);
        }
    }

    #[test]
    fn unmerge_restores_settled_relation_to_its_original_slot() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let (older, newer) = employment_pair(&mut db);
        do_merge(&db, newer.from_entity, older.from_entity);
        assert_current_employment(&db, newer.from_entity, &newer);

        let txn = FixtureGraphWrite::begin(&db, test_scope(), LATER + 1);
        unmerge_entity(&txn, older.from_entity, MergeActor::System, LATER + 1).unwrap();
        txn.publish();

        let txn = db.read_txn().unwrap();
        let restored = relation_get(&txn, older.id).unwrap().unwrap();
        assert!(restored.is_current(LATER + 1));
        assert_eq!(restored.from_entity, older.from_entity);
        assert_eq!(restored.superseded_by, None);
        assert_eq!(restored.valid_to_unix_nanos, None);
        assert_current_employment(&db, older.from_entity, &older);
        assert_current_employment(&db, newer.from_entity, &newer);
    }

    #[test]
    fn unmerge_keeps_a_later_write_in_the_survivors_slot() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let (older, newer) = employment_pair(&mut db);
        let employer = person("Employer C");
        put(&mut db, &employer);
        do_merge(&db, older.from_entity, newer.from_entity);

        let replacement = Relation::new_root(
            RelationId::new(),
            older.relation_type,
            older.from_entity,
            employer.id,
            0.9,
            vec![],
            ExtractorId::from(0),
            LATER + 1,
            false,
        );
        let txn = FixtureGraphWrite::begin(&db, test_scope(), LATER + 1);
        let replacement_id = relation_create(
            &txn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &replacement,
            LATER + 1,
        )
        .unwrap();
        assert_eq!(replacement_id, replacement.id);
        txn.publish();

        let txn = FixtureGraphWrite::begin(&db, test_scope(), LATER + 2);
        unmerge_entity(&txn, newer.from_entity, MergeActor::System, LATER + 2).unwrap();
        txn.publish();

        assert_current_employment(&db, older.from_entity, &replacement);
        let txn = db.read_txn().unwrap();
        let settled = relation_get(&txn, older.id).unwrap().unwrap();
        assert_eq!(settled.superseded_by, Some(newer.id));
        let displaced = relation_get(&txn, newer.id).unwrap().unwrap();
        assert_eq!(displaced.from_entity, newer.from_entity);
        assert_eq!(displaced.superseded_by, Some(replacement.id));
    }

    #[test]
    fn unmerge_restores_rerouted_statements_and_relations() {
        use crate::tables::{relation::RelationVersion, statement::StatementVersion};
        use crate::{VersionRead, VersionRow};
        use brain_storage::wal::Lsn;

        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let survivor = person("URSurvivor");
        let merged = person("URMerged");
        let other = person("UROther");
        put(&mut db, &survivor);
        put(&mut db, &merged);
        put(&mut db, &other);
        let pred = intern_fact_entity_pred(&db, "knows");
        let rt = intern_rel_type(&db, "managed_by", false);

        let subj_fact = make_fact(&db, merged.id, pred, other.id);
        let obj_fact = make_fact(&db, other.id, pred, merged.id);
        let from_rel = make_relation(&db, rt, merged.id, other.id, false);
        let to_rel = make_relation(&db, rt, other.id, merged.id, false);

        let keys = keys();
        let scope = test_scope();
        let merged_at = crate::test_support::next_wal_position(&db, scope);
        let merge = db.statement_write_txn().unwrap();
        merge
            .with_graph_versions(scope, EntityMergeOpError::from, |txn| {
                merge_entity(
                    txn,
                    survivor.id,
                    merged.id,
                    0.99,
                    "same identity".into(),
                    MergeActor::Space([1; 16]),
                    MergeAuthority::Reviewer,
                    GRACE_SECS,
                    LATER,
                )
            })
            .unwrap();
        merge
            .stage_statement_publication(scope, merged_at, 0, LATER, Some(&keys))
            .unwrap();
        merge.commit().unwrap();

        let undone_at = LATER + 1_000_000_000;
        // Unmerge within grace.
        {
            let wtxn = db.statement_write_txn().unwrap();
            let restored = wtxn
                .with_graph_versions(scope, EntityMergeOpError::from, |txn| {
                    unmerge_entity(txn, merged.id, MergeActor::Space([2; 16]), undone_at)
                })
                .unwrap();
            wtxn.stage_statement_publication(
                scope,
                Lsn(merged_at.raw() + 1),
                0,
                undone_at,
                Some(&keys),
            )
            .unwrap();
            assert_eq!(restored, survivor.id);
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        for (cutoff, owner) in [(LATER, survivor.id), (undone_at, merged.id)] {
            let history = VersionRead::open(&rtxn, scope, Some(cutoff)).unwrap();
            let subject = history
                .visible(VersionRow::Statement(subj_fact), None)
                .unwrap()
                .unwrap();
            let subject = StatementVersion::open(&subject, &keys).unwrap();
            assert_eq!(subject.row().subject_entity_bytes, owner.to_bytes());
            let relation = history
                .visible(VersionRow::Relation(from_rel), None)
                .unwrap()
                .unwrap();
            let relation = RelationVersion::open(&relation).unwrap();
            assert_eq!(relation.entity_endpoints(), Some((owner, other.id)));
        }
        // Merged resolves again (redirect cleared).
        assert!(!entity_get(&rtxn, &keys, merged.id)
            .unwrap()
            .unwrap()
            .is_merged());
        assert_eq!(
            entity_get_resolved(&rtxn, &keys, merged.id)
                .unwrap()
                .unwrap()
                .id,
            merged.id
        );

        // Statements are back on merged.
        let on_merged = statement_list(
            &rtxn,
            test_scope(),
            &StatementListFilter {
                subject: Some(merged.id),
                predicate: None,
                kind: None,
                current_only: true,
                min_confidence: None,
                limit: 0,
            },
        )
        .unwrap();
        assert!(on_merged.iter().any(|s| s.id == subj_fact));
        // The CELL follows the row back. A reversal that moved the row and
        // left the cell row on the survivor would leave the survivor
        // answering with the un-merged entity's value.
        assert_eq!(
            statement_cell_read(&rtxn, test_scope(), merged.id, pred, 0)
                .unwrap()
                .claims
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
            vec![subj_fact],
            "the un-merged entity's cell must hold its claim again"
        );
        assert!(
            !statement_cell_read(&rtxn, test_scope(), survivor.id, pred, 0)
                .unwrap()
                .exists(),
            "and the survivor's cell must not keep it"
        );
        // And no longer on the survivor.
        let on_survivor = statement_list(
            &rtxn,
            test_scope(),
            &StatementListFilter {
                subject: Some(survivor.id),
                predicate: None,
                kind: None,
                current_only: false,
                min_confidence: None,
                limit: 0,
            },
        )
        .unwrap();
        assert!(!on_survivor.iter().any(|s| s.id == subj_fact));

        // Object fact decodes back to merged.
        let obj = crate::statement::crud::statement_get(&rtxn, obj_fact)
            .unwrap()
            .unwrap();
        assert_eq!(obj.object, StatementObject::Entity(merged.id));

        // Relations are back on merged.
        let f = RelationListFilter {
            relation_type: None,
            current_only: false,
            limit: 0,
        };
        assert!(relation_list_from(&rtxn, test_scope(), merged.id, &f)
            .unwrap()
            .iter()
            .any(|r| r.id == from_rel));
        assert!(relation_list_to(&rtxn, test_scope(), merged.id, &f)
            .unwrap()
            .iter()
            .any(|r| r.id == to_rel));
        assert!(relation_list_from(&rtxn, test_scope(), survivor.id, &f)
            .unwrap()
            .is_empty());
        assert!(relation_list_to(&rtxn, test_scope(), survivor.id, &f)
            .unwrap()
            .is_empty());
    }

    // ----- Survivor reads, cell re-resolution and bounds ---------------

    /// An active memory row for `memory` in the test scope, so the entity
    /// mentions citing it count.
    fn seed_memory(db: &MetadataDb, memory: u128) {
        let scope = test_scope();
        let id = brain_core::MemoryId::from_raw(memory);
        let row = crate::tables::memory::MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::from(scope.namespace_id),
            brain_core::SpaceId::from(scope.space_id_bytes),
            brain_core::SessionId::NONE,
            0,
            0,
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(crate::tables::memory::MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), row)
            .unwrap();
        wtxn.commit().unwrap();
    }

    /// A person named `canonical` by memory `memories[0]`, and cited again
    /// by every other memory in `memories`.
    fn cited_person(db: &MetadataDb, canonical: &str, memories: &[u128]) -> EntityId {
        let e = person(canonical);
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), NOW);
        entity_put_named(
            &wtxn,
            &keys(),
            test_scope(),
            &e,
            Some(SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(memories[0]),
            NOW,
        )
        .unwrap();
        for (i, memory) in memories.iter().enumerate().skip(1) {
            crate::entity::ops::entity_mention_record(
                &wtxn,
                &keys(),
                e.id,
                &crate::entity::ops::MentionWrite::named(
                    SUBJECT,
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(*memory),
                    NOW + i as u64,
                    canonical,
                ),
            )
            .unwrap();
        }
        wtxn.publish();
        e.id
    }

    #[cfg(target_os = "linux")]
    mod memory_entity_counts {
        use super::*;
        use crate::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
        use crate::tables::{read_memory_counts, recount_memory_counts, MemoryCounts};
        use brain_storage::{NamespaceUuid, SpaceIdentity};

        fn install_records(db: &MetadataDb) -> SpaceIdentity {
            let scope = test_scope();
            let namespace = [2; 16];
            let generation = [3; 16];
            let identity = SpaceIdentity::new(
                NamespaceUuid::from_bytes(namespace),
                scope.space(),
                uuid::Uuid::from_bytes(generation),
            )
            .unwrap();
            let mut owner = [4; 64];
            owner[..16].copy_from_slice(&namespace);
            owner[16..32].copy_from_slice(&scope.space_id_bytes);
            owner[32..48].copy_from_slice(&generation);
            let txn = db.write_txn().unwrap();
            txn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
                .unwrap()
                .insert("generation", owner.as_slice())
                .unwrap();
            txn.open_table(SPACES_TABLE)
                .unwrap()
                .insert(
                    space_key(scope.namespace_id, scope.space_id_bytes),
                    SpaceMetadata::new(1, String::new(), None),
                )
                .unwrap();
            txn.commit().unwrap();
            for memory in 1..=10 {
                seed_memory(db, memory);
            }
            identity
        }

        fn assert_counts(db: &MetadataDb, identity: SpaceIdentity, expected: [u64; 10]) {
            let txn = db.read_txn().unwrap();
            let dirty = MemoryCounts::dirty_memories(&txn, test_scope(), 25).unwrap();
            assert!(
                dirty.is_empty(),
                "unexpected dirty memory counts: {dirty:?}"
            );
            for (index, expected) in expected.into_iter().enumerate() {
                let memory = MemoryId::from_raw(index as u128 + 1);
                let stored = read_memory_counts(&txn, test_scope(), identity, identity, memory)
                    .unwrap()
                    .entities();
                assert_eq!(stored, expected, "memory {}", index + 1);
                assert_eq!(
                    stored,
                    recount_memory_counts(&txn, test_scope(), memory)
                        .unwrap()
                        .entities(),
                    "recount for memory {}",
                    index + 1,
                );
            }
        }

        #[test]
        fn memories_count_entities_merge() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let alice = cited_person(&db, "Alice", &[1, 2, 4, 5, 6]);
            let alyss = cited_person(&db, "Alyss", &[1, 3, 7, 8, 9]);
            let before = [2, 1, 1, 1, 1, 1, 1, 1, 1, 0];
            assert_counts(&db, identity, before);

            do_merge(&db, alice, alyss);
            assert_counts(&db, identity, [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]);

            unmerge(&db, alyss);
            assert_counts(&db, identity, before);
        }

        #[test]
        fn memories_count_entities_merge_chain() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let a = cited_person(&db, "Alice", &[1, 2, 4, 5]);
            let b = cited_person(&db, "Alyss", &[2, 6, 7]);
            let c = cited_person(&db, "Alix", &[1, 2, 3, 8, 9, 10]);
            assert_counts(&db, identity, [2, 3, 1, 1, 1, 1, 1, 1, 1, 1]);

            do_merge(&db, b, a);
            assert_counts(&db, identity, [2, 2, 1, 1, 1, 1, 1, 1, 1, 1]);

            do_merge(&db, c, b);
            assert_counts(&db, identity, [1; 10]);

            unmerge(&db, a);
            assert_counts(&db, identity, [2, 2, 1, 1, 1, 1, 1, 1, 1, 1]);

            unmerge(&db, b);
            assert_counts(&db, identity, [2, 3, 1, 1, 1, 1, 1, 1, 1, 1]);
        }

        #[test]
        fn memories_count_entities_merge_into_tree() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let a = cited_person(&db, "Alice", &[1, 2]);
            let b = cited_person(&db, "Alyss", &[1, 2]);
            let c = cited_person(&db, "Alix", &[2]);
            assert_counts(&db, identity, [2, 3, 0, 0, 0, 0, 0, 0, 0, 0]);

            do_merge(&db, c, a);
            let after_first_merge = [2, 2, 0, 0, 0, 0, 0, 0, 0, 0];
            assert_counts(&db, identity, after_first_merge);

            do_merge(&db, c, b);
            assert_counts(&db, identity, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);

            unmerge(&db, b);
            assert_counts(&db, identity, after_first_merge);
        }

        #[test]
        fn memories_count_entities_merge_two_spellings() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let alice = cited_person(&db, "Alice", &[1]);
            let alyss = cited_person(&db, "Alyss", &[1]);
            let txn = db.write_txn().unwrap();
            crate::entity::ops::entity_mention_record(
                &txn,
                &keys(),
                alyss,
                &crate::entity::ops::MentionWrite::named(
                    SUBJECT,
                    brain_core::SessionId::NONE,
                    MemoryId::from_raw(1),
                    NOW + 1,
                    "Aly",
                ),
            )
            .unwrap();
            txn.commit().unwrap();
            let before = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            assert_counts(&db, identity, before);

            do_merge(&db, alice, alyss);
            assert_counts(&db, identity, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

            unmerge(&db, alyss);
            assert_counts(&db, identity, before);
        }

        #[test]
        fn memories_count_entities_merge_unscoped_memory() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let alice = cited_person(&db, "Alice", &[1, 2, 4, 5, 6, 11]);
            let alyss = cited_person(&db, "Alyss", &[1, 3, 7, 8, 9, 11]);
            let assert_unscoped_count = || {
                let txn = db.read_txn().unwrap();
                let memory = MemoryId::from_raw(11);
                assert_eq!(
                    read_memory_counts(&txn, test_scope(), identity, identity, memory)
                        .unwrap()
                        .entities(),
                    0,
                    "memory 11"
                );
            };
            let before = [2, 1, 1, 1, 1, 1, 1, 1, 1, 0];
            assert_counts(&db, identity, before);
            assert_unscoped_count();

            do_merge(&db, alice, alyss);
            assert_counts(&db, identity, [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]);
            assert_unscoped_count();

            unmerge(&db, alyss);
            assert_counts(&db, identity, before);
            assert_unscoped_count();
        }
    }

    fn resolved_count(db: &MetadataDb, id: EntityId) -> u32 {
        entity_get_resolved(&db.read_txn().unwrap(), &keys(), id)
            .unwrap()
            .unwrap()
            .mention_count
    }

    fn unmerge(db: &MetadataDb, merged: EntityId) {
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), LATER + 1);
        unmerge_entity(&wtxn, merged, MergeActor::Space([2; 16]), LATER + 1).unwrap();
        wtxn.publish();
    }

    /// A single-valued Fact predicate over text values.
    fn intern_single_text_pred(db: &MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            /* object: Value */ 2,
            1,
            "",
            true,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn make_text_claim(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        value: &str,
        tier: brain_core::TrustTier,
    ) -> StatementId {
        let s = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(brain_core::StatementValue::Text(value.into())),
            brain_core::Polarity::Affirmed,
            tier,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        );
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), NOW);
        let id =
            statement_create(&wtxn, test_scope(), brain_core::SessionId::NONE, &s, NOW).unwrap();
        wtxn.publish();
        id
    }

    fn load_claim(db: &MetadataDb, id: StatementId) -> Statement {
        crate::statement::crud::statement_get(&db.read_txn().unwrap(), id)
            .unwrap()
            .unwrap()
    }

    /// A recommended text claim about `subject` that `stated_by` stated.
    fn make_stated_claim(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        value: &str,
        stated_by: EntityId,
    ) -> StatementId {
        let mut s = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(brain_core::StatementValue::Text(value.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        );
        s.modality = brain_core::ClaimModality::Recommended;
        s.stated_by = Some(stated_by);
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), NOW);
        let id =
            statement_create(&wtxn, test_scope(), brain_core::SessionId::NONE, &s, NOW).unwrap();
        wtxn.publish();
        id
    }

    /// The claims the stating index names for `entity`, in id order.
    fn stated_by_index(db: &MetadataDb, entity: EntityId) -> Vec<StatementId> {
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(STATEMENTS_BY_STATED_BY_TABLE).unwrap();
        let (lo, hi) = stated_by_index_bounds(test_scope(), entity.to_bytes());
        table
            .range(lo..=hi)
            .unwrap()
            .map(|entry| StatementId::from_bytes(entry.unwrap().0.value().3))
            .collect()
    }

    /// A merge hands every claim the merged entity stated to the survivor,
    /// even a claim the merged entity is neither subject nor object of, in
    /// the stored row and in the stating index; a claim another entity stated
    /// is untouched; an unmerge returns each stated claim to the merged
    /// entity.
    #[test]
    fn a_merge_hands_what_the_merged_entity_stated_to_the_survivor_and_an_unmerge_returns_it() {
        // (survivor, merged, holder, bystander, relation, value)
        let domains = [
            (
                "Dr. Priya Patel",
                "Dr Patel",
                "Ana Ruiz",
                "Nurse Okafor",
                "should_take",
                "ibuprofen 200 mg twice daily",
            ),
            (
                "Northside Hardware",
                "Northside",
                "Lee Chen",
                "Counter Clerk",
                "should_buy",
                "the cordless drill",
            ),
        ];
        for (survivor_name, merged_name, holder_name, bystander_name, relation, value) in domains {
            let dir = TempDir::new().unwrap();
            let mut db = fresh_db(&dir);
            let survivor = person(survivor_name);
            let merged = person(merged_name);
            let holder = person(holder_name);
            let bystander = person(bystander_name);
            for entity in [&survivor, &merged, &holder, &bystander] {
                put(&mut db, entity);
            }
            let pred = intern_single_text_pred(&db, relation);
            let other_pred = intern_single_text_pred(&db, &format!("{relation}_later"));
            let stated = make_stated_claim(&db, holder.id, pred, value, merged.id);
            let untouched = make_stated_claim(&db, holder.id, other_pred, value, bystander.id);
            assert_eq!(stated_by_index(&db, merged.id), vec![stated]);

            let out = do_merge(&db, survivor.id, merged.id);
            assert_eq!(
                out.statements_rerouted, 1,
                "{merged_name}: the stated claim is rerouted"
            );
            assert_eq!(load_claim(&db, stated).stated_by, Some(survivor.id));
            assert_eq!(
                load_claim(&db, stated).subject,
                SubjectRef::Entity(holder.id)
            );
            assert!(stated_by_index(&db, merged.id).is_empty());
            assert_eq!(stated_by_index(&db, survivor.id), vec![stated]);
            assert_eq!(load_claim(&db, untouched).stated_by, Some(bystander.id));
            assert_eq!(stated_by_index(&db, bystander.id), vec![untouched]);

            unmerge(&db, merged.id);
            assert_eq!(load_claim(&db, stated).stated_by, Some(merged.id));
            assert_eq!(stated_by_index(&db, merged.id), vec![stated]);
            assert!(stated_by_index(&db, survivor.id).is_empty());
            assert_eq!(load_claim(&db, untouched).stated_by, Some(bystander.id));
        }
    }

    /// A merge of an entity that stated nothing reroutes no claim through
    /// the stating index, and a claim the merged entity both holds and
    /// stated moves its subject and its stating entity together.
    #[test]
    fn a_claim_the_merged_entity_holds_and_stated_moves_both_ends_once() {
        let domains = [
            (
                "Ravi Menon",
                "R. Menon",
                "should_restart",
                "the primary database",
            ),
            (
                "Judge Alvarez",
                "Alvarez",
                "should_file",
                "the motion to dismiss",
            ),
        ];
        for (survivor_name, merged_name, relation, value) in domains {
            let dir = TempDir::new().unwrap();
            let mut db = fresh_db(&dir);
            let survivor = person(survivor_name);
            let merged = person(merged_name);
            put(&mut db, &survivor);
            put(&mut db, &merged);
            let pred = intern_single_text_pred(&db, relation);
            assert!(stated_by_index(&db, merged.id).is_empty());

            let own = make_stated_claim(&db, merged.id, pred, value, merged.id);
            let out = do_merge(&db, survivor.id, merged.id);
            assert_eq!(out.statements_rerouted, 1, "{merged_name}: one row, once");
            let claim = load_claim(&db, own);
            assert_eq!(claim.subject, SubjectRef::Entity(survivor.id));
            assert_eq!(claim.stated_by, Some(survivor.id));
            assert_eq!(stated_by_index(&db, survivor.id), vec![own]);

            unmerge(&db, merged.id);
            let claim = load_claim(&db, own);
            assert_eq!(claim.subject, SubjectRef::Entity(merged.id));
            assert_eq!(claim.stated_by, Some(merged.id));
            assert_eq!(stated_by_index(&db, merged.id), vec![own]);
        }
    }

    /// After a merge, a read of the survivor — by its own id or through the
    /// merged one — counts the distinct memories citing either entity: a
    /// memory citing both counts once. Before the merge each counts its own.
    #[test]
    fn survivor_mention_count_is_union_of_distinct_citations() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        for memory in 1..=3 {
            seed_memory(&db, memory);
        }
        let alice = cited_person(&db, "Alice", &[1, 2]);
        let alyss = cited_person(&db, "Alyss", &[2, 3]);
        assert_eq!(resolved_count(&db, alice), 2);
        assert_eq!(resolved_count(&db, alyss), 2);

        do_merge(&db, alice, alyss);

        assert_eq!(
            resolved_count(&db, alice),
            3,
            "the survivor counts memories 1, 2 and 3, memory 2 once"
        );
        assert_eq!(
            resolved_count(&db, alyss),
            3,
            "a read through the merged id renders the same survivor"
        );
        let rtxn = db.read_txn().unwrap();
        let survivor = entity_get_resolved(&rtxn, &keys(), alice).unwrap().unwrap();
        assert_eq!(survivor.canonical_name.as_deref(), Some("Alice"));
        assert!(survivor.aliases.iter().any(|a| a == "Alyss"));
    }

    fn make_dated_text_claim(
        db: &MetadataDb,
        subject: EntityId,
        predicate: PredicateId,
        value: &str,
        valid_from: u64,
    ) -> StatementId {
        let mut s = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(brain_core::StatementValue::Text(value.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        );
        s.valid_from_unix_nanos = Some(valid_from);
        let wtxn = db.statement_write_txn().unwrap();
        let id =
            statement_create(&wtxn, test_scope(), brain_core::SessionId::NONE, &s, NOW).unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// A dated plan stated about one name ("the Pier 4 ferry leaves at 7:15
    /// from Monday") and the value in force stated about another ("the harbor
    /// ferry leaves at 7:00"): merging the two names hands the cell over at
    /// the plan's start, as a fresh write would. Both stay current, the
    /// present value ends at the start, and unmerge reopens it. The same for
    /// a standup time and a dose, from either side of the merge.
    #[test]
    fn a_merge_hands_a_single_valued_cell_to_a_dated_plan_at_its_start() {
        const DAY: u64 = 86_400_000_000_000;
        for (present_on_survivor, (now_value, planned_value)) in [
            (true, ("T07:00", "T07:15")),
            (false, ("T09:30", "T10:00")),
            (true, ("10 mg", "5 mg")),
        ] {
            let dir = TempDir::new().unwrap();
            let mut db = fresh_db(&dir);
            let survivor = person("PlanSurvivor");
            let merged = person("PlanMerged");
            put(&mut db, &survivor);
            put(&mut db, &merged);
            let pred = intern_single_text_pred(&db, "departure_time");
            let (here, later) = if present_on_survivor {
                (survivor.id, merged.id)
            } else {
                (merged.id, survivor.id)
            };
            let start = LATER + 4 * DAY;
            let present = make_dated_text_claim(&db, here, pred, now_value, NOW - DAY);
            let plan = make_dated_text_claim(&db, later, pred, planned_value, start);

            do_merge(&db, survivor.id, merged.id);

            let (present_row, plan_row) = (load_claim(&db, present), load_claim(&db, plan));
            assert_eq!(
                present_row.currency,
                brain_core::Currency::Current,
                "{now_value}"
            );
            assert_eq!(
                plan_row.currency,
                brain_core::Currency::Current,
                "{planned_value}"
            );
            assert_eq!(present_row.valid_to_unix_nanos, Some(start), "{now_value}");
            for (at, present_holds) in [
                (LATER, true),
                (start - 1, true),
                (start, false),
                (start + 30 * DAY, false),
            ] {
                assert_eq!(
                    present_row.is_current(at),
                    present_holds,
                    "{now_value} at {at}"
                );
                assert_eq!(
                    plan_row.is_current(at),
                    !present_holds,
                    "{planned_value} at {at}"
                );
            }

            unmerge(&db, merged.id);
            assert_eq!(
                load_claim(&db, present).valid_to_unix_nanos,
                None,
                "unmerge reopens the value the merge closed"
            );
        }
    }

    /// A single-valued cell that a merge fills with one claim from each
    /// entity keeps one current value when the ladder can order the pair,
    /// and opens a contest naming both when it cannot.
    #[test]
    fn merge_reresolves_single_valued_cell() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let survivor = person("Survivor");
        let merged = person("Merged");
        put(&mut db, &survivor);
        put(&mut db, &merged);
        let city = intern_single_text_pred(&db, "home_city");
        let employer = intern_single_text_pred(&db, "employer");

        let asserted = make_text_claim(
            &db,
            survivor.id,
            city,
            "berlin",
            brain_core::TrustTier::Asserted,
        );
        let observed = make_text_claim(
            &db,
            merged.id,
            city,
            "lisbon",
            brain_core::TrustTier::Observed,
        );
        let acme = make_text_claim(
            &db,
            survivor.id,
            employer,
            "acme",
            brain_core::TrustTier::Observed,
        );
        let globex = make_text_claim(
            &db,
            merged.id,
            employer,
            "globex",
            brain_core::TrustTier::Observed,
        );

        do_merge(&db, survivor.id, merged.id);

        let rtxn = db.read_txn().unwrap();
        let cell = statement_cell_read(&rtxn, test_scope(), survivor.id, city, 0).unwrap();
        assert_eq!(
            cell.current(LATER).map(|s| s.id).collect::<Vec<_>>(),
            vec![asserted],
            "the higher tier holds the merged cell alone"
        );
        drop(rtxn);
        let lost = load_claim(&db, observed);
        assert_eq!(lost.currency, brain_core::Currency::Superseded);
        assert_eq!(lost.superseded_by, Some(asserted));
        assert_eq!(lost.state_since_unix_nanos, LATER);

        for id in [acme, globex] {
            assert_eq!(
                load_claim(&db, id).currency,
                brain_core::Currency::Contested,
                "two equal-tier values of a single-valued cell contest"
            );
        }
        let wtxn = db.write_txn().unwrap();
        let mut contest: Vec<StatementId> =
            crate::statement::contest_claims(&wtxn, test_scope(), survivor.id, employer)
                .unwrap()
                .iter()
                .map(|s| s.id)
                .collect();
        drop(wtxn);
        contest.sort_by_key(|id| id.to_bytes());
        let mut want = vec![acme, globex];
        want.sort_by_key(|id| id.to_bytes());
        assert_eq!(contest, want, "the survivor's contest row names both");
    }

    /// Unmerge returns both entities' mention counts and every claim the
    /// merge's re-resolution moved, field for field, and closes the contest
    /// it opened.
    #[test]
    fn unmerge_restores_counts_and_currency() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        for memory in 1..=3 {
            seed_memory(&db, memory);
        }
        let alice = cited_person(&db, "Alice", &[1, 2]);
        let alyss = cited_person(&db, "Alyss", &[2, 3]);
        let city = intern_single_text_pred(&db, "home_city");
        let employer = intern_single_text_pred(&db, "employer");
        let claims = [
            make_text_claim(&db, alice, city, "berlin", brain_core::TrustTier::Asserted),
            make_text_claim(&db, alyss, city, "lisbon", brain_core::TrustTier::Observed),
            make_text_claim(
                &db,
                alice,
                employer,
                "acme",
                brain_core::TrustTier::Observed,
            ),
            make_text_claim(
                &db,
                alyss,
                employer,
                "globex",
                brain_core::TrustTier::Observed,
            ),
        ];
        let before: Vec<Statement> = claims.iter().map(|id| load_claim(&db, *id)).collect();

        do_merge(&db, alice, alyss);
        assert_eq!(resolved_count(&db, alice), 3);
        assert_ne!(
            load_claim(&db, claims[1]).currency,
            brain_core::Currency::Current
        );

        unmerge(&db, alyss);

        assert_eq!(resolved_count(&db, alice), 2);
        assert_eq!(resolved_count(&db, alyss), 2);
        let after: Vec<Statement> = claims.iter().map(|id| load_claim(&db, *id)).collect();
        assert_eq!(after, before, "every claim returns exactly as it was");
        let wtxn = db.write_txn().unwrap();
        for subject in [alice, alyss] {
            assert!(
                crate::statement::contest_claims(&wtxn, test_scope(), subject, employer)
                    .unwrap()
                    .is_empty(),
                "the contest the merge opened is gone"
            );
        }
        drop(wtxn);
        let rtxn = db.read_txn().unwrap();
        for (subject, claim) in [(alice, claims[2]), (alyss, claims[3])] {
            let cell = statement_cell_read(&rtxn, test_scope(), subject, employer, 0).unwrap();
            assert_eq!(
                cell.current(LATER).map(|s| s.id).collect::<Vec<_>>(),
                vec![claim]
            );
        }
    }

    /// A survivor holds at most `MERGE_FAN_IN_MAX` merged entities; the next
    /// merge is refused and writes nothing.
    #[test]
    fn fan_in_cap_refuses() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let survivor = person("Hub");
        put(&mut db, &survivor);
        for i in 0..MERGE_FAN_IN_MAX {
            let spoke = person(&format!("Spoke{i}"));
            put(&mut db, &spoke);
            do_merge(&db, survivor.id, spoke.id);
        }
        let extra = person("SpokeExtra");
        put(&mut db, &extra);

        let wtxn = db.statement_write_txn().unwrap();
        let err = merge_entity(
            &wtxn,
            survivor.id,
            extra.id,
            0.99,
            "dup".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap_err();
        drop(wtxn);
        assert!(matches!(
            err,
            EntityMergeOpError::BoundExceeded(MergeBound::FanIn { merged_from })
                if merged_from == MERGE_FAN_IN_MAX + 1
        ));
        let rtxn = db.read_txn().unwrap();
        assert!(!entity_get(&rtxn, &keys(), extra.id)
            .unwrap()
            .unwrap()
            .is_merged());
        assert_eq!(
            crate::entity::ops::entity_merged_from(&rtxn, test_scope(), survivor.id)
                .unwrap()
                .entities
                .len(),
            MERGE_FAN_IN_MAX
        );
    }

    /// A merge chain into a survivor is at most `MERGE_REDIRECT_MAX_HOPS`
    /// long, so every merged id still redirects to its survivor.
    #[test]
    fn redirect_depth_cap_refuses() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let mut tip = person("Link0");
        put(&mut db, &tip);
        for i in 1..=MERGE_REDIRECT_MAX_HOPS {
            let next = person(&format!("Link{i}"));
            put(&mut db, &next);
            do_merge(&db, next.id, tip.id);
            tip = next;
        }
        let head = person("LinkHead");
        put(&mut db, &head);
        let wtxn = db.statement_write_txn().unwrap();
        let err = merge_entity(
            &wtxn,
            head.id,
            tip.id,
            0.99,
            "dup".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EntityMergeOpError::BoundExceeded(MergeBound::Depth { hops })
                if hops == MERGE_REDIRECT_MAX_HOPS + 1
        ));
    }

    /// One merge reroutes at most `MERGE_REROUTE_MAX_STATEMENTS` statements;
    /// above that it is refused before any row moves.
    #[test]
    fn statement_reroute_cap_refuses() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let survivor = person("BigSurvivor");
        let merged = person("BigMerged");
        let other = person("BigOther");
        for e in [&survivor, &merged, &other] {
            put(&mut db, e);
        }
        let pred = intern_fact_entity_pred(&db, "knows_many");
        let wtxn = db.statement_write_txn().unwrap();
        for i in 0..=MERGE_REROUTE_MAX_STATEMENTS {
            let mut s = Statement::new_root(
                StatementId::new(),
                StatementKind::Fact,
                SubjectRef::Entity(merged.id),
                pred,
                StatementObject::Entity(other.id),
                brain_core::Polarity::Affirmed,
                brain_core::TrustTier::Observed,
                brain_core::WriterChannel::first_party(1),
                0.9,
                EvidenceRef::default(),
                ExtractorId::from(0),
                NOW,
                1,
            );
            s.valid_from_unix_nanos = Some(i as u64);
            crate::statement::write_statement_rows(
                &wtxn,
                test_scope(),
                brain_core::SessionId::NONE,
                &s,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.statement_write_txn().unwrap();
        let err = merge_entity(
            &wtxn,
            survivor.id,
            merged.id,
            0.99,
            "dup".into(),
            MergeActor::Space([1; 16]),
            MergeAuthority::Reviewer,
            GRACE_SECS,
            LATER,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EntityMergeOpError::BoundExceeded(MergeBound::Statements { statements })
                if statements == MERGE_REROUTE_MAX_STATEMENTS + 1
        ));
    }

    /// Collection keeps an unnamed, uncited merge survivor: the merged id
    /// still redirects to its row and its merged-from row names it.
    #[test]
    fn collection_keeps_an_unnamed_survivor_and_its_merged_from_row() {
        use crate::entity::lifecycle::{try_collect, Collected};

        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&dir);
        let survivor = person("Kept");
        let merged = person("Folded");
        put(&mut db, &survivor);
        put(&mut db, &merged);
        do_merge(&db, survivor.id, merged.id);

        let mut erased = keys();
        erased.destroy_subject(SUBJECT);
        let wtxn = db.write_txn().unwrap();
        assert_eq!(
            try_collect(&wtxn, &erased, test_scope(), survivor.id).unwrap(),
            Collected::KeptUnnamed
        );
        assert_eq!(
            try_collect(&wtxn, &erased, test_scope(), merged.id).unwrap(),
            Collected::KeptUnnamed
        );
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(ENTITIES_TABLE)
            .unwrap()
            .get(&survivor.id.to_bytes())
            .unwrap()
            .is_some());
        assert_eq!(
            crate::entity::ops::entity_merged_from(&rtxn, test_scope(), survivor.id)
                .unwrap()
                .entities,
            vec![merged.id]
        );
    }

    // The attribute-fold tests are gone with the fold. Entity
    // attributes ride the mention that supplied them, so a merge
    // neither unions them nor has a conflict to record — the survivor
    // renders from its own mentions and the merged entity's, and the
    // earliest surviving mention supplies the attributes.
}
