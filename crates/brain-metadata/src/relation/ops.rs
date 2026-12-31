//! Relation CRUD over the unified edge table + sidecar metadata.
//!
//! Substrate edges and typed relations are collapsed into one redb
//! table pair. This module is the typed-relation writer
//! plus reader projections on that pair:
//!
//! - `relation_create` writes one row to
//!   [`crate::tables::edge::EDGES_TABLE`] + its reverse, and one row
//!   to [`RELATION_METADATA_TABLE`] (the sidecar) + 0..N rows to
//!   [`RELATION_BY_EVIDENCE_TABLE`].
//! - `relation_supersede` updates the old sidecar (`is_current = 0`,
//!   `superseded_by = new_id`, validity ends at or before the new relation's
//!   start) and inserts the successor. The edge row of the superseded
//!   relation stays and its earlier image retains the original validity.
//! - `relation_tombstone` flips the sidecar `tombstoned` bit; the
//!   edge row stays.
//! - `relation_list_from` / `_to` walk the unified edge table
//!   (`walk_outgoing` / `walk_incoming` filtered to `Typed`) and
//!   project sidecar metadata back to [`Relation`].
//! - `relation_get` is a sidecar point lookup keyed by `RelationId`.
//! - Cardinality probes prefix-scan the unified table by
//!   `(from, Typed(rel_type_id), *)` and filter on sidecar
//!   `is_current = 1`.
//!
//! Point reads through [`relation_get_with_properties`] include properties
//! for the caller's scope. A missing subject key leaves the relation's
//! shape readable with empty properties. Shape reads, listings and
//! traversal leave properties sealed.

use crate::space_history::HistoryRelation;
use crate::space_stats::GraphRowTable;
use crate::{RowVisibility, VersionRead};
use brain_core::nodes::relation::ValidityFilter;
use brain_core::{canonical_pair, Relation};
use brain_core::{
    Cardinality, EdgeKindRef, EntityId, EntityTypeId, MemoryId, NodeRef, RelationId, RelationTypeId,
};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::entity::ops::EntityOpError;
use crate::relation::types::RelationTypeOpError;
use crate::tables::edge::{
    self, derived_by, origin, EdgeData, EdgeKeyError, EdgeOpError, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use crate::tables::entity::EntityMetadata;
use crate::tables::entity_mention::{MentionKeyError, SubjectDataKeys};
use crate::tables::memory::MemoryMetadata;
use crate::tables::relation::{
    metadata_from_relation, relation_from_metadata, relation_with_properties, RelationAttribution,
    RelationMetadata, RelationPropertyError, CURRENT_RELATIONS_BY_MEMORY,
    RELATIONS_BY_SESSION_TABLE, RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE,
};
use crate::tables::scope::RowScope;
use crate::tables::space::{space_key, SPACES_TABLE};

use super::edge_log::{self, EdgeGroup, EdgeLogEntry, RelationOrder};

mod edge_refold;
mod slot_settle;

pub use slot_settle::{
    relation_settle_in_place, relation_settle_merged_slots, relation_settlement_restore,
};

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug)]
pub enum RelationOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("edge op error: {0}")]
    EdgeOp(#[from] EdgeOpError),

    #[error("edge key decode error: {0}")]
    EdgeKey(#[from] EdgeKeyError),

    #[error("relation {0:?} not found")]
    NotFound(RelationId),

    #[error("relation {0:?} already exists")]
    AlreadyExists(RelationId),

    #[error("relation type {0:?} not registered")]
    UnknownRelationType(RelationTypeId),

    #[error("entity {0:?} not registered")]
    UnknownEntity(EntityId),

    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),

    #[error("relation {0:?} already superseded by {1:?}")]
    AlreadySuperseded(RelationId, RelationId),

    #[error("relation {0:?} is tombstoned")]
    AlreadyTombstoned(RelationId),

    #[error("relation type mismatch on supersede: old={old:?} new={new:?}")]
    TypeMismatch {
        old: RelationTypeId,
        new: RelationTypeId,
    },

    #[error("endpoint mismatch on supersede")]
    EndpointMismatch,

    #[error(
        "cardinality violation ({variant:?}): {conflicting} existing current relation(s) conflict"
    )]
    CardinalityViolation {
        variant: Cardinality,
        conflicting: usize,
    },

    /// The relation type declares a concrete `from` / `to` entity type
    /// and the supplied endpoint has a different one. `side` is
    /// `"from"` or `"to"`.
    #[error(
        "entity type violation on {side}: relation type requires {expected:?} but entity {entity:?} is {actual:?}"
    )]
    EndpointTypeViolation {
        side: &'static str,
        entity: EntityId,
        expected: EntityTypeId,
        actual: EntityTypeId,
    },

    /// The declared refinement hierarchy refused the edge, or could not be
    /// consulted. [`HierarchyError::WouldCloseCycle`] is the refusal a caller
    /// acts on: a hierarchy must stay acyclic, because with a cycle every
    /// object in it refines every other and the refinement rung decides at
    /// random.
    ///
    /// [`HierarchyError::WouldCloseCycle`]: crate::schema::hierarchy::HierarchyError::WouldCloseCycle
    #[error("hierarchy: {0}")]
    Hierarchy(#[from] crate::schema::hierarchy::HierarchyError),

    #[error("relation type op: {0}")]
    RelationTypeOp(#[from] RelationTypeOpError),

    #[error("entity op: {0}")]
    EntityOp(#[from] EntityOpError),

    /// A relation's properties could not be sealed or opened.
    #[error("relation properties: {0}")]
    Properties(#[from] RelationPropertyError),
}

impl From<crate::VersionStoreError> for RelationOpError {
    fn from(error: crate::VersionStoreError) -> Self {
        match error {
            crate::VersionStoreError::Table(error) => Self::Table(error),
            crate::VersionStoreError::Storage(error) => Self::Storage(error),
            error => Self::Storage(crate::snapshot::version_storage_error(error)),
        }
    }
}

// ---------------------------------------------------------------------------
// Filter.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct RelationListFilter {
    pub relation_type: Option<RelationTypeId>,
    pub current_only: bool,
    /// Hard cap on returned rows. `0` defaults to [`DEFAULT_LIST_LIMIT`].
    pub limit: usize,
}

impl RelationListFilter {
    fn row_cap(&self) -> usize {
        if self.limit == 0 {
            DEFAULT_LIST_LIMIT
        } else {
            self.limit.min(DEFAULT_LIST_LIMIT)
        }
    }
}

pub const DEFAULT_LIST_LIMIT: usize = 1_000;

type Id = [u8; 16];

pub fn assertion_source_is_live(
    memories: &impl ReadableTable<Id, MemoryMetadata>,
    scope: RowScope,
    memory: MemoryId,
) -> Result<bool, redb::StorageError> {
    Ok(memories.get(memory.to_be_bytes())?.is_some_and(|row| {
        let row = row.value();
        row.namespace_id == scope.namespace_id
            && row.space_id_bytes == scope.space_id_bytes
            && row.is_active()
    }))
}

pub fn relation_endpoint_is_live(
    entities: &impl ReadableTable<Id, EntityMetadata>,
    scope: RowScope,
    entity: EntityId,
) -> Result<bool, redb::StorageError> {
    Ok(live_endpoint(entities, scope, entity)?.is_some())
}

fn live_endpoint(
    entities: &impl ReadableTable<Id, EntityMetadata>,
    scope: RowScope,
    entity: EntityId,
) -> Result<Option<EntityMetadata>, redb::StorageError> {
    Ok(entities
        .get(entity.to_bytes())?
        .map(|row| row.value())
        .filter(|row| {
            row.scope() == scope
                && !row.is_tombstoned()
                && !row.is_orphaned()
                && row.merged_into().is_none()
        }))
}

// ---------------------------------------------------------------------------
// Read paths.
// ---------------------------------------------------------------------------

/// Count relation metadata rows that name `relation_type_id`, capped at
/// `limit` (pass `usize::MAX` for an exact count). The question is whether
/// removing the registry row would leave a typed edge unable to name its
/// relation type, so tombstoned relations count because their metadata still
/// stamps the type id and remains part of history. The row namespace need not
/// be the namespace that coined the type, so namespace filtering is unsafe.
pub fn relation_reference_count_by_type(
    wtxn: &WriteTransaction,
    relation_type_id: RelationTypeId,
    limit: usize,
) -> Result<usize, RelationOpError> {
    if limit == 0 {
        return Ok(0);
    }
    let want = relation_type_id.raw();
    let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let mut count = 0usize;
    for entry in t.iter()? {
        let (_, v) = entry?;
        let row: RelationMetadata = v.value();
        if row.relation_type_id == want {
            count += 1;
            if count >= limit {
                break;
            }
        }
    }
    Ok(count)
}

/// Fetch a relation's shape by id. Returns `None` if absent.
///
/// `properties_blob` comes back empty; see the module docs.
pub fn relation_get(
    rtxn: &ReadTransaction,
    id: RelationId,
) -> Result<Option<Relation>, RelationOpError> {
    let t = rtxn.open_table(RELATION_METADATA_TABLE)?;
    let row: Option<RelationMetadata> = t.get(&id.to_bytes())?.map(|g| g.value());
    Ok(row.as_ref().map(|m| relation_from_metadata(id, m)))
}

/// Fetch one relation and open its properties within the supplied scope.
/// An absent, foreign or erased contribution returns `None`.
pub fn relation_get_with_properties(
    rtxn: &ReadTransaction,
    scope: RowScope,
    id: RelationId,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<Relation>, RelationOpError> {
    let versions = VersionRead::open(rtxn, scope, None)?;
    relation_get_scoped(&versions, scope, id, keys)
}

pub fn relation_get_scoped(
    versions: &VersionRead<'_>,
    scope: RowScope,
    id: RelationId,
    keys: &dyn SubjectDataKeys,
) -> Result<Option<Relation>, RelationOpError> {
    let Some(row) =
        versions.read_relation(id, crate::RowVisibility::Retained, ValidityFilter::Any)?
    else {
        return Ok(None);
    };
    if !relation_contributor_admitted(&row, keys) {
        return Ok(None);
    }
    match relation_with_properties(keys, scope, id, &row) {
        Ok(relation) => Ok(Some(relation)),
        Err(MentionKeyError::NoSubjectKey) => Ok(Some(relation_from_metadata(id, &row))),
        Err(err) => Err(RelationPropertyError::Key(err).into()),
    }
}

/// A relation asserted by a subject requires that contributor's current key.
pub fn relation_contributor_admitted(row: &RelationMetadata, keys: &dyn SubjectDataKeys) -> bool {
    row.asserted_by().is_none_or(|id| keys.holds_subject(id))
}

/// Walk a supersession chain. Anchor may be the chain root or any
/// chain member. Returns chain in version-ascending order.
pub fn relation_history(
    rtxn: &ReadTransaction,
    anchor: RelationId,
) -> Result<Vec<Relation>, RelationOpError> {
    let t = rtxn.open_table(RELATION_METADATA_TABLE)?;
    let anchor_row: Option<RelationMetadata> = t.get(&anchor.to_bytes())?.map(|g| g.value());
    let Some(anchor_row) = anchor_row else {
        return Err(RelationOpError::NotFound(anchor));
    };
    let chain_root_bytes = anchor_row.chain_root_bytes;
    // A supersession chain never crosses a tenant boundary, so the
    // anchor's own scope bounds the whole chain — filter the scan to it.
    let anchor_ns = anchor_row.namespace_id;
    let anchor_space = anchor_row.space_id_bytes;

    // Linear scan: chains are short (1–3 entries typical). A
    // chain-root secondary index can be added if this becomes hot.
    let mut chain = Vec::new();
    for entry in t.iter()? {
        let (k, v) = entry?;
        let m = v.value();
        if m.chain_root_bytes == chain_root_bytes
            && m.namespace_id == anchor_ns
            && m.space_id_bytes == anchor_space
        {
            let id = RelationId::from(k.value());
            chain.push(relation_from_metadata(id, &m));
        }
    }
    chain.sort_by_key(|r| r.version);
    Ok(chain)
}

fn relation_visibility(current_only: bool, include_tombstoned: bool) -> RowVisibility {
    match (current_only, include_tombstoned) {
        (true, _) => RowVisibility::Current,
        (false, true) => RowVisibility::Retained,
        (false, false) => RowVisibility::Visible,
    }
}

fn relation_matches_key(row: &RelationMetadata, key: &edge::EdgeKey, outgoing: bool) -> bool {
    let Ok(source) = row.source_node() else {
        return false;
    };
    let Ok(target) = row.target_node() else {
        return false;
    };
    let (from, to) = if outgoing {
        (source, target)
    } else {
        (target, source)
    };
    key.kind == EdgeKindRef::Typed(RelationTypeId::from(row.relation_type_id))
        && ((key.from == from && key.to == to)
            || (row.is_symmetric() && key.from == to && key.to == from))
}

/// List relations where `entity` is the `from` endpoint, optionally
/// filtered by relation type and `current_only`.
pub fn relation_list_from(
    rtxn: &ReadTransaction,
    scope: RowScope,
    entity: EntityId,
    filter: &RelationListFilter,
) -> Result<Vec<Relation>, RelationOpError> {
    list_directional(
        rtxn,
        &VersionRead::open(rtxn, scope, None)?,
        entity,
        filter,
        /* outgoing */ true,
        filter.row_cap(),
        (
            relation_visibility(filter.current_only, true),
            &super::filter::RelationFilter::default(),
            |_| true,
        ),
    )
}

/// List relations where `entity` is the `to` endpoint.
pub fn relation_list_to(
    rtxn: &ReadTransaction,
    scope: RowScope,
    entity: EntityId,
    filter: &RelationListFilter,
) -> Result<Vec<Relation>, RelationOpError> {
    list_directional(
        rtxn,
        &VersionRead::open(rtxn, scope, None)?,
        entity,
        filter,
        /* outgoing */ false,
        filter.row_cap(),
        (
            relation_visibility(filter.current_only, true),
            &super::filter::RelationFilter::default(),
            |_| true,
        ),
    )
}

/// List the relations extracted within one session, narrowed by
/// `filter`'s row predicates (`relation_type`, `current_only`).
///
/// `session` names exactly one session. `SessionId::NONE` selects the
/// relations carrying no session and nothing else; every other value
/// selects that session and nothing else. No value means "every session" —
/// a caller wanting the whole space anchors on an endpoint via
/// [`relation_list_from`] / [`relation_list_to`] instead.
///
/// Anchored on [`RELATIONS_BY_SESSION_TABLE`], so the walk visits one
/// session's sidecars rather than every edge at an endpoint. Tombstoned
/// relations are excluded unless `include_tombstoned`.
pub fn relation_list_in_session(
    rtxn: &ReadTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    filter: &RelationListFilter,
    include_tombstoned: bool,
) -> Result<Vec<Relation>, RelationOpError> {
    let cap = filter.row_cap();
    let ns = scope.namespace_id;
    let ag = scope.space_id_bytes;
    let want = session.raw();
    let by_session = rtxn.open_table(RELATIONS_BY_SESSION_TABLE)?;
    let versions = VersionRead::open(rtxn, scope, None)?;
    let visibility = relation_visibility(filter.current_only, include_tombstoned);
    let lo = (ns, ag, want, [0u8; 16]);
    let hi = (ns, ag, want, [0xffu8; 16]);
    let mut out = Vec::new();
    for entry in by_session.range(lo..=hi)? {
        let (k, _) = entry?;
        let (_, _, _, id_bytes) = k.value();
        let id = RelationId::from(id_bytes);
        let Some(meta) = versions.read_relation(id, visibility, ValidityFilter::Any)? else {
            continue;
        };
        if meta.session_id != want {
            continue;
        }
        if let Some(want_type) = filter.relation_type {
            if meta.relation_type_id != want_type.raw() {
                continue;
            }
        }
        out.push(relation_from_metadata(id, &meta));
        if out.len() >= cap {
            break;
        }
    }
    Ok(out)
}

/// The relations one traversal step may follow from `entity`: those of an
/// admitted type whose qualification `qualified` follows. Reads one extra
/// row to detect whether the directional cap omitted any rows.
pub fn relation_list_for_expansion(
    rtxn: &ReadTransaction,
    versions: &VersionRead<'_>,
    entity: EntityId,
    filter: &RelationListFilter,
    outgoing: bool,
    type_filter: impl Fn(RelationTypeId) -> bool,
    (edge_filter, qualified): (
        &super::filter::RelationFilter,
        super::traversal::QualifiedEdges,
    ),
) -> Result<Vec<Relation>, RelationOpError> {
    list_directional(
        rtxn,
        versions,
        entity,
        filter,
        outgoing,
        filter.row_cap() + 1,
        (
            relation_visibility(filter.current_only, false),
            edge_filter,
            |row: &RelationMetadata| {
                type_filter(RelationTypeId::from(row.relation_type_id))
                    && qualified.follows(row.polarity(), row.modality(), row.valid_from_unix_nanos)
            },
        ),
    )
}

fn list_directional(
    rtxn: &ReadTransaction,
    versions: &VersionRead<'_>,
    entity: EntityId,
    filter: &RelationListFilter,
    outgoing: bool,
    cap: usize,
    (visibility, edge_filter, include): (
        RowVisibility,
        &super::filter::RelationFilter,
        impl Fn(&RelationMetadata) -> bool,
    ),
) -> Result<Vec<Relation>, RelationOpError> {
    let kind_filter = filter.relation_type.map(EdgeKindRef::Typed);
    let anchor = NodeRef::Entity(entity);
    let (lo, hi) = edge::range_bounds(anchor, kind_filter);
    let table = if outgoing {
        rtxn.open_table(EDGES_TABLE)?
    } else {
        rtxn.open_table(EDGES_REVERSE_TABLE)?
    };

    let mut out = Vec::new();
    for entry in table.range(lo.as_slice()..=hi.as_slice())? {
        let (key, _) = entry?;
        let key = edge::EdgeKey::decode(key.value())?;
        if key.from != anchor || !matches!(key.kind, EdgeKindRef::Typed(_)) {
            continue;
        }
        if kind_filter.is_some_and(|want| key.kind != want) {
            continue;
        }
        let id = RelationId::from(key.disambiguator);
        let Some(meta) = edge_filter.resolve(versions, id, visibility)? else {
            continue;
        };
        if !relation_matches_key(&meta, &key, outgoing) {
            continue;
        }
        if !include(&meta) {
            continue;
        }
        out.push(relation_from_metadata(id, &meta));
        if out.len() >= cap {
            break;
        }
    }
    Ok(out)
}

/// One page of a keyset-paginated directional relation listing.
pub struct RelationPage {
    /// The relations on this page, in edge-index scan order
    /// (`(kind, other_endpoint, relation_id)` byte order).
    pub rows: Vec<Relation>,
    /// `true` when at least one more wire-visible relation exists past
    /// the last row on this page.
    pub has_more: bool,
    /// Raw edge-table key of the last emitted row — the opaque resume
    /// point the caller folds into the next cursor. `None` on an empty
    /// page (nothing to resume after).
    pub last_key: Option<Vec<u8>>,
}

/// Keyset (seek) page over relations where `entity` is the `from`
/// endpoint. See `list_directional_page`.
pub fn relation_list_from_page(
    rtxn: &ReadTransaction,
    scope: RowScope,
    entity: EntityId,
    filter: &RelationListFilter,
    include_tombstoned: bool,
    after_key: Option<&[u8]>,
    limit: usize,
) -> Result<RelationPage, RelationOpError> {
    list_directional_page(
        rtxn,
        &VersionRead::open(rtxn, scope, None)?,
        entity,
        (
            filter.relation_type,
            &super::filter::RelationFilter::default(),
            |_| true,
        ),
        relation_visibility(filter.current_only, include_tombstoned),
        (after_key, limit),
        /* outgoing */ true,
    )
}

/// Keyset (seek) page over relations where `entity` is the `to`
/// endpoint. See `list_directional_page`.
pub fn relation_list_to_page(
    rtxn: &ReadTransaction,
    scope: RowScope,
    entity: EntityId,
    filter: &RelationListFilter,
    include_tombstoned: bool,
    after_key: Option<&[u8]>,
    limit: usize,
) -> Result<RelationPage, RelationOpError> {
    list_directional_page(
        rtxn,
        &VersionRead::open(rtxn, scope, None)?,
        entity,
        (
            filter.relation_type,
            &super::filter::RelationFilter::default(),
            |_| true,
        ),
        relation_visibility(filter.current_only, include_tombstoned),
        (after_key, limit),
        /* outgoing */ false,
    )
}

/// A scoped directional page whose filter and custody are checked before the limit.
pub fn relation_page(
    rtxn: &ReadTransaction,
    versions: &VersionRead<'_>,
    entity: EntityId,
    (relation_type, edge_filter, keys): (
        Option<RelationTypeId>,
        &super::filter::RelationFilter,
        &dyn SubjectDataKeys,
    ),
    visibility: RowVisibility,
    (after_key, limit): (Option<&[u8]>, usize),
    outgoing: bool,
) -> Result<RelationPage, RelationOpError> {
    list_directional_page(
        rtxn,
        versions,
        entity,
        (relation_type, edge_filter, |row| {
            relation_contributor_admitted(row, keys)
        }),
        visibility,
        (after_key, limit),
        outgoing,
    )
}

/// Page directly from the edge index: range the anchor's contiguous
/// keyspace, resume strictly past `after_key` when present, and apply
/// every wire-visible predicate (scope wall, `current_only`,
/// `include_tombstoned`, relation-type) *inside* the walk. Collects at
/// most `limit` admitted rows, then peeks one further admitted row to
/// set `has_more` — so a page is never short while a full next page
/// exists, and rows past the former 1000-row window are reachable.
///
/// Unlike the whole-window [`list_directional`], cost is proportional to
/// one page, not to (pages × window), and the returned `last_key` is the
/// real edge-table key of the last row so the next seek is exact even
/// under concurrent writes.
#[allow(clippy::too_many_arguments)]
fn list_directional_page(
    rtxn: &ReadTransaction,
    versions: &VersionRead<'_>,
    entity: EntityId,
    (relation_type, edge_filter, admits): (
        Option<RelationTypeId>,
        &super::filter::RelationFilter,
        impl Fn(&RelationMetadata) -> bool,
    ),
    visibility: RowVisibility,
    (after_key, limit): (Option<&[u8]>, usize),
    outgoing: bool,
) -> Result<RelationPage, RelationOpError> {
    use std::ops::Bound;

    let anchor = NodeRef::Entity(entity);
    let kind_filter = relation_type.map(EdgeKindRef::Typed);
    let (prefix, hi) = edge::range_bounds(anchor, kind_filter);

    let table = if outgoing {
        rtxn.open_table(EDGES_TABLE)?
    } else {
        rtxn.open_table(EDGES_REVERSE_TABLE)?
    };

    let lo_bound: Bound<&[u8]> = match after_key {
        Some(k) => Bound::Excluded(k),
        None => Bound::Included(prefix.as_slice()),
    };
    let hi_bound: Bound<&[u8]> = Bound::Included(hi.as_slice());

    let mut rows = Vec::new();
    let mut has_more = false;
    let mut last_key: Option<Vec<u8>> = None;

    for entry in table.range((lo_bound, hi_bound))? {
        let (k, v) = entry?;
        let raw = k.value();
        let key = edge::EdgeKey::decode(raw)?;
        // The range prefix already isolates the anchor; re-check
        // defensively so a corrupt key can never surface a foreign row.
        if key.from != anchor {
            continue;
        }
        if let Some(want) = kind_filter {
            if key.kind != want {
                continue;
            }
        }
        // Only typed edges are relations; ignore any substrate Builtin /
        // Mentions edge that happens to anchor here.
        if !matches!(key.kind, EdgeKindRef::Typed(_)) {
            let _ = v;
            continue;
        }
        let id = RelationId::from(key.disambiguator);
        let Some(meta) = edge_filter.resolve(versions, id, visibility)? else {
            continue;
        };
        if !relation_matches_key(&meta, &key, outgoing) || !admits(&meta) {
            continue;
        }

        // Admitted. If the page is already full, this row proves a next
        // page exists — stop without emitting it.
        if rows.len() == limit {
            has_more = true;
            break;
        }
        last_key = Some(raw.to_vec());
        rows.push(relation_from_metadata(id, &meta));
    }

    Ok(RelationPage {
        rows,
        has_more,
        last_key,
    })
}

/// Returns ids of all relations that cite `memory_id` as evidence.
pub fn relations_with_evidence(
    rtxn: &ReadTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<Vec<RelationId>, RelationOpError> {
    let t = rtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
    let mem_bytes = memory_id.to_be_bytes();
    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        mem_bytes,
        [0u8; 16],
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        mem_bytes,
        [0xFFu8; 16],
    );
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        let (k_ns, k_space, k_mem, k_rel) = k.value();
        if k_ns != scope.namespace_id || k_space != scope.space_id_bytes || k_mem != mem_bytes {
            continue;
        }
        out.push(RelationId::from(k_rel));
    }
    Ok(out)
}

/// Remove every current-relation posting owned by this space, orphans included.
pub fn purge_current_relations_by_memory(
    txn: &WriteTransaction,
    scope: RowScope,
) -> Result<(), redb::TableError> {
    let ns = scope.namespace_id;
    let space = scope.space_id_bytes;
    let first = [0; 16];
    let last = [u8::MAX; 16];
    let mut members = txn.open_table(CURRENT_RELATIONS_BY_MEMORY)?;
    for entry in members.extract_if(
        (ns, space, first, first)..=(ns, space, last, last),
        |_, _| true,
    )? {
        entry?;
    }
    Ok(())
}

/// Bounded page of current relation IDs and the stored total for the memory.
pub struct CurrentRelationsPage {
    ids: Vec<RelationId>,
    total: u64,
    #[cfg(test)]
    visited: usize,
}

impl CurrentRelationsPage {
    pub fn ids(&self) -> &[RelationId] {
        &self.ids
    }

    pub fn total(&self) -> u64 {
        self.total
    }
}

/// Seek current relation IDs for a memory in its pinned records snapshot.
/// IDs are ordered by their stored bytes. The total comes from the count bank.
pub fn current_relations_for_memory(
    rtxn: &ReadTransaction,
    scope: RowScope,
    identity: brain_storage::SpaceIdentity,
    memory: MemoryId,
    limit: usize,
) -> Result<CurrentRelationsPage, RelationOpError> {
    if scope.space() != identity.space()
        || rtxn
            .open_table(SPACES_TABLE)?
            .get(space_key(scope.namespace_id, scope.space_id_bytes))?
            .is_none()
    {
        return Err(RelationOpError::InvalidArgument("space not found"));
    }

    let mut page = CurrentRelationsPage {
        ids: Vec::new(),
        total: 0,
        #[cfg(test)]
        visited: 0,
    };
    // A missing table means no relation has ever been written to this store.
    let members = match rtxn.open_table(CURRENT_RELATIONS_BY_MEMORY) {
        Ok(members) => members,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(page),
        Err(error) => return Err(error.into()),
    };
    page.total = crate::tables::read_memory_counts(rtxn, scope, identity, identity, memory)
        .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?
        .relations();

    if limit > 0 {
        let key = |id| {
            (
                scope.namespace_id,
                scope.space_id_bytes,
                memory.to_be_bytes(),
                id,
            )
        };
        for entry in members
            .range(key([0; 16])..=key([u8::MAX; 16]))?
            .take(limit)
        {
            #[cfg(test)]
            {
                page.visited += 1;
            }
            let (key, _) = entry?;
            page.ids.push(RelationId::from(key.value().3));
        }
    }
    Ok(page)
}

// ---------------------------------------------------------------------------
// Write paths.
// ---------------------------------------------------------------------------

/// Create a new relation.
///
/// Both endpoints must be live and unmerged in the caller's exact scope.
/// An unavailable endpoint returns [`RelationOpError::UnknownEntity`]
/// with the same id, so a refusal reveals no entity in another scope.
/// Attribution and keying scope mismatches are refused before endpoint
/// resolution, regardless of whether either endpoint exists.
///
/// Endpoints are validated against the entity types the relation type
/// declares. An inverted relation — one whose endpoints are the exact
/// mirror image of a concretely declared `from` / `to` pair — is
/// corrected by exchanging them (and logged); any other violation is
/// rejected with [`RelationOpError::EndpointTypeViolation`]. See
/// `resolve_endpoint_direction`.
///
/// `attribution` names the subject whose memory asserted the relation.
/// The row's properties are sealed under that subject's data key and the
/// row joins that subject's erasure enumeration, so an erasure drops
/// exactly the edges one subject asserted. A caller that cannot name a
/// subject passes [`RelationAttribution::Unattributed`], and a
/// properties blob then has no key to seal it under and is **refused**.
pub fn relation_create(
    wtxn: &WriteTransaction,
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
    session: brain_core::SessionId,
    r: &Relation,
    now_unix_nanos: u64,
) -> Result<RelationId, RelationOpError> {
    relation_create_with_supersession(wtxn, scope, attribution, session, r, now_unix_nanos)
        .map(|(id, _)| id)
}

/// Creates a relation and returns any cardinality predecessor's before image and evidence.
pub fn relation_create_with_supersession(
    wtxn: &WriteTransaction,
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
    session: brain_core::SessionId,
    r: &Relation,
    now_unix_nanos: u64,
) -> Result<(RelationId, Option<RelationPredecessor>), RelationOpError> {
    relation_create_ordered(
        wtxn,
        scope,
        attribution,
        session,
        r,
        RelationOrder::Arrival {
            at_unix_nanos: now_unix_nanos,
        },
    )
}

/// [`relation_create_with_supersession`], with the relation taking its place
/// among the relations of its type and pair by `order`.
///
/// A derived relation of a type relating many to many enters the edge log.
/// When a relation already logged for its type and pair was derived from a
/// later write, the group is re-folded in origin order and ends as it would
/// have had every logged relation arrived in that order: the relation lands
/// in its own row or in the row it folds into, and reports no predecessor.
/// Otherwise the relation settles against the rows as they stand.
pub fn relation_create_ordered(
    wtxn: &WriteTransaction,
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
    session: brain_core::SessionId,
    r: &Relation,
    order: RelationOrder,
) -> Result<(RelationId, Option<RelationPredecessor>), RelationOpError> {
    let now_unix_nanos = order.at_unix_nanos();
    if r.confidence.is_nan() || !(0.0..=1.0).contains(&r.confidence) {
        return Err(RelationOpError::InvalidArgument(
            "confidence must be in [0, 1] and not NaN",
        ));
    }

    require_attribution_scope(scope, attribution)?;

    let from_entity_type = require_live_endpoint(wtxn, scope, r.from_entity)?;
    let to_entity_type = require_live_endpoint(wtxn, scope, r.to_entity)?;
    let declared = lookup_type(wtxn, r.relation_type)?;
    let cardinality = declared.cardinality;
    // A labelled edge has a direction unless its label says otherwise or the
    // writer read its predicate as holding the same both ways (`r.is_symmetric`
    // on a labelled edge: "Tom is Leah's friend"); the type's symmetry governs
    // an unlabelled association.
    let projected = r
        .open_label
        .as_ref()
        .is_some_and(|label| label.source_role.is_some());
    let is_symmetric = if projected {
        declared.is_symmetric || r.is_symmetric
    } else {
        declared.is_symmetric
            && r.open_label
                .as_ref()
                .is_none_or(|label| label.is_symmetric() || r.is_symmetric)
    };

    // Declared endpoint types are enforced on write, exactly like the
    // declared cardinality below. Checked before the symmetric
    // canonicalisation so `from` / `to` still mean what the caller
    // said. A relation type with no declared type (`Any`, or an
    // implicit-from-write type) constrains nothing.
    let direction = resolve_endpoint_direction(r, from_entity_type, to_entity_type, &declared)?;

    // A hierarchy edge decides contradiction (§6a), and a cycle in the
    // hierarchy makes everything refine everything. An edge of a
    // hierarchy-flagged type whose target already reaches its source is
    // refused. The test is unbounded reachability, not a depth probe: a cycle
    // longer than the refinement cap is still a cycle, and a bounded probe
    // would admit it one edge at a time.
    if crate::schema::hierarchy::hierarchy_edge_closes_cycle(
        wtxn,
        scope,
        r.relation_type,
        r.from_entity,
        r.to_entity,
    )? {
        return Err(crate::schema::hierarchy::HierarchyError::WouldCloseCycle {
            from: r.from_entity,
            to: r.to_entity,
        }
        .into());
    }

    {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        if t.get(&r.id.to_bytes())?.is_some() {
            return Err(RelationOpError::AlreadyExists(r.id));
        }
    }

    let mut to_insert = r.clone();
    if direction == EndpointDirection::Swapped {
        // Extraction inverts relation direction often enough that the
        // declared types are the only signal that can catch it. A swap
        // rewrites what the caller asked for, so it is never silent.
        tracing::warn!(
            target: "brain_metadata::relation",
            relation = ?r.id,
            relation_type = ?r.relation_type,
            from_entity = ?r.from_entity,
            to_entity = ?r.to_entity,
            from_actual_type = ?from_entity_type,
            to_actual_type = ?to_entity_type,
            declared_from_type = ?declared.from_type,
            declared_to_type = ?declared.to_type,
            "relation_create: endpoints violate declared from/to types but conform when \
             exchanged; swapping from/to"
        );
        std::mem::swap(&mut to_insert.from_entity, &mut to_insert.to_entity);
    }
    to_insert.is_symmetric = is_symmetric;
    if is_symmetric && to_insert.open_label.is_none() {
        let (a, b) = canonical_pair(to_insert.from_entity, to_insert.to_entity);
        to_insert.from_entity = a;
        to_insert.to_entity = b;
    }

    // A projected relation is identified by its type, its source and target
    // in that order, its canonical predicate and roles, and its
    // qualification: the same fact projected again by another memory is the
    // current relation it names, which that memory then evidences too. A
    // reciprocal statement fills the roles the other way round and stays its
    // own relation.
    if projected {
        let endpoints = Some((to_insert.from_entity, to_insert.to_entity));
        if let Some(existing) = find_active_relation(wtxn, scope, &to_insert, |row| {
            row.entity_endpoints() == endpoints && has_same_qualification(row, &to_insert)
        })? {
            attribute(wtxn, scope, existing, attribution)?;
            return Ok((existing, None));
        }
        insert_new_relation(
            wtxn,
            scope,
            attribution,
            session,
            &to_insert,
            now_unix_nanos,
        )?;
        return Ok((to_insert.id, None));
    }

    let RelationOrder::Origin {
        claim,
        at_unix_nanos,
    } = order
    else {
        return settle_relation(
            wtxn,
            scope,
            attribution,
            session,
            r,
            &to_insert,
            cardinality,
            now_unix_nanos,
        );
    };
    if cardinality != Cardinality::ManyToMany {
        return settle_relation(
            wtxn,
            scope,
            attribution,
            session,
            r,
            &to_insert,
            cardinality,
            now_unix_nanos,
        );
    }
    let group = EdgeGroup::of(
        to_insert.relation_type,
        to_insert.from_entity,
        to_insert.to_entity,
        to_insert.is_symmetric,
    );
    let mut entered = metadata_from_relation(&to_insert, scope, attribution)?;
    entered.session_id = session.raw();
    if edge_log::has_later_claim(wtxn, scope, group, claim)? {
        let arriving = edge_refold::Arriving {
            claim,
            id: to_insert.id,
            at_unix_nanos,
            entered: entered.clone(),
        };
        if let Some(landed) = edge_refold::refold(wtxn, scope, group, arriving)? {
            let entry = EdgeLogEntry {
                entered,
                at_unix_nanos,
                folded_into_bytes: (landed != to_insert.id).then_some(landed.to_bytes()),
            };
            edge_log::put(wtxn, scope, group, claim, to_insert.id, &entry)?;
            return Ok((landed, None));
        }
    }
    let settled = settle_relation(
        wtxn,
        scope,
        attribution,
        session,
        r,
        &to_insert,
        cardinality,
        now_unix_nanos,
    )?;
    let entry = EdgeLogEntry {
        entered,
        at_unix_nanos,
        folded_into_bytes: (settled.0 != to_insert.id).then_some(settled.0.to_bytes()),
    };
    edge_log::put(wtxn, scope, group, claim, to_insert.id, &entry)?;
    Ok(settled)
}

/// Withdraw every relation `memory`, derived from the write at `origin`,
/// logged in `scope`'s edge groups, so each group ends as if the memory had
/// never been written: a group
/// that is a fold of its log is folded again without the write's relations,
/// and the rows they held are unlinked and tombstoned at `at_unix_nanos`;
/// any other group only loses the write's log entries. Returns each row
/// tombstoned, as it stood before.
pub fn relation_withdraw_origin(
    wtxn: &WriteTransaction,
    scope: RowScope,
    origin: brain_core::derivation_order::OriginKey,
    memory: MemoryId,
    at_unix_nanos: u64,
) -> Result<Vec<HistoryRelation>, RelationOpError> {
    let mut tombstoned = Vec::new();
    for group in edge_log::origin_groups(wtxn, scope, origin)? {
        tombstoned.extend(edge_refold::withdraw(
            wtxn,
            scope,
            group,
            origin,
            memory,
            at_unix_nanos,
        )?);
    }
    Ok(tombstoned)
}

/// Settle the prepared `to_insert` (the caller's `r` with its endpoints
/// oriented and ordered) against the relations as they stand: fold it into
/// the same qualified relation, requalify one stated with another modality,
/// supersede the one its cardinality allows, or insert it.
#[allow(clippy::too_many_arguments)]
fn settle_relation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
    session: brain_core::SessionId,
    r: &Relation,
    to_insert: &Relation,
    cardinality: Cardinality,
    now_unix_nanos: u64,
) -> Result<(RelationId, Option<RelationPredecessor>), RelationOpError> {
    // An active relation with the same endpoints, type and qualifiers
    // represents the same qualified fact.
    if let Some(existing) =
        find_active_relation(wtxn, scope, to_insert, |row| has_same_qualification(row, r))?
    {
        // One row, several contributors: the fold is keyed on content
        // with no subject in it, so this subject joins the existing
        // row's enumeration rather than producing a second row. Its
        // properties are the first contributor's and are not re-sealed.
        attribute(wtxn, scope, existing, attribution)?;
        return Ok((existing, None));
    }
    // The same relation stated with another modality ("Acme plans to renew
    // the contract", later "Acme renewed the contract") is one relation with
    // one modality: the later statement replaces the earlier, which stays on
    // record as superseded.
    if let Some(requalified) =
        find_active_relation(wtxn, scope, to_insert, |row| is_requalified(row, r))?
    {
        return supersede_relation(
            wtxn,
            scope,
            attribution,
            session,
            requalified,
            to_insert,
            now_unix_nanos,
            Supersession::Cardinality,
        )
        .map(|(id, before)| (id, Some(before)));
    }

    let conflicting = find_cardinality_conflicts(wtxn, scope, to_insert, cardinality)?;
    match conflicting.len() {
        0 => {
            insert_new_relation(wtxn, scope, attribution, session, to_insert, now_unix_nanos)?;
            Ok((to_insert.id, None))
        }
        1 => supersede_relation(
            wtxn,
            scope,
            attribution,
            session,
            conflicting[0],
            to_insert,
            now_unix_nanos,
            Supersession::Cardinality,
        )
        .map(|(id, before)| (id, Some(before))),
        _ => Err(RelationOpError::CardinalityViolation {
            variant: cardinality,
            conflicting: conflicting.len(),
        }),
    }
}

/// Supersede `old_id` with `new_relation`.
///
/// Both replacement endpoints must be live and unmerged in the caller's exact scope;
/// unavailable endpoints return [`RelationOpError::UnknownEntity`].
/// The replacement must connect the same entities in the same order, with
/// either order accepted for a symmetric relation.
///
/// `attribution` is the subject asserting the replacement, and the
/// replacement's properties seal under it. The superseded row keeps its
/// own subject and its own sealed properties — a supersession rewrites
/// no payload.
#[allow(clippy::too_many_arguments)]
pub fn relation_supersede(
    wtxn: &WriteTransaction,
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
    session: brain_core::SessionId,
    old_id: RelationId,
    new_relation: &Relation,
    now_unix_nanos: u64,
) -> Result<RelationId, RelationOpError> {
    supersede_relation(
        wtxn,
        scope,
        attribution,
        session,
        old_id,
        new_relation,
        now_unix_nanos,
        Supersession::Explicit,
    )
    .map(|(id, _)| id)
}

pub struct RelationPredecessor {
    before: HistoryRelation,
    evidence: Vec<[u8; 16]>,
}

impl RelationPredecessor {
    /// The relation the new row superseded.
    pub fn superseded(&self) -> RelationId {
        RelationId::from_bytes(self.before.id)
    }

    pub fn into_parts(self) -> (HistoryRelation, Vec<[u8; 16]>) {
        (self.before, self.evidence)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Supersession {
    Explicit,
    Cardinality,
}

#[allow(clippy::too_many_arguments)]
fn supersede_relation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
    session: brain_core::SessionId,
    old_id: RelationId,
    new_relation: &Relation,
    now_unix_nanos: u64,
    supersession: Supersession,
) -> Result<(RelationId, RelationPredecessor), RelationOpError> {
    if new_relation.confidence.is_nan() || !(0.0..=1.0).contains(&new_relation.confidence) {
        return Err(RelationOpError::InvalidArgument(
            "confidence must be in [0, 1] and not NaN",
        ));
    }

    let mut old = {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        let row = t.get(&old_id.to_bytes())?.map(|g| g.value());
        row.ok_or(RelationOpError::NotFound(old_id))?
    };
    // Tenant wall (authoritative). The old row's owning scope is adopted
    // for the new row + evidence rows, so a caller from another tenant
    // could otherwise re-home its replacement into the victim's scope.
    // The caller must own `old`; a row owned by another tenant reads as
    // NotFound (no existence leak). Past this guard the caller scope and
    // the row's own scope are identical.
    if scope != old.scope() {
        return Err(RelationOpError::NotFound(old_id));
    }
    require_live_endpoint(wtxn, scope, new_relation.from_entity)?;
    require_live_endpoint(wtxn, scope, new_relation.to_entity)?;
    if old.is_tombstoned() {
        return Err(RelationOpError::AlreadyTombstoned(old_id));
    }
    if let Some(succ) = old.superseded_by_bytes {
        return Err(RelationOpError::AlreadySuperseded(
            old_id,
            RelationId::from(succ),
        ));
    }
    if old.relation_type_id != new_relation.relation_type.raw() {
        return Err(RelationOpError::TypeMismatch {
            old: RelationTypeId::from(old.relation_type_id),
            new: new_relation.relation_type,
        });
    }
    if supersession == Supersession::Explicit {
        let from = new_relation.from_entity;
        let to = new_relation.to_entity;
        let endpoints = old.entity_endpoints();
        if endpoints != Some((from, to)) && !(old.is_symmetric() && endpoints == Some((to, from))) {
            return Err(RelationOpError::EndpointMismatch);
        }
    }
    {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        if t.get(&new_relation.id.to_bytes())?.is_some() {
            return Err(RelationOpError::AlreadyExists(new_relation.id));
        }
    }

    let chain_root_bytes = if old.supersedes_bytes.is_none() {
        old_id.to_bytes()
    } else {
        old.chain_root_bytes
    };
    let new_version = old.version.saturating_add(1);

    let mut new_to_insert = Relation {
        open_label: old.open_label(),
        ..new_relation.clone()
    };
    new_to_insert.version = new_version;
    new_to_insert.supersedes = Some(old_id);
    new_to_insert.superseded_by = None;
    new_to_insert.chain_root = RelationId::from(chain_root_bytes);
    new_to_insert.is_symmetric = old.is_symmetric();
    if new_to_insert.is_symmetric {
        (new_to_insert.from_entity, new_to_insert.to_entity) =
            canonical_pair(new_to_insert.from_entity, new_to_insert.to_entity);
    }

    let before = relation_before_image(old_id, &old)?;
    old.superseded_by_bytes = Some(new_to_insert.id.to_bytes());
    old.close_validity_at(
        new_to_insert
            .valid_from_unix_nanos
            .unwrap_or(new_to_insert.extracted_at_unix_nanos),
    );
    old.is_current = 0;

    {
        let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        t.put_graph_row(wtxn, &old_id.to_bytes(), &old)?;
    }

    insert_new_relation(
        wtxn,
        scope,
        attribution,
        session,
        &new_to_insert,
        now_unix_nanos,
    )?;
    Ok((
        new_to_insert.id,
        RelationPredecessor {
            before,
            evidence: old.evidence_inline,
        },
    ))
}

/// Read the structural history image from a relation row held by the writer.
pub fn relation_before_image(
    id: RelationId,
    row: &RelationMetadata,
) -> Result<HistoryRelation, RelationOpError> {
    Ok(HistoryRelation {
        id: id.to_bytes(),
        source: row
            .source_node()
            .map_err(|_| RelationOpError::EndpointMismatch)?,
        target: row
            .target_node()
            .map_err(|_| RelationOpError::EndpointMismatch)?,
        relation_type_id: row.relation_type_id,
        polarity: row.polarity(),
        valid_from: row.valid_from_unix_nanos,
        valid_to: row.valid_to_unix_nanos,
        superseded_by: row.superseded_by_bytes,
    })
}

/// Soft delete. Flips the sidecar `tombstoned` + `is_current` bits.
/// The unified edge row stays — tombstone is a sidecar property.
pub fn relation_tombstone(
    wtxn: &WriteTransaction,
    id: RelationId,
    now_unix_nanos: u64,
) -> Result<(), RelationOpError> {
    let mut row = {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        let row = t.get(&id.to_bytes())?.map(|g| g.value());
        row.ok_or(RelationOpError::NotFound(id))?
    };
    if row.is_tombstoned() {
        return Ok(());
    }
    row.tombstoned = 1;
    row.tombstoned_at_unix_nanos = Some(now_unix_nanos);
    row.is_current = 0;
    {
        let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        t.put_graph_row(wtxn, &id.to_bytes(), &row)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal helpers.
// ---------------------------------------------------------------------------

/// Refuse attribution and sealing modes that cannot own a row in `scope`.
///
/// Scope and keying refusals depend only on the request. Replay's ciphertext
/// variant must also match whether the request names a contributing subject.
fn require_attribution_scope(
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
) -> Result<(), RelationPropertyError> {
    use crate::tables::entity_mention::{MentionKeyError, MentionSeal};

    let knowledge = scope.is_knowledge_space();
    if knowledge && attribution.subject().is_some() {
        return Err(RelationPropertyError::SubjectInKnowledgeSpace);
    }
    match attribution {
        RelationAttribution::Tenant { .. } if !knowledge => {
            Err(RelationPropertyError::TenantOutsideKnowledgeSpace)
        }
        RelationAttribution::Sealed {
            subject,
            properties,
        } => match (properties, subject) {
            (Some(MentionSeal::Subject(_)), None) | (Some(MentionSeal::Space(_)), Some(_)) => {
                Err(RelationPropertyError::Key(MentionKeyError::VariantMismatch))
            }
            (Some(MentionSeal::Space(_)), None) if !knowledge => {
                Err(RelationPropertyError::TenantOutsideKnowledgeSpace)
            }
            _ => Ok(()),
        },
        _ => Ok(()),
    }
}

/// Return the type of a live, unmerged endpoint in the caller's exact scope.
///
/// Unavailable endpoints receive the same refusal and id payload.
/// An ordinary entity references the knowledge base through
/// [`crate::tables::entity::EntityMetadata::kb_ref_bytes`]; that pointer does
/// not make the knowledge-space entity a resident endpoint. A relation may
/// name a knowledge-space endpoint only when it is itself in that space.
fn require_live_endpoint(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: EntityId,
) -> Result<EntityTypeId, RelationOpError> {
    let entities = wtxn.open_table(crate::tables::entity::ENTITIES_TABLE)?;
    let row = live_endpoint(&entities, scope, id)?.ok_or(RelationOpError::UnknownEntity(id))?;
    Ok(EntityTypeId::from(row.entity_type_id))
}

/// The write-time constraints a relation type declares.
struct DeclaredConstraints {
    cardinality: Cardinality,
    is_symmetric: bool,
    /// `None` = declared `Any` (or an implicit-from-write type): the
    /// endpoint may be any entity type.
    from_type: Option<EntityTypeId>,
    to_type: Option<EntityTypeId>,
}

fn lookup_type(
    wtxn: &WriteTransaction,
    id: RelationTypeId,
) -> Result<DeclaredConstraints, RelationOpError> {
    use crate::tables::relation_type::{
        decode_entity_type_id, RelationTypeDefinition, RELATION_TYPES_TABLE,
    };
    let t = wtxn.open_table(RELATION_TYPES_TABLE)?;
    let row: Option<RelationTypeDefinition> = t.get(&id.raw())?.map(|g| g.value());
    let row = row.ok_or(RelationOpError::UnknownRelationType(id))?;
    let cardinality = Cardinality::from_u8(row.cardinality).ok_or(
        RelationOpError::InvalidArgument("relation type has unknown cardinality"),
    )?;
    Ok(DeclaredConstraints {
        cardinality,
        is_symmetric: row.is_symmetric != 0,
        from_type: decode_entity_type_id(row.from_entity_type_id),
        to_type: decode_entity_type_id(row.to_entity_type_id),
    })
}

/// Which way round the endpoints go into storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndpointDirection {
    /// The supplied endpoints satisfy the declared types.
    AsGiven,
    /// The supplied endpoints violate the declared types, and
    /// exchanging them satisfies both.
    Swapped,
}

/// Validate the endpoints against the entity types the relation type
/// declares, and decide whether an inverted relation should be
/// corrected rather than rejected.
///
/// `declared == None` (the `Any` sentinel) is fully permissive — the
/// seeded `brain:` relation types rely on it.
///
/// The swap rule is deliberately narrow:
///
/// - Both declared sides must be concrete. An `Any` side carries no
///   directional information, so it can never be the evidence that a
///   relation is inverted: with `from: Person / to: Any`, every
///   `(NonPerson, Person)` pair would become "fixable", and a correctly
///   directed relation whose subject merely has the wrong type would be
///   silently reversed. When one side declares nothing, there is no
///   well-defined "right way round" to swap into, so the violation is
///   reported instead.
/// - The exchange must satisfy *both* declared sides. A partial
///   improvement (one side would now match, the other still would not)
///   is not a direction error and is rejected as before.
///
/// Together these make the swap unambiguous: it fires only when the
/// declared pair is concrete, asymmetric in type, and the supplied
/// endpoints are exactly its mirror image.
///
/// The check runs *before* the symmetric `canonical_pair`
/// canonicalisation, so `from` / `to` still mean what the caller said.
/// The two compose without double-swapping: `canonical_pair` sorts by
/// [`EntityId`] and is therefore order-insensitive, so for a symmetric
/// relation type the stored row is byte-identical whether or not the
/// swap fired — the swap only turns a would-be rejection into an
/// accepted write, which is the correct outcome for a relation type
/// whose endpoints are interchangeable by definition.
fn resolve_endpoint_direction(
    r: &Relation,
    from_actual: EntityTypeId,
    to_actual: EntityTypeId,
    declared: &DeclaredConstraints,
) -> Result<EndpointDirection, RelationOpError> {
    let from_ok = declared.from_type.is_none_or(|want| want == from_actual);
    let to_ok = declared.to_type.is_none_or(|want| want == to_actual);
    if from_ok && to_ok {
        return Ok(EndpointDirection::AsGiven);
    }

    if let (Some(want_from), Some(want_to)) = (declared.from_type, declared.to_type) {
        if want_from == to_actual
            && want_to == from_actual
            && r.open_label
                .as_ref()
                .is_none_or(|label| label.source_role.is_none())
        {
            return Ok(EndpointDirection::Swapped);
        }
    }

    // Not fixable by exchange — report the violating side, `from` first
    // so the error is deterministic when both sides are wrong.
    let (side, entity, expected, actual) = if from_ok {
        ("to", r.to_entity, declared.to_type, to_actual)
    } else {
        ("from", r.from_entity, declared.from_type, from_actual)
    };
    Err(RelationOpError::EndpointTypeViolation {
        side,
        entity,
        expected: expected.expect("invariant: the violating side has a concrete declared type"),
        actual,
    })
}

/// Cardinality probe.
///
/// For each side covered by `cardinality`, walk every current Typed
/// edge with the same relation type and qualification anchored at that
/// endpoint and collect its id. Caller resolves single-conflict
/// → auto-supersede and multi-conflict → `CardinalityViolation`.
fn find_cardinality_conflicts(
    wtxn: &WriteTransaction,
    scope: RowScope,
    r: &Relation,
    cardinality: Cardinality,
) -> Result<Vec<RelationId>, RelationOpError> {
    let mut found: Vec<RelationId> = Vec::new();

    let want_from = matches!(cardinality, Cardinality::ManyToOne | Cardinality::OneToOne);
    let want_to = matches!(cardinality, Cardinality::OneToMany | Cardinality::OneToOne);

    if want_from {
        collect_typed_conflicts(
            wtxn,
            scope,
            NodeRef::Entity(r.from_entity),
            r,
            /* outgoing */ true,
            &mut found,
        )?;
    }
    if want_to {
        collect_typed_conflicts(
            wtxn,
            scope,
            NodeRef::Entity(r.to_entity),
            r,
            /* outgoing */ false,
            &mut found,
        )?;
    }
    Ok(found)
}

/// A duplicate must match both endpoints, the relation type and both qualifiers.
/// The current relation of `r`'s endpoints (either order when symmetric)
/// and type, other than `r` itself, whose row `accepts`.
fn find_active_relation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    r: &Relation,
    accepts: impl Fn(&RelationMetadata) -> bool,
) -> Result<Option<RelationId>, RelationOpError> {
    for (candidate, meta) in
        current_relations_keyed(wtxn, scope, r.relation_type, r.from_entity, r.to_entity)?
    {
        if candidate == r.id {
            continue;
        }
        let endpoints = meta.entity_endpoints();
        let same_pair = endpoints == Some((r.from_entity, r.to_entity))
            || (r.is_symmetric && endpoints == Some((r.to_entity, r.from_entity)));
        if same_pair && accepts(&meta) {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

/// Every current relation of `relation_type` in `scope` keyed from `from` to
/// `to`, with its row.
fn current_relations_keyed(
    wtxn: &WriteTransaction,
    scope: RowScope,
    relation_type: RelationTypeId,
    from: EntityId,
    to: EntityId,
) -> Result<Vec<(RelationId, RelationMetadata)>, RelationOpError> {
    let table = wtxn.open_table(EDGES_TABLE)?;
    let sidecar = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let mut found = Vec::new();
    for key in typed_pair_edge_keys(&table, relation_type, from, to)? {
        let Some(meta) = sidecar.get(&key.disambiguator)?.map(|g| g.value()) else {
            continue;
        };
        // Same scope wall as the cardinality probe — a foreign-tenant edge
        // surfaced by the shared table is not a relation of this scope.
        if meta.namespace_id != scope.namespace_id || meta.space_id_bytes != scope.space_id_bytes {
            continue;
        }
        if meta.is_current() {
            found.push((RelationId::from(key.disambiguator), meta));
        }
    }
    Ok(found)
}

/// Every edge key of `relation_type` from `from` to `to`, in every scope. The
/// lookup is one exact range over `(from, kind, to)`: it reads only the edges
/// between that pair, however many edges of the type `from` has.
fn typed_pair_edge_keys(
    edges: &impl ReadableTable<&'static [u8], EdgeData>,
    relation_type: RelationTypeId,
    from: EntityId,
    to: EntityId,
) -> Result<Vec<edge::EdgeKey>, RelationOpError> {
    let (low, high) = edge::EdgeKey::pair_range(
        NodeRef::Entity(from),
        EdgeKindRef::Typed(relation_type),
        NodeRef::Entity(to),
    );
    let mut keys = Vec::new();
    for entry in edges.range(low.as_slice()..=high.as_slice())? {
        let (k, _) = entry?;
        keys.push(edge::EdgeKey::decode(k.value())?);
    }
    Ok(keys)
}

/// Sets where the window of relation `id` ends: at `end`, or open when `end`
/// is `None`. Only a current relation of `scope` whose row `states` accepts
/// changes; one whose window starts at or after `end` keeps its window,
/// since it never held before that end. Returns whether the row changed.
pub fn relation_set_window_end(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: RelationId,
    end: Option<u64>,
    states: impl Fn(&RelationMetadata) -> bool,
) -> Result<bool, RelationOpError> {
    let mut table = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let Some(mut meta) = table.get(&id.to_bytes())?.map(|row| row.value()) else {
        return Ok(false);
    };
    let starts_before_end = match (end, meta.valid_from_unix_nanos) {
        (Some(end), Some(from)) => from < end,
        _ => true,
    };
    if meta.scope() != scope
        || !meta.is_current()
        || !states(&meta)
        || meta.valid_to_unix_nanos == end
        || !starts_before_end
    {
        return Ok(false);
    }
    meta.valid_to_unix_nanos = end;
    table.put_graph_row(wtxn, &id.to_bytes(), &meta)?;
    Ok(true)
}

fn has_same_qualification(row: &RelationMetadata, relation: &Relation) -> bool {
    (row.polarity(), row.modality()) == (relation.polarity, relation.modality)
        && row.matches_open_label(relation.open_label.as_ref())
}

/// Whether `relation` states the row's relation, with the same polarity, under
/// another modality.
fn is_requalified(row: &RelationMetadata, relation: &Relation) -> bool {
    row.polarity() == relation.polarity
        && row.modality() != relation.modality
        && row.matches_open_label(relation.open_label.as_ref())
}

fn collect_typed_conflicts(
    wtxn: &WriteTransaction,
    scope: RowScope,
    anchor: NodeRef,
    relation: &Relation,
    outgoing: bool,
    out: &mut Vec<RelationId>,
) -> Result<(), RelationOpError> {
    let kind = EdgeKindRef::Typed(relation.relation_type);
    // walk_outgoing / walk_incoming take a read transaction; reopen
    // the relevant table on the write txn and range-scan directly.
    let key_prefix = anchor.to_bytes().to_vec();
    let mut prefix_with_kind = key_prefix.clone();
    kind.encode_into(&mut prefix_with_kind);
    let mut hi = prefix_with_kind.clone();
    hi.extend_from_slice(&[0xFF; 17 + 16]);

    let table = if outgoing {
        wtxn.open_table(EDGES_TABLE)?
    } else {
        wtxn.open_table(EDGES_REVERSE_TABLE)?
    };
    let sidecar = wtxn.open_table(RELATION_METADATA_TABLE)?;
    for entry in table.range(prefix_with_kind.as_slice()..=hi.as_slice())? {
        let (k, _) = entry?;
        let key = edge::EdgeKey::decode(k.value())?;
        if key.from != anchor {
            continue;
        }
        if key.kind != kind {
            continue;
        }
        let candidate = RelationId::from(key.disambiguator);
        if candidate == relation.id {
            continue;
        }
        let meta = sidecar
            .get(&key.disambiguator)?
            .ok_or(RelationOpError::NotFound(candidate))?
            .value();
        // Cardinality conflicts are scoped: an `acme` relation must not
        // be superseded by (or block) a `globex` one. The shared edge
        // table can surface a foreign-tenant edge; the sidecar scope is
        // the wall.
        if meta.namespace_id != scope.namespace_id || meta.space_id_bytes != scope.space_id_bytes {
            continue;
        }
        if meta.is_current() && has_same_qualification(&meta, relation) && !out.contains(&candidate)
        {
            out.push(candidate);
        }
    }
    Ok(())
}

/// Record the attributed subject in the erasure enumeration, if the
/// write named one.
///
/// An unattributed row is deliberately absent from the index: an erasure
/// of any subject must not drop a row nobody claimed to have asserted,
/// and listing it under some default subject would make every erasure
/// delete it.
fn attribute(
    wtxn: &WriteTransaction,
    scope: RowScope,
    relation_id: RelationId,
    attribution: &RelationAttribution<'_>,
) -> Result<(), RelationOpError> {
    if let Some(subject) = attribution.subject() {
        crate::entity::lifecycle::relation_attribute_to_subject(wtxn, scope, relation_id, subject)?;
    }
    Ok(())
}

/// Insert a fresh relation row.
///
/// Writes:
/// 1. one row to `EDGES_TABLE` + reverse mirror keyed by
///    `(from, Typed(rt_id), to, RelationId.bytes)`
/// 2. one row to `RELATION_METADATA_TABLE`
/// 3. one row to `RELATION_BY_EVIDENCE_TABLE` per evidence MemoryId
/// 4. one row to `RELATIONS_BY_SESSION_TABLE` keyed on the relation's session
/// 5. one row to `RELATIONS_BY_SUBJECT_TABLE` when the write names a
///    contributing subject — the enumeration an erasure walks
///
/// This is the single writer of a new relation's row and every one of its
/// indexes, used by both the live write path and WAL replay.
fn insert_new_relation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
    session: brain_core::SessionId,
    r: &Relation,
    now_unix_nanos: u64,
) -> Result<(), RelationOpError> {
    // Sidecar — carries the owning scope + the per-utterance session
    // (stamped after building; the brain-core `Relation` has no session
    // slot). Session is a grouping column, never a key.
    let mut m = metadata_from_relation(r, scope, attribution)?;
    m.session_id = session.raw();
    insert_relation_row(wtxn, scope, r.id, &m, now_unix_nanos)
}

/// Write a fresh relation row `m` under `id` with its edges and every index,
/// attributed to the subject the row names.
fn insert_relation_row(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: RelationId,
    m: &RelationMetadata,
    now_unix_nanos: u64,
) -> Result<(), RelationOpError> {
    let (from_entity, to_entity) = m
        .entity_endpoints()
        .ok_or(RelationOpError::InvalidArgument(
            "relation endpoints are not entities",
        ))?;
    let relation_type = RelationTypeId::from(m.relation_type_id);
    // Typed entity edges have no memory link count contribution.
    // Edge row(s). Symmetric typed relations write the mirror
    // explicitly here — `edge::link`'s auto-mirror is reserved for
    // substrate `Builtin` kinds. Mirroring at the relation layer
    // keeps the `is_symmetric` bit colocated with the rest of the
    // sidecar metadata.
    {
        let mut edges = wtxn.open_table(EDGES_TABLE)?;
        let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;
        let data = EdgeData::new(
            1.0,
            origin::AUTO_DERIVED,
            derived_by::CLIENT,
            now_unix_nanos,
        );
        edge::link(
            &mut edges,
            &mut reverse,
            NodeRef::Entity(from_entity),
            EdgeKindRef::Typed(relation_type),
            NodeRef::Entity(to_entity),
            id.to_bytes(),
            &data,
        )?;
        if m.is_symmetric() && from_entity != to_entity {
            edge::link(
                &mut edges,
                &mut reverse,
                NodeRef::Entity(to_entity),
                EdgeKindRef::Typed(relation_type),
                NodeRef::Entity(from_entity),
                id.to_bytes(),
                &data,
            )?;
        }
    }

    {
        let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        t.put_graph_row(wtxn, &id.to_bytes(), m)?;
    }

    // Erasure enumeration — present only when the write named a subject.
    if let Some(subject) = m.asserted_by() {
        crate::entity::lifecycle::relation_attribute_to_subject(wtxn, scope, id, subject)?;
    }

    // Evidence reverse index.
    {
        let mut t = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
        for mem in &m.evidence_inline {
            t.insert(
                &(
                    scope.namespace_id,
                    scope.space_id_bytes,
                    *mem,
                    id.to_bytes(),
                ),
                &(),
            )?;
        }
    }

    // by_session — every relation, session 0 included. A row with no
    // session is indexed under 0 so a scan for one session can never reach it.
    {
        let mut t = wtxn.open_table(RELATIONS_BY_SESSION_TABLE)?;
        t.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                m.session_id,
                id.to_bytes(),
            ),
            &(),
        )?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::relation::types::relation_type_intern;
    use crate::test_support::FixtureGraphWrite;
    use brain_core::ExtractorId;
    use brain_core::{Entity, EntityType};
    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("md.redb")).unwrap();
        let txn = db.write_txn().unwrap();
        for name in [
            "Person",
            "Organization",
            "Project",
            "Event",
            "Place",
            "Concept",
        ] {
            crate::test_support::fixture_entity_type(&txn, test_scope().namespace_id, name);
        }
        txn.commit().unwrap();
        (dir, db)
    }

    fn make_entity(db: &mut crate::MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        put_entity_in_scope(&wtxn, test_scope(), id, name);
        wtxn.commit().unwrap();
        id
    }

    fn put_entity_in_scope(wtxn: &WriteTransaction, scope: RowScope, id: EntityId, name: &str) {
        let n = normalize_name(name);
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            n,
            1_700_000_000_000_000_000,
        );
        let subject = if scope.is_knowledge_space() {
            None
        } else {
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT)
        };
        entity_put_named(
            wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            scope,
            &e,
            subject,
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
    }

    /// Insert an entity of an arbitrary entity type (the `make_entity`
    /// helper always makes a Person).
    fn make_entity_typed(
        db: &mut crate::MetadataDb,
        name: &str,
        entity_type: brain_core::EntityTypeId,
    ) -> EntityId {
        let id = EntityId::new();
        let n = normalize_name(name);
        let e = Entity::new_active(id, entity_type, name.into(), n, 1_700_000_000_000_000_000);
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// Insert an entity with both a chosen id and a chosen entity type.
    fn make_entity_typed_with(
        db: &mut crate::MetadataDb,
        id: EntityId,
        name: &str,
        entity_type: brain_core::EntityTypeId,
    ) -> EntityId {
        let n = normalize_name(name);
        let e = Entity::new_active(id, entity_type, name.into(), n, 1_700_000_000_000_000_000);
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn make_entity_with(db: &mut crate::MetadataDb, id: EntityId, name: &str) -> EntityId {
        let n = normalize_name(name);
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            n,
            1_700_000_000_000_000_000,
        );
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_type(
        db: &mut crate::MetadataDb,
        name: &str,
        cardinality: Cardinality,
        symmetric: bool,
    ) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let id = relation_type_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            None,
            None,
            cardinality,
            symmetric,
            1,
            "",
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// Intern a relation type that declares concrete `from` / `to`
    /// entity types.
    fn intern_typed_endpoints(
        db: &mut crate::MetadataDb,
        name: &str,
        from_type: brain_core::EntityTypeId,
        to_type: brain_core::EntityTypeId,
    ) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let id = relation_type_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(from_type),
            Some(to_type),
            Cardinality::ManyToMany,
            false,
            1,
            "",
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn fresh_rel(
        type_id: RelationTypeId,
        from: EntityId,
        to: EntityId,
        symmetric: bool,
    ) -> Relation {
        Relation::new_root(
            RelationId::new(),
            type_id,
            from,
            to,
            0.9,
            vec![],
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            symmetric,
        )
    }

    fn create_in_session(
        db: &mut crate::MetadataDb,
        session: brain_core::SessionId,
        relation: &Relation,
    ) -> RelationId {
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), 1_700_000_000_000_000_000);
        let id = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            session,
            relation,
            0,
        )
        .unwrap();
        wtxn.publish();
        id
    }

    #[test]
    fn reference_count_by_type_counts_every_row_that_names_it() {
        let (_dir, mut db) = open_db();
        let from = make_entity(&mut db, "from");
        let to = make_entity(&mut db, "to");
        let relation_type = intern_type(&mut db, "owns", Cardinality::ManyToMany, false);
        let unrelated = RelationTypeId::from(relation_type.raw() + 7);
        let first = fresh_rel(relation_type, from, to, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &first,
            0,
        )
        .unwrap();
        assert_eq!(
            relation_reference_count_by_type(&wtxn, relation_type, usize::MAX).unwrap(),
            1,
            "a relation metadata row names its type"
        );
        relation_tombstone(&wtxn, first.id, 1).unwrap();
        assert_eq!(
            relation_reference_count_by_type(&wtxn, relation_type, usize::MAX).unwrap(),
            1,
            "a tombstoned relation still names its type"
        );
        let other_scope = RowScope::from_bytes(test_scope().namespace_id + 1, [0xAB; 16]);
        let other_from = EntityId::new();
        let other_to = EntityId::new();
        put_entity_in_scope(&wtxn, other_scope, other_from, "other-from");
        put_entity_in_scope(&wtxn, other_scope, other_to, "other-to");
        let second = fresh_rel(relation_type, other_from, other_to, false);
        relation_create(
            &wtxn,
            other_scope,
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &second,
            0,
        )
        .unwrap();
        assert_eq!(
            relation_reference_count_by_type(&wtxn, relation_type, usize::MAX).unwrap(),
            2,
            "a row in another namespace still names the type"
        );
        assert_eq!(
            relation_reference_count_by_type(&wtxn, unrelated, usize::MAX).unwrap(),
            0,
            "an unrelated type id has no references"
        );
    }

    #[test]
    fn create_asymmetric_round_trips() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a");
        let b = make_entity(&mut db, "b");
        let t = intern_type(&mut db, "knows", Cardinality::ManyToMany, false);
        let r = fresh_rel(t, a, b, false);

        let wtxn = db.write_txn().unwrap();
        let id = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(id, r.id);

        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(got, r);
    }

    #[test]
    fn create_symmetric_canonicalises_ordering() {
        let (_dir, mut db) = open_db();
        let a = EntityId::from([2u8; 16]);
        let b = EntityId::from([1u8; 16]);
        let _ = make_entity_with(&mut db, a, "a");
        let _ = make_entity_with(&mut db, b, "b");
        let t = intern_type(&mut db, "knows_sym", Cardinality::ManyToMany, true);
        let r = fresh_rel(t, a, b, true);

        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, r.id).unwrap().unwrap();
        assert_eq!(got.from_entity, b);
        assert_eq!(got.to_entity, a);
        assert!(got.is_symmetric);
    }

    #[test]
    fn retained_relation_properties_require_current_subject_custody() {
        use crate::tables::entity_mention::{
            fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT,
        };

        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-properties");
        let b = make_entity(&mut db, "b-properties");
        let ty = intern_type(&mut db, "knows_properties", Cardinality::ManyToMany, false);
        let mut relation = fresh_rel(ty, a, b, false);
        relation.asserted_by = Some(FIXTURE_SUBJECT);
        relation.properties_blob = b"since=2024-03-01".to_vec();
        let mut keys = fixture_entity_keys();
        let scope = test_scope();
        let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
        let id = relation_create(
            &wtxn,
            scope,
            &RelationAttribution::Subject {
                subject: FIXTURE_SUBJECT,
                keys: &keys,
            },
            brain_core::SessionId::NONE,
            &relation,
            0,
        )
        .unwrap();
        wtxn.publish();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            relation_get_with_properties(&rtxn, scope, id, &keys).unwrap(),
            Some(relation),
        );
        let foreign_scope = RowScope::from_bytes(scope.namespace_id + 1, scope.space_id_bytes);
        assert!(
            relation_get_with_properties(&rtxn, foreign_scope, id, &keys)
                .unwrap()
                .is_none()
        );

        let mut wrong_keys = InMemoryEntityKeys::new([0x5A; 32]);
        wrong_keys.admit_subject(FIXTURE_SUBJECT, [0x22; 32]);
        assert!(matches!(
            relation_get_with_properties(&rtxn, scope, id, &wrong_keys),
            Err(RelationOpError::Properties(RelationPropertyError::Key(
                MentionKeyError::Unreadable
            )))
        ));

        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        let shape = relation_get(&rtxn, id).unwrap().unwrap();
        assert!(shape.properties_blob.is_empty());
        assert_eq!(
            relation_get_with_properties(&rtxn, scope, id, &keys).unwrap(),
            None,
        );
    }

    #[test]
    fn create_self_loop_allowed() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "self");
        let t = intern_type(&mut db, "knows_self", Cardinality::ManyToMany, false);
        let r = fresh_rel(t, a, a, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn create_unknown_relation_type_rejected() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-ut");
        let b = make_entity(&mut db, "b-ut");
        let r = fresh_rel(RelationTypeId::from(9999), a, b, false);
        let wtxn = db.write_txn().unwrap();
        let err = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap_err();
        assert!(matches!(err, RelationOpError::UnknownRelationType(_)));
    }

    #[test]
    fn create_unknown_endpoint_rejected() {
        let (_dir, mut db) = open_db();
        let t = intern_type(&mut db, "knows_ue", Cardinality::ManyToMany, false);
        let r = fresh_rel(t, EntityId::new(), EntityId::new(), false);
        let wtxn = db.write_txn().unwrap();
        let err = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap_err();
        assert!(matches!(err, RelationOpError::UnknownEntity(_)));
    }

    #[test]
    fn create_refuses_attribution_scope_mismatches_before_endpoint_resolution() {
        use crate::tables::entity_mention::FIXTURE_SUBJECT;
        use crate::tables::relation::seal_relation_properties;

        let (_dir, db) = open_db();
        let scope = test_scope();
        let knowledge = RowScope::from_bytes(scope.namespace_id, scope.knowledge_space());
        let keys = crate::tables::entity_mention::fixture_entity_keys();
        let space_seal = seal_relation_properties(
            knowledge,
            RelationId::new(),
            0,
            b"tenant assertion",
            &RelationAttribution::Tenant { keys: &keys },
        )
        .unwrap()
        .unwrap();
        let wtxn = db.write_txn().unwrap();

        for (scope, attribution, expected) in [
            (
                scope,
                RelationAttribution::Tenant { keys: &keys },
                RelationPropertyError::TenantOutsideKnowledgeSpace,
            ),
            (
                knowledge,
                RelationAttribution::Subject {
                    subject: FIXTURE_SUBJECT,
                    keys: &keys,
                },
                RelationPropertyError::SubjectInKnowledgeSpace,
            ),
            (
                knowledge,
                RelationAttribution::Sealed {
                    subject: Some(FIXTURE_SUBJECT),
                    properties: None,
                },
                RelationPropertyError::SubjectInKnowledgeSpace,
            ),
            (
                scope,
                RelationAttribution::Sealed {
                    subject: None,
                    properties: Some(&space_seal),
                },
                RelationPropertyError::TenantOutsideKnowledgeSpace,
            ),
        ] {
            for properties in [Vec::new(), b"assertion".to_vec()] {
                let mut relation = fresh_rel(
                    RelationTypeId::from(9999),
                    EntityId::new(),
                    EntityId::new(),
                    false,
                );
                relation.properties_blob = properties;
                let refusal = relation_create(
                    &wtxn,
                    scope,
                    &attribution,
                    brain_core::SessionId::NONE,
                    &relation,
                    0,
                )
                .unwrap_err();
                match refusal {
                    RelationOpError::Properties(found) => assert_eq!(found, expected),
                    other => panic!("expected {expected:?}, found {other:?}"),
                }
                assert!(wtxn
                    .open_table(RELATION_METADATA_TABLE)
                    .unwrap()
                    .get(&relation.id.to_bytes())
                    .unwrap()
                    .is_none());
            }
        }
        assert_eq!(
            wtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
        assert_eq!(
            wtxn.open_table(EDGES_REVERSE_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    fn kb_reference_does_not_admit_a_knowledge_space_relation_endpoint() {
        use crate::entity::ops::entity_set_kb_ref;
        use crate::tables::entity::ENTITIES_TABLE;

        let (_dir, mut db) = open_db();
        let local = make_entity(&mut db, "local identity");
        let ty = intern_type(&mut db, "kb_reference", Cardinality::ManyToMany, false);
        let scope = test_scope();
        let knowledge = RowScope::from_bytes(scope.namespace_id, scope.knowledge_space());
        let canonical = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        put_entity_in_scope(&wtxn, knowledge, canonical, "canonical identity");
        entity_set_kb_ref(&wtxn, local, Some(canonical)).unwrap();

        let row = wtxn
            .open_table(ENTITIES_TABLE)
            .unwrap()
            .get(&local.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(row.scope(), scope);
        assert_eq!(row.kb_ref(), Some(canonical));

        for (from, to) in [(local, canonical), (canonical, local)] {
            let relation = fresh_rel(ty, from, to, false);
            let refusal = relation_create(
                &wtxn,
                scope,
                &RelationAttribution::Unattributed,
                brain_core::SessionId::NONE,
                &relation,
                0,
            )
            .unwrap_err();
            assert!(matches!(
                refusal,
                RelationOpError::UnknownEntity(id) if id == canonical
            ));
            assert!(wtxn
                .open_table(RELATION_METADATA_TABLE)
                .unwrap()
                .get(&relation.id.to_bytes())
                .unwrap()
                .is_none());
        }
        assert_eq!(
            wtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
        assert_eq!(
            wtxn.open_table(EDGES_REVERSE_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    fn create_nonresident_endpoints_are_indistinguishable_from_unknown_ids() {
        let (_dir, mut db) = open_db();
        let local = make_entity(&mut db, "resident");
        let ty = intern_type(&mut db, "residence", Cardinality::ManyToMany, false);
        let scope = test_scope();
        let nonresident_scopes = [
            RowScope::from_bytes(scope.namespace_id, [0xCD; 16]),
            RowScope::from_bytes(999, scope.space_id_bytes),
            RowScope::from_bytes(scope.namespace_id, scope.knowledge_space()),
        ];
        let wtxn = db.write_txn().unwrap();

        for endpoint_scope in nonresident_scopes {
            for from_is_nonresident in [true, false] {
                let endpoint = EntityId::new();
                let relation = if from_is_nonresident {
                    fresh_rel(ty, endpoint, local, false)
                } else {
                    fresh_rel(ty, local, endpoint, false)
                };
                let unknown = relation_create(
                    &wtxn,
                    scope,
                    &RelationAttribution::Unattributed,
                    brain_core::SessionId::NONE,
                    &relation,
                    0,
                )
                .unwrap_err();
                assert!(matches!(
                    &unknown,
                    RelationOpError::UnknownEntity(id) if *id == endpoint
                ));

                let name = if from_is_nonresident { "from" } else { "to" };
                put_entity_in_scope(&wtxn, endpoint_scope, endpoint, name);
                let nonresident = relation_create(
                    &wtxn,
                    scope,
                    &RelationAttribution::Unattributed,
                    brain_core::SessionId::NONE,
                    &relation,
                    0,
                )
                .unwrap_err();
                assert!(matches!(
                    &nonresident,
                    RelationOpError::UnknownEntity(id) if *id == endpoint
                ));
                assert_eq!(nonresident.to_string(), unknown.to_string());
                assert_eq!(format!("{nonresident:?}"), format!("{unknown:?}"));
                assert!(wtxn
                    .open_table(RELATION_METADATA_TABLE)
                    .unwrap()
                    .get(&relation.id.to_bytes())
                    .unwrap()
                    .is_none());
            }
        }
        assert_eq!(
            wtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
        assert_eq!(
            wtxn.open_table(EDGES_REVERSE_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    fn create_with_both_endpoints_in_knowledge_space_round_trips() {
        let (_dir, mut db) = open_db();
        let ty = intern_type(
            &mut db,
            "knowledge_relation",
            Cardinality::ManyToMany,
            false,
        );
        let scope = RowScope::from_bytes(test_scope().namespace_id, test_scope().knowledge_space());
        let from = EntityId::new();
        let to = EntityId::new();
        let relation = fresh_rel(ty, from, to, false);
        let wtxn = db.write_txn().unwrap();
        put_entity_in_scope(&wtxn, scope, from, "knowledge-from");
        put_entity_in_scope(&wtxn, scope, to, "knowledge-to");
        let keys = crate::tables::entity_mention::fixture_entity_keys();
        let stored = relation_create(
            &wtxn,
            scope,
            &RelationAttribution::Tenant { keys: &keys },
            brain_core::SessionId::NONE,
            &relation,
            0,
        )
        .unwrap();
        assert_eq!(stored, relation.id);
        let row = wtxn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(&stored.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(row.scope(), scope);
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(relation_get(&rtxn, stored).unwrap(), Some(relation));
    }

    #[test]
    fn supersede_refuses_different_target_without_writes() {
        let (_dir, mut db) = open_db();
        let from = make_entity(&mut db, "from");
        let to = make_entity(&mut db, "to");
        let other = make_entity(&mut db, "other");
        let ty = intern_type(&mut db, "directed", Cardinality::ManyToMany, false);
        let old = fresh_rel(ty, from, to, false);
        let replacement = fresh_rel(ty, from, other, false);
        let session = brain_core::SessionId::NONE;
        create_in_session(&mut db, session, &old);

        let wtxn = db.write_txn().unwrap();
        let err = relation_supersede(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            session,
            old.id,
            &replacement,
            1,
        )
        .unwrap_err();
        assert!(matches!(err, RelationOpError::EndpointMismatch));
        assert_eq!(
            wtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            1
        );
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(relation_get(&rtxn, old.id).unwrap(), Some(old));
        assert!(relation_get(&rtxn, replacement.id).unwrap().is_none());
    }

    fn assert_supersede_preserves_chain(symmetric: bool, swap_endpoints: bool) {
        let (_dir, mut db) = open_db();
        let from = make_entity(&mut db, "from");
        let to = make_entity(&mut db, "to");
        let ty = intern_type(&mut db, "connected", Cardinality::ManyToMany, symmetric);
        let old = fresh_rel(ty, from, to, symmetric);
        let session = brain_core::SessionId::NONE;
        create_in_session(&mut db, session, &old);
        let (from, to) = if swap_endpoints {
            let (first, second) = canonical_pair(from, to);
            (second, first)
        } else {
            (from, to)
        };
        let replacement = fresh_rel(ty, from, to, false);

        let wtxn = db.write_txn().unwrap();
        let id = relation_supersede(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            session,
            old.id,
            &replacement,
            1,
        )
        .unwrap();
        assert_eq!(id, replacement.id);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let superseded = relation_get(&rtxn, old.id).unwrap().unwrap();
        let successor = relation_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(superseded.superseded_by, Some(id));
        assert_eq!(successor.supersedes, Some(old.id));
        assert_eq!(successor.chain_root, old.id);
        assert_eq!(successor.version, 2);
        assert_eq!(successor.is_symmetric, symmetric);
    }

    /// Supersedes a relation that starts at `old_start` with one that starts
    /// at `new_start` and was recorded at `new_extracted_at`, and returns
    /// the superseded relation's window.
    fn superseded_window(
        old_start: Option<u64>,
        new_start: Option<u64>,
        new_extracted_at: u64,
    ) -> (Option<u64>, Option<u64>) {
        let (_dir, mut db) = open_db();
        let from = make_entity(&mut db, "from");
        let to = make_entity(&mut db, "to");
        let ty = intern_type(&mut db, "located_in", Cardinality::ManyToMany, false);
        let mut old = fresh_rel(ty, from, to, false);
        old.valid_from_unix_nanos = old_start;
        create_in_session(&mut db, brain_core::SessionId::NONE, &old);
        let mut replacement = fresh_rel(ty, from, to, false);
        replacement.valid_from_unix_nanos = new_start;
        replacement.extracted_at_unix_nanos = new_extracted_at;

        let wtxn = db.write_txn().unwrap();
        relation_supersede(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            old.id,
            &replacement,
            new_extracted_at,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        relation_get(&rtxn, old.id)
            .unwrap()
            .unwrap()
            .validity_bounds()
    }

    #[test]
    fn superseded_relation_starting_after_its_successor_ends_at_its_own_start() {
        const T: u64 = 1_700_000_000_000_000_000;
        assert_eq!(
            superseded_window(Some(T + 200), Some(T + 100), T + 500),
            (Some(T + 200), Some(T + 200))
        );
    }

    #[test]
    fn superseded_relation_ends_where_its_successor_starts() {
        const T: u64 = 1_700_000_000_000_000_000;
        assert_eq!(
            superseded_window(Some(T), Some(T + 100), T + 500),
            (Some(T), Some(T + 100))
        );
        assert_eq!(
            superseded_window(None, None, T + 500),
            (None, Some(T + 500))
        );
    }

    #[test]
    fn supersede_allows_swapped_symmetric_endpoints() {
        assert_supersede_preserves_chain(true, true);
    }

    #[test]
    fn supersede_allows_same_endpoints() {
        assert_supersede_preserves_chain(false, false);
    }

    #[test]
    fn supersede_refuses_tombstoned_and_merged_endpoints_before_writes() {
        use crate::entity::merge::{merge_entity, MergeActor};
        use crate::entity::ops::entity_tombstone;
        use crate::tables::entity_mention::fixture_entity_keys;

        let (_dir, mut db) = open_db();
        let from = make_entity(&mut db, "from");
        let to = make_entity(&mut db, "to");
        let tombstoned = make_entity(&mut db, "tombstoned");
        let merged = make_entity(&mut db, "merged");
        let ty = intern_type(&mut db, "directed", Cardinality::ManyToMany, false);
        let old = fresh_rel(ty, from, to, false);
        let session = brain_core::SessionId::NONE;
        create_in_session(&mut db, session, &old);

        let txn = db.statement_write_txn().unwrap();
        entity_tombstone(&txn, &fixture_entity_keys(), tombstoned).unwrap();
        merge_entity(
            &txn,
            to,
            merged,
            0.99,
            "duplicate".into(),
            MergeActor::System,
            crate::entity::merge::MergeAuthority::Reviewer,
            60,
            10,
        )
        .unwrap();
        let replacements = [
            (tombstoned, fresh_rel(ty, tombstoned, to, false)),
            (merged, fresh_rel(ty, from, merged, false)),
        ];
        for (unavailable, replacement) in &replacements {
            let result = supersede_relation(
                &txn,
                test_scope(),
                &RelationAttribution::Unattributed,
                session,
                old.id,
                replacement,
                11,
                Supersession::Cardinality,
            );
            let Err(err) = result else {
                panic!("superseded onto unavailable endpoint {unavailable:?}");
            };
            assert!(matches!(err, RelationOpError::UnknownEntity(id) if id == *unavailable));
        }
        txn.commit().unwrap();

        let read = db.read_txn().unwrap();
        let table = read.open_table(RELATION_METADATA_TABLE).unwrap();
        let row = table.get(&old.id.to_bytes()).unwrap().unwrap().value();
        assert!(row.is_current());
        assert_eq!(relation_from_metadata(old.id, &row), old);
        for (_, replacement) in replacements {
            assert!(table.get(&replacement.id.to_bytes()).unwrap().is_none());
        }
    }

    #[test]
    fn supersede_refuses_nonresident_endpoints_without_changing_the_old_relation() {
        let (_dir, mut db) = open_db();
        let from = make_entity(&mut db, "supersede-from");
        let to = make_entity(&mut db, "supersede-to");
        let ty = intern_type(
            &mut db,
            "supersede_residence",
            Cardinality::ManyToMany,
            false,
        );
        let scope = test_scope();
        let old = fresh_rel(ty, from, to, false);
        let wtxn = db.write_txn().unwrap();
        assert_eq!(
            relation_create(
                &wtxn,
                scope,
                &RelationAttribution::Unattributed,
                brain_core::SessionId::NONE,
                &old,
                0,
            )
            .unwrap(),
            old.id
        );

        for endpoint_scope in [
            RowScope::from_bytes(scope.namespace_id, [0xCD; 16]),
            RowScope::from_bytes(scope.namespace_id, scope.knowledge_space()),
        ] {
            for from_is_nonresident in [true, false] {
                let endpoint = EntityId::new();
                let replacement = if from_is_nonresident {
                    fresh_rel(ty, endpoint, to, false)
                } else {
                    fresh_rel(ty, from, endpoint, false)
                };
                let unknown = relation_supersede(
                    &wtxn,
                    scope,
                    &RelationAttribution::Unattributed,
                    brain_core::SessionId::NONE,
                    old.id,
                    &replacement,
                    1,
                )
                .unwrap_err();
                let name = if from_is_nonresident { "from" } else { "to" };
                put_entity_in_scope(&wtxn, endpoint_scope, endpoint, name);
                let nonresident = relation_supersede(
                    &wtxn,
                    scope,
                    &RelationAttribution::Unattributed,
                    brain_core::SessionId::NONE,
                    old.id,
                    &replacement,
                    1,
                )
                .unwrap_err();
                assert!(matches!(
                    &unknown,
                    RelationOpError::UnknownEntity(id) if *id == endpoint
                ));
                assert!(matches!(
                    &nonresident,
                    RelationOpError::UnknownEntity(id) if *id == endpoint
                ));
                assert_eq!(nonresident.to_string(), unknown.to_string());
                assert_eq!(format!("{nonresident:?}"), format!("{unknown:?}"));
                let table = wtxn.open_table(RELATION_METADATA_TABLE).unwrap();
                let row = table.get(&old.id.to_bytes()).unwrap().unwrap().value();
                assert_eq!(relation_from_metadata(old.id, &row), old);
                assert!(table.get(&replacement.id.to_bytes()).unwrap().is_none());
            }
        }
        assert_eq!(
            wtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            1
        );
        assert_eq!(
            wtxn.open_table(EDGES_REVERSE_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            1
        );
    }

    // ----- Declared from / to entity type enforcement. -----

    const ORGANIZATION_ID: brain_core::EntityTypeId = brain_core::EntityTypeId(2);

    /// Intern a relation type with per-side control over the declared
    /// entity types and the symmetric flag.
    #[allow(clippy::too_many_arguments)]
    fn intern_endpoints_full(
        db: &mut crate::MetadataDb,
        name: &str,
        from_type: Option<brain_core::EntityTypeId>,
        to_type: Option<brain_core::EntityTypeId>,
        symmetric: bool,
    ) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let id = relation_type_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            from_type,
            to_type,
            Cardinality::ManyToMany,
            symmetric,
            1,
            "",
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    #[test]
    fn declared_endpoint_types_accept_conforming_relation() {
        let (_dir, mut db) = open_db();
        let person = make_entity(&mut db, "conforming-person");
        let org = make_entity_typed(&mut db, "conforming-org", ORGANIZATION_ID);
        let t = intern_typed_endpoints(
            &mut db,
            "works_at_ok",
            EntityType::PERSON_ID,
            ORGANIZATION_ID,
        );

        let r = fresh_rel(t, person, org, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        // Conforming endpoints are stored exactly as supplied — the
        // direction defence must never fire on a correct relation.
        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, r.id).unwrap().unwrap();
        assert_eq!(got.from_entity, person);
        assert_eq!(got.to_entity, org);
    }

    // ----- Auto-swap of inverted relations. -----

    #[test]
    fn inverted_endpoints_are_swapped_not_rejected() {
        // The published mitigation for extractor direction errors: when
        // the violation is fixable by exchanging subject and object,
        // exchange them.
        let (_dir, mut db) = open_db();
        let person = make_entity(&mut db, "inverted-person");
        let org = make_entity_typed(&mut db, "inverted-org", ORGANIZATION_ID);
        let t = intern_typed_endpoints(
            &mut db,
            "works_at_swap",
            EntityType::PERSON_ID,
            ORGANIZATION_ID,
        );

        // Supplied backwards: (Organization, Person).
        let r = Relation {
            polarity: brain_core::nodes::assertion::Polarity::Denied,
            modality: brain_core::nodes::assertion::Modality::Permitted,
            ..fresh_rel(t, org, person, false)
        };
        let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
        let id = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.publish();
        assert_eq!(id, r.id, "the swap keeps the caller's relation id");

        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(got.from_entity, person, "from is now the Person");
        assert_eq!(got.to_entity, org, "to is now the Organization");
        assert_eq!((got.polarity, got.modality), (r.polarity, r.modality));

        let filter = RelationListFilter {
            relation_type: Some(t),
            current_only: true,
            limit: 0,
        };
        let outgoing = relation_list_from(&rtxn, test_scope(), person, &filter).unwrap();
        let incoming = relation_list_to(&rtxn, test_scope(), org, &filter).unwrap();
        assert_eq!(outgoing.as_slice(), std::slice::from_ref(&got));
        assert_eq!(incoming.as_slice(), std::slice::from_ref(&got));
    }

    #[test]
    fn partial_match_does_not_swap() {
        // from conforms, to does not, and exchanging would break the
        // side that currently conforms. Not a direction error — reject.
        let (_dir, mut db) = open_db();
        let person = make_entity(&mut db, "partial-person");
        let other_person = make_entity(&mut db, "partial-person-2");
        let t = intern_typed_endpoints(
            &mut db,
            "works_at_partial",
            EntityType::PERSON_ID,
            ORGANIZATION_ID,
        );

        let r = fresh_rel(t, person, other_person, false);
        let wtxn = db.write_txn().unwrap();
        let err = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            RelationOpError::EndpointTypeViolation { side: "to", .. }
        ));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        assert!(relation_get(&rtxn, r.id).unwrap().is_none());
    }

    #[test]
    fn unfixable_violation_still_rejected() {
        // Neither side matches and exchanging fixes neither.
        let (_dir, mut db) = open_db();
        let place_a = make_entity_typed(&mut db, "unfixable-a", brain_core::EntityTypeId(5));
        let place_b = make_entity_typed(&mut db, "unfixable-b", brain_core::EntityTypeId(5));
        let t = intern_typed_endpoints(
            &mut db,
            "works_at_unfixable",
            EntityType::PERSON_ID,
            ORGANIZATION_ID,
        );

        let r = fresh_rel(t, place_a, place_b, false);
        let wtxn = db.write_txn().unwrap();
        let err = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap_err();
        match err {
            RelationOpError::EndpointTypeViolation {
                side,
                entity,
                expected,
                actual,
            } => {
                assert_eq!(side, "from", "both sides wrong reports `from` first");
                assert_eq!(entity, place_a);
                assert_eq!(expected, EntityType::PERSON_ID);
                assert_eq!(actual, brain_core::EntityTypeId(5));
            }
            other => panic!("expected EndpointTypeViolation, got {other:?}"),
        }
    }

    #[test]
    fn any_side_never_grounds_a_swap() {
        // `from: Person / to: Any`. An `Any` side carries no directional
        // information, so a from-side violation is not evidence of an
        // inversion — reject rather than silently reverse the caller.
        let (_dir, mut db) = open_db();
        let person = make_entity(&mut db, "any-side-person");
        let org = make_entity_typed(&mut db, "any-side-org", ORGANIZATION_ID);
        let t = intern_endpoints_full(
            &mut db,
            "half_declared",
            Some(EntityType::PERSON_ID),
            None,
            false,
        );

        let r = fresh_rel(t, org, person, false);
        let wtxn = db.write_txn().unwrap();
        let err = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            RelationOpError::EndpointTypeViolation { side: "from", .. }
        ));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        assert!(relation_get(&rtxn, r.id).unwrap().is_none());
    }

    #[test]
    fn swap_composes_with_symmetric_canonicalisation() {
        // The type check runs before `canonical_pair`. Because
        // `canonical_pair` sorts by id it is order-insensitive, so the
        // swap can never double-apply: the stored pair is the canonical
        // one either way, and the only effect of the swap is that the
        // write is accepted at all.
        let (_dir, mut db) = open_db();
        // Ids chosen so canonical (ascending) order puts the Org first —
        // i.e. the opposite of the declared from/to order.
        let org = make_entity_typed_with(
            &mut db,
            EntityId::from([1u8; 16]),
            "sym-org",
            ORGANIZATION_ID,
        );
        let person = make_entity_typed_with(
            &mut db,
            EntityId::from([2u8; 16]),
            "sym-person",
            EntityType::PERSON_ID,
        );
        let t = intern_endpoints_full(
            &mut db,
            "sym_works_at",
            Some(EntityType::PERSON_ID),
            Some(ORGANIZATION_ID),
            true,
        );

        // Supplied backwards relative to the declaration.
        let r = fresh_rel(t, org, person, true);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, r.id).unwrap().unwrap();
        let (a, b) = canonical_pair(person, org);
        assert_eq!((got.from_entity, got.to_entity), (a, b));
        assert!(got.is_symmetric);
    }

    #[test]
    fn declared_from_type_rejects_mismatch() {
        let (_dir, mut db) = open_db();
        let org_as_from = make_entity_typed(&mut db, "bad-from-org", ORGANIZATION_ID);
        let org = make_entity_typed(&mut db, "target-org", ORGANIZATION_ID);
        let t = intern_typed_endpoints(
            &mut db,
            "works_at_from",
            EntityType::PERSON_ID,
            ORGANIZATION_ID,
        );

        let r = fresh_rel(t, org_as_from, org, false);
        let wtxn = db.write_txn().unwrap();
        let err = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap_err();
        match err {
            RelationOpError::EndpointTypeViolation {
                side,
                entity,
                expected,
                actual,
            } => {
                assert_eq!(side, "from");
                assert_eq!(entity, org_as_from);
                assert_eq!(expected, EntityType::PERSON_ID);
                assert_eq!(actual, ORGANIZATION_ID);
            }
            other => panic!("expected EndpointTypeViolation, got {other:?}"),
        }
    }

    #[test]
    fn declared_to_type_rejects_mismatch() {
        let (_dir, mut db) = open_db();
        let person = make_entity(&mut db, "bad-to-person");
        let other_person = make_entity(&mut db, "person-as-org");
        let t = intern_typed_endpoints(
            &mut db,
            "works_at_to",
            EntityType::PERSON_ID,
            ORGANIZATION_ID,
        );

        let r = fresh_rel(t, person, other_person, false);
        let wtxn = db.write_txn().unwrap();
        let err = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            RelationOpError::EndpointTypeViolation { side: "to", .. }
        ));
    }

    #[test]
    fn any_endpoint_type_permits_every_entity_type() {
        // Any endpoints accept independently typed entities.
        let (_dir, mut db) = open_db();
        let concept = make_entity_typed(&mut db, "a-concept", brain_core::EntityTypeId(6));
        let place = make_entity_typed(&mut db, "a-place", brain_core::EntityTypeId(5));
        let t = intern_type(&mut db, "any_to_any", Cardinality::ManyToMany, false);

        let r = fresh_rel(t, concept, place, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn open_vocab_type_has_no_endpoint_constraint() {
        // Implicit-from-write types carry no from / to declaration, so
        // extraction-minted relations are never type-rejected.
        let (_dir, mut db) = open_db();
        let concept = make_entity_typed(&mut db, "implicit-concept", brain_core::EntityTypeId(6));
        let person = make_entity(&mut db, "implicit-person");
        let t = {
            let wtxn = db.write_txn().unwrap();
            let t = crate::relation::types::relation_type_intern_or_get(
                &wtxn,
                crate::tables::scope::DeclScope::base("test"),
                "coined",
                0,
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
            t
        };

        let r = fresh_rel(t, concept, person, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn seeded_brain_schema_relations_still_write() {
        let (_dir, mut db) = open_db();
        let person_a = make_entity(&mut db, "fixture-person-a");
        let person_b = make_entity(&mut db, "fixture-person-b");
        let txn = db.write_txn().unwrap();
        let place_type =
            crate::test_support::fixture_entity_type(&txn, test_scope().namespace_id, "Place");
        txn.commit().unwrap();
        let place = make_entity_typed(&mut db, "fixture-place", place_type);
        let related_to = {
            let rtxn = db.read_txn().unwrap();
            crate::relation::types::relation_type_lookup_by_qname(
                &rtxn,
                crate::tables::scope::DeclScope::base("brain"),
                "related_to",
            )
            .unwrap()
            .expect("brain:related_to is seeded at open")
        };
        assert_eq!(related_to.from_type, None, "seeded Any stays unconstrained");
        assert_eq!(related_to.to_type, None);

        // Any / Any accepts a Person → Place edge.
        let r = fresh_rel(related_to.id, person_a, place, related_to.is_symmetric);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        // Open labels keep the caller's direction on the generic type.
        let r = Relation {
            open_label: Some(
                brain_core::nodes::relation::OpenRelationLabel::new(
                    "belongs to".into(),
                    "is part of another entity".into(),
                )
                .unwrap(),
            ),
            ..fresh_rel(related_to.id, place, person_b, false)
        };
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            3,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = relation_get(&rtxn, r.id).unwrap().unwrap();
        assert_eq!(got.from_entity, place, "Any/Any must not swap");
        assert_eq!(got.to_entity, person_b, "Any/Any must not swap");
    }

    fn related_to_type(db: &crate::MetadataDb) -> brain_core::RelationType {
        let rtxn = db.read_txn().unwrap();
        crate::relation::types::relation_type_lookup_by_qname(
            &rtxn,
            crate::tables::scope::DeclScope::base("brain"),
            "related_to",
        )
        .unwrap()
        .expect("brain:related_to is seeded at open")
    }

    fn projected_label(
        surface: &str,
        slot: brain_core::nodes::relation::GenericRelationSlot,
        predicate: u32,
    ) -> brain_core::nodes::relation::OpenRelationLabel {
        brain_core::nodes::relation::OpenRelationLabel::projected(
            surface.into(),
            format!("the sense of {surface}"),
            brain_core::nodes::relation::RelationRole::new(slot, None).unwrap(),
            brain_core::PredicateId::from(predicate),
        )
        .unwrap()
    }

    fn create_all(db: &mut crate::MetadataDb, relations: &[&Relation]) -> Vec<RelationId> {
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), 1_700_000_000_000_000_000);
        let ids = relations
            .iter()
            .map(|relation| {
                relation_create(
                    &wtxn,
                    test_scope(),
                    &RelationAttribution::Unattributed,
                    brain_core::SessionId::NONE,
                    relation,
                    1,
                )
                .unwrap()
            })
            .collect();
        wtxn.publish();
        ids
    }

    fn listed(db: &crate::MetadataDb, entity: EntityId, outgoing: bool) -> Vec<RelationId> {
        let rtxn = db.read_txn().unwrap();
        let filter = RelationListFilter {
            relation_type: None,
            current_only: true,
            limit: 0,
        };
        let rows = if outgoing {
            relation_list_from(&rtxn, test_scope(), entity, &filter)
        } else {
            relation_list_to(&rtxn, test_scope(), entity, &filter)
        };
        rows.unwrap()
            .into_iter()
            .map(|relation| relation.id)
            .collect()
    }

    #[test]
    fn a_projected_role_edge_keeps_its_direction_in_every_domain() {
        use brain_core::nodes::relation::GenericRelationSlot::{Destination, Object, Recipient};

        let (_dir, mut db) = open_db();
        let related_to = related_to_type(&db);
        // Org chart "Neria reports to David", clinical "Dr. Ruiz prescribed
        // amlodipine to J. Wu", logistics "pallet P-9 shipped to depot D2".
        for (index, (surface, slot)) in [
            ("report to", Object),
            ("prescribe", Recipient),
            ("ship", Destination),
        ]
        .into_iter()
        .enumerate()
        {
            let source = make_entity(&mut db, &format!("source-{index}"));
            let target = make_entity(&mut db, &format!("target-{index}"));
            let relation = Relation {
                open_label: Some(projected_label(surface, slot, index as u32 + 1)),
                ..fresh_rel(related_to.id, source, target, false)
            };
            let [id] = create_all(&mut db, &[&relation])[..] else {
                panic!("one relation");
            };
            let stored = {
                let rtxn = db.read_txn().unwrap();
                relation_get(&rtxn, id).unwrap().unwrap()
            };
            assert!(!stored.is_symmetric, "{surface}: a role edge is directed");
            assert_eq!((stored.from_entity, stored.to_entity), (source, target));
            assert_eq!(
                listed(&db, source, true),
                vec![id],
                "{surface}: from the subject"
            );
            assert_eq!(
                listed(&db, target, false),
                vec![id],
                "{surface}: into the filler"
            );
            assert!(
                listed(&db, target, true).is_empty(),
                "{surface}: the filler does not lead back to the subject"
            );
            assert!(listed(&db, source, false).is_empty(), "{surface}");
        }
    }

    #[test]
    fn a_co_participant_edge_reads_the_same_from_either_side_and_is_stored_once() {
        use brain_core::nodes::relation::GenericRelationSlot::Participant;

        let (_dir, mut db) = open_db();
        let related_to = related_to_type(&db);
        let leah = make_entity(&mut db, "leah");
        let tom = make_entity(&mut db, "tom");
        // Bakery note "Leah works there with Tom", and later "Tom works there
        // with Leah": one fact, stated from either side.
        let forward = Relation {
            open_label: Some(projected_label("work with", Participant, 7)),
            ..fresh_rel(related_to.id, leah, tom, false)
        };
        let reverse = Relation {
            open_label: Some(projected_label("work alongside", Participant, 7)),
            ..fresh_rel(related_to.id, tom, leah, false)
        };
        let ids = create_all(&mut db, &[&forward, &reverse]);
        assert_eq!(ids, vec![forward.id, forward.id], "one relation");
        let rtxn = db.read_txn().unwrap();
        let stored = relation_get(&rtxn, forward.id).unwrap().unwrap();
        assert!(stored.is_symmetric);
        assert_eq!((stored.from_entity, stored.to_entity), (leah, tom));
        drop(rtxn);
        for entity in [leah, tom] {
            assert_eq!(listed(&db, entity, true), vec![forward.id]);
        }
    }

    #[test]
    fn one_predicate_in_one_role_is_one_relation_whatever_the_surface() {
        use brain_core::nodes::relation::GenericRelationSlot::{Location, Object};

        let (_dir, mut db) = open_db();
        let related_to = related_to_type(&db);
        let sensor = make_entity(&mut db, "t-4");
        let hall = make_entity(&mut db, "hall c");
        let edge = |surface: &str, slot, predicate| Relation {
            open_label: Some(projected_label(surface, slot, predicate)),
            ..fresh_rel(related_to.id, sensor, hall, false)
        };
        // Three sensor logs state the property `location` (predicate 11) with
        // different words; a fourth reads the sensor *in* the hall (predicate
        // 12, location role); a fifth states another predicate entirely.
        let first = edge("be in", Object, 11);
        let ids = create_all(
            &mut db,
            &[
                &first,
                &edge("sit in", Object, 11),
                &edge("be located in", Object, 11),
                &edge("read", Location, 12),
                &edge("belong to", Object, 13),
            ],
        );
        assert_eq!(
            &ids[..3],
            &[first.id; 3],
            "same predicate and role: one relation"
        );
        assert!(
            ids[3] != first.id && ids[4] != first.id && ids[3] != ids[4],
            "another predicate or role is another relation: {ids:?}"
        );
        let rtxn = db.read_txn().unwrap();
        let stored = relation_get(&rtxn, first.id).unwrap().unwrap();
        assert_eq!(
            stored.open_label.as_ref().map(|label| label.text.as_str()),
            Some("be in"),
            "the relation keeps the first surface"
        );
    }

    #[test]
    fn many_to_one_auto_supersedes_on_from_side() {
        let (_dir, mut db) = open_db();
        let priya = make_entity(&mut db, "priya");
        let alice = make_entity(&mut db, "alice");
        let bob = make_entity(&mut db, "bob");
        let t = intern_type(&mut db, "managed_by", Cardinality::ManyToOne, false);

        let r1 = fresh_rel(t, priya, alice, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r1,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let r2 = fresh_rel(t, priya, bob, false);
        let wtxn = db.write_txn().unwrap();
        let result_id = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r2,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let g1 = relation_get(&rtxn, r1.id).unwrap().unwrap();
        let g2 = relation_get(&rtxn, result_id).unwrap().unwrap();
        assert_eq!(g1.superseded_by, Some(g2.id));
        assert_eq!(g2.supersedes, Some(r1.id));
        assert_eq!(g2.chain_root, r1.id);
        assert_eq!(g2.version, 2);
    }

    #[test]
    fn one_to_many_auto_supersedes_on_to_side() {
        let (_dir, mut db) = open_db();
        let priya = make_entity(&mut db, "priya2");
        let acme = make_entity(&mut db, "acme");
        let t = intern_type(&mut db, "employed_by", Cardinality::OneToMany, false);

        let r1 = fresh_rel(t, priya, acme, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r1,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let new_employee = make_entity(&mut db, "new-employee");
        let r2 = fresh_rel(t, new_employee, acme, false);
        let wtxn = db.write_txn().unwrap();
        let result_id = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r2,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let g1 = relation_get(&rtxn, r1.id).unwrap().unwrap();
        assert_eq!(g1.superseded_by, Some(result_id));
    }

    #[test]
    fn many_to_many_no_supersession() {
        // Two DISTINCT ManyToMany tuples that share the `from` endpoint but
        // point at different `to` entities are genuine multi-values: both
        // stay current, neither supersedes the other.
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "mm-a");
        let b = make_entity(&mut db, "mm-b");
        let c = make_entity(&mut db, "mm-c");
        let t = intern_type(&mut db, "knows_mm", Cardinality::ManyToMany, false);

        let r1 = fresh_rel(t, a, b, false);
        let r2 = fresh_rel(t, a, c, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r1,
            0,
        )
        .unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r2,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let g1 = relation_get(&rtxn, r1.id).unwrap().unwrap();
        let g2 = relation_get(&rtxn, r2.id).unwrap().unwrap();
        assert!(g1.superseded_by.is_none());
        assert!(g2.superseded_by.is_none());
    }

    #[test]
    fn many_to_many_identical_reapply_is_noop() {
        // A transient LLM failure makes the extractor worker re-run the whole
        // pipeline, re-applying an already-committed pattern-tier ManyToMany
        // relation with a freshly-minted RelationId. The exact same
        // `(from, type, to)` tuple must NOT leak a second edge: the second
        // create is a no-op returning the first row's id, and only one active
        // row exists.
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "dup-a");
        let b = make_entity(&mut db, "dup-b");
        let t = intern_type(&mut db, "knows_dup", Cardinality::ManyToMany, false);

        let r1 = fresh_rel(t, a, b, false);
        let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
        let id1 = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r1,
            0,
        )
        .unwrap();
        wtxn.publish();

        // The retry: same tuple, different minted id.
        let r2 = fresh_rel(t, a, b, false);
        assert_ne!(r1.id, r2.id);
        let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
        let id2 = relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r2,
            1,
        )
        .unwrap();
        wtxn.publish();

        // No-op: the create returns the pre-existing id and never files r2.
        assert_eq!(id2, id1);
        let rtxn = db.read_txn().unwrap();
        assert!(relation_get(&rtxn, r2.id).unwrap().is_none());

        let filter = RelationListFilter {
            current_only: true,
            ..Default::default()
        };
        let current = relation_list_from(&rtxn, test_scope(), a, &filter).unwrap();
        assert_eq!(
            current.len(),
            1,
            "identical retry must not add a second edge"
        );
        assert_eq!(current[0].id, r1.id);
    }

    #[test]
    fn distinct_many_tuples_coexist_after_dedup() {
        // Dedup must never collapse legitimately-distinct Many values: three
        // different `to` entities on a ManyToMany type all stay current.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "multi-subj");
        let x = make_entity(&mut db, "multi-x");
        let y = make_entity(&mut db, "multi-y");
        let z = make_entity(&mut db, "multi-z");
        let t = intern_type(&mut db, "linked_to", Cardinality::ManyToMany, false);

        for (lsn, to) in [x, y, z].into_iter().enumerate() {
            let r = fresh_rel(t, subj, to, false);
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
            relation_create(
                &wtxn,
                test_scope(),
                &RelationAttribution::Unattributed,
                brain_core::SessionId::NONE,
                &r,
                lsn as u64,
            )
            .unwrap();
            wtxn.publish();
        }

        let rtxn = db.read_txn().unwrap();
        let filter = RelationListFilter {
            current_only: true,
            ..Default::default()
        };
        let current = relation_list_from(&rtxn, test_scope(), subj, &filter).unwrap();
        assert_eq!(current.len(), 3);
    }

    #[test]
    fn open_vocab_relation_accumulates_as_set() {
        // The extraction apply path mints open-vocab relation types via
        // `relation_type_intern_or_get`, which defaults to ManyToMany. A
        // subject linked to several distinct places (e.g. several `camped_at`
        // sites) must therefore yield several CURRENT rows — none superseded —
        // so both enumerate and count read off the same live set.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "camper");
        let p1 = make_entity(&mut db, "lake");
        let p2 = make_entity(&mut db, "ridge");
        let p3 = make_entity(&mut db, "valley");

        let t = {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
            let t = crate::relation::types::relation_type_intern_or_get(
                &wtxn,
                crate::tables::scope::DeclScope::base("brain"),
                "camped_at",
                0,
                1,
            )
            .unwrap();
            wtxn.publish();
            t
        };

        for (lsn, place) in [p1, p2, p3].into_iter().enumerate() {
            let r = fresh_rel(t, subj, place, false);
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
            relation_create(
                &wtxn,
                test_scope(),
                &RelationAttribution::Unattributed,
                brain_core::SessionId::NONE,
                &r,
                lsn as u64,
            )
            .unwrap();
            wtxn.publish();
        }

        let rtxn = db.read_txn().unwrap();
        let filter = RelationListFilter {
            current_only: true,
            ..Default::default()
        };
        let current = relation_list_from(&rtxn, test_scope(), subj, &filter).unwrap();
        // All three places remain current — enumerate + count both work.
        assert_eq!(current.len(), 3);
        let tos: Vec<_> = current.iter().map(|r| r.to_entity).collect();
        assert!(tos.contains(&p1));
        assert!(tos.contains(&p2));
        assert!(tos.contains(&p3));
    }

    #[test]
    fn tombstone_drops_from_current_listing() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "ta");
        let b = make_entity(&mut db, "tb");
        let t = intern_type(&mut db, "knows_t", Cardinality::ManyToMany, false);
        let r = fresh_rel(t, a, b, false);

        let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.publish();

        let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
        relation_tombstone(&wtxn, r.id, 999).unwrap();
        wtxn.publish();

        let rtxn = db.read_txn().unwrap();
        let filter = RelationListFilter {
            current_only: true,
            ..Default::default()
        };
        let from_a = relation_list_from(&rtxn, test_scope(), a, &filter).unwrap();
        assert!(from_a.is_empty(), "current_only excludes tombstoned");

        let filter_all = RelationListFilter::default();
        let from_a_all = relation_list_from(&rtxn, test_scope(), a, &filter_all).unwrap();
        assert_eq!(from_a_all.len(), 1, "without current_only, sees tombstoned");
        assert!(from_a_all[0].tombstoned);
    }

    #[test]
    fn cardinality_freed_after_tombstone() {
        let (_dir, mut db) = open_db();
        let priya = make_entity(&mut db, "p-card");
        let alice = make_entity(&mut db, "a-card");
        let bob = make_entity(&mut db, "b-card");
        let t = intern_type(&mut db, "managed_by_card", Cardinality::ManyToOne, false);

        let r1 = fresh_rel(t, priya, alice, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r1,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        relation_tombstone(&wtxn, r1.id, 1).unwrap();
        wtxn.commit().unwrap();

        let r2 = fresh_rel(t, priya, bob, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r2,
            2,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let g1 = relation_get(&rtxn, r1.id).unwrap().unwrap();
        let g2 = relation_get(&rtxn, r2.id).unwrap().unwrap();
        assert!(g1.tombstoned);
        assert!(g2.supersedes.is_none(), "tombstoned slot frees cardinality");
    }

    #[test]
    fn history_walks_chain() {
        let (_dir, mut db) = open_db();
        let priya = make_entity(&mut db, "p-hist");
        let a = make_entity(&mut db, "a-hist");
        let b = make_entity(&mut db, "b-hist");
        let c = make_entity(&mut db, "c-hist");
        let t = intern_type(&mut db, "managed_by_hist", Cardinality::ManyToOne, false);

        let r1 = fresh_rel(t, priya, a, false);
        let r2 = fresh_rel(t, priya, b, false);
        let r3 = fresh_rel(t, priya, c, false);

        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r1,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r2,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r3,
            2,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let chain = relation_history(&rtxn, r1.id).unwrap();
        assert_eq!(chain.len(), 3);
        assert_eq!(chain[0].id, r1.id);
        assert_eq!(chain[1].id, r2.id);
        assert_eq!(chain[2].id, r3.id);
    }

    #[test]
    fn list_with_type_filter() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "f-a");
        let b = make_entity(&mut db, "f-b");
        let t1 = intern_type(&mut db, "type_one", Cardinality::ManyToMany, false);
        let t2 = intern_type(&mut db, "type_two", Cardinality::ManyToMany, false);

        let r1 = fresh_rel(t1, a, b, false);
        let r2 = fresh_rel(t2, a, b, false);
        let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r1,
            0,
        )
        .unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r2,
            1,
        )
        .unwrap();
        wtxn.publish();

        let rtxn = db.read_txn().unwrap();
        let filter = RelationListFilter {
            relation_type: Some(t1),
            current_only: true,
            ..Default::default()
        };
        let out = relation_list_from(&rtxn, test_scope(), a, &filter).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].relation_type, t1);
    }

    #[test]
    fn memories_relation_current_membership_bounded() {
        use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        use crate::tables::space::SpaceMetadata;
        use brain_core::{MemoryKind, NamespaceId, TrustTier};
        use brain_storage::{NamespaceUuid, SpaceIdentity};

        let (_dir, mut db) = open_db();
        let scope = test_scope();
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([2; 16]),
            scope.space(),
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let from = make_entity(&mut db, "membership-source");
        let ty = intern_type(&mut db, "membership_edge", Cardinality::ManyToMany, false);
        let memory = MemoryId::from_raw(41);
        let other_memory = MemoryId::from_raw(42);
        let session = brain_core::SessionId::NONE;

        let wtxn = db.write_txn().unwrap();
        let mut owner = [4; 64];
        owner[..16].copy_from_slice(&[2; 16]);
        owner[16..32].copy_from_slice(&scope.space_id_bytes);
        owner[32..48].copy_from_slice(&[3; 16]);
        wtxn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        wtxn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                SpaceMetadata::new(1, String::new(), None),
            )
            .unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            for slot in 1..=10 {
                let id = MemoryId::from_raw(u128::from(slot + 40));
                let row = MemoryMetadata::new_active(
                    id,
                    NamespaceId::from(scope.namespace_id),
                    scope.space(),
                    session,
                    slot,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                memories.insert(id.to_be_bytes(), row).unwrap();
            }
        }
        wtxn.commit().unwrap();

        let assert_page = |db: &crate::MetadataDb, memory: MemoryId, limit, expected_total| {
            let rtxn = db.read_txn().unwrap();
            let table = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
            let expected: Vec<_> = table
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap())
                .filter_map(|(key, row)| {
                    let row = row.value();
                    (row.scope() == scope
                        && row.is_current()
                        && !row.is_tombstoned()
                        && row.evidence_inline.contains(&memory.to_be_bytes()))
                    .then(|| RelationId::from(key.value()))
                })
                .collect();
            assert_eq!(expected.len(), expected_total);
            let page = current_relations_for_memory(&rtxn, scope, identity, memory, limit).unwrap();
            assert_eq!(page.total(), expected_total as u64);
            let returned = limit.min(expected_total);
            assert_eq!(page.ids(), &expected[..returned]);
            assert_eq!(page.visited, returned);
        };

        assert_page(&db, memory, 2, 0);
        assert_page(&db, other_memory, 2, 0);
        let unregistered = RowScope::from_bytes(scope.namespace_id + 1, scope.space_id_bytes);
        assert!(matches!(
            current_relations_for_memory(
                &db.read_txn().unwrap(),
                unregistered,
                identity,
                memory,
                2
            ),
            Err(RelationOpError::InvalidArgument("space not found"))
        ));
        let mut created = Vec::new();
        for index in 1..=20 {
            let to = make_entity(&mut db, &format!("membership-target-{index}"));
            let mut row = fresh_rel(ty, from, to, false);
            row.evidence = vec![memory, memory, other_memory];
            create_in_session(&mut db, session, &row);
            created.push((row.id, to));
            if index == 5 || index == 20 {
                assert_page(&db, memory, 2, index);
                assert_page(&db, other_memory, 2, index);
                assert_page(&db, memory, 25, index);
                assert_page(&db, other_memory, 25, index);
            }
        }

        let (old_id, to) = created[0];
        let mut replacement = fresh_rel(ty, from, to, false);
        replacement.evidence = vec![memory];
        let wtxn = db.write_txn().unwrap();
        relation_supersede(
            &wtxn,
            scope,
            &RelationAttribution::Unattributed,
            session,
            old_id,
            &replacement,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_page(&db, memory, 25, 20);
        assert_page(&db, other_memory, 25, 19);

        let wtxn = db.write_txn().unwrap();
        relation_tombstone(&wtxn, replacement.id, 2).unwrap();
        wtxn.abort().unwrap();
        assert_page(&db, memory, 25, 20);
        assert_page(&db, other_memory, 25, 19);

        let wtxn = db.write_txn().unwrap();
        relation_tombstone(&wtxn, replacement.id, 2).unwrap();
        wtxn.commit().unwrap();
        assert_page(&db, memory, 25, 19);
        assert_page(&db, other_memory, 25, 19);
        assert_page(&db, memory, 0, 19);
        assert_page(&db, other_memory, 0, 19);

        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .remove_graph_row(&wtxn, &created[1].0.to_bytes())
            .unwrap();
        wtxn.commit().unwrap();
        assert_page(&db, memory, 25, 18);
        assert_page(&db, other_memory, 25, 18);
    }

    #[test]
    fn memories_relation_current_membership_purge_scoped() {
        let (_dir, db) = open_db();
        let scope = test_scope();
        let other_scope = RowScope::from_bytes(scope.namespace_id + 1, scope.space_id_bytes);
        let key = |scope: RowScope, bytes| (scope.namespace_id, scope.space_id_bytes, bytes, bytes);
        let first = [0; 16];
        let last = [u8::MAX; 16];
        let lower_space = RowScope::from_bytes(scope.namespace_id, first);
        let upper_space = RowScope::from_bytes(scope.namespace_id, last);

        let wtxn = db.write_txn().unwrap();
        {
            let mut table = wtxn.open_table(CURRENT_RELATIONS_BY_MEMORY).unwrap();
            for owner in [lower_space, scope, upper_space, other_scope] {
                table.insert(key(owner, first), ()).unwrap();
                table.insert(key(owner, last), ()).unwrap();
            }
        }
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        purge_current_relations_by_memory(&wtxn, scope).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(CURRENT_RELATIONS_BY_MEMORY).unwrap();
        let remaining: Vec<_> = table
            .iter()
            .unwrap()
            .map(|entry| entry.unwrap().0.value())
            .collect();
        assert_eq!(
            remaining,
            [
                key(lower_space, first),
                key(lower_space, last),
                key(upper_space, first),
                key(upper_space, last),
                key(other_scope, first),
                key(other_scope, last),
            ]
        );
    }

    #[test]
    fn relations_with_evidence_returns_dependents() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "ev-a");
        let b = make_entity(&mut db, "ev-b");
        let t = intern_type(&mut db, "ev_type", Cardinality::ManyToMany, false);
        let mem = MemoryId::pack(1, brain_core::SessionId::NONE.into(), 0);
        let mut r = fresh_rel(t, a, b, false);
        r.evidence = vec![mem];

        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let deps = relations_with_evidence(&rtxn, test_scope(), mem).unwrap();
        assert_eq!(deps, vec![r.id]);
    }

    #[test]
    fn relation_list_to_finds_incoming() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "lt-a");
        let b = make_entity(&mut db, "lt-b");
        let t = intern_type(&mut db, "lt_type", Cardinality::ManyToMany, false);

        let r = fresh_rel(t, a, b, false);
        let wtxn = FixtureGraphWrite::begin(&db, test_scope(), 1_700_000_000_000_000_000);
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            0,
        )
        .unwrap();
        wtxn.publish();

        let rtxn = db.read_txn().unwrap();
        let filter = RelationListFilter::default();
        let to_b = relation_list_to(&rtxn, test_scope(), b, &filter).unwrap();
        assert_eq!(to_b.len(), 1);
        assert_eq!(to_b[0].id, r.id);
    }

    #[test]
    fn relation_session_round_trips_with_and_without_a_session() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "session-round-trip-a");
        let b = make_entity(&mut db, "session-round-trip-b");
        let c = make_entity(&mut db, "session-round-trip-c");
        let t = intern_type(
            &mut db,
            "session_round_trip_type",
            Cardinality::ManyToMany,
            false,
        );
        // Distinct `to` endpoints: an identical active `(from, type, to)`
        // tuple is deduplicated by `relation_create`, which would collapse
        // the two sessions onto one row.
        let seven = fresh_rel(t, a, b, false);
        let none = fresh_rel(t, a, c, false);
        let seven_id = create_in_session(&mut db, brain_core::SessionId(7), &seven);
        let none_id = create_in_session(&mut db, brain_core::SessionId::NONE, &none);
        assert_ne!(seven_id, none_id);
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert_eq!(
            table
                .get(&seven_id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .session_id,
            7
        );
        assert_eq!(
            table
                .get(&none_id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .session_id,
            0
        );
    }

    #[test]
    fn relation_session_filter_excludes_other_sessions_and_sessionless_rows() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "session-filter-a");
        let b = make_entity(&mut db, "session-filter-b");
        let c = make_entity(&mut db, "session-filter-c");
        let d = make_entity(&mut db, "session-filter-d");
        let t = intern_type(
            &mut db,
            "session_filter_type",
            Cardinality::ManyToMany,
            false,
        );
        // Distinct `to` endpoints keep the three rows from being
        // deduplicated onto one `(from, type, to)` tuple.
        let seven = fresh_rel(t, a, b, false);
        let nine = fresh_rel(t, a, c, false);
        let none = fresh_rel(t, a, d, false);
        let seven_id = create_in_session(&mut db, brain_core::SessionId(7), &seven);
        let nine_id = create_in_session(&mut db, brain_core::SessionId(9), &nine);
        let none_id = create_in_session(&mut db, brain_core::SessionId::NONE, &none);
        assert_ne!(seven_id, nine_id);
        assert_ne!(seven_id, none_id);
        let rtxn = db.read_txn().unwrap();
        let rows = relation_list_in_session(
            &rtxn,
            test_scope(),
            brain_core::SessionId(7),
            &RelationListFilter::default(),
            false,
        )
        .unwrap();
        assert_eq!(
            rows.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![seven_id]
        );
    }

    #[test]
    fn relation_sessionless_filter_excludes_session_tagged_rows() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "sessionless-filter-a");
        let b = make_entity(&mut db, "sessionless-filter-b");
        let c = make_entity(&mut db, "sessionless-filter-c");
        let t = intern_type(
            &mut db,
            "sessionless_filter_type",
            Cardinality::ManyToMany,
            false,
        );
        // Distinct `to` endpoints keep the two rows from being deduplicated
        // onto one `(from, type, to)` tuple.
        let tagged = fresh_rel(t, a, b, false);
        let untagged = fresh_rel(t, a, c, false);
        let tagged_id = create_in_session(&mut db, brain_core::SessionId(7), &tagged);
        let untagged_id = create_in_session(&mut db, brain_core::SessionId::NONE, &untagged);
        assert_ne!(tagged_id, untagged_id);
        let rtxn = db.read_txn().unwrap();
        let rows = relation_list_in_session(
            &rtxn,
            test_scope(),
            brain_core::SessionId::NONE,
            &RelationListFilter::default(),
            false,
        )
        .unwrap();
        assert_eq!(
            rows.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![untagged_id]
        );
    }

    #[test]
    fn cross_scope_supersede_denied_no_row_in_victim_scope() {
        // A caller in another tenant must not supersede a relation it does
        // not own: NotFound, and no replacement row lands in the victim's
        // scope (the W3 re-home defence).
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "xs-a");
        let b = make_entity(&mut db, "xs-b");
        let t = intern_type(&mut db, "xs_type", Cardinality::ManyToMany, false);
        let old = fresh_rel(t, a, b, false);
        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &old,
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let other_scope = RowScope::from_bytes(999, [0xCD; 16]);
        let new = fresh_rel(t, a, b, false);
        let new_id = new.id;
        let wtxn = db.write_txn().unwrap();
        let err = relation_supersede(
            &wtxn,
            other_scope,
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            old.id,
            &new,
            1,
        )
        .expect_err("cross-scope supersede must be denied");
        assert!(matches!(err, RelationOpError::NotFound(id) if id == old.id));
        drop(wtxn);

        let rtxn = db.read_txn().unwrap();
        let old_got = relation_get(&rtxn, old.id).unwrap().unwrap();
        assert!(old_got.superseded_by.is_none(), "victim row must be intact");
        assert!(
            relation_get(&rtxn, new_id).unwrap().is_none(),
            "no replacement row may be stamped into the victim scope"
        );
    }

    /// A hub entity's relation to one target is found by reading only the
    /// edges between that pair, however many edges of the type the hub has.
    #[test]
    fn keyed_relation_lookup_reads_only_the_pair_edges_of_a_hub() {
        let (_dir, mut db) = open_db();
        let knows = intern_type(&mut db, "knows", Cardinality::ManyToMany, false);
        let likes = intern_type(&mut db, "likes", Cardinality::ManyToMany, false);
        let hub = make_entity(&mut db, "hub");
        let target = make_entity(&mut db, "target");
        let stranger = make_entity(&mut db, "stranger");
        for i in 0..64 {
            let spoke = make_entity(&mut db, &format!("spoke {i}"));
            create_in_session(
                &mut db,
                brain_core::SessionId::NONE,
                &fresh_rel(knows, hub, spoke, false),
            );
        }
        let wanted = create_in_session(
            &mut db,
            brain_core::SessionId::NONE,
            &fresh_rel(knows, hub, target, false),
        );
        create_in_session(
            &mut db,
            brain_core::SessionId::NONE,
            &fresh_rel(likes, hub, target, false),
        );

        let wtxn = db.write_txn().unwrap();
        let edges = wtxn.open_table(EDGES_TABLE).unwrap();
        let touched = typed_pair_edge_keys(&edges, knows, hub, target).unwrap();
        assert_eq!(
            touched.len(),
            1,
            "the lookup reads only the edge between the pair"
        );
        assert_eq!(touched[0].disambiguator, wanted.to_bytes());
        assert!(typed_pair_edge_keys(&edges, knows, hub, stranger)
            .unwrap()
            .is_empty());
        drop(edges);

        let found: Vec<RelationId> =
            current_relations_keyed(&wtxn, test_scope(), knows, hub, target)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
        assert_eq!(found, vec![wanted]);
        assert!(
            current_relations_keyed(&wtxn, test_scope(), knows, hub, stranger)
                .unwrap()
                .is_empty()
        );
        assert!(
            current_relations_keyed(&wtxn, test_scope(), knows, target, hub)
                .unwrap()
                .is_empty(),
            "the lookup is keyed from the source to the target"
        );
    }

    // -----------------------------------------------------------------
    // Entity fixtures.
    //
    // An entity is created BY a mention: the identity row carries only
    // the name tag, and the spelling is sealed under the writing
    // subject's data key. A fixture needs a key source and a
    // contributing subject even when all it wants is for an entity to
    // exist.
}
