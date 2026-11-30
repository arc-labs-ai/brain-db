//! The declared refinement hierarchy — §6a — and the walk the resolution
//! ladder reads it through.
//!
//! A tenant marks one or more of its own relation types a **hierarchy**. An
//! edge `A → B` of such a type means A is finer than B, so `refines(A, B)` is
//! a bounded upward walk over hierarchy-flagged edges from A looking for B.
//! There is no separate ontology store: the edges are ordinary typed relations
//! and the flag lives on the relation-type registry row.
//!
//! ## The hierarchy is per space, and the type declaration is per namespace
//!
//! A relation TYPE is declared namespace-wide and inherited by every space
//! (§6b), so the `hierarchy` flag is namespace-wide. Its EDGES are not: an
//! edge is a relation row, and a relation row carries `(namespace, space)`.
//! The walk reads the edges of one space and no other, and it cannot do
//! otherwise — an entity id is minted per space, so the same name resolves to
//! DISTINCT ids in two spaces (§3c, [`crate::tables::entity`]) and a coarser
//! entity in another space is a different id that `refines` could never match.
//! An entity crosses a space only by `kb_ref`, which is a column and not a
//! join, and this walk does not follow it.
//!
//! Three rules this module enforces, and nothing else may:
//!
//! - **A hierarchy is declared at `ASSERTED` or `CURATED`.** The gate is on
//!   the TYPE's declaration: a relation row carries no trust tier, so the
//!   tier of an individual edge is not a thing this module can read. An
//!   `OBSERVED` writer that can create a relation of a flagged type can
//!   therefore place a hierarchy edge, and the per-space walk above is what
//!   bounds the damage to that writer's own space.
//! - **The flagged edge set is acyclic.** A cycle makes everything refine
//!   everything. The check runs at BOTH points that can create one: when an
//!   edge is proposed on an already-flagged type, and when the flag is set on
//!   a type whose edges already exist. Checking only the first lets a type be
//!   flagged after its cycle is built, and the cycle is then admitted with no
//!   check at all.
//! - **The check is a reachability test, never a depth probe.** A cycle longer
//!   than the depth cap is still a cycle: each of its edges passes a bounded
//!   probe, so a capped search admits it one edge at a time. The walk the
//!   LADDER takes is depth-capped, for latency; the walk that admits an edge
//!   is not.
//!
//! Absence of a hierarchy degrades precision, never correctness: with no
//! flagged type nothing refines anything and the ladder passes to world time.

use std::collections::{HashSet, VecDeque};

use brain_core::truth::ladder::Refinement;
use brain_core::{EdgeKindRef, EntityId, NodeRef, RelationTypeId, StatementObject, TrustTier};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::tables::edge::{EdgeData, EdgeKey, EDGES_TABLE};
use crate::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
use crate::tables::relation_type::{
    encode_hierarchy_tier, RelationTypeDefinition, RELATION_TYPES_TABLE,
};
use crate::tables::scope::RowScope;

// ---------------------------------------------------------------------------
// Constants (§15).
// ---------------------------------------------------------------------------

/// §15's **hierarchy depth cap**, in edges: how far the refinement walk climbs
/// before giving up. Separate from §6's evidence-DAG depth cap because the two
/// measure different things — the deepest declared hierarchy against the
/// deepest derivation chain — and the hierarchy owns this one so the ladder
/// never has to carry it.
///
/// Set too shallow, a true refinement is reported as a contradiction. The
/// value is not yet measured against a real declared hierarchy; it matches the
/// traversal module's `MAX_DEPTH`, which is the deepest walk this engine
/// serves anywhere else.
pub const HIERARCHY_DEPTH_CAP: u8 = 5;

/// Hard bound on nodes visited by one acyclicity or refinement search, so a
/// hub entity cannot turn an admission check into an unbounded scan. Reaching
/// it is reported as a refusal on the admission path: an edge whose safety
/// could not be established is not admitted.
const MAX_VISITED: usize = 100_000;

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug)]
pub enum HierarchyError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("edge key decode: {0}")]
    KeyDecode(#[from] crate::tables::edge::EdgeKeyError),

    #[error("relation type {0:?} not found")]
    NotFound(RelationTypeId),

    #[error(
        "relation type {qname:?} cannot be declared a hierarchy at tier {tier:?}: \
         a hierarchy edge decides contradiction for the whole namespace and \
         requires ASSERTED or CURATED"
    )]
    TierTooLow { qname: String, tier: TrustTier },

    #[error(
        "relation type {qname:?} cannot be declared a hierarchy: its existing edges \
         already contain a cycle through entity {entity:?}"
    )]
    AlreadyCyclic { qname: String, entity: EntityId },

    #[error(
        "hierarchy edge {from:?} -> {to:?} would close a cycle: {to:?} already \
         reaches {from:?} over declared hierarchy edges"
    )]
    WouldCloseCycle { from: EntityId, to: EntityId },

    #[error("hierarchy search exceeded {0} visited entities without settling")]
    SearchTooLarge(usize),
}

// ---------------------------------------------------------------------------
// Declaring a hierarchy.
// ---------------------------------------------------------------------------

/// Declare `id` a refinement hierarchy at `tier`, or clear the flag with
/// `None`.
///
/// Refuses a tier below `ASSERTED`, and refuses to flag a type whose existing
/// edges — unioned with every type already flagged — contain a cycle. The
/// second check is the one a review found missing: a type flagged only at
/// declaration time can have its edges built first and its cycle admitted
/// afterwards, because the per-edge check never ran.
///
/// Clearing the flag needs no check: removing edges from the hierarchy cannot
/// create a cycle in it.
///
/// Called from schema-apply after the relation type is interned, so a
/// re-declaration that drops `hierarchy:` clears the flag.
///
/// # Errors
/// [`HierarchyError::NotFound`] when the type has no registry row,
/// [`HierarchyError::TierTooLow`] below `ASSERTED`,
/// [`HierarchyError::AlreadyCyclic`] when the resulting edge set has a cycle.
pub fn relation_type_set_hierarchy(
    wtxn: &WriteTransaction,
    id: RelationTypeId,
    tier: Option<TrustTier>,
) -> Result<(), HierarchyError> {
    let row: RelationTypeDefinition = {
        let t = wtxn.open_table(RELATION_TYPES_TABLE)?;
        let found = t.get(&id.raw())?.map(|g| g.value());
        found.ok_or(HierarchyError::NotFound(id))?
    };

    if let Some(t) = tier {
        if t < TrustTier::Asserted {
            return Err(HierarchyError::TierTooLow {
                qname: format!("{}:{}", row.namespace, row.name),
                tier: t,
            });
        }
    }

    let encoded = encode_hierarchy_tier(tier);
    if row.hierarchy_tier == encoded {
        return Ok(());
    }

    // Setting the flag admits this type's whole existing edge set into the
    // hierarchy at once, so the acyclicity rule is checked over the set that
    // results, not over one proposed edge.
    if tier.is_some() {
        let mut types = hierarchy_relation_type_ids_wtxn(wtxn)?;
        if !types.contains(&id) {
            types.push(id);
        }
        if let Some(entity) = find_cycle_entity(wtxn, &types)? {
            return Err(HierarchyError::AlreadyCyclic {
                qname: format!("{}:{}", row.namespace, row.name),
                entity,
            });
        }
    }

    let mut updated = row;
    updated.hierarchy_tier = encoded;
    let mut t = wtxn.open_table(RELATION_TYPES_TABLE)?;
    t.insert(&id.raw(), &updated)?;
    Ok(())
}

/// Every relation type currently flagged a hierarchy, write txn.
///
/// # Errors
/// Propagates a registry read failure.
pub fn hierarchy_relation_type_ids_wtxn(
    wtxn: &WriteTransaction,
) -> Result<Vec<RelationTypeId>, HierarchyError> {
    let t = crate::schema::source::open(wtxn, RELATION_TYPES_TABLE)?;
    let mut out = Vec::new();
    for entry in t.iter()? {
        let (k, v) = entry?;
        if v.value().is_hierarchy() {
            out.push(RelationTypeId::from(k.value()));
        }
    }
    Ok(out)
}

/// Read-transaction counterpart to [`hierarchy_relation_type_ids_wtxn`].
///
/// # Errors
/// Propagates a registry read failure.
pub fn hierarchy_relation_type_ids(
    rtxn: &ReadTransaction,
) -> Result<Vec<RelationTypeId>, HierarchyError> {
    let t = crate::schema::source::open_read(&rtxn, RELATION_TYPES_TABLE)?;
    let mut out = Vec::new();
    for entry in t.iter()? {
        let (k, v) = entry?;
        if v.value().is_hierarchy() {
            out.push(RelationTypeId::from(k.value()));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Admitting an edge.
// ---------------------------------------------------------------------------

/// Whether adding `from → to` on `relation_type` would close a cycle in the
/// declared hierarchy.
///
/// `false` for a relation type that is not flagged a hierarchy: an ordinary
/// edge is free to be part of any cycle it likes, because nothing resolves
/// truth from it.
///
/// A self-edge is a cycle of length one. Otherwise the test asks whether `to`
/// already reaches `from` over hierarchy edges, with no depth bound — a cycle
/// longer than [`HIERARCHY_DEPTH_CAP`] is still a cycle, and a bounded probe
/// would admit each of its edges in turn.
///
/// # Errors
/// Propagates a storage failure, or [`HierarchyError::SearchTooLarge`] when
/// the walk exceeds its visited bound without settling.
pub fn hierarchy_edge_closes_cycle(
    wtxn: &WriteTransaction,
    scope: RowScope,
    relation_type: RelationTypeId,
    from: EntityId,
    to: EntityId,
) -> Result<bool, HierarchyError> {
    let types = hierarchy_relation_type_ids_wtxn(wtxn)?;
    if !types.contains(&relation_type) {
        return Ok(false);
    }
    if from == to {
        return Ok(true);
    }
    let edges = wtxn.open_table(EDGES_TABLE)?;
    let sidecar = wtxn.open_table(RELATION_METADATA_TABLE)?;
    reaches(&edges, &sidecar, &types, scope, to, from, None)
}

// ---------------------------------------------------------------------------
// The refinement walk.
// ---------------------------------------------------------------------------

/// The declared hierarchy of one scope, as the resolution ladder reads it.
///
/// Implements [`Refinement`]: `refines(finer, coarser)` climbs from `finer`
/// over hierarchy-flagged edges looking for `coarser`, at most
/// [`HIERARCHY_DEPTH_CAP`] edges.
///
/// **Only entity objects participate, and no other kind of object refines
/// anything at all.** §6a offers literals interval containment and nothing
/// else, and then withholds it: a statement's object carries a point — text,
/// integer, float, bool, an instant, or opaque bytes — and never an interval,
/// so there is nothing for a point to be inside. Every non-entity pair
/// therefore answers "no refinement" and falls to world time or to a contest.
/// The claim's validity window is not a substitute: that window is §7's
/// world-time axis, which rung 3 reads, and two claims about *when* something
/// was true are not two claims whose *objects* stand in a refinement
/// relation.
///
/// Holds its tables open, so one instance serves a whole resolution without
/// reopening them per pair.
pub struct DeclaredHierarchy {
    edges: redb::ReadOnlyTable<&'static [u8], EdgeData>,
    sidecar: redb::ReadOnlyTable<[u8; 16], RelationMetadata>,
    types: Vec<RelationTypeId>,
    scope: RowScope,
}

impl DeclaredHierarchy {
    /// Open the declared hierarchy for `scope`.
    ///
    /// # Errors
    /// Propagates a registry or edge-table read failure.
    pub fn open(rtxn: &ReadTransaction, scope: RowScope) -> Result<Self, HierarchyError> {
        Ok(Self {
            types: hierarchy_relation_type_ids(rtxn)?,
            edges: rtxn.open_table(EDGES_TABLE)?,
            sidecar: rtxn.open_table(RELATION_METADATA_TABLE)?,
            scope,
        })
    }

    /// Whether this scope declares any hierarchy at all. With none, nothing
    /// refines anything and the ladder falls through to world time.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.types.is_empty()
    }

    /// `refines`, on entity ids rather than statement objects.
    ///
    /// # Errors
    /// Propagates a storage failure, or [`HierarchyError::SearchTooLarge`].
    pub fn entity_refines(
        &self,
        finer: EntityId,
        coarser: EntityId,
    ) -> Result<bool, HierarchyError> {
        if self.types.is_empty() || finer == coarser {
            return Ok(false);
        }
        reaches(
            &self.edges,
            &self.sidecar,
            &self.types,
            self.scope,
            finer,
            coarser,
            Some(HIERARCHY_DEPTH_CAP),
        )
    }
}

impl Refinement for DeclaredHierarchy {
    /// A storage failure or an over-large walk answers "does not refine".
    /// Refinement is a rung that fails toward conflict: a pair it cannot
    /// decide passes to world time and, failing that, contests — which is the
    /// same outcome an undeclared hierarchy produces, and never a silent
    /// merge.
    fn refines(&self, finer: &StatementObject, coarser: &StatementObject) -> bool {
        let (StatementObject::Entity(f), StatementObject::Entity(c)) = (finer, coarser) else {
            return false;
        };
        match self.entity_refines(*f, *c) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    target: "brain_metadata::hierarchy",
                    error = %e,
                    "refinement walk failed; treating the pair as unrelated",
                );
                false
            }
        }
    }
}

/// The declared hierarchy as seen from inside a write transaction.
///
/// The statement write path resolves a cell inside the transaction that is
/// writing the claim, so it cannot read the hierarchy from a separate snapshot
/// taken before the write: a `SCHEMA_UPLOAD` and a statement in one
/// transaction would then disagree about what refines what.
///
/// Unlike [`DeclaredHierarchy`] this opens its tables per walk rather than
/// holding them, because redb refuses a second live handle to a table already
/// open on the same write transaction, and a resolution has other tables open
/// around it. A scope that declares no hierarchy opens nothing: the only cost
/// is the one registry scan [`Self::open`] does.
pub struct DeclaredHierarchyW<'t> {
    wtxn: &'t WriteTransaction,
    types: Vec<RelationTypeId>,
    scope: RowScope,
}

impl<'t> DeclaredHierarchyW<'t> {
    /// Open the declared hierarchy for `scope` on `wtxn`.
    ///
    /// # Errors
    /// Propagates a registry read failure.
    pub fn open(wtxn: &'t WriteTransaction, scope: RowScope) -> Result<Self, HierarchyError> {
        Ok(Self {
            types: hierarchy_relation_type_ids_wtxn(wtxn)?,
            wtxn,
            scope,
        })
    }

    /// Whether this scope declares any hierarchy at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.types.is_empty()
    }

    /// `refines`, on entity ids rather than statement objects.
    ///
    /// # Errors
    /// Propagates a storage failure, or [`HierarchyError::SearchTooLarge`].
    pub fn entity_refines(
        &self,
        finer: EntityId,
        coarser: EntityId,
    ) -> Result<bool, HierarchyError> {
        if self.types.is_empty() || finer == coarser {
            return Ok(false);
        }
        let edges = self.wtxn.open_table(EDGES_TABLE)?;
        let sidecar = self.wtxn.open_table(RELATION_METADATA_TABLE)?;
        reaches(
            &edges,
            &sidecar,
            &self.types,
            self.scope,
            finer,
            coarser,
            Some(HIERARCHY_DEPTH_CAP),
        )
    }
}

impl Refinement for DeclaredHierarchyW<'_> {
    /// Same failure posture as [`DeclaredHierarchy`]: a pair the walk cannot
    /// decide is reported as unrelated and reaches a later rung.
    fn refines(&self, finer: &StatementObject, coarser: &StatementObject) -> bool {
        let (StatementObject::Entity(f), StatementObject::Entity(c)) = (finer, coarser) else {
            return false;
        };
        match self.entity_refines(*f, *c) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    target: "brain_metadata::hierarchy",
                    error = %e,
                    "refinement walk failed; treating the pair as unrelated",
                );
                false
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The walk itself.
// ---------------------------------------------------------------------------

/// Hierarchy-edge successors of `node`: the coarser end of every current,
/// in-scope edge of a flagged type anchored at `node`.
fn coarser_than<E, S>(
    edges: &E,
    sidecar: &S,
    types: &[RelationTypeId],
    scope: RowScope,
    node: EntityId,
) -> Result<Vec<EntityId>, HierarchyError>
where
    E: ReadableTable<&'static [u8], EdgeData>,
    S: ReadableTable<[u8; 16], RelationMetadata>,
{
    let anchor = NodeRef::Entity(node);
    let mut out = Vec::new();
    for rt in types {
        let kind = EdgeKindRef::Typed(*rt);
        let mut lo = anchor.to_bytes().to_vec();
        kind.encode_into(&mut lo);
        let mut hi = lo.clone();
        hi.extend_from_slice(&[0xFF; NodeRef::BYTES + 16]);
        for entry in edges.range::<&[u8]>(lo.as_slice()..=hi.as_slice())? {
            let (k, _) = entry?;
            let key = EdgeKey::decode(k.value())?;
            if key.from != anchor || key.kind != kind {
                continue;
            }
            let NodeRef::Entity(other) = key.to else {
                continue;
            };
            // The edge tables are shared across tenants and carry no scope, so
            // the relation sidecar is the wall — and the authority on whether
            // the edge is still current.
            let Some(meta) = sidecar.get(key.disambiguator)?.map(|g| g.value()) else {
                continue;
            };
            if meta.namespace_id != scope.namespace_id
                || meta.space_id_bytes != scope.space_id_bytes
            {
                continue;
            }
            if !meta.is_current() || meta.is_tombstoned() {
                continue;
            }
            if !out.contains(&other) {
                out.push(other);
            }
        }
    }
    Ok(out)
}

/// Whether `target` is reachable from `start` over hierarchy edges.
///
/// `max_depth = None` is an unbounded reachability test, which is what the
/// acyclicity rule requires. `Some(cap)` bounds the refinement walk's latency,
/// and a true refinement deeper than the cap is reported as unrelated — §15's
/// "too shallow: a true refinement is reported as a contradiction".
fn reaches<E, S>(
    edges: &E,
    sidecar: &S,
    types: &[RelationTypeId],
    scope: RowScope,
    start: EntityId,
    target: EntityId,
    max_depth: Option<u8>,
) -> Result<bool, HierarchyError>
where
    E: ReadableTable<&'static [u8], EdgeData>,
    S: ReadableTable<[u8; 16], RelationMetadata>,
{
    if start == target {
        return Ok(true);
    }
    let mut seen: HashSet<EntityId> = HashSet::from([start]);
    let mut frontier: VecDeque<(EntityId, u8)> = VecDeque::from([(start, 0u8)]);
    while let Some((node, depth)) = frontier.pop_front() {
        if max_depth.is_some_and(|cap| depth >= cap) {
            continue;
        }
        for next in coarser_than(edges, sidecar, types, scope, node)? {
            if next == target {
                return Ok(true);
            }
            if seen.insert(next) {
                if seen.len() > MAX_VISITED {
                    return Err(HierarchyError::SearchTooLarge(MAX_VISITED));
                }
                frontier.push_back((next, depth + 1));
            }
        }
    }
    Ok(false)
}

/// An entity on a cycle in the union of `types`' current edges, or `None` when
/// that edge set is acyclic.
///
/// Scans the relation sidecar once and builds the adjacency per
/// `(namespace, space)` — the edge set of one scope is the hierarchy of that
/// scope, and two scopes cannot share an entity id. Paid at schema-apply time,
/// which is where admitting a whole existing edge set into the hierarchy
/// happens.
fn find_cycle_entity(
    wtxn: &WriteTransaction,
    types: &[RelationTypeId],
) -> Result<Option<EntityId>, HierarchyError> {
    use std::collections::HashMap;

    if types.is_empty() {
        return Ok(None);
    }
    let wanted: HashSet<u32> = types.iter().map(|t| t.raw()).collect();
    // Keyed on the owning scope so one tenant's edges never join another's.
    let mut graphs: HashMap<(u32, [u8; 16]), HashMap<EntityId, Vec<EntityId>>> = HashMap::new();
    {
        let sidecar = wtxn.open_table(RELATION_METADATA_TABLE)?;
        for entry in sidecar.iter()? {
            let (_, v) = entry?;
            let meta: RelationMetadata = v.value();
            if !wanted.contains(&meta.relation_type_id) {
                continue;
            }
            if !meta.is_current() || meta.is_tombstoned() {
                continue;
            }
            let (Ok(NodeRef::Entity(from)), Ok(NodeRef::Entity(to))) =
                (meta.source_node(), meta.target_node())
            else {
                continue;
            };
            graphs
                .entry((meta.namespace_id, meta.space_id_bytes))
                .or_default()
                .entry(from)
                .or_default()
                .push(to);
        }
    }
    for graph in graphs.values() {
        if let Some(e) = first_cycle(graph) {
            return Ok(Some(e));
        }
    }
    Ok(None)
}

/// Iterative three-colour DFS. Returns an entity that sits on a cycle.
///
/// Iterative rather than recursive because the depth is the declared
/// hierarchy's, which a tenant chooses — a recursive walk would make a deep
/// declaration a stack overflow.
fn first_cycle(graph: &std::collections::HashMap<EntityId, Vec<EntityId>>) -> Option<EntityId> {
    let mut done: HashSet<EntityId> = HashSet::new();
    let mut on_stack: HashSet<EntityId> = HashSet::new();
    for root in graph.keys() {
        if done.contains(root) {
            continue;
        }
        // (node, next-child-index); the index is what makes the walk iterative
        // without losing the "leaving this node" moment that clears on_stack.
        let mut stack: Vec<(EntityId, usize)> = vec![(*root, 0)];
        on_stack.insert(*root);
        while let Some((node, idx)) = stack.pop() {
            let children = graph.get(&node).map(Vec::as_slice).unwrap_or(&[]);
            if idx < children.len() {
                let child = children[idx];
                stack.push((node, idx + 1));
                if on_stack.contains(&child) {
                    return Some(child);
                }
                if !done.contains(&child) {
                    on_stack.insert(child);
                    stack.push((child, 0));
                }
            } else {
                on_stack.remove(&node);
                done.insert(node);
            }
        }
    }
    None
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn e(n: u8) -> EntityId {
        EntityId::from_bytes([n; 16])
    }

    fn graph(edges: &[(u8, u8)]) -> HashMap<EntityId, Vec<EntityId>> {
        let mut g: HashMap<EntityId, Vec<EntityId>> = HashMap::new();
        for (f, t) in edges {
            g.entry(e(*f)).or_default().push(e(*t));
        }
        g
    }

    /// A chain is acyclic however long it is.
    #[test]
    fn a_chain_has_no_cycle() {
        let g = graph(&[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)]);
        assert_eq!(first_cycle(&g), None);
    }

    /// A diamond is acyclic: two paths to one ancestor is a legitimate
    /// hierarchy, not a cycle, so the walk must not mistake a re-visit for
    /// one.
    #[test]
    fn a_diamond_is_not_a_cycle() {
        let g = graph(&[(1, 2), (1, 3), (2, 4), (3, 4)]);
        assert_eq!(first_cycle(&g), None);
    }

    /// A cycle longer than the refinement depth cap is still found: the search
    /// is unbounded reachability, so no cycle length escapes it.
    #[test]
    fn a_cycle_longer_than_the_depth_cap_is_found() {
        let len = HIERARCHY_DEPTH_CAP + 4;
        let mut edges: Vec<(u8, u8)> = (1..len).map(|i| (i, i + 1)).collect();
        edges.push((len, 1));
        assert!(
            first_cycle(&graph(&edges)).is_some(),
            "a {len}-node cycle must be detected past a cap of {HIERARCHY_DEPTH_CAP}"
        );
    }

    /// A self-edge is a cycle of length one.
    #[test]
    fn a_self_edge_is_a_cycle() {
        assert_eq!(first_cycle(&graph(&[(1, 1)])), Some(e(1)));
    }

    /// A cycle in a component the scan reaches second is still found: the
    /// outer loop restarts from every unfinished root.
    #[test]
    fn a_cycle_in_a_later_component_is_found() {
        let g = graph(&[(1, 2), (2, 3), (10, 11), (11, 10)]);
        assert!(first_cycle(&g).is_some());
    }
}
