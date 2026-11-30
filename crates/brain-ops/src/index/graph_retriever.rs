//! Production `GraphRetriever` impl.
//!
//! The trait + value types live in `brain-index::graph_retriever`; the
//! impl that reads redb tables lives here so `brain-index` stays free
//! of the `brain-metadata` → `brain-storage` → `glommio` Linux-only
//! transitive dep.
//!
//! ## Which store a walk reads
//!
//! A namespace's entities, relations, statements and memories live in that
//! namespace's own database. A walk therefore opens the store its config's
//! `caller_namespace` names, and a config naming none is refused — an
//! `EntityId` is a bare UUIDv7 and a `GraphQuery::Path`'s endpoints carry no
//! namespace, so there is nothing in a query to recover a namespace from, and
//! scanning the shard's stores for an id that matches would be a cross-tenant
//! read with a by-id disguise.
//!
//! Resolving the store is not the tenant wall, only its outer half. Every row
//! the walk touches is re-checked against the caller's `(namespace, space)`
//! below, because the edge table is not scope-keyed and a row of another
//! namespace can sit in the same file.
//!
//! ## One walk for every anchor
//!
//! Every edge — substrate `Builtin`, `Mentions`, and typed
//! `Typed(rel_id)` — lives in the same physical pair of tables
//! (`EDGES_TABLE` / `EDGES_REVERSE_TABLE`, keyed by
//! `(NodeRef, EdgeKindRef, NodeRef, disambiguator)`). The retriever
//! does not dispatch on anchor kind: it BFSes over `NodeRef` and emits
//! whatever neighbours and relations the edges produce.
//!
//! ## Per-edge emission
//!
//! - `EdgeKindRef::Builtin(_)` — neighbour emitted (Memory or Entity
//!   per the neighbour's `NodeRef` variant). No relation id exists,
//!   so no `RankedItemId::Relation` is produced.
//! - `EdgeKindRef::Mentions` — same shape as Builtin. The extractor
//!   writes these memory→entity edges, so the walk reaches an entity
//!   from the memory that mentioned it.
//! - `EdgeKindRef::Typed(rt)` — neighbour emitted **and** the
//!   `RelationId` (recovered from the edge-key disambiguator) emitted
//!   as a separate `RankedItemId::Relation` hit. Superseded
//!   (non-current) relations are dropped via the sidecar lookup so
//!   the walk reflects the live graph.
//! - A `SimilarTo` edge the similarity worker derived from the vector
//!   index — no neighbour emitted and no traversal past it. The edge
//!   restates the semantic retriever's own index, so counting it would
//!   give one signal two votes in fusion. The same kind written by a
//!   client is independent evidence and is walked normally.
//!
//! ## Session narrowing
//!
//! `GraphRetrieverConfig.session_ids` narrows the walk to named sessions
//! inside the caller's `(namespace, space)` scope. A memory, a typed
//! relation and a statement each name the session they were written in, so
//! each is tested against the narrowing and an out-of-session one is neither
//! emitted nor crossed. An entity names no session — the same person appears
//! in many conversations — so an entity is admitted by whichever admitted
//! memory mentions it or admitted relation links it. An empty narrowing
//! admits every session; the anchor is admitted whatever its session and is
//! never emitted.
//!
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use brain_core::SubjectRef;
use brain_core::{
    EdgeKind, EdgeKindRef, EntityId, MemoryId, NodeRef, RelationId, RelationTypeId, StatementId,
};
use brain_index::{
    proximity_score, validate_graph_depth, Direction, GraphError, GraphQuery, GraphRetriever,
    GraphRetrieverConfig, GraphScope, RankedItem, RankedItemId,
};
use brain_metadata::statement::{statement_list, StatementListFilter, StatementOpError};
use brain_metadata::tables::edge::{
    derived_by, walk_incoming, walk_outgoing, EdgeData, EdgeOpError, EdgeRow,
};
use brain_metadata::tables::entity::ENTITIES_TABLE;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::relation::RELATION_METADATA_TABLE;
use brain_metadata::tables::statement::STATEMENTS_TABLE;
use brain_planner::executor::context::{NamespaceStores, SharedMetadataDb};
use redb::ReadTransaction;

/// Production `GraphRetriever` impl. Cheap to clone — one resolver handle;
/// redb MVCC handles read concurrency.
///
/// It holds the namespace store *resolver*, not a store. A tenant's
/// entities, relations, statements and memories live in that tenant's own
/// database, so the walk opens the store the query's scope names and nothing
/// else. The resolver has no `read_txn`, which is what makes "open a
/// transaction before knowing whose rows it will read" unwritable here.
#[derive(Clone)]
pub struct BrainGraphRetriever {
    stores: NamespaceStores,
}

impl BrainGraphRetriever {
    #[must_use]
    pub fn new(stores: NamespaceStores) -> Self {
        Self { stores }
    }

    /// The store of the space holding a namespace-wide walk's anchor, among
    /// the caller's namespace's spaces; the caller's own space when no space
    /// holds it, so an absent anchor reads as absent there.
    fn anchor_store(
        &self,
        scope: GraphScope,
        query: &GraphQuery,
    ) -> Result<SharedMetadataDb, GraphError> {
        let anchor = match query {
            GraphQuery::Star { anchor, .. } | GraphQuery::Subgraph { anchor, .. } => *anchor,
            GraphQuery::Path { from, .. } => brain_index::GraphAnchor::Entity(*from),
        };
        if let brain_index::GraphAnchor::Memory(id) = anchor {
            return self.stores.memory_store(id).map_err(|e| {
                GraphError::IndexUnavailable(format!("anchor's space store unopenable: {e}"))
            });
        }
        let brain_index::GraphAnchor::Entity(entity) = anchor else {
            return self.store(scope);
        };
        let namespace = brain_core::NamespaceId::from(scope.namespace());
        let spaces = self.stores.namespace_spaces(namespace).map_err(|e| {
            GraphError::IndexUnavailable(format!("namespace spaces unopenable: {e}"))
        })?;
        for (_, store) in spaces {
            let holds = store
                .read_txn()
                .ok()
                .and_then(|rtxn| {
                    rtxn.open_table(brain_metadata::tables::entity::ENTITIES_TABLE)
                        .ok()
                })
                .and_then(|t| t.get(&entity.to_bytes()).ok().flatten().map(|_| ()))
                .is_some();
            if holds {
                return Ok(store);
            }
        }
        self.store(scope)
    }

    /// The database holding `scope`'s rows: its space's own store.
    ///
    /// Resolution is fallible and never falls back: a namespace whose store
    /// will not open is reported, never replaced by another namespace's
    /// store.
    fn store(&self, scope: GraphScope) -> Result<SharedMetadataDb, GraphError> {
        let namespace = brain_core::NamespaceId::from(scope.namespace());
        self.stores
            .space(namespace, scope.space_bytes())
            .map_err(|e| {
                GraphError::IndexUnavailable(format!(
                    "namespace store {} unopenable: {e}",
                    scope.namespace()
                ))
            })
    }
}

impl GraphRetriever for BrainGraphRetriever {
    fn retrieve(
        &self,
        query: &GraphQuery,
        config: &GraphRetrieverConfig,
    ) -> Result<Vec<RankedItem>, GraphError> {
        // The caller's scope, before anything is opened. It decides both
        // which store the walk reads and which rows inside it the walk may
        // emit; a query that names no caller is refused here rather than
        // served out of a store nobody asked for.
        let scope = config.scope()?;
        validate_graph_depth(query, config)?;

        // A walk reads the store of the space its anchor lives in: an edge or
        // a relation never leaves its space's store. Space-scoped, that is the
        // caller's space; namespace-wide, the anchor may sit in a sibling.
        let store = if config.namespace_wide {
            self.anchor_store(scope, query)?
        } else {
            self.store(scope)?
        };
        let row_scope =
            brain_metadata::RowScope::from_bytes(scope.namespace(), scope.space_bytes());
        let rtxn = store
            .read_txn()
            .map_err(|e| GraphError::IndexUnavailable(format!("read_txn: {e}")))?;

        // One always-on graph algorithm: the proximity-decay BFS walk below
        // (no flag, no PPR alternative). Its structural output is
        // cue-conditioned by the recall layer — each candidate is scaled by
        // its cosine to the query — so the entity-graph lane is always lit
        // without the subject-dump flood, while the walk keeps the
        // direction / relation-type-filter / closed-neighbourhood semantics
        // typed-graph QUERY relies on.
        match query {
            GraphQuery::Star {
                anchor,
                depth,
                direction,
                relation_types,
                include_statements,
            } => walk(
                &rtxn,
                row_scope,
                NodeRef::from(*anchor),
                *depth,
                *direction,
                relation_types.as_deref(),
                *include_statements,
                config,
            ),
            GraphQuery::Path {
                from,
                to,
                max_depth,
            } => run_path(&rtxn, row_scope, *from, *to, *max_depth, config),
            GraphQuery::Subgraph { anchor, depth } => walk(
                &rtxn,
                row_scope,
                NodeRef::from(*anchor),
                *depth,
                Direction::Both,
                None,
                // Subgraph traditionally pulls evidence statements
                // for entity anchors; for memory anchors there are
                // no statement subjects to pivot from so the flag
                // is harmless.
                true,
                config,
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Unified BFS.
// ---------------------------------------------------------------------------

/// Global cap on nodes popped/expanded by a single walk. Past this the
/// walk stops expanding and ranks what it has already gathered (no error)
/// — a dense intra-tenant subgraph can never pin the shard in an unbounded
/// BFS. Mirrors `brain_metadata::relation::traversal::MAX_TOTAL_VISITED`.
const MAX_TOTAL_VISITED: usize = 100_000;

/// Per-node cap on edges *scanned* (examined, not merely accepted) while
/// expanding one node. A hub with millions of superseded / foreign /
/// temporal edges — none of which increment the branching count — cannot
/// force a full-degree scan: expansion of that node halts once this many
/// edges have been examined. Set well above `max_branching` so a normal
/// node (hundreds of edges) is never truncated by it.
const MAX_SCAN_PER_NODE: usize = 10_000;

/// Per-hit accumulator carrying enough information to rank and
/// dedupe. We push raw entries and sort once at the end — sorting
/// per-frontier wastes work because later hops can only score lower
/// at equal weights.
#[derive(Clone, Copy, Debug)]
struct EmittedNode {
    id: RankedItemId,
    score: f32,
}

#[allow(clippy::too_many_arguments)]
fn walk(
    rtxn: &ReadTransaction,
    scope: brain_metadata::RowScope,
    anchor: NodeRef,
    depth: u8,
    direction: Direction,
    relation_type_filter: Option<&[RelationTypeId]>,
    include_statements: bool,
    config: &GraphRetrieverConfig,
) -> Result<Vec<RankedItem>, GraphError> {
    // `scope` is the caller's own, resolved once at the read boundary. It
    // picked the store this transaction is over, and every scoped read below
    // (anchor guard, node emission, statement pivot, sidecar currency check)
    // re-checks each row against it — so a foreign row that reached this
    // store by any route is still neither surfaced nor confirmed to exist.
    let mode = scope_mode(config);

    // Anchor existence guard. Picks the matching `*AnchorNotFound`
    // variant so the router can tell entity vs memory misses apart. A
    // foreign-tenant anchor is reported identically to an absent one — no
    // cross-tenant existence oracle.
    check_anchor_exists(rtxn, scope, mode, anchor)?;

    // Bounded latency + memory: the walk stops expanding once the wall
    // clock or the total-visited budget is spent and ranks what it has.
    let start = Instant::now();
    let timeout = Duration::from_millis(u64::from(config.timeout_ms));

    let mut visited: HashSet<NodeRef> = HashSet::new();
    // `(node, hop, edge_weight_into_node)`. Anchor enters with
    // weight 1.0 (unused — it's never emitted).
    let mut frontier: VecDeque<(NodeRef, u8, f32)> = VecDeque::new();
    frontier.push_back((anchor, 0, 1.0));

    let mut emitted: Vec<EmittedNode> = Vec::new();
    let mut emitted_relations: HashSet<RelationId> = HashSet::new();
    let mut emitted_statements: HashSet<StatementId> = HashSet::new();
    let max_branching = config.max_branching as usize;

    while let Some((node, d, weight_in)) = frontier.pop_front() {
        // Termination guards, checked before any work on this node: a
        // dense subgraph cannot outlast the time budget, and total node
        // expansion is capped. Both return the partial result rather than
        // erroring so a legitimate large intra-tenant walk still yields
        // its top hits.
        if visited.len() >= MAX_TOTAL_VISITED {
            break;
        }
        if config.timeout_ms > 0 && start.elapsed() >= timeout {
            break;
        }

        if !visited.insert(node) {
            continue;
        }

        // Tenant wall and session narrowing: a neighbour pushed from the
        // unified edge table (which is not scope-keyed) may belong to another
        // tenant, and a memory neighbour may belong to another session. Skip
        // such a node entirely — no emit, no statement pivot, no expansion —
        // so neither a foreign tenant's rows nor another conversation's
        // memories enter the result, and the walk descends into neither. The
        // anchor (d == 0) is the caller's own declared starting point: scope
        // is checked by `check_anchor_exists`, and it is never emitted.
        if d > 0 && !node_admitted(rtxn, scope, mode, config, node)? {
            continue;
        }

        if d > 0 {
            // Anchor itself is omitted from the result set. Score
            // folds the incoming edge weight in so heavier edges at
            // equal depth outrank lighter ones — preserves the
            // substrate retriever's pre-Wave-3a contract while
            // collapsing the entity-side score (weight = 1.0 for
            // typed relations) to plain `proximity_score(d)`.
            emitted.push(EmittedNode {
                id: node_to_id(node),
                score: proximity_score(d) * weight_in,
            });
        }

        // Statement pivot — only meaningful for entity nodes.
        if include_statements {
            if let NodeRef::Entity(e) = node {
                push_statements(
                    rtxn,
                    scope,
                    config,
                    e,
                    d,
                    max_branching,
                    &mut emitted,
                    &mut emitted_statements,
                )?;
            }
        }

        if d >= depth {
            continue;
        }

        let neighbours = collect_neighbours(rtxn, node, direction)?;

        // Per-hop branching cap. Stable ordering by `(kind bytes, to
        // bytes, disambiguator)` is what `collect_neighbours` returns
        // already, so the truncation is reproducible across runs.
        let mut count = 0usize;
        for (scanned, (kind, neighbour, disamb, data)) in neighbours.into_iter().enumerate() {
            // Per-node scan bound (DoS): count *every* edge examined —
            // including the temporal / filtered / superseded / foreign
            // ones skipped below — so a high-degree hub cannot force an
            // unbounded per-node scan even when none of its edges are
            // candidate-producing.
            if scanned >= MAX_SCAN_PER_NODE {
                break;
            }
            // Temporal edges record session order, not relevance — they
            // are a filter signal, never candidate-producing. Skip them
            // (without consuming the per-hop branching budget) so the
            // graph lane can't propagate the query-independent
            // FollowedBy session chain into retrieval.
            if matches!(kind, EdgeKindRef::Builtin(EdgeKind::FollowedBy)) {
                continue;
            }
            // An edge the similarity worker derived from the vector index is
            // the semantic lane restating itself, never independent
            // corroboration — the walk neither emits the neighbour it reaches
            // nor traverses past it. Skipped without consuming the per-hop
            // branching budget, so a near-duplicate hub cannot shed the
            // memory's extraction-derived and client-supplied edges.
            if is_semantic_projection(kind, &data) {
                continue;
            }
            if count >= max_branching {
                tracing::warn!(
                    target: "brain_ops::graph_retriever",
                    anchor = ?node,
                    cap = config.max_branching,
                    "graph walk branching truncated at per-hop cap",
                );
                break;
            }

            if !kind_matches_filter(kind, relation_type_filter) {
                continue;
            }

            // Typed edges go through the sidecar, which drops a superseded,
            // foreign-tenant or out-of-session relation and supplies the
            // relation id as a separate hit.
            if let EdgeKindRef::Typed(_) = kind {
                let rel_id = RelationId::from(disamb);
                if !typed_edge_admitted(rtxn, scope, mode, config, rel_id)? {
                    continue;
                }
                if emitted_relations.insert(rel_id) {
                    // Relations sit at the same hop as the edge that
                    // introduced them — `d` (the parent's hop), not
                    // `d + 1`. Matches the pre-Wave-3a behaviour.
                    emitted.push(EmittedNode {
                        id: RankedItemId::Relation(rel_id),
                        score: proximity_score(d),
                    });
                }
            }

            count += 1;
            if !visited.contains(&neighbour) {
                frontier.push_back((neighbour, d + 1, data.weight));
            }
        }
    }

    Ok(rank_emitted(emitted, config.top_k))
}
fn collect_neighbours(
    rtxn: &ReadTransaction,
    node: NodeRef,
    direction: Direction,
) -> Result<Vec<EdgeRow>, GraphError> {
    let outgoing =
        || -> Result<_, GraphError> { walk_outgoing(rtxn, node, None).map_err(map_edge_err) };
    let incoming =
        || -> Result<_, GraphError> { walk_incoming(rtxn, node, None).map_err(map_edge_err) };

    let mut out = Vec::new();
    match direction {
        Direction::Outgoing => out.extend(outgoing()?),
        Direction::Incoming => out.extend(incoming()?),
        Direction::Both => {
            out.extend(outgoing()?);
            out.extend(incoming()?);
        }
    }

    // Both-direction walks can yield the same physical edge twice
    // when a symmetric `Builtin` kind has mirrored rows. Dedupe on
    // `(kind, neighbour, disambiguator)` so the per-hop branching
    // cap counts unique edges only.
    out.sort_by(|a, b| {
        a.0.to_bytes()
            .cmp(&b.0.to_bytes())
            .then_with(|| a.1.to_bytes().cmp(&b.1.to_bytes()))
            .then_with(|| a.2.cmp(&b.2))
    });
    out.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1 && a.2 == b.2);
    Ok(out)
}

/// Whether this edge is a projection of the semantic index rather than
/// independent evidence. The similarity worker writes `SimilarTo` from
/// nearest-neighbour search over the same memory vectors the semantic
/// retriever searches, so a neighbour reached over one carries nothing the
/// semantic lane does not already carry; fusion would score a single signal
/// as two corroborating lanes. A `SimilarTo` edge from any other writer — a
/// client `LINK`, an `ENCODE` edge — is an independent assertion, and a
/// `Mentions` edge is extraction evidence whatever byte it carries.
fn is_semantic_projection(kind: EdgeKindRef, data: &EdgeData) -> bool {
    matches!(kind, EdgeKindRef::Builtin(EdgeKind::SimilarTo))
        && data.derived_by == derived_by::SIMILARITY_WORKER
}

fn kind_matches_filter(kind: EdgeKindRef, filter: Option<&[RelationTypeId]>) -> bool {
    match (kind, filter) {
        // `None` means "include every kind", so substrate and typed
        // edges both pass.
        (_, None) => true,
        // A non-empty allow-list restricts to typed edges with the
        // listed relation types. Substrate `Builtin` / `Mentions`
        // edges have no relation type, so they're excluded — the
        // filter is asking specifically about typed relations.
        (EdgeKindRef::Typed(rt), Some(types)) => types.contains(&rt),
        (EdgeKindRef::Builtin(_) | EdgeKindRef::Mentions, Some(_)) => false,
    }
}

/// Whether a typed edge may be followed and its relation emitted: the relation
/// is the current version of its chain, its sidecar is inside the caller's read
/// scope, and the walk's session narrowing admits the session it was asserted
/// in.
///
/// The sidecar is the authority for all three. A relation whose sidecar is out
/// of the caller's read scope is treated as absent, so the unified edge table —
/// which is not scope-keyed — can never leak a foreign tenant's typed relation
/// into the walk; the namespace half is always enforced and the space half
/// relaxes only under namespace-wide reads. A relation asserted in a session
/// outside the narrowing is likewise treated as absent, so a session-scoped
/// walk neither emits it nor crosses it into the entity beyond.
fn typed_edge_admitted(
    rtxn: &ReadTransaction,
    scope: brain_metadata::RowScope,
    mode: brain_metadata::ScopeMode,
    config: &GraphRetrieverConfig,
    rel_id: RelationId,
) -> Result<bool, GraphError> {
    let sidecar = rtxn
        .open_table(RELATION_METADATA_TABLE)
        .map_err(|e| GraphError::IndexUnavailable(format!("sidecar open: {e}")))?;
    let row = sidecar
        .get(&rel_id.to_bytes())
        .map_err(|e| GraphError::IndexUnavailable(format!("sidecar get: {e}")))?;
    Ok(row
        .map(|g| {
            let m = g.value();
            scope.admits(m.namespace_id, &m.space_id_bytes, mode)
                && config.admits_session(m.session_id)
                && m.is_current()
        })
        .unwrap_or(false))
}

fn check_anchor_exists(
    rtxn: &ReadTransaction,
    scope: brain_metadata::RowScope,
    mode: brain_metadata::ScopeMode,
    anchor: NodeRef,
) -> Result<(), GraphError> {
    match anchor {
        NodeRef::Memory(m) => check_memory_anchor(rtxn, scope, mode, m),
        NodeRef::Entity(e) => check_entity_anchor(rtxn, scope, mode, e),
    }
}

fn check_memory_anchor(
    rtxn: &ReadTransaction,
    scope: brain_metadata::RowScope,
    mode: brain_metadata::ScopeMode,
    anchor: MemoryId,
) -> Result<(), GraphError> {
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| GraphError::IndexUnavailable(format!("open memories table: {e}")))?;
    let row = memories
        .get(&anchor.to_be_bytes())
        .map_err(|e| GraphError::IndexUnavailable(format!("memories.get: {e}")))?;
    let Some(row) = row else {
        return Err(GraphError::MemoryAnchorNotFound(anchor));
    };
    let m = row.value();
    // Tenant wall: a foreign-tenant memory anchor is reported identically
    // to an absent one — the client supplies the anchor raw, so an
    // out-of-scope hit must not become a cross-tenant existence oracle.
    if m.is_tombstoned() || !scope.admits(m.namespace_id, &m.space_id_bytes, mode) {
        return Err(GraphError::MemoryAnchorNotFound(anchor));
    }
    Ok(())
}

fn check_entity_anchor(
    rtxn: &ReadTransaction,
    scope: brain_metadata::RowScope,
    mode: brain_metadata::ScopeMode,
    anchor: EntityId,
) -> Result<(), GraphError> {
    let entities = rtxn
        .open_table(ENTITIES_TABLE)
        .map_err(|e| GraphError::IndexUnavailable(format!("open entities table: {e}")))?;
    let row = entities
        .get(&anchor.to_bytes())
        .map_err(|e| GraphError::IndexUnavailable(format!("entities.get: {e}")))?;
    // Tenant wall: the primary entity table is a flat keyspace, and the
    // client supplies the anchor raw. Treat an out-of-scope hit exactly
    // like a miss so the walk never confirms a foreign entity's existence.
    let in_scope = row
        .map(|g| {
            let m = g.value();
            scope.admits(m.namespace_id, &m.space_id_bytes, mode)
        })
        .unwrap_or(false);
    if !in_scope {
        return Err(GraphError::AnchorNotFound(anchor));
    }
    Ok(())
}

/// Whether `node` may be emitted and expanded: its primary row belongs to the
/// caller's tenant, and the walk's session narrowing admits it.
///
/// The unified edge table is not scope-keyed, so a neighbour reached over it
/// may be another tenant's memory or entity; the primary row carries the
/// owning `(namespace, space)` and is the authority. A missing row is out of
/// scope — nothing to emit.
///
/// A memory row names the session it was encoded into, so the narrowing is
/// decided here and an out-of-session memory is neither emitted nor expanded.
/// An entity has no per-session identity — the same person appears across many
/// sessions — so an entity carries no session for the narrowing to test: it is
/// admitted by the memory that mentions it or the relation that links it, each
/// of which the narrowing gates on the way in.
fn node_admitted(
    rtxn: &ReadTransaction,
    scope: brain_metadata::RowScope,
    mode: brain_metadata::ScopeMode,
    config: &GraphRetrieverConfig,
    node: NodeRef,
) -> Result<bool, GraphError> {
    match node {
        NodeRef::Entity(e) => {
            let entities = rtxn.open_table(ENTITIES_TABLE).map_err(|err| {
                GraphError::IndexUnavailable(format!("open entities table: {err}"))
            })?;
            Ok(entities
                .get(&e.to_bytes())
                .map_err(|err| GraphError::IndexUnavailable(format!("entities.get: {err}")))?
                .map(|g| {
                    let m = g.value();
                    scope.admits(m.namespace_id, &m.space_id_bytes, mode)
                })
                .unwrap_or(false))
        }
        NodeRef::Memory(m) => {
            let memories = rtxn.open_table(MEMORIES_TABLE).map_err(|err| {
                GraphError::IndexUnavailable(format!("open memories table: {err}"))
            })?;
            Ok(memories
                .get(&m.to_be_bytes())
                .map_err(|err| GraphError::IndexUnavailable(format!("memories.get: {err}")))?
                .map(|g| {
                    let r = g.value();
                    scope.admits(r.namespace_id, &r.space_id_bytes, mode)
                        && config.admits_session(r.session_id)
                })
                .unwrap_or(false))
        }
    }
}

fn node_to_id(n: NodeRef) -> RankedItemId {
    match n {
        NodeRef::Memory(m) => RankedItemId::Memory(m),
        NodeRef::Entity(e) => RankedItemId::Entity(e),
    }
}

// ---------------------------------------------------------------------------
// Path (entity-only in v1).
// ---------------------------------------------------------------------------

fn run_path(
    rtxn: &ReadTransaction,
    scope: brain_metadata::RowScope,
    from: EntityId,
    to: EntityId,
    max_depth: u8,
    config: &GraphRetrieverConfig,
) -> Result<Vec<RankedItem>, GraphError> {
    let mode = scope_mode(config);

    // Both endpoints are scope-checked: a foreign-tenant endpoint is
    // reported as absent, never confirmed.
    check_entity_anchor(rtxn, scope, mode, from)?;
    check_entity_anchor(rtxn, scope, mode, to)?;

    // Single-source BFS from `from`. Tracks parent for each
    // discovered entity so we can reconstruct the path once `to`
    // is dequeued.
    let mut visited: HashSet<EntityId> = HashSet::new();
    visited.insert(from);
    let mut parents: HashMap<EntityId, (EntityId, RelationId)> = HashMap::new();
    let mut frontier: VecDeque<(EntityId, u8)> = VecDeque::new();
    frontier.push_back((from, 0));

    let mut found = false;
    while let Some((current, hop)) = frontier.pop_front() {
        if current == to {
            found = true;
            break;
        }
        if hop >= max_depth {
            continue;
        }

        let neighbours = collect_neighbours(rtxn, NodeRef::Entity(current), Direction::Both)?;
        let mut count = 0usize;
        let cap = config.max_branching as usize;
        for (kind, neighbour, disamb, _data) in neighbours {
            if count >= cap {
                break;
            }
            // Path is the typed graph; substrate edges
            // never form a relation-chain so they're not eligible.
            let EdgeKindRef::Typed(_) = kind else {
                continue;
            };
            let rel_id = RelationId::from(disamb);
            if !typed_edge_admitted(rtxn, scope, mode, config, rel_id)? {
                continue;
            }
            let NodeRef::Entity(neighbour) = neighbour else {
                continue;
            };
            if visited.insert(neighbour) {
                parents.insert(neighbour, (current, rel_id));
                frontier.push_back((neighbour, hop + 1));
            }
            count += 1;
        }
    }

    let mut entities: Vec<(EntityId, u8)> = Vec::new();
    let mut relations: Vec<(RelationId, u8)> = Vec::new();
    if found {
        // Walk back from `to` via `parents`. Both endpoints emit at
        // hop 0 (score 1.0); intermediates carry the distance from
        // the target node.
        entities.push((from, 0));
        entities.push((to, 0));
        let mut cursor = to;
        let mut depth_from_target: u8 = 1;
        while let Some((parent, rel_id)) = parents.get(&cursor) {
            relations.push((*rel_id, depth_from_target.saturating_sub(1)));
            if *parent != from {
                entities.push((*parent, depth_from_target));
            }
            cursor = *parent;
            depth_from_target = depth_from_target.saturating_add(1);
            if cursor == from {
                break;
            }
        }
    } else {
        // No path; emit both endpoints with the proximity-1 score so
        // the planner can still highlight the disconnected pair.
        entities.push((from, 1));
        entities.push((to, 1));
    }

    let mut items: Vec<EmittedNode> = Vec::with_capacity(entities.len() + relations.len());
    for (id, d) in entities {
        items.push(EmittedNode {
            id: RankedItemId::Entity(id),
            score: proximity_score(d),
        });
    }
    for (id, d) in relations {
        items.push(EmittedNode {
            id: RankedItemId::Relation(id),
            score: proximity_score(d),
        });
    }
    Ok(rank_emitted(items, config.top_k))
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// Derive the read-scope mode from the retriever config. `namespace_wide`
/// is the wire/config bit; here it becomes the [`brain_metadata::ScopeMode`]
/// the centralized `admits` predicate takes. Space-scoped (the default) is
/// the strict `(namespace, space)` wall.
fn scope_mode(config: &GraphRetrieverConfig) -> brain_metadata::ScopeMode {
    if config.namespace_wide {
        brain_metadata::ScopeMode::Namespace
    } else {
        brain_metadata::ScopeMode::Space
    }
}

#[allow(clippy::too_many_arguments)]
fn push_statements(
    rtxn: &ReadTransaction,
    scope: brain_metadata::RowScope,
    config: &GraphRetrieverConfig,
    subject: EntityId,
    hop: u8,
    cap: usize,
    out: &mut Vec<EmittedNode>,
    seen: &mut HashSet<StatementId>,
) -> Result<(), GraphError> {
    let filter = StatementListFilter {
        subject: Some(subject),
        predicate: None,
        kind: None,
        current_only: true,
        min_confidence: None,
        limit: cap,
    };
    // NOTE: the statement pivot stays strictly space-scoped even under a
    // namespace-wide walk. `statement_list` is the shared workhorse of the
    // write path (40+ callers) and its by-subject index is keyed
    // `(ns, space, subject, …)` — space sits *between* namespace and
    // subject, so a namespace-wide subject scan is not a contiguous range
    // and would need per-space enumeration. For v1 that is an accepted
    // completeness gap, never a leak: a sibling-space entity reached over
    // the mixed edge table is emitted (it passes the namespace wall), but
    // its statements are pivoted only within the caller's own space.
    let rows = statement_list(rtxn, scope, &filter).map_err(map_statement_err)?;
    // The session a statement was extracted in lives on its primary row. The
    // by-subject listing is the selective anchor for an entity hop, so the
    // narrowing is a per-row test against that row rather than a re-anchor on
    // the by-session index, and the table is opened only when a narrowing is
    // active.
    let primary = if config.session_ids.is_empty() {
        None
    } else {
        Some(
            rtxn.open_table(STATEMENTS_TABLE)
                .map_err(|e| GraphError::IndexUnavailable(format!("open statements table: {e}")))?,
        )
    };
    for s in rows {
        if !matches!(s.subject, SubjectRef::Entity(_)) {
            continue;
        }
        if let Some(table) = primary.as_ref() {
            let admitted = table
                .get(&s.id.to_bytes())
                .map_err(|e| GraphError::IndexUnavailable(format!("statements.get: {e}")))?
                .map(|g| config.admits_session(g.value().session_id))
                .unwrap_or(false);
            if !admitted {
                continue;
            }
        }
        if !seen.insert(s.id) {
            continue;
        }
        out.push(EmittedNode {
            id: RankedItemId::Statement(s.id),
            score: proximity_score(hop),
        });
    }
    Ok(())
}

fn rank_emitted(mut items: Vec<EmittedNode>, top_k: usize) -> Vec<RankedItem> {
    // Score-descending; ties broken on the same id_sort_key the
    // pre-unification retriever used so RRF stays deterministic
    // across runs.
    items.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| id_sort_key(&a.id).cmp(&id_sort_key(&b.id)))
    });
    items.truncate(top_k);
    items
        .into_iter()
        .enumerate()
        .map(|(i, it)| RankedItem {
            id: it.id,
            rank: (i as u32) + 1,
            score: it.score,
            snippet: None,
        })
        .collect()
}

fn id_sort_key(id: &RankedItemId) -> [u8; 17] {
    let mut key = [0u8; 17];
    match id {
        RankedItemId::Memory(m) => {
            key[0] = 0;
            key[1..].copy_from_slice(&m.raw().to_be_bytes());
        }
        RankedItemId::Statement(s) => {
            key[0] = 1;
            key[1..].copy_from_slice(&s.to_bytes());
        }
        RankedItemId::Entity(e) => {
            key[0] = 2;
            key[1..].copy_from_slice(&e.to_bytes());
        }
        RankedItemId::Relation(r) => {
            key[0] = 3;
            key[1..].copy_from_slice(&r.to_bytes());
        }
    }
    key
}

fn map_edge_err(e: EdgeOpError) -> GraphError {
    GraphError::IndexUnavailable(format!("edges scan: {e}"))
}

fn map_statement_err(e: StatementOpError) -> GraphError {
    GraphError::IndexUnavailable(format!("statement_list: {e}"))
}

#[cfg(test)]
mod tests;
