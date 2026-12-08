//! `GRAPH_FETCH` handler — paginated export of the caller's typed graph.
//!
//! Not RECALL: no cue, no ranking, no relevance suppression. It walks the
//! caller's `(namespace, space)` typed-graph state and returns a page of
//! nodes + edges plus an opaque keyset cursor.
//!
//! ## Pagination spine
//!
//! The one typed-graph index that is `(namespace, space)`-prefixed is
//! `STATEMENTS_BY_SUBJECT_TABLE`, so that is the pagination spine: each page
//! ranges it forward from the cursor and takes up to `limit` statements. The
//! entity set is *derived from traversal* — subjects and entity-objects of
//! the statements on the page, plus the relation/mention neighbours of those
//! entities — rather than a dedicated entity index. A purely-relational
//! entity that is never a statement subject/object surfaces only if a
//! neighbouring statemented entity pulls it in.
//!
//! Once that spine is exhausted the export pages the scope's own
//! `ENTITY_BY_TYPE` index, which is `(namespace, space)`-prefixed and so as
//! cheap to range as the spine. That second phase is what reaches an entity
//! no statement names, and it is what makes the export a correct COUNT of a
//! space's entities: a space whose writes produced entities and no facts
//! between them would otherwise report zero while holding dozens.
//!
//! ## Completeness, not disjointness
//!
//! An entity can be reached on more than one page, so its relation/mention
//! edges may be emitted on more than one page. Every node and edge carries a
//! stable id; the client accumulates them into a set and dedups by id. The
//! server guarantees each node/edge appears in *at least one* page, not that
//! pages are disjoint — this is what lets the cursor stay a single keyset
//! position instead of a growing "seen" set.
//!
//! ## Memory edges
//!
//! `include_memory_edges` adds the stored memory↔memory links (`SimilarTo`,
//! `FollowedBy`, …). Those hang off *memories*, which sit two hops off the
//! statement spine: page statements → subject/object entities → mentioning
//! memories. So the flag requires `include_memories` — that is the layer
//! that puts memory nodes on the page at all — and is rejected without it.
//!
//! An edge may point at a memory that mentions no entity on this page. Rather
//! than drop it (a lost edge violates completeness) or emit it dangling (the
//! client cannot render an unknown endpoint), the far memory is emitted as a
//! node too. That is exactly the completeness-not-disjointness contract: the
//! node set widens, the client dedups by id. The walk is one hop — far
//! memories are endpoints, not new seeds — so the page stays bounded.

use redb::ReadableTable;
use std::collections::HashSet;

use brain_core::{
    EdgeKind, EdgeKindRef, EntityId, MemoryId, NodeRef, StatementId, StatementObject,
    StatementValue, SubjectRef,
};
use brain_metadata::relation::types::relation_type_get;
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::statement_get;
use brain_metadata::tables::edge::{walk_incoming, walk_outgoing};
use brain_metadata::tables::entity::ENTITIES_TABLE;
use brain_metadata::tables::entity::{ByTypeKey, ENTITY_BY_TYPE_TABLE};
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::relation::RELATION_METADATA_TABLE;
use brain_metadata::tables::statement::STATEMENTS_BY_SUBJECT_TABLE;
use brain_metadata::RowScope;
use brain_metadata::TextReader;
use brain_protocol::{
    GraphEdge, GraphEdgeKindWire, GraphFetchRequest, GraphFetchResponseFrame, GraphNode,
    GraphNodeKindWire,
};

use crate::context::OpsContext;
use crate::error::OpError;

/// Cursor wire-format version. A mismatch means the cursor is stale.
const CURSOR_VERSION: u8 = 1;

/// Which walk a cursor resumes.
///
/// The statement spine cannot reach an entity that is not a statement
/// subject or object, and a space whose writes produced entities but no
/// facts between them — a tenant with no model provider, say — has nothing
/// else to reach them by. So the export runs the spine first and then pages
/// the scope's own entity index, which is `(namespace, space)`-prefixed and
/// therefore as cheap to range as the spine is.
///
/// Re-emitting an entity the spine already returned costs nothing: this
/// export guarantees every node appears in *at least one* page, not that
/// pages are disjoint, and the client dedups by id. That is what lets the
/// second phase be a plain scan with no "already seen" set to carry.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Walking `STATEMENTS_BY_SUBJECT`, resuming after this key.
    Statements(StmtKey),
    /// Walking `ENTITY_BY_TYPE`, resuming after this key.
    Entities(ByTypeKey),
}

const PHASE_STATEMENTS: u8 = 0;
const PHASE_ENTITIES: u8 = 1;

/// Serialized `ENTITY_BY_TYPE` key: `ns(4) + space(16) + type(4) + entity(16)`.
const ENTITY_KEY_LEN: usize = 4 + 16 + 4 + 16;

/// Serialized `STATEMENTS_BY_SUBJECT` key: `ns(4) + space(16) + subject(16)
/// + kind(1) + predicate(4) + is_current(1) + statement_id(16)`.
const STMT_KEY_LEN: usize = 4 + 16 + 16 + 1 + 4 + 1 + 16;

/// `[version(1)][flags(1)][phase(1)][key(58 | 40)]`.
const CURSOR_LEN: usize = 1 + 1 + 1 + STMT_KEY_LEN;
/// The same, for an entity-phase cursor.
const ENTITY_CURSOR_LEN: usize = 1 + 1 + 1 + ENTITY_KEY_LEN;

/// Max statements consumed off the spine per page. The wire caps `limit` at
/// this too; nodes/edges per page are bounded by it via the traversal.
const MAX_LIMIT: u32 = 500;

/// Per-entity cap on relation + mention edges walked in one page, so a single
/// hub entity (thousands of relations) can't explode a page. A hub whose
/// edges exceed this is truncated on the page it's reached; the rest surface
/// on later pages that re-reach it (completeness-not-disjointness).
const MAX_EDGES_PER_ENTITY: usize = 512;

/// Per-memory cap on builtin memory↔memory edges walked in one page — the
/// memory-side counterpart of [`MAX_EDGES_PER_ENTITY`], and deliberately the
/// same number so one hub memory can't outweigh a hub entity. Truncation is
/// safe for the same reason: a later page that re-reaches the memory emits
/// the rest.
const MAX_EDGES_PER_MEMORY: usize = MAX_EDGES_PER_ENTITY;

/// Edge kind bytes (mirror `GraphEdgeKindWire`). The memory↔memory kinds are
/// derived from `EdgeKind` via `GraphEdgeKindWire::from`, not spelled here.
const EDGE_RELATION: u8 = 0;
const EDGE_FACT: u8 = 1;
const EDGE_HAS_STATEMENT: u8 = 2;
const EDGE_MENTIONS: u8 = 3;

const FLAG_STATEMENTS: u8 = 0b0001;
const FLAG_MEMORIES: u8 = 0b0010;
const FLAG_TOMBSTONED: u8 = 0b0100;
const FLAG_MEMORY_EDGES: u8 = 0b1000;

type StmtKey = (u32, [u8; 16], [u8; 16], u8, u32, u8, [u8; 16]);

pub fn handle_graph_fetch(
    req: GraphFetchRequest,
    ctx: &OpsContext,
) -> Result<GraphFetchResponseFrame, OpError> {
    let store = ctx.executor.tenant_store()?;
    let keys = store.entity_keys()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    let scope = RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    graph_fetch_in(&rtxn, scope, keys, req)
}

/// GRAPH_FETCH of one store's read transaction: one page of `scope`'s typed
/// graph and the cursor that resumes it. `keys` names entities and opens the
/// text of every memory node on the page.
///
/// # Errors
/// InvalidRequest for a limit outside `1..=MAX_LIMIT`, memory edges without
/// memories, or a cursor that is stale or minted for another scope; Internal
/// for a row that does not read or a memory text that does not open.
pub fn graph_fetch_in(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    keys: &dyn EntityKeys,
    req: GraphFetchRequest,
) -> Result<GraphFetchResponseFrame, OpError> {
    if req.limit == 0 || req.limit > MAX_LIMIT {
        return Err(OpError::InvalidRequest(format!(
            "limit must be in 1..={MAX_LIMIT}"
        )));
    }
    // Memory edges hang off memory nodes. Without the layer that emits those
    // nodes there is nothing for the edges to attach to, so reject rather
    // than silently returning edges the client cannot place.
    if req.include_memory_edges && !req.include_memories {
        return Err(OpError::InvalidRequest(
            "include_memory_edges requires include_memories".into(),
        ));
    }

    let flags = req_flags(&req);
    let resume: Option<Phase> = if req.cursor.is_empty() {
        None
    } else {
        Some(decode_cursor(&req.cursor, flags, scope)?)
    };
    // The entity phase runs alone once the spine is done; a cursor naming it
    // skips the statement walk entirely.
    let after_key: Option<StmtKey> = match resume {
        Some(Phase::Statements(k)) => Some(k),
        _ => None,
    };
    let entities_only = matches!(resume, Some(Phase::Entities(_)));

    let by_subject = rtxn
        .open_table(STATEMENTS_BY_SUBJECT_TABLE)
        .map_err(|e| OpError::Internal(format!("open statements_by_subject: {e}")))?;

    let ns = scope.namespace_id;
    let ag = scope.space_id_bytes;
    // Whole-space range over the subject-anchored index.
    let lo_key: StmtKey = (ns, ag, [0u8; 16], 0, 0, 0, [0u8; 16]);
    let hi_key: StmtKey = (
        ns,
        ag,
        [0xffu8; 16],
        u8::MAX,
        u32::MAX,
        u8::MAX,
        [0xffu8; 16],
    );
    let lower = match &after_key {
        // Resume strictly after the last key returned — but never below the
        // caller's own floor. `decode_cursor` already rejects an out-of-tenant
        // cursor; clamping the effective lower bound to `max(decoded, lo_key)`
        // is defence in depth so a decoded key that somehow sorts below the
        // caller's scope can never widen the scan onto a neighbour's rows.
        Some(k) if *k > lo_key => std::ops::Bound::Excluded(*k),
        _ => std::ops::Bound::Included(lo_key),
    };
    let range = by_subject
        .range((lower, std::ops::Bound::Included(hi_key)))
        .map_err(|e| OpError::Internal(format!("statement range: {e}")))?;

    let mut builder = GraphBuilder::new(
        Some(keys),
        scope,
        req.include_statements,
        req.include_memories,
        req.include_memory_edges,
        req.include_tombstoned,
    );
    let mut consumed = 0u32;
    let mut last_key: Option<StmtKey> = None;
    let mut has_more = false;

    for entry in range {
        if entities_only {
            break;
        }
        if consumed == req.limit {
            has_more = true;
            break;
        }
        let (k, v) = entry.map_err(|e| OpError::Internal(format!("statement row: {e}")))?;
        let key = k.value();
        let (row_ns, row_ag, _subj, _kind, _pred, is_current, _sid_bytes) = key;
        // Tenant wall (defence in depth): the range is already bounded to the
        // caller's `(ns, space)`, but never trust a row's scope implicitly — a
        // forged cursor that widened the lower bound must not leak a neighbour's
        // statement text/values here. Skip any row outside the caller's scope.
        if row_ns != ns || row_ag != ag {
            continue;
        }
        // Only current (non-superseded) statements form the live graph.
        if is_current == 0 {
            continue;
        }
        let sid = StatementId::from_bytes(v.value());
        let Some(stmt) = statement_get(rtxn, sid)
            .map_err(|e| OpError::Internal(format!("statement_get: {e}")))?
        else {
            continue;
        };
        if stmt.tombstoned && !req.include_tombstoned {
            continue;
        }
        last_key = Some(key);
        consumed += 1;

        // Subject must be a concrete entity to place it on the graph.
        let SubjectRef::Entity(subject_id) = stmt.subject else {
            continue;
        };
        let subject_on_page = builder.emit_entity(rtxn, keys, subject_id)?;

        let predicate = predicate_get(rtxn, stmt.predicate)
            .ok()
            .flatten()
            .map(|p| p.canonical())
            .unwrap_or_default();

        match &stmt.object {
            StatementObject::Entity(object_id) => {
                let object_on_page = builder.emit_entity(rtxn, keys, *object_id)?;
                if subject_on_page && object_on_page {
                    builder.emit_edge(
                        subject_id.to_bytes(),
                        object_id.to_bytes(),
                        EDGE_FACT,
                        predicate,
                    );
                }
            }
            StatementObject::Value(value) => {
                if builder.include_statements {
                    let label = format!("{predicate}: {}", render_value(value));
                    builder.emit_node(GraphNode {
                        id: sid.to_bytes(),
                        kind: GraphNodeKindWire::Statement as u8,
                        label,
                        type_qname: String::new(),
                    });
                    builder.emit_edge(
                        subject_id.to_bytes(),
                        sid.to_bytes(),
                        EDGE_HAS_STATEMENT,
                        predicate,
                    );
                }
            }
            // Statement/Memory-referencing objects are provenance plumbing,
            // not entity-graph nodes; skip in the export.
            StatementObject::Statement(_) | StatementObject::Memory(_) => {}
        }
    }

    // Phase two: the scope's own entities, once the spine has nothing left.
    //
    // Runs only when the statement walk is finished — either it ran dry on
    // this page, or a cursor said the export is already past it. This is what
    // reaches an entity no statement names, which is every entity in a space
    // whose extractions produced mentions but no facts; before it, such a
    // space exported an empty graph and counted zero entities while holding
    // dozens.
    let mut last_entity: Option<ByTypeKey> = None;
    if !has_more {
        let by_type = rtxn
            .open_table(ENTITY_BY_TYPE_TABLE)
            .map_err(|e| OpError::Internal(format!("open entity_by_type: {e}")))?;
        // Whole-space range: every type the scope has, in id order.
        let lo_e: ByTypeKey = (ns, ag, 0, [0u8; 16]);
        let hi_e: ByTypeKey = (ns, ag, u32::MAX, [0xffu8; 16]);
        let lower_e = match resume {
            Some(Phase::Entities(k)) if k > lo_e => std::ops::Bound::Excluded(k),
            _ => std::ops::Bound::Included(lo_e),
        };
        let e_range = by_type
            .range((lower_e, std::ops::Bound::Included(hi_e)))
            .map_err(|e| OpError::Internal(format!("entity range: {e}")))?;
        for entry in e_range {
            if consumed == req.limit {
                has_more = true;
                break;
            }
            let (k, _) = entry.map_err(|e| OpError::Internal(format!("entity row: {e}")))?;
            let key = k.value();
            let (row_ns, row_ag, _type_id, eid_bytes) = key;
            // Tenant wall, as on the spine: never trust a row's scope because
            // the range was built from it.
            if row_ns != ns || row_ag != ag {
                continue;
            }
            last_entity = Some(key);
            consumed += 1;
            // `emit_entity` re-reads the primary row and drops anything whose
            // owning scope is not the caller's, so a stale index row cannot
            // put a foreign entity on the page.
            let _ = builder.emit_entity(rtxn, keys, EntityId::from_bytes(eid_bytes))?;
        }
    }

    // Relation + mention edges for every entity discovered on this page —
    // from either phase, so an entity reached by the entity scan still gets
    // its relations and the memories that mention it.
    let page_entities: Vec<EntityId> = builder.entities_this_page.clone();
    for eid in page_entities {
        builder.emit_relations(rtxn, keys, eid)?;
        if builder.include_memories {
            builder.emit_mentions(rtxn, eid)?;
        }
    }

    // Builtin memory↔memory edges for every memory the mention walk put on
    // the page. One hop only: `emit_memory_edges` may add far-endpoint memory
    // nodes, and those are not themselves walked.
    if builder.include_memory_edges {
        let page_memories: Vec<MemoryId> = builder.memories_this_page.clone();
        for mid in page_memories {
            builder.emit_memory_edges(rtxn, mid)?;
        }
    }

    // Which walk the next page resumes. The entity phase only ever runs once
    // the spine is exhausted, so a position in it supersedes the statement
    // key: handing back the statement cursor here would replay the spine and
    // never reach the entities again.
    let next_cursor = if !has_more {
        Vec::new()
    } else if let Some(k) = last_entity {
        encode_cursor(flags, &Phase::Entities(k))
    } else if let Some(k) = last_key {
        encode_cursor(flags, &Phase::Statements(k))
    } else {
        Vec::new()
    };

    Ok(GraphFetchResponseFrame {
        nodes: builder.nodes,
        edges: builder.edges,
        next_cursor,
        is_final: true,
    })
}

/// Accumulates the page's nodes + edges with per-page dedup so a node/edge
/// reached twice within one page is emitted once.
struct GraphBuilder<'k> {
    /// The per-subject data keys a memory node's text label opens under. Held
    /// on the builder because every memory node needs it and the builder is
    /// the layer that knows the page's scope.
    subject_keys: Option<&'k dyn brain_metadata::SubjectDataKeys>,
    /// The caller's tenant scope. Every node/edge emitted must belong to
    /// it: the shared entity / relation-sidecar / memory tables are flat
    /// keyspaces, so a write in another tenant can attach a relation or
    /// mention to one of the caller's ids. This scope is the wall that
    /// keeps the foreign endpoint out of the export.
    scope: RowScope,
    include_statements: bool,
    include_memories: bool,
    include_memory_edges: bool,
    include_tombstoned: bool,
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    seen_nodes: HashSet<[u8; 16]>,
    seen_edges: HashSet<([u8; 16], [u8; 16], u8)>,
    /// Entities emitted from the statement spine — the seeds for the
    /// relation/mention walk.
    entities_this_page: Vec<EntityId>,
    seen_entity_seeds: HashSet<[u8; 16]>,
    /// Memories emitted by the mention walk — the seeds for the memory-edge
    /// walk. Far endpoints pulled in *by* that walk are deliberately not
    /// added here, so the traversal stays one hop.
    memories_this_page: Vec<MemoryId>,
    seen_memory_seeds: HashSet<[u8; 16]>,
    /// Entity-type id → the canonical `"<namespace>:<Name>"` clients receive.
    ///
    /// Held on the builder because an export pages over many nodes sharing a
    /// handful of types, so one cache serves the whole page.
    qnames: brain_metadata::EntityTypeQnames,
}

impl<'k> GraphBuilder<'k> {
    fn new(
        subject_keys: Option<&'k dyn brain_metadata::SubjectDataKeys>,
        scope: RowScope,
        include_statements: bool,
        include_memories: bool,
        include_memory_edges: bool,
        include_tombstoned: bool,
    ) -> Self {
        Self {
            subject_keys,
            scope,
            include_statements,
            include_memories,
            include_memory_edges,
            include_tombstoned,
            nodes: Vec::new(),
            edges: Vec::new(),
            seen_nodes: HashSet::new(),
            seen_edges: HashSet::new(),
            entities_this_page: Vec::new(),
            seen_entity_seeds: HashSet::new(),
            memories_this_page: Vec::new(),
            seen_memory_seeds: HashSet::new(),
            qnames: brain_metadata::EntityTypeQnames::new(),
        }
    }

    fn emit_node(&mut self, node: GraphNode) {
        if self.seen_nodes.insert(node.id) {
            self.nodes.push(node);
        }
    }

    fn emit_edge(&mut self, from: [u8; 16], to: [u8; 16], kind: u8, label: String) {
        if self.seen_edges.insert((from, to, kind)) {
            self.edges.push(GraphEdge {
                from_id: from,
                to_id: to,
                kind,
                label,
            });
        }
    }

    /// Emit an entity node (deduped) and record it as a walk seed.
    ///
    /// Tenant wall: the primary entity table is a flat keyspace shared
    /// across tenants, and an entity can be reached as a statement object
    /// or relation far-endpoint written by another tenant. Load the
    /// primary row and skip the id entirely — no seed, no node — unless its
    /// owning `(namespace, space)` is the caller's.
    /// Emit `eid`'s node, returning whether it is on this page. A missing row,
    /// another tenant's row, and a tombstoned entity the request did not ask
    /// for are all absent from the page, and no edge may name one.
    fn emit_entity(
        &mut self,
        rtxn: &redb::ReadTransaction,
        keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
        eid: EntityId,
    ) -> Result<bool, OpError> {
        let entities = rtxn
            .open_table(ENTITIES_TABLE)
            .map_err(|e| OpError::Internal(format!("open entities: {e}")))?;
        let Some(meta) = entities
            .get(&eid.to_bytes())
            .map_err(|e| OpError::Internal(format!("entity_get: {e}")))?
            .map(|g| g.value())
        else {
            return Ok(false);
        };
        if meta.namespace_id != self.scope.namespace_id
            || meta.space_id_bytes != self.scope.space_id_bytes
        {
            return Ok(false);
        }
        // Tombstoned entities are excluded unless requested.
        if meta.is_tombstoned() && !self.include_tombstoned {
            return Ok(false);
        }
        if self.seen_entity_seeds.insert(eid.to_bytes()) {
            self.entities_this_page.push(eid);
        }
        if self.seen_nodes.contains(&eid.to_bytes()) {
            return Ok(true);
        }
        let type_qname = self.qnames.resolve(rtxn, meta.entity_type_id);
        // The row carries no name: the label is what the entity's earliest
        // surviving mention spells it, and an entity with no readable
        // mention is labelled with the empty string — unnamed.
        let label = brain_metadata::entity::ops::entity_rendered_name(rtxn, keys, eid)
            .map_err(|e| OpError::Internal(format!("entity_rendered_name: {e}")))?
            .map_or_else(String::new, |n| n.canonical_name);
        self.emit_node(GraphNode {
            id: eid.to_bytes(),
            kind: GraphNodeKindWire::Entity as u8,
            label,
            type_qname,
        });
        Ok(true)
    }

    /// Include only primary memory rows in the caller's scope.
    /// Tombstoned memories are excluded unless requested.
    fn memory_is_included(
        &self,
        rtxn: &redb::ReadTransaction,
        mem_id: MemoryId,
    ) -> Result<bool, OpError> {
        let t = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| OpError::Internal(format!("open memories: {e}")))?;
        let Some(meta) = t
            .get(&mem_id.to_be_bytes())
            .map_err(|e| OpError::Internal(format!("memory_get: {e}")))?
            .map(|g| g.value())
        else {
            return Ok(false);
        };
        Ok(meta.namespace_id == self.scope.namespace_id
            && meta.space_id_bytes == self.scope.space_id_bytes
            && (!meta.is_tombstoned() || self.include_tombstoned))
    }

    /// Walk the typed relations incident to `eid` (both directions), emitting
    /// a `Relation` edge and both endpoint entity nodes for each, deduped on
    /// the edge identity `(from, type, to)`. Bounded by
    /// [`MAX_EDGES_PER_ENTITY`].
    fn emit_relations(
        &mut self,
        rtxn: &redb::ReadTransaction,
        keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
        eid: EntityId,
    ) -> Result<(), OpError> {
        let sidecar = rtxn
            .open_table(RELATION_METADATA_TABLE)
            .map_err(|e| OpError::Internal(format!("open relation metadata: {e}")))?;
        let mut walked = 0usize;
        for outgoing in [true, false] {
            let rows = if outgoing {
                walk_outgoing(rtxn, NodeRef::Entity(eid), None)
            } else {
                walk_incoming(rtxn, NodeRef::Entity(eid), None)
            }
            .map_err(|e| OpError::Internal(format!("walk relation: {e}")))?;
            for (kind, other, disamb, _data) in rows {
                if walked >= MAX_EDGES_PER_ENTITY {
                    return Ok(());
                }
                let EdgeKindRef::Typed(rt_id) = kind else {
                    continue;
                };
                let NodeRef::Entity(other_id) = other else {
                    continue;
                };
                // Tenant wall: the shared edge table is not scope-keyed, so
                // the walk can surface a relation another tenant created
                // incident to this entity. The sidecar (keyed by the
                // relation's disambiguator) carries the owning scope and is
                // the authority that filters it out.
                let Some(meta) = sidecar
                    .get(&disamb)
                    .map_err(|e| OpError::Internal(format!("relation sidecar: {e}")))?
                    .map(|g| g.value())
                else {
                    continue;
                };
                if meta.namespace_id != self.scope.namespace_id
                    || meta.space_id_bytes != self.scope.space_id_bytes
                {
                    continue;
                }
                // Tombstoned relations are excluded unless requested.
                if meta.is_tombstoned() && !self.include_tombstoned {
                    continue;
                }
                let Some(rt) = relation_type_get(rtxn, rt_id)
                    .map_err(|e| OpError::Internal(format!("relation_type_get: {e}")))?
                else {
                    continue;
                };
                let (from_id, to_id) = if outgoing {
                    (eid, other_id)
                } else {
                    (other_id, eid)
                };
                // The far endpoint may be an entity we haven't emitted yet.
                // An endpoint absent from the page carries no edge and
                // consumes no budget.
                if !self.emit_entity(rtxn, keys, other_id)? {
                    continue;
                }
                walked += 1;
                self.emit_edge(
                    from_id.to_bytes(),
                    to_id.to_bytes(),
                    EDGE_RELATION,
                    rt.canonical(),
                );
            }
        }
        Ok(())
    }

    /// Emit memory nodes for the memories that mention `eid`, plus a
    /// `Mentions` edge each. Bounded by [`MAX_EDGES_PER_ENTITY`].
    fn emit_mentions(
        &mut self,
        rtxn: &redb::ReadTransaction,
        eid: EntityId,
    ) -> Result<(), OpError> {
        let rows = walk_incoming(rtxn, NodeRef::Entity(eid), Some(EdgeKindRef::Mentions))
            .map_err(|e| OpError::Internal(format!("walk mentions: {e}")))?;
        // A memory node is labelled with a snippet of its stored text, which
        // is sealed under that memory's own subject's data key. The open was
        // `.ok()` while the text was plaintext — a label silently blank where
        // the table would not open. A store with no key source now refuses the
        // page rather than exporting a graph whose memory nodes are unlabelled
        // for a reason nothing records.
        let texts = TextReader::open(rtxn, self.subject_keys, self.scope)
            .map_err(|e| OpError::Internal(format!("open texts: {e}")))?;
        let mut walked = 0usize;
        for (_kind, from, _disamb, _data) in rows {
            if walked >= MAX_EDGES_PER_ENTITY {
                break;
            }
            let NodeRef::Memory(mem_id) = from else {
                continue;
            };
            // Tenant wall: a foreign tenant can mention one of the caller's
            // entities. Skip the memory (node, seed, and edge) unless it
            // belongs to the caller's scope.
            if !self.memory_is_included(rtxn, mem_id)? {
                continue;
            }
            walked += 1;
            let mem_bytes = mem_id.to_be_bytes();
            self.emit_memory_node(&texts, mem_id)?;
            // Only mentioned memories seed the memory-edge walk.
            if self.seen_memory_seeds.insert(mem_bytes) {
                self.memories_this_page.push(mem_id);
            }
            self.emit_edge(mem_bytes, eid.to_bytes(), EDGE_MENTIONS, String::new());
        }
        Ok(())
    }

    /// Emit a memory node (deduped), labelled with a snippet of its stored
    /// text when the `texts` table is readable.
    fn emit_memory_node(
        &mut self,
        texts: &TextReader<'_>,
        mem_id: MemoryId,
    ) -> Result<(), OpError> {
        let mem_bytes = mem_id.to_be_bytes();
        if self.seen_nodes.contains(&mem_bytes) {
            return Ok(());
        }
        // A memory with no text gets an empty label. A text that exists and
        // does not open refuses: a blank label is what this export gives a
        // memory that carries no text, and a destroyed subject key must not
        // read as that.
        let label = texts
            .get_string(mem_id)
            .map_err(|e| OpError::Internal(format!("memory text: {e}")))?
            .map(|s| snippet(&s))
            .unwrap_or_default();
        self.emit_node(GraphNode {
            id: mem_bytes,
            kind: GraphNodeKindWire::Memory as u8,
            label,
            type_qname: String::new(),
        });
        Ok(())
    }

    /// Emit the stored memory↔memory edges incident to `mem_id` (both
    /// directions), plus the far-endpoint memory node for each so no edge
    /// dangles. Symmetric kinds are canonicalised to one direction per pair —
    /// the edge table stores those twice by design, and emitting both rows
    /// would render as a spurious bidirectional pair. Bounded by
    /// [`MAX_EDGES_PER_MEMORY`].
    fn emit_memory_edges(
        &mut self,
        rtxn: &redb::ReadTransaction,
        mem_id: MemoryId,
    ) -> Result<(), OpError> {
        let texts = TextReader::open(rtxn, self.subject_keys, self.scope)
            .map_err(|e| OpError::Internal(format!("open texts: {e}")))?;
        let mut walked = 0usize;
        for outgoing in [true, false] {
            let rows = if outgoing {
                walk_outgoing(rtxn, NodeRef::Memory(mem_id), None)
            } else {
                walk_incoming(rtxn, NodeRef::Memory(mem_id), None)
            }
            .map_err(|e| OpError::Internal(format!("walk memory edges: {e}")))?;
            for (kind, other, _disamb, _data) in rows {
                if walked >= MAX_EDGES_PER_MEMORY {
                    return Ok(());
                }
                // Builtin kinds are memory↔memory by construction; Mentions
                // and Typed rows on this anchor belong to other layers.
                let EdgeKindRef::Builtin(edge_kind) = kind else {
                    continue;
                };
                let NodeRef::Memory(other_id) = other else {
                    continue;
                };
                // Tenant wall: the far endpoint may be a memory another
                // tenant linked to this one. Skip it (node and edge) unless
                // it belongs to the caller's scope.
                if !self.memory_is_included(rtxn, other_id)? {
                    continue;
                }
                let (from, to) = memory_edge_endpoints(edge_kind, mem_id, other_id, outgoing);
                walked += 1;
                self.emit_memory_node(&texts, other_id)?;
                self.emit_edge(
                    from.to_be_bytes(),
                    to.to_be_bytes(),
                    GraphEdgeKindWire::from(edge_kind) as u8,
                    builtin_edge_label(edge_kind).to_string(),
                );
            }
        }
        Ok(())
    }
}

/// Orient one memory edge for the wire. Asymmetric kinds keep the stored
/// direction; symmetric kinds (`SimilarTo`, `Contradicts`) are collapsed onto
/// a single id-ordered representative so the pair yields one edge regardless
/// of which endpoint the page reached first.
fn memory_edge_endpoints(
    kind: EdgeKind,
    anchor: MemoryId,
    other: MemoryId,
    outgoing: bool,
) -> (MemoryId, MemoryId) {
    if kind.is_symmetric() {
        if anchor.to_be_bytes() <= other.to_be_bytes() {
            (anchor, other)
        } else {
            (other, anchor)
        }
    } else if outgoing {
        (anchor, other)
    } else {
        (other, anchor)
    }
}

/// Human-facing label for a builtin memory edge. The `kind` byte is already
/// authoritative; the label spares a generic renderer a mapping table, the
/// same way `Relation` / `Fact` edges carry their predicate name.
fn builtin_edge_label(kind: EdgeKind) -> &'static str {
    match kind {
        EdgeKind::Caused => "caused",
        EdgeKind::FollowedBy => "followed_by",
        EdgeKind::DerivedFrom => "derived_from",
        EdgeKind::SimilarTo => "similar_to",
        EdgeKind::Contradicts => "contradicts",
        EdgeKind::Supports => "supports",
        EdgeKind::References => "references",
        EdgeKind::PartOf => "part_of",
    }
}

/// Render a statement value object as a short label (no `Debug` wrapper).
fn render_value(v: &StatementValue) -> String {
    match v {
        StatementValue::Text(s) => s.clone(),
        StatementValue::Integer(n) => n.to_string(),
        StatementValue::Float(f) => f.to_string(),
        StatementValue::Bool(b) => b.to_string(),
        StatementValue::UnixNanos(t) => t.to_string(),
        StatementValue::Blob(b) => format!("<{} bytes>", b.len()),
    }
}

/// First ~80 chars of memory text for a memory-node label.
fn snippet(text: &str) -> String {
    const MAX: usize = 80;
    if text.chars().count() <= MAX {
        return text.to_string();
    }
    let mut out: String = text.chars().take(MAX).collect();
    out.push('…');
    out
}

fn req_flags(req: &GraphFetchRequest) -> u8 {
    (u8::from(req.include_statements) * FLAG_STATEMENTS)
        | (u8::from(req.include_memories) * FLAG_MEMORIES)
        | (u8::from(req.include_tombstoned) * FLAG_TOMBSTONED)
        | (u8::from(req.include_memory_edges) * FLAG_MEMORY_EDGES)
}

fn key_to_bytes(k: &StmtKey) -> [u8; STMT_KEY_LEN] {
    let (ns, ag, subj, kind, pred, is_current, sid) = k;
    let mut out = [0u8; STMT_KEY_LEN];
    out[0..4].copy_from_slice(&ns.to_be_bytes());
    out[4..20].copy_from_slice(ag);
    out[20..36].copy_from_slice(subj);
    out[36] = *kind;
    out[37..41].copy_from_slice(&pred.to_be_bytes());
    out[41] = *is_current;
    out[42..58].copy_from_slice(sid);
    out
}

fn bytes_to_key(b: &[u8]) -> Option<StmtKey> {
    if b.len() != STMT_KEY_LEN {
        return None;
    }
    let ns = u32::from_be_bytes(b[0..4].try_into().ok()?);
    let mut ag = [0u8; 16];
    ag.copy_from_slice(&b[4..20]);
    let mut subj = [0u8; 16];
    subj.copy_from_slice(&b[20..36]);
    let kind = b[36];
    let pred = u32::from_be_bytes(b[37..41].try_into().ok()?);
    let is_current = b[41];
    let mut sid = [0u8; 16];
    sid.copy_from_slice(&b[42..58]);
    Some((ns, ag, subj, kind, pred, is_current, sid))
}

fn entity_key_to_bytes(k: &ByTypeKey) -> [u8; ENTITY_KEY_LEN] {
    let (ns, space, type_id, eid) = k;
    let mut out = [0u8; ENTITY_KEY_LEN];
    out[0..4].copy_from_slice(&ns.to_be_bytes());
    out[4..20].copy_from_slice(space);
    out[20..24].copy_from_slice(&type_id.to_be_bytes());
    out[24..40].copy_from_slice(eid);
    out
}

fn bytes_to_entity_key(b: &[u8]) -> Option<ByTypeKey> {
    if b.len() != ENTITY_KEY_LEN {
        return None;
    }
    let ns = u32::from_be_bytes(b[0..4].try_into().ok()?);
    let mut space = [0u8; 16];
    space.copy_from_slice(&b[4..20]);
    let type_id = u32::from_be_bytes(b[20..24].try_into().ok()?);
    let mut eid = [0u8; 16];
    eid.copy_from_slice(&b[24..40]);
    Some((ns, space, type_id, eid))
}

fn encode_cursor(flags: u8, phase: &Phase) -> Vec<u8> {
    let mut out = Vec::with_capacity(CURSOR_LEN);
    out.push(CURSOR_VERSION);
    out.push(flags);
    match phase {
        Phase::Statements(key) => {
            out.push(PHASE_STATEMENTS);
            out.extend_from_slice(&key_to_bytes(key));
        }
        Phase::Entities(key) => {
            out.push(PHASE_ENTITIES);
            out.extend_from_slice(&entity_key_to_bytes(key));
        }
    }
    out
}

/// Decode a continuation token minted by [`encode_cursor`], verifying it names
/// the caller's own `scope`. The `StmtKey` embeds `(namespace, space)` as its
/// leading fields, so a cursor is bound to a tenant: one whose scope differs
/// from the caller's is rejected rather than used as the scan lower bound.
///
/// Without this a forged cursor carrying `ns=0/space=0` would set the scan
/// floor below the caller's range and walk statements belonging to tenants
/// sorting beneath it — a cross-tenant read. The version/flags checks stay:
/// a cursor that survives them but points at another tenant is rejected as
/// out-of-tenant, not silently honoured.
fn decode_cursor(cursor: &[u8], flags: u8, scope: RowScope) -> Result<Phase, OpError> {
    let stale = || OpError::InvalidRequest("stale_cursor: layer toggles changed".into());
    // Version, flags and phase are checked before any key is read, so a
    // cursor minted for a different export shape never reaches the decoders.
    if cursor.len() < 3 || cursor[0] != CURSOR_VERSION || cursor[1] != flags {
        return Err(stale());
    }
    let out_of_tenant =
        || OpError::InvalidRequest("cursor does not belong to the caller's tenant".into());
    // Both key types lead with `(namespace, space)`, so both are bound to a
    // tenant the same way: a cursor naming another one is refused rather than
    // used as a scan floor. Without this a forged cursor sorting below the
    // caller's range would widen the scan onto a neighbour's rows.
    match cursor[2] {
        PHASE_STATEMENTS => {
            if cursor.len() != CURSOR_LEN {
                return Err(stale());
            }
            let key = bytes_to_key(&cursor[3..]).ok_or_else(stale)?;
            let (ns, ag, ..) = key;
            if ns != scope.namespace_id || ag != scope.space_id_bytes {
                return Err(out_of_tenant());
            }
            Ok(Phase::Statements(key))
        }
        PHASE_ENTITIES => {
            if cursor.len() != ENTITY_CURSOR_LEN {
                return Err(stale());
            }
            let key = bytes_to_entity_key(&cursor[3..]).ok_or_else(stale)?;
            let (ns, ag, ..) = key;
            if ns != scope.namespace_id || ag != scope.space_id_bytes {
                return Err(out_of_tenant());
            }
            Ok(Phase::Entities(key))
        }
        _ => Err(stale()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{
        Cardinality, Entity, EntityType, ExtractorId, Relation, RelationId, SessionId,
    };
    use brain_metadata::entity::ops::{entity_put_named, normalize_name};
    use brain_metadata::relation::ops::{relation_create, relation_tombstone};
    use brain_metadata::relation::types::relation_type_intern;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::tables::relation::RelationAttribution;
    use brain_metadata::tables::scope::DeclScope;
    use brain_metadata::MetadataDb;
    use brain_protocol::GraphFetchRequest;

    fn key() -> StmtKey {
        (7, [1u8; 16], [0xABu8; 16], 3, 0x00C0_FFEE, 1, [0x42u8; 16])
    }

    /// The scope whose `(namespace, space)` matches [`key`], so a cursor built
    /// from `key()` is in-tenant for this caller.
    fn caller_scope() -> RowScope {
        RowScope::from_bytes(7, [1u8; 16])
    }

    fn fetch_request() -> GraphFetchRequest {
        GraphFetchRequest {
            limit: MAX_LIMIT,
            cursor: Vec::new(),
            include_statements: false,
            include_memories: false,
            include_memory_edges: false,
            include_tombstoned: false,
            act_as: None,
        }
    }

    fn builder_for_request(req: &GraphFetchRequest) -> GraphBuilder<'static> {
        GraphBuilder::new(
            None,
            caller_scope(),
            req.include_statements,
            req.include_memories,
            req.include_memory_edges,
            req.include_tombstoned,
        )
    }

    struct RelationFixture {
        db: MetadataDb,
        anchor: EntityId,
        live_targets: Vec<EntityId>,
        tombstoned_targets: Vec<EntityId>,
        _dir: tempfile::TempDir,
    }

    fn relation_fixture(tombstoned: usize, live: usize, outgoing: bool) -> RelationFixture {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let anchor = EntityId::from_bytes([0xff; 16]);
        let keys = fixture_entity_keys();
        let wtxn = db.write_txn().unwrap();
        let rt = relation_type_intern(
            &wtxn,
            DeclScope::base("test"),
            "connected",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        let targets: Vec<_> = (1..=tombstoned + live)
            .map(|i| EntityId::from_bytes((i as u128).to_be_bytes()))
            .collect();
        for eid in std::iter::once(anchor).chain(targets.iter().copied()) {
            let name = format!("entity-{eid:?}");
            let entity = Entity::new_active(
                eid,
                EntityType::PERSON_ID,
                name.clone(),
                normalize_name(&name),
                0,
            );
            entity_put_named(
                &wtxn,
                &keys,
                caller_scope(),
                &entity,
                Some(FIXTURE_SUBJECT),
                SessionId::DEFAULT,
                MemoryId::from_raw(1),
                0,
            )
            .unwrap();
        }
        for (i, target) in targets.iter().copied().enumerate() {
            let (from, to) = if outgoing {
                (anchor, target)
            } else {
                (target, anchor)
            };
            let relation = Relation::new_root(
                RelationId::new(),
                rt,
                from,
                to,
                0.9,
                vec![],
                ExtractorId::from(0),
                0,
                false,
            );
            let id = relation_create(
                &wtxn,
                caller_scope(),
                &RelationAttribution::Unattributed,
                SessionId::DEFAULT,
                &relation,
                0,
            )
            .unwrap();
            if i < tombstoned {
                relation_tombstone(&wtxn, id, 1).unwrap();
            }
        }
        wtxn.commit().unwrap();
        RelationFixture {
            db,
            anchor,
            live_targets: targets[tombstoned..].to_vec(),
            tombstoned_targets: targets[..tombstoned].to_vec(),
            _dir: dir,
        }
    }

    fn relation_edges(fix: &RelationFixture, req: &GraphFetchRequest) -> Vec<GraphEdge> {
        let rtxn = fix.db.read_txn().unwrap();
        let mut builder = builder_for_request(req);
        builder
            .emit_entity(&rtxn, &fixture_entity_keys(), fix.anchor)
            .unwrap();
        builder
            .emit_relations(&rtxn, &fixture_entity_keys(), fix.anchor)
            .unwrap();
        builder.edges
    }

    #[test]
    fn tombstoned_relations_are_excluded_unless_requested() {
        for outgoing in [true, false] {
            let fix = relation_fixture(1, 0, outgoing);
            let req = fetch_request();
            assert!(relation_edges(&fix, &req).is_empty());
            let edges = relation_edges(
                &fix,
                &GraphFetchRequest {
                    include_tombstoned: true,
                    ..req
                },
            );
            assert_eq!(edges.len(), 1);
            let (from, to) = if outgoing {
                (fix.anchor, fix.tombstoned_targets[0])
            } else {
                (fix.tombstoned_targets[0], fix.anchor)
            };
            assert_eq!(
                (edges[0].from_id, edges[0].to_id, edges[0].kind),
                (from.to_bytes(), to.to_bytes(), EDGE_RELATION)
            );
        }
    }

    #[test]
    fn live_relations_are_included_with_either_tombstone_setting() {
        for outgoing in [true, false] {
            let fix = relation_fixture(0, 1, outgoing);
            for include_tombstoned in [false, true] {
                let edges = relation_edges(
                    &fix,
                    &GraphFetchRequest {
                        include_tombstoned,
                        ..fetch_request()
                    },
                );
                assert_eq!(edges.len(), 1);
                let (from, to) = if outgoing {
                    (fix.anchor, fix.live_targets[0])
                } else {
                    (fix.live_targets[0], fix.anchor)
                };
                assert_eq!(
                    (edges[0].from_id, edges[0].to_id, edges[0].kind),
                    (from.to_bytes(), to.to_bytes(), EDGE_RELATION)
                );
            }
        }
    }

    #[test]
    fn skipped_tombstoned_relations_do_not_consume_the_edge_budget() {
        for outgoing in [true, false] {
            let fix = relation_fixture(8, MAX_EDGES_PER_ENTITY, outgoing);
            let edges = relation_edges(&fix, &fetch_request());
            let expected: HashSet<_> = fix.live_targets.iter().map(|id| id.to_bytes()).collect();
            let actual: HashSet<_> = edges
                .iter()
                .map(|e| if outgoing { e.to_id } else { e.from_id })
                .collect();
            assert_eq!(edges.len(), MAX_EDGES_PER_ENTITY);
            assert_eq!(actual, expected);
            assert!(edges.iter().all(|e| e.kind == EDGE_RELATION));
        }
    }

    #[test]
    fn key_bytes_round_trip() {
        let k = key();
        let bytes = key_to_bytes(&k);
        assert_eq!(bytes.len(), STMT_KEY_LEN);
        assert_eq!(bytes_to_key(&bytes), Some(k));
    }

    #[test]
    fn cursor_round_trips_and_binds_flags() {
        let flags = FLAG_STATEMENTS | FLAG_MEMORIES;
        let cur = encode_cursor(flags, &Phase::Statements(key()));
        assert_eq!(cur.len(), CURSOR_LEN);
        assert_eq!(
            decode_cursor(&cur, flags, caller_scope()).unwrap(),
            Phase::Statements(key())
        );
    }

    #[test]
    fn cursor_rejects_changed_flags() {
        // A cursor minted with statements+memories must not resume a request
        // that dropped a layer — the derived result set would differ.
        let cur = encode_cursor(FLAG_STATEMENTS | FLAG_MEMORIES, &Phase::Statements(key()));
        assert!(decode_cursor(&cur, FLAG_STATEMENTS, caller_scope()).is_err());
        assert!(decode_cursor(&cur, 0, caller_scope()).is_err());
    }

    #[test]
    fn cursor_rejects_wrong_version_and_length() {
        let mut cur = encode_cursor(0, &Phase::Statements(key()));
        assert!(decode_cursor(&cur[..CURSOR_LEN - 1], 0, caller_scope()).is_err());
        cur[0] = CURSOR_VERSION.wrapping_add(1);
        assert!(decode_cursor(&cur, 0, caller_scope()).is_err());
    }

    /// A cursor is bound to the tenant that minted it. Replaying one against a
    /// different caller — a different namespace, or a different space in the
    /// same namespace — must be rejected, not honoured as a scan lower bound.
    #[test]
    fn cursor_rejects_wrong_tenant() {
        let cur = encode_cursor(0, &Phase::Statements(key()));
        // Same layout, in-tenant → accepted.
        assert_eq!(
            decode_cursor(&cur, 0, caller_scope()).unwrap(),
            Phase::Statements(key())
        );
        // Foreign namespace.
        let other_ns = RowScope::from_bytes(8, [1u8; 16]);
        assert!(decode_cursor(&cur, 0, other_ns).is_err());
        // Same namespace, foreign space.
        let other_space = RowScope::from_bytes(7, [2u8; 16]);
        assert!(decode_cursor(&cur, 0, other_space).is_err());
    }

    /// The specific leak path: a forged cursor claiming the reserved
    /// `ns=0/space=0` scope (which sorts below every real tenant) must be
    /// rejected for any real caller, so it can never become a scan floor that
    /// walks a neighbour's statements. This is the failure branch the
    /// length/version/flags checks let through before the tenant bind.
    #[test]
    fn forged_zero_scope_cursor_rejected_for_real_caller() {
        // A well-formed cursor (correct len, version, flags) whose embedded
        // key names the reserved zero scope rather than the caller's.
        let forged_key: StmtKey = (0, [0u8; 16], [0u8; 16], 0, 0, 1, [0u8; 16]);
        let cur = encode_cursor(0, &Phase::Statements(forged_key));
        assert_eq!(cur.len(), CURSOR_LEN);
        assert_eq!(cur[0], CURSOR_VERSION);
        assert_eq!(cur[1], 0);
        // Rejected loudly for a real tenant rather than used as the floor.
        let err = decode_cursor(&cur, 0, caller_scope()).unwrap_err();
        assert!(matches!(err, OpError::InvalidRequest(_)));
    }

    fn entity_key() -> ByTypeKey {
        (7, [1u8; 16], 0x00AB_CDEF, [0x5Au8; 16])
    }

    /// The entity phase's cursor round-trips and is distinguishable from a
    /// statement one, so resuming cannot land in the wrong walk.
    #[test]
    fn entity_cursor_round_trips_and_is_its_own_phase() {
        let cur = encode_cursor(0, &Phase::Entities(entity_key()));
        assert_eq!(cur.len(), ENTITY_CURSOR_LEN);
        assert_eq!(cur[2], PHASE_ENTITIES);
        assert_eq!(
            decode_cursor(&cur, 0, caller_scope()).unwrap(),
            Phase::Entities(entity_key())
        );

        let stmt = encode_cursor(0, &Phase::Statements(key()));
        assert_eq!(stmt[2], PHASE_STATEMENTS);
        assert_ne!(stmt.len(), cur.len());
    }

    /// The entity index is `(namespace, space)`-prefixed exactly like the
    /// statement spine, so its cursor carries the same tenant bind — a
    /// forged one must not become the floor of a scan over a neighbour's
    /// entities.
    #[test]
    fn entity_cursor_rejects_wrong_tenant() {
        let cur = encode_cursor(0, &Phase::Entities(entity_key()));
        assert!(decode_cursor(&cur, 0, RowScope::from_bytes(8, [1u8; 16])).is_err());
        assert!(decode_cursor(&cur, 0, RowScope::from_bytes(7, [2u8; 16])).is_err());

        // And the same zero-scope forgery the statement phase refuses.
        let forged: ByTypeKey = (0, [0u8; 16], 0, [0u8; 16]);
        let cur = encode_cursor(0, &Phase::Entities(forged));
        assert!(matches!(
            decode_cursor(&cur, 0, caller_scope()).unwrap_err(),
            OpError::InvalidRequest(_)
        ));
    }

    /// A cursor minted before the entity phase existed names a position in a
    /// walk that no longer has that shape. It is refused as stale so the
    /// export restarts, rather than being read as a phase byte plus a short
    /// key.
    #[test]
    fn a_previous_version_cursor_is_stale() {
        let mut old = vec![1u8, 0u8];
        old.extend_from_slice(&key_to_bytes(&key()));
        assert!(decode_cursor(&old, 0, caller_scope()).is_err());
    }

    /// An unknown phase byte is refused rather than defaulted to a walk.
    #[test]
    fn an_unknown_phase_is_stale() {
        let mut cur = encode_cursor(0, &Phase::Statements(key()));
        cur[2] = 9;
        assert!(decode_cursor(&cur, 0, caller_scope()).is_err());
    }

    #[test]
    fn req_flags_maps_each_toggle() {
        let base = GraphFetchRequest {
            limit: 10,
            cursor: Vec::new(),
            include_statements: false,
            include_memories: false,
            include_memory_edges: false,
            include_tombstoned: false,
            act_as: None,
        };
        assert_eq!(req_flags(&base), 0);
        assert_eq!(
            req_flags(&GraphFetchRequest {
                include_statements: true,
                ..base.clone()
            }),
            FLAG_STATEMENTS
        );
        assert_eq!(
            req_flags(&GraphFetchRequest {
                include_memories: true,
                include_tombstoned: true,
                ..base.clone()
            }),
            FLAG_MEMORIES | FLAG_TOMBSTONED
        );
        assert_eq!(
            req_flags(&GraphFetchRequest {
                include_memories: true,
                include_memory_edges: true,
                ..base
            }),
            FLAG_MEMORIES | FLAG_MEMORY_EDGES
        );
    }

    /// Toggling the memory-edge layer mid-scroll must invalidate the cursor
    /// for the same reason the other layers do: the resumed page would
    /// belong to a differently-shaped export.
    #[test]
    fn cursor_rejects_memory_edge_toggle_mid_scroll() {
        let with = FLAG_MEMORIES | FLAG_MEMORY_EDGES;
        let cur = encode_cursor(with, &Phase::Statements(key()));
        assert_eq!(
            decode_cursor(&cur, with, caller_scope()).unwrap(),
            Phase::Statements(key())
        );
        assert!(decode_cursor(&cur, FLAG_MEMORIES, caller_scope()).is_err());

        let without = encode_cursor(FLAG_MEMORIES, &Phase::Statements(key()));
        assert!(decode_cursor(&without, with, caller_scope()).is_err());
    }

    /// The three node kinds this export emits each name a `GraphNodeKindWire`
    /// variant and are distinct. A byte this build cannot name decodes as
    /// `Unknown`, which a node the server itself produced must never be.
    #[test]
    fn exported_node_kinds_are_named_wire_variants() {
        let kinds = [
            GraphNodeKindWire::Entity,
            GraphNodeKindWire::Statement,
            GraphNodeKindWire::Memory,
        ];
        let mut seen = std::collections::HashSet::new();
        for k in kinds {
            let byte = k as u8;
            assert!(seen.insert(byte), "{k:?} duplicate wire byte {byte}");
            assert_ne!(k, GraphNodeKindWire::Unknown);
        }
        assert_eq!(seen.len(), 3);
    }

    /// Every builtin kind must map to its own wire byte, and none may
    /// collide with the four typed-graph edge bytes emitted by the same
    /// export. Without this a client could not tell `SimilarTo` from
    /// `FollowedBy` — the whole point of the layer.
    #[test]
    fn builtin_edge_kinds_have_distinct_non_colliding_wire_bytes() {
        let mut seen = std::collections::HashSet::new();
        for k in ALL_EDGE_KINDS {
            let byte = GraphEdgeKindWire::from(k) as u8;
            assert!(seen.insert(byte), "{k:?} duplicate wire byte {byte}");
            assert!(
                ![EDGE_RELATION, EDGE_FACT, EDGE_HAS_STATEMENT, EDGE_MENTIONS].contains(&byte),
                "{k:?} collides with a typed-graph edge byte"
            );
            assert!(!builtin_edge_label(k).is_empty());
        }
        assert_eq!(seen.len(), 8);
    }

    /// Symmetric kinds collapse onto one id-ordered representative, so the
    /// pair yields a single edge whichever endpoint the page reached first.
    /// Asymmetric kinds keep the stored direction.
    #[test]
    fn memory_edge_endpoints_canonicalise_only_symmetric_kinds() {
        let lo = MemoryId::pack(0, 1, 1);
        let hi = MemoryId::pack(0, 2, 1);
        assert!(lo.to_be_bytes() < hi.to_be_bytes());

        for k in [EdgeKind::SimilarTo, EdgeKind::Contradicts] {
            assert_eq!(memory_edge_endpoints(k, lo, hi, true), (lo, hi));
            assert_eq!(memory_edge_endpoints(k, lo, hi, false), (lo, hi));
            assert_eq!(memory_edge_endpoints(k, hi, lo, true), (lo, hi));
            assert_eq!(memory_edge_endpoints(k, hi, lo, false), (lo, hi));
        }
        for k in ALL_EDGE_KINDS.into_iter().filter(|k| !k.is_symmetric()) {
            // Anchor is the source when the row came from the forward table,
            // the target when it came from the reverse one.
            assert_eq!(memory_edge_endpoints(k, hi, lo, true), (hi, lo));
            assert_eq!(memory_edge_endpoints(k, hi, lo, false), (lo, hi));
        }
    }

    const ALL_EDGE_KINDS: [EdgeKind; 8] = [
        EdgeKind::Caused,
        EdgeKind::FollowedBy,
        EdgeKind::DerivedFrom,
        EdgeKind::SimilarTo,
        EdgeKind::Contradicts,
        EdgeKind::Supports,
        EdgeKind::References,
        EdgeKind::PartOf,
    ];

    #[test]
    fn snippet_truncates_long_text() {
        let short = "Sarah Chen";
        assert_eq!(snippet(short), short);
        let long: String = "x".repeat(200);
        let s = snippet(&long);
        assert!(s.chars().count() <= 81); // 80 + ellipsis
        assert!(s.ends_with('…'));
    }
}
