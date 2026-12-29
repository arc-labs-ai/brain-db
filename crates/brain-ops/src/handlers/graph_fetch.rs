//! `GRAPH_FETCH` handler — paginated export of the caller's typed graph.
//!
//! Not RECALL: no cue, no ranking, no relevance suppression. It walks the
//! caller's `(namespace, space)` typed-graph state and returns a page of
//! nodes + edges plus an opaque keyset cursor.
//!
//! ## One ordered sequence of rows
//!
//! The export is a single sequence of rows — a row is one node or one edge —
//! walked over the space's own `(namespace, space)`-prefixed indexes, in four
//! phases:
//!
//! 1. **Entities** — one node per live entity, in `ENTITY_BY_TYPE` order.
//! 2. **Relations** — for each entity in the same order, one edge per current
//!    relation it is the stored source of (a symmetric relation once, from its
//!    stored source), in edge-key order.
//! 3. **Statements** — `STATEMENTS_BY_SUBJECT` order. A statement whose object
//!    is another entity is one `Fact` edge; a statement with a value object,
//!    or whose object is its own subject, is a statement node plus its
//!    `HasStatement` edge (with `include_statements`). Current and contested
//!    claims are exported with their state.
//! 4. **Memories** (with `include_memories`) — `MEMORIES_BY_SCOPE` order: the
//!    memory node, then its `Mentions` edges, then (with
//!    `include_memory_edges`) its memory↔memory edges, symmetric kinds once
//!    per pair.
//!
//! A page holds at most `limit` rows and its cursor is the position of its
//! last row, so each row appears on exactly one page. An edge may name a node
//! delivered on another page; the client joins them by id.

use redb::ReadableTable;
use std::collections::BTreeMap;

use brain_core::nodes::relation::ValidityFilter;
use brain_core::{
    Currency, EdgeKind, EdgeKindRef, EntityId, MemoryId, NodeRef, StatementId, StatementObject,
    StatementValue, SubjectRef,
};
use brain_metadata::query_access::MemoryRead;
use brain_metadata::relation::ops::relation_contributor_admitted;
use brain_metadata::relation::types::relation_type_get;
use brain_metadata::schema::predicate::{predicate_get, predicate_surface};
use brain_metadata::statement::statement_get_scoped;
use brain_metadata::tables::edge::{walk_incoming, walk_outgoing};
use brain_metadata::tables::entity::{ByTypeKey, EntityMetadata, ENTITY_BY_TYPE_TABLE};
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_BY_SCOPE_TABLE};
use brain_metadata::tables::relation::relation_from_metadata;
use brain_metadata::tables::statement::STATEMENTS_BY_SUBJECT_TABLE;
use brain_metadata::TextReader;
use brain_metadata::{RowScope, RowVisibility, VersionRead};
use brain_protocol::ops::relation::{
    typed_relation_qualification, RelationIdentity, ValidityFilterWire,
};
use brain_protocol::shared::enums::ClaimStateWire;
use brain_protocol::{
    GraphEdge, GraphEdgeKindWire, GraphFetchRequest, GraphFetchResponseFrame, GraphNode,
    GraphNodeKindWire, GraphStatementRef,
};

use crate::error::OpError;

/// Most rows one page may hold.
const MAX_LIMIT: u32 = 500;

const FLAG_STATEMENTS: u8 = 0b0001;
const FLAG_MEMORIES: u8 = 0b0010;
const FLAG_TOMBSTONED: u8 = 0b0100;
const FLAG_MEMORY_EDGES: u8 = 0b1000;

/// `STATEMENTS_BY_SUBJECT` key: `(ns, space, subject, kind, predicate,
/// is_current, statement_id)`.
type StmtKey = (u32, [u8; 16], [u8; 16], u8, u32, u8, [u8; 16]);
/// `MEMORIES_BY_SCOPE` key: `(ns, space, memory_id)`.
type MemoryKey = (u32, [u8; 16], [u8; 16]);
/// A relation edge under its source entity: `(relation type, target, relation id)`.
type RelationEdgeKey = (u32, [u8; 16], [u8; 16]);
/// A memory's edge: `(wire edge kind, other endpoint, disambiguator)`.
type MemoryEdgeKey = (u8, [u8; 16], [u8; 16]);

/// What of a statement a page has delivered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StatementPart {
    /// Every row of the statement.
    Done,
    /// The statement node, not yet its `HasStatement` edge.
    Node,
}

/// What of a memory a page has delivered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemoryPart {
    /// The node, none of its edges.
    Node,
    /// The node and its edges up to and including this one.
    Edge(MemoryEdgeKey),
}

/// The position of one row in the export: a page resumes strictly after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Position {
    Entities(ByTypeKey),
    Relations(ByTypeKey, RelationEdgeKey),
    Statements(StmtKey, StatementPart),
    Memories(MemoryKey, MemoryPart),
}

const PHASE_ENTITIES: u8 = 0;
const PHASE_RELATIONS: u8 = 1;
const PHASE_STATEMENTS: u8 = 2;
const PHASE_MEMORIES: u8 = 3;

impl Position {
    const fn phase(&self) -> u8 {
        match self {
            Self::Entities(_) => PHASE_ENTITIES,
            Self::Relations(..) => PHASE_RELATIONS,
            Self::Statements(..) => PHASE_STATEMENTS,
            Self::Memories(..) => PHASE_MEMORIES,
        }
    }
}

/// One node or edge and the position after which the next page resumes.
enum Row {
    Node(GraphNode),
    Edge(GraphEdge),
}

/// The rows of one page. It gathers one row past `limit` so the page knows
/// whether another follows without a second walk.
struct Page<'k, 'pin> {
    keys: &'k dyn EntityKeys,
    scope: RowScope,
    include_statements: bool,
    include_memories: bool,
    include_memory_edges: bool,
    include_tombstoned: bool,
    versions: VersionRead<'pin>,
    memories: Option<MemoryRead<'pin>>,
    validity: ValidityFilter,
    capacity: usize,
    rows: Vec<(Row, Position)>,
    qnames: brain_metadata::EntityTypeQnames,
}

impl Page<'_, '_> {
    fn visibility(&self) -> RowVisibility {
        if self.include_tombstoned {
            RowVisibility::Retained
        } else {
            RowVisibility::Visible
        }
    }

    fn entity(&self, id: EntityId) -> Result<Option<EntityMetadata>, OpError> {
        Ok(self
            .versions
            .read_entity(id, self.visibility())
            .map_err(graph_read_error)?
            .filter(|row| row.merged_into().is_none() && !row.is_orphaned()))
    }

    fn memory(&self, id: MemoryId) -> Result<Option<MemoryMetadata>, OpError> {
        let Some(memories) = &self.memories else {
            return Ok(None);
        };
        Ok(memories
            .source(id, self.include_tombstoned)
            .map_err(graph_read_error)?
            .filter(|row| {
                row.subject()
                    .is_none_or(|subject| self.keys.holds_subject(subject))
            }))
    }

    fn full(&self) -> bool {
        self.rows.len() >= self.capacity
    }

    fn push(&mut self, row: Row, at: Position) {
        self.rows.push((row, at));
    }
}

/// GRAPH_FETCH of one store's read transaction: one page of `scope`'s typed
/// graph and the cursor that resumes it. `keys` names entities and opens the
/// text of every memory node on the page.
///
/// # Errors
/// InvalidRequest for a limit outside `1..=MAX_LIMIT`, memory edges without
/// memories, an empty or unbounded validity window, or a cursor that is stale
/// or minted for another scope; Internal for a row that does not read or a
/// memory text that does not open.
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
    let validity = req
        .validity
        .to_filter()
        .map_err(|e| OpError::InvalidRequest(format!("validity: {e}")))?;

    let shape = CursorShape {
        flags: req_flags(&req),
        validity: req.validity,
    };
    let resume = if req.cursor.is_empty() {
        None
    } else {
        Some(decode_cursor(&req.cursor, &shape, scope)?)
    };

    let mut page = Page {
        keys,
        scope,
        include_statements: req.include_statements,
        include_memories: req.include_memories,
        include_memory_edges: req.include_memory_edges,
        include_tombstoned: req.include_tombstoned,
        versions: VersionRead::open(rtxn, scope, None).map_err(graph_read_error)?,
        memories: req
            .include_memories
            .then(|| MemoryRead::open(rtxn, scope, None))
            .transpose()
            .map_err(graph_read_error)?,
        validity,
        capacity: req.limit as usize + 1,
        rows: Vec::new(),
        qnames: brain_metadata::EntityTypeQnames::new(),
    };
    let from_phase = resume.as_ref().map_or(PHASE_ENTITIES, Position::phase);

    if from_phase == PHASE_ENTITIES {
        let after = match resume {
            Some(Position::Entities(k)) => Some(k),
            _ => None,
        };
        entity_phase(rtxn, &mut page, after)?;
    }
    if from_phase <= PHASE_RELATIONS && !page.full() {
        let after = match resume {
            Some(Position::Relations(anchor, edge)) => Some((anchor, edge)),
            _ => None,
        };
        relation_phase(rtxn, &mut page, after)?;
    }
    if from_phase <= PHASE_STATEMENTS && !page.full() {
        let after = match resume {
            Some(Position::Statements(k, part)) => Some((k, part)),
            _ => None,
        };
        statement_phase(rtxn, &mut page, after)?;
    }
    if page.include_memories && !page.full() {
        let after = match resume {
            Some(Position::Memories(k, part)) => Some((k, part)),
            _ => None,
        };
        memory_phase(rtxn, &mut page, after)?;
    }

    let has_more = page.rows.len() > req.limit as usize;
    page.rows.truncate(req.limit as usize);
    let next_cursor = match (has_more, page.rows.last()) {
        (true, Some((_, at))) => encode_cursor(&shape, at),
        _ => Vec::new(),
    };
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for (row, _) in page.rows {
        match row {
            Row::Node(node) => nodes.push(node),
            Row::Edge(edge) => edges.push(edge),
        }
    }
    Ok(GraphFetchResponseFrame {
        nodes,
        edges,
        next_cursor,
        is_final: true,
    })
}

// ---------------------------------------------------------------------------
// Phases.
// ---------------------------------------------------------------------------

fn scope_entity_range(scope: RowScope) -> (ByTypeKey, ByTypeKey) {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    (
        (ns, space, 0, [0u8; 16]),
        (ns, space, u32::MAX, [0xffu8; 16]),
    )
}

/// Ascending keys of `scope`'s entities strictly after `after`.
fn entity_keys_after(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    after: Option<ByTypeKey>,
    mut visit: impl FnMut(ByTypeKey) -> Result<bool, OpError>,
) -> Result<(), OpError> {
    let by_type = rtxn
        .open_table(ENTITY_BY_TYPE_TABLE)
        .map_err(|e| OpError::Internal(format!("open entity_by_type: {e}")))?;
    let (lo, hi) = scope_entity_range(scope);
    let lower = match after {
        Some(k) if k >= lo => std::ops::Bound::Excluded(k),
        _ => std::ops::Bound::Included(lo),
    };
    for entry in by_type
        .range((lower, std::ops::Bound::Included(hi)))
        .map_err(|e| OpError::Internal(format!("entity range: {e}")))?
    {
        let (k, _) = entry.map_err(|e| OpError::Internal(format!("entity row: {e}")))?;
        let key = k.value();
        // Tenant wall: never trust a row's scope because the range was built from it.
        if key.0 != scope.namespace_id || key.1 != scope.space_id_bytes {
            continue;
        }
        if !visit(key)? {
            break;
        }
    }
    Ok(())
}

fn entity_phase(
    rtxn: &redb::ReadTransaction,
    page: &mut Page<'_, '_>,
    after: Option<ByTypeKey>,
) -> Result<(), OpError> {
    let scope = page.scope;
    entity_keys_after(rtxn, scope, after, |key| {
        if let Some(node) = entity_node(rtxn, page, EntityId::from_bytes(key.3))? {
            page.push(Row::Node(node), Position::Entities(key));
        }
        Ok(!page.full())
    })
}

fn relation_phase(
    rtxn: &redb::ReadTransaction,
    page: &mut Page<'_, '_>,
    after: Option<(ByTypeKey, RelationEdgeKey)>,
) -> Result<(), OpError> {
    let scope = page.scope;
    // The anchor a cursor stopped inside resumes past its last edge.
    if let Some((anchor, edge)) = after {
        relation_edges(rtxn, page, anchor, Some(edge))?;
        if page.full() {
            return Ok(());
        }
    }
    entity_keys_after(rtxn, scope, after.map(|(anchor, _)| anchor), |anchor| {
        relation_edges(rtxn, page, anchor, None)?;
        Ok(!page.full())
    })
}

/// The current relations `anchor` is the stored source of, after `after`.
fn relation_edges(
    rtxn: &redb::ReadTransaction,
    page: &mut Page<'_, '_>,
    anchor: ByTypeKey,
    after: Option<RelationEdgeKey>,
) -> Result<(), OpError> {
    let source = EntityId::from_bytes(anchor.3);
    if page.entity(source)?.is_none() {
        return Ok(());
    }
    let visibility = if page.include_tombstoned {
        RowVisibility::RetainedCurrent
    } else {
        RowVisibility::Current
    };
    let mut edges: BTreeMap<RelationEdgeKey, ()> = BTreeMap::new();
    for (kind, other, disamb, _) in walk_outgoing(rtxn, NodeRef::Entity(source), None)
        .map_err(|e| OpError::Internal(format!("walk relation: {e}")))?
    {
        let (EdgeKindRef::Typed(rt), NodeRef::Entity(target)) = (kind, other) else {
            continue;
        };
        edges.insert((rt.raw(), target.to_bytes(), disamb), ());
    }
    let lower = match after {
        Some(k) => std::ops::Bound::Excluded(k),
        None => std::ops::Bound::Unbounded,
    };
    for (&(rt_raw, target_bytes, disamb), ()) in edges.range((lower, std::ops::Bound::Unbounded)) {
        let id = brain_core::RelationId::from(disamb);
        let Some(meta) = page
            .versions
            .read_relation(id, visibility, page.validity)
            .map_err(graph_read_error)?
        else {
            continue;
        };
        let relation = relation_from_metadata(id, &meta);
        let target = EntityId::from_bytes(target_bytes);
        // Symmetric edges are exported once, from the stored source.
        if relation.superseded_by.is_some()
            || relation.from_entity != source
            || relation.to_entity != target
            || relation.relation_type.raw() != rt_raw
            || !relation_contributor_admitted(&meta, page.keys)
            || page.entity(target)?.is_none()
        {
            continue;
        }
        let Some(rt) = relation_type_get(rtxn, brain_core::RelationTypeId::from(rt_raw))
            .map_err(|e| OpError::Internal(format!("relation_type_get: {e}")))?
        else {
            continue;
        };
        let qname = rt.canonical();
        let open_label = meta.open_label();
        let label = open_label
            .as_ref()
            .map_or_else(|| qname.clone(), |l| l.text.clone());
        let qualification = typed_relation_qualification(meta.polarity(), meta.modality());
        let evidence = super::relation::relation_evidence(rtxn, &relation)?;
        page.push(
            Row::Edge(GraphEdge {
                from_id: source.to_bytes(),
                to_id: target_bytes,
                kind: GraphEdgeKindWire::Relation as u8,
                label,
                statement: None,
                relation: Some(RelationIdentity::of(&relation, qname, evidence)),
                polarity: Some(qualification.polarity),
                modality: Some(qualification.modality),
                recurrence: Some(qualification.recurrence),
            }),
            Position::Relations(anchor, (rt_raw, target_bytes, disamb)),
        );
        if page.full() {
            break;
        }
    }
    Ok(())
}

fn statement_phase(
    rtxn: &redb::ReadTransaction,
    page: &mut Page<'_, '_>,
    after: Option<(StmtKey, StatementPart)>,
) -> Result<(), OpError> {
    let by_subject = rtxn
        .open_table(STATEMENTS_BY_SUBJECT_TABLE)
        .map_err(|e| OpError::Internal(format!("open statements_by_subject: {e}")))?;
    let (ns, space) = (page.scope.namespace_id, page.scope.space_id_bytes);
    let lo: StmtKey = (ns, space, [0u8; 16], 0, 0, 0, [0u8; 16]);
    let hi: StmtKey = (
        ns,
        space,
        [0xffu8; 16],
        u8::MAX,
        u32::MAX,
        u8::MAX,
        [0xffu8; 16],
    );
    // A statement whose node a page delivered resumes with its edge.
    if let Some((key, StatementPart::Node)) = after {
        if let Some(rows) = statement_rows(rtxn, page, StatementId::from_bytes(key.6))? {
            if let Some(edge) = rows.edge {
                page.push(
                    Row::Edge(edge),
                    Position::Statements(key, StatementPart::Done),
                );
            }
        }
        if page.full() {
            return Ok(());
        }
    }
    let lower = match after {
        Some((k, _)) if k >= lo => std::ops::Bound::Excluded(k),
        _ => std::ops::Bound::Included(lo),
    };
    for entry in by_subject
        .range((lower, std::ops::Bound::Included(hi)))
        .map_err(|e| OpError::Internal(format!("statement range: {e}")))?
    {
        let (k, v) = entry.map_err(|e| OpError::Internal(format!("statement row: {e}")))?;
        let key = k.value();
        // Tenant wall (defence in depth).
        if key.0 != ns || key.1 != space {
            continue;
        }
        let Some(rows) = statement_rows(rtxn, page, StatementId::from_bytes(v.value()))? else {
            continue;
        };
        match (rows.node, rows.edge) {
            (Some(node), Some(edge)) => {
                page.push(
                    Row::Node(node),
                    Position::Statements(key, StatementPart::Node),
                );
                if page.full() {
                    break;
                }
                page.push(
                    Row::Edge(edge),
                    Position::Statements(key, StatementPart::Done),
                );
            }
            (None, Some(edge)) => {
                page.push(
                    Row::Edge(edge),
                    Position::Statements(key, StatementPart::Done),
                );
            }
            _ => {}
        }
        if page.full() {
            break;
        }
    }
    Ok(())
}

/// The rows one statement exports: a `Fact` edge, or a statement node and its
/// `HasStatement` edge. `None` when the statement is not exported.
struct StatementRows {
    node: Option<GraphNode>,
    edge: Option<GraphEdge>,
}

fn statement_rows(
    rtxn: &redb::ReadTransaction,
    page: &mut Page<'_, '_>,
    id: StatementId,
) -> Result<Option<StatementRows>, OpError> {
    let Some(stmt) = statement_get_scoped(
        &page.versions,
        id,
        page.keys,
        page.visibility(),
        page.validity,
    )
    .map_err(graph_read_error)?
    else {
        return Ok(None);
    };
    if !matches!(stmt.currency, Currency::Current | Currency::Contested) {
        return Ok(None);
    }
    let SubjectRef::Entity(subject) = stmt.subject else {
        return Ok(None);
    };
    if page.entity(subject)?.is_none() {
        return Ok(None);
    }
    let predicate = predicate_get(rtxn, stmt.predicate)
        .map_err(|e| OpError::Internal(format!("predicate_get: {e}")))?;
    let (qname, readable) = predicate.map_or_else(
        || (String::new(), String::new()),
        |p| {
            let readable = predicate_surface(&p.name).to_owned();
            (p.canonical(), readable)
        },
    );
    let state = ClaimStateWire::from(stmt.currency);
    let reference = GraphStatementRef {
        statement_id: id.to_bytes(),
        predicate: qname,
        state,
        polarity: brain_protocol::ops::statement::polarity_to_wire(stmt.polarity),
    };
    // An entity object other than the subject is an edge between two
    // entities. An object that is the subject itself joins nothing, so it is
    // exported like a value: a statement node naming the object.
    let value = match &stmt.object {
        StatementObject::Entity(object) if *object != subject => {
            if page.entity(*object)?.is_none() {
                return Ok(None);
            }
            return Ok(Some(StatementRows {
                node: None,
                edge: Some(statement_edge(
                    subject,
                    object.to_bytes(),
                    GraphEdgeKindWire::Fact,
                    readable,
                    reference,
                )),
            }));
        }
        StatementObject::Entity(object) => entity_label(rtxn, page.keys, *object)?,
        StatementObject::Value(value) => render_value(value),
        // Statement/Memory-referencing objects are provenance plumbing,
        // not entity-graph nodes.
        StatementObject::Statement(_) | StatementObject::Memory(_) => return Ok(None),
    };
    if !page.include_statements {
        return Ok(None);
    }
    Ok(Some(StatementRows {
        node: Some(GraphNode {
            id: id.to_bytes(),
            kind: GraphNodeKindWire::Statement as u8,
            label: format!("{readable}: {value}"),
            type_qname: None,
            entity_kind: None,
            state: Some(state),
        }),
        edge: Some(statement_edge(
            subject,
            id.to_bytes(),
            GraphEdgeKindWire::HasStatement,
            readable,
            reference,
        )),
    }))
}

fn statement_edge(
    subject: EntityId,
    to: [u8; 16],
    kind: GraphEdgeKindWire,
    label: String,
    reference: GraphStatementRef,
) -> GraphEdge {
    GraphEdge {
        from_id: subject.to_bytes(),
        to_id: to,
        kind: kind as u8,
        label,
        statement: Some(reference),
        relation: None,
        polarity: None,
        modality: None,
        recurrence: None,
    }
}

fn memory_phase(
    rtxn: &redb::ReadTransaction,
    page: &mut Page<'_, '_>,
    after: Option<(MemoryKey, MemoryPart)>,
) -> Result<(), OpError> {
    let texts = TextReader::open(rtxn, Some(page.keys), page.scope)
        .map_err(|e| OpError::Internal(format!("open texts: {e}")))?;
    // A memory a cursor stopped inside resumes past its last delivered row.
    if let Some((key, part)) = after {
        let memory = MemoryId::from_be_bytes(key.2);
        if page.memory(memory)?.is_some() {
            let edge_after = match part {
                MemoryPart::Node => None,
                MemoryPart::Edge(edge) => Some(edge),
            };
            memory_edges(rtxn, page, key, edge_after)?;
        }
        if page.full() {
            return Ok(());
        }
    }
    let members = rtxn
        .open_table(MEMORIES_BY_SCOPE_TABLE)
        .map_err(|e| OpError::Internal(format!("open memories_by_scope: {e}")))?;
    let (ns, space) = (page.scope.namespace_id, page.scope.space_id_bytes);
    let lo: MemoryKey = (ns, space, [0u8; 16]);
    let hi: MemoryKey = (ns, space, [0xffu8; 16]);
    let lower = match after {
        Some((k, _)) if k >= lo => std::ops::Bound::Excluded(k),
        _ => std::ops::Bound::Included(lo),
    };
    for entry in members
        .range((lower, std::ops::Bound::Included(hi)))
        .map_err(|e| OpError::Internal(format!("memory range: {e}")))?
    {
        let (k, _) = entry.map_err(|e| OpError::Internal(format!("memory row: {e}")))?;
        let key = k.value();
        if key.0 != ns || key.1 != space {
            continue;
        }
        let memory = MemoryId::from_be_bytes(key.2);
        let Some(row) = page.memory(memory)? else {
            continue;
        };
        // A memory with no text gets an empty label. A text that exists and
        // does not open refuses: a destroyed subject key must not read as a
        // memory without text.
        let label = texts
            .get_string_of_row(&row)
            .map_err(|e| OpError::Internal(format!("memory text: {e}")))?
            .map(|s| snippet(&s))
            .unwrap_or_default();
        page.push(
            Row::Node(GraphNode {
                id: key.2,
                kind: GraphNodeKindWire::Memory as u8,
                label,
                type_qname: None,
                entity_kind: None,
                state: None,
            }),
            Position::Memories(key, MemoryPart::Node),
        );
        if page.full() {
            break;
        }
        memory_edges(rtxn, page, key, None)?;
        if page.full() {
            break;
        }
    }
    Ok(())
}

/// The edges a memory exports after `after`: `Mentions` of live entities,
/// then (with `include_memory_edges`) memory↔memory edges. An asymmetric
/// edge belongs to its stored source; a symmetric one to the lower id of its
/// pair.
fn memory_edges(
    rtxn: &redb::ReadTransaction,
    page: &mut Page<'_, '_>,
    key: MemoryKey,
    after: Option<MemoryEdgeKey>,
) -> Result<(), OpError> {
    let memory = MemoryId::from_be_bytes(key.2);
    let mut edges: BTreeMap<MemoryEdgeKey, (EdgeKindRef, NodeRef)> = BTreeMap::new();
    for (kind, other, disamb, _) in walk_outgoing(rtxn, NodeRef::Memory(memory), None)
        .map_err(|e| OpError::Internal(format!("walk memory edges: {e}")))?
    {
        match (kind, other) {
            (EdgeKindRef::Mentions, NodeRef::Entity(entity)) => {
                edges.insert(
                    (GraphEdgeKindWire::Mentions as u8, entity.to_bytes(), disamb),
                    (kind, other),
                );
            }
            (EdgeKindRef::Builtin(edge_kind), NodeRef::Memory(far))
                if page.include_memory_edges =>
            {
                if edge_kind.is_symmetric() && far.to_be_bytes() < key.2 {
                    continue;
                }
                edges.insert(
                    (
                        GraphEdgeKindWire::from(edge_kind) as u8,
                        far.to_be_bytes(),
                        [0u8; 16],
                    ),
                    (kind, other),
                );
            }
            _ => {}
        }
    }
    if page.include_memory_edges {
        // A symmetric edge may be stored from the higher id only.
        for (kind, other, _, _) in walk_incoming(rtxn, NodeRef::Memory(memory), None)
            .map_err(|e| OpError::Internal(format!("walk memory edges: {e}")))?
        {
            if let (EdgeKindRef::Builtin(edge_kind), NodeRef::Memory(far)) = (kind, other) {
                if edge_kind.is_symmetric() && far.to_be_bytes() > key.2 {
                    edges.insert(
                        (
                            GraphEdgeKindWire::from(edge_kind) as u8,
                            far.to_be_bytes(),
                            [0u8; 16],
                        ),
                        (kind, other),
                    );
                }
            }
        }
    }
    let lower = match after {
        Some(k) => std::ops::Bound::Excluded(k),
        None => std::ops::Bound::Unbounded,
    };
    for (&edge_key, &(kind, other)) in edges.range((lower, std::ops::Bound::Unbounded)) {
        let edge = match (kind, other) {
            (EdgeKindRef::Mentions, NodeRef::Entity(entity)) => {
                if page.entity(entity)?.is_none() {
                    continue;
                }
                mention_edge(memory, entity)
            }
            (EdgeKindRef::Builtin(edge_kind), NodeRef::Memory(far)) => {
                // Tenant wall: the far memory may be another tenant's.
                if page.memory(far)?.is_none() {
                    continue;
                }
                memory_edge(edge_kind, memory, far)
            }
            _ => continue,
        };
        page.push(
            Row::Edge(edge),
            Position::Memories(key, MemoryPart::Edge(edge_key)),
        );
        if page.full() {
            break;
        }
    }
    Ok(())
}

fn mention_edge(memory: MemoryId, entity: EntityId) -> GraphEdge {
    GraphEdge {
        from_id: memory.to_be_bytes(),
        to_id: entity.to_bytes(),
        kind: GraphEdgeKindWire::Mentions as u8,
        label: String::new(),
        statement: None,
        relation: None,
        polarity: None,
        modality: None,
        recurrence: None,
    }
}

/// A memory↔memory edge from `anchor`, which owns it: its stored source, or
/// the lower id of a symmetric pair.
fn memory_edge(kind: EdgeKind, anchor: MemoryId, far: MemoryId) -> GraphEdge {
    GraphEdge {
        from_id: anchor.to_be_bytes(),
        to_id: far.to_be_bytes(),
        kind: GraphEdgeKindWire::from(kind) as u8,
        label: builtin_edge_label(kind).to_owned(),
        statement: None,
        relation: None,
        polarity: None,
        modality: None,
        recurrence: None,
    }
}

// ---------------------------------------------------------------------------
// Rows of the caller's scope.
// ---------------------------------------------------------------------------

/// The node of an exported entity: its readable name, open kind and declared
/// type. `None` for an entity the export leaves out.
fn entity_node(
    rtxn: &redb::ReadTransaction,
    page: &mut Page<'_, '_>,
    id: EntityId,
) -> Result<Option<GraphNode>, OpError> {
    let Some(meta) = page.entity(id)? else {
        return Ok(None);
    };
    let type_qname = page.qnames.resolve(rtxn, meta.entity_type_id);
    Ok(Some(GraphNode {
        id: id.to_bytes(),
        kind: GraphNodeKindWire::Entity as u8,
        label: entity_label(rtxn, page.keys, id)?,
        type_qname: (!type_qname.is_empty()).then_some(type_qname),
        entity_kind: meta.kind().map(|kind| kind.as_str().to_owned()),
        state: None,
    }))
}

/// What the entity's earliest surviving mention spells it; empty when no
/// readable mention names it.
fn entity_label(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<String, OpError> {
    Ok(
        brain_metadata::entity::ops::entity_rendered_name(rtxn, keys, id)
            .map_err(|e| OpError::Internal(format!("entity_rendered_name: {e}")))?
            .map_or_else(String::new, |n| n.canonical_name),
    )
}

fn graph_read_error(error: impl std::fmt::Display) -> OpError {
    OpError::Internal(format!("graph version: {error}"))
}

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
        EdgeKind::Supersedes => "supersedes",
        EdgeKind::ContinuedBy => "continued_by",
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
        StatementValue::Time(time) => time.to_string(),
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

// ---------------------------------------------------------------------------
// Cursor.
// ---------------------------------------------------------------------------

/// What a cursor binds besides its position: the layer toggles and the
/// validity filter. A cursor resumed under another shape is stale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CursorShape {
    flags: u8,
    validity: ValidityFilterWire,
}

/// `[flags(1)][validity(17)][phase(1)][position]`.
const SHAPE_LEN: usize = 1 + 17;
const ENTITY_KEY_LEN: usize = 4 + 16 + 4 + 16;
const STMT_KEY_LEN: usize = 4 + 16 + 16 + 1 + 4 + 1 + 16;
const MEMORY_KEY_LEN: usize = 4 + 16 + 16;
const EDGE_KEY_LEN: usize = 1 + 16 + 16;
const RELATION_EDGE_KEY_LEN: usize = 4 + 16 + 16;

fn req_flags(req: &GraphFetchRequest) -> u8 {
    (u8::from(req.include_statements) * FLAG_STATEMENTS)
        | (u8::from(req.include_memories) * FLAG_MEMORIES)
        | (u8::from(req.include_tombstoned) * FLAG_TOMBSTONED)
        | (u8::from(req.include_memory_edges) * FLAG_MEMORY_EDGES)
}

fn shape_bytes(shape: &CursorShape) -> [u8; SHAPE_LEN] {
    let mut out = [0u8; SHAPE_LEN];
    out[0] = shape.flags;
    let (tag, a, b) = match shape.validity {
        ValidityFilterWire::Any => (0u8, 0, 0),
        ValidityFilterWire::AsOf { at_unix_nanos } => (1, at_unix_nanos, 0),
        ValidityFilterWire::Window {
            from_unix_nanos,
            to_unix_nanos,
        } => (
            2 | u8::from(from_unix_nanos.is_some()) << 2 | u8::from(to_unix_nanos.is_some()) << 3,
            from_unix_nanos.unwrap_or(0),
            to_unix_nanos.unwrap_or(0),
        ),
    };
    out[1] = tag;
    out[2..10].copy_from_slice(&a.to_be_bytes());
    out[10..18].copy_from_slice(&b.to_be_bytes());
    out
}

fn put_entity_key(out: &mut Vec<u8>, (ns, space, type_id, eid): &ByTypeKey) {
    out.extend_from_slice(&ns.to_be_bytes());
    out.extend_from_slice(space);
    out.extend_from_slice(&type_id.to_be_bytes());
    out.extend_from_slice(eid);
}

fn put_stmt_key(out: &mut Vec<u8>, (ns, space, subj, kind, pred, is_current, sid): &StmtKey) {
    out.extend_from_slice(&ns.to_be_bytes());
    out.extend_from_slice(space);
    out.extend_from_slice(subj);
    out.push(*kind);
    out.extend_from_slice(&pred.to_be_bytes());
    out.push(*is_current);
    out.extend_from_slice(sid);
}

fn encode_cursor(shape: &CursorShape, at: &Position) -> Vec<u8> {
    let mut out = shape_bytes(shape).to_vec();
    out.push(at.phase());
    match at {
        Position::Entities(key) => put_entity_key(&mut out, key),
        Position::Relations(anchor, (rt, target, id)) => {
            put_entity_key(&mut out, anchor);
            out.extend_from_slice(&rt.to_be_bytes());
            out.extend_from_slice(target);
            out.extend_from_slice(id);
        }
        Position::Statements(key, part) => {
            put_stmt_key(&mut out, key);
            out.push(u8::from(*part == StatementPart::Node));
        }
        Position::Memories((ns, space, mid), part) => {
            out.extend_from_slice(&ns.to_be_bytes());
            out.extend_from_slice(space);
            out.extend_from_slice(mid);
            if let MemoryPart::Edge((kind, other, disamb)) = part {
                out.push(*kind);
                out.extend_from_slice(other);
                out.extend_from_slice(disamb);
            }
        }
    }
    out
}

/// Reads fixed-width fields off a cursor body.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_at_checked(N)?;
        self.0 = rest;
        head.try_into().ok()
    }
    fn u32(&mut self) -> Option<u32> {
        self.take::<4>().map(u32::from_be_bytes)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take::<1>().map(|[b]| b)
    }
    fn entity_key(&mut self) -> Option<ByTypeKey> {
        Some((self.u32()?, self.take()?, self.u32()?, self.take()?))
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Decode a continuation token minted by [`encode_cursor`] for `shape`,
/// verifying it names the caller's own `scope`. Every position leads with the
/// `(namespace, space)` of the index it ranges, so a cursor naming another
/// tenant is refused rather than used as a scan floor.
fn decode_cursor(cursor: &[u8], shape: &CursorShape, scope: RowScope) -> Result<Position, OpError> {
    let stale =
        || OpError::InvalidRequest("stale_cursor: layer toggles or validity changed".into());
    let malformed = || OpError::InvalidRequest("malformed cursor".into());
    let (head, body) = cursor.split_at_checked(SHAPE_LEN).ok_or_else(malformed)?;
    if head != shape_bytes(shape) {
        return Err(stale());
    }
    let (&phase, body) = body.split_first().ok_or_else(malformed)?;
    let mut r = Reader(body);
    let (position, (ns, space)) = match phase {
        PHASE_ENTITIES if body.len() == ENTITY_KEY_LEN => {
            let key = r.entity_key().ok_or_else(malformed)?;
            (Position::Entities(key), (key.0, key.1))
        }
        PHASE_RELATIONS if body.len() == ENTITY_KEY_LEN + RELATION_EDGE_KEY_LEN => {
            let key = r.entity_key().ok_or_else(malformed)?;
            let edge = (
                r.u32().ok_or_else(malformed)?,
                r.take().ok_or_else(malformed)?,
                r.take().ok_or_else(malformed)?,
            );
            (Position::Relations(key, edge), (key.0, key.1))
        }
        PHASE_STATEMENTS if body.len() == STMT_KEY_LEN + 1 => {
            let key: StmtKey = (
                r.u32().ok_or_else(malformed)?,
                r.take().ok_or_else(malformed)?,
                r.take().ok_or_else(malformed)?,
                r.u8().ok_or_else(malformed)?,
                r.u32().ok_or_else(malformed)?,
                r.u8().ok_or_else(malformed)?,
                r.take().ok_or_else(malformed)?,
            );
            let part = match r.u8().ok_or_else(malformed)? {
                0 => StatementPart::Done,
                1 => StatementPart::Node,
                _ => return Err(malformed()),
            };
            (Position::Statements(key, part), (key.0, key.1))
        }
        PHASE_MEMORIES
            if body.len() == MEMORY_KEY_LEN || body.len() == MEMORY_KEY_LEN + EDGE_KEY_LEN =>
        {
            let key: MemoryKey = (
                r.u32().ok_or_else(malformed)?,
                r.take().ok_or_else(malformed)?,
                r.take().ok_or_else(malformed)?,
            );
            let part = if r.is_empty() {
                MemoryPart::Node
            } else {
                MemoryPart::Edge((
                    r.u8().ok_or_else(malformed)?,
                    r.take().ok_or_else(malformed)?,
                    r.take().ok_or_else(malformed)?,
                ))
            };
            (Position::Memories(key, part), (key.0, key.1))
        }
        _ => return Err(malformed()),
    };
    if ns != scope.namespace_id || space != scope.space_id_bytes {
        return Err(OpError::InvalidRequest(
            "cursor does not belong to the caller's tenant".into(),
        ));
    }
    if matches!(position, Position::Memories(..)) && shape.flags & FLAG_MEMORIES == 0 {
        return Err(stale());
    }
    Ok(position)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caller_scope() -> RowScope {
        RowScope::from_bytes(7, [1u8; 16])
    }

    #[test]
    fn point_and_graph_reads_agree_on_scoped_versions() {
        use brain_core::{Entity, SessionId};
        use brain_metadata::entity::ops::{entity_put_named, normalize_name};
        use brain_metadata::tables::entity::{flags, EntityVersion};
        use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
        use brain_metadata::{MetadataDb, RecordStamp, VersionWriter};
        use brain_protocol::EntityGetRequest;

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("graph.redb")).unwrap();
        let scope = caller_scope();
        let keys = fixture_entity_keys();
        let id = EntityId::new();
        let write = db.write_txn().unwrap();
        let kind = brain_metadata::test_support::fixture_entity_type(
            &write,
            scope.namespace_id,
            "Artifact",
        );
        let entity = Entity::new_active(
            id,
            kind,
            "instrument".into(),
            normalize_name("instrument"),
            10,
        );
        entity_put_named(
            &write,
            &keys,
            scope,
            &entity,
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::from_raw(0),
            10,
        )
        .unwrap();
        {
            use brain_metadata::tables::entity::ENTITIES_TABLE;
            let table = write.open_table(ENTITIES_TABLE).unwrap();
            let mut row = table.get(id.to_bytes()).unwrap().unwrap().value();
            let mut versions = VersionWriter::open(&write, scope).unwrap();
            EntityVersion::publish(&mut versions, RecordStamp::new(10, 1, 0), &row).unwrap();
            row.flags |= flags::TOMBSTONED;
            EntityVersion::publish(&mut versions, RecordStamp::new(20, 2, 0), &row).unwrap();
        }
        write.commit().unwrap();
        let read = db.read_txn().unwrap();
        let point = |scope| {
            crate::handlers::entity::entity_get_in(
                &read,
                scope,
                &keys,
                EntityGetRequest {
                    entity_id: id.to_bytes(),
                    act_as: None,
                },
            )
        };
        let graph = |scope, include_tombstoned| {
            graph_fetch_in(
                &read,
                scope,
                &keys,
                GraphFetchRequest {
                    limit: 10,
                    cursor: Vec::new(),
                    include_statements: false,
                    include_memories: false,
                    include_memory_edges: false,
                    include_tombstoned,
                    validity: ValidityFilterWire::Any,
                    act_as: None,
                },
            )
            .unwrap()
        };
        assert!(
            point(scope).is_ok(),
            "inspection retains the entity identity"
        );
        assert!(graph(scope, false).nodes.is_empty());
        assert_eq!(graph(scope, true).nodes[0].id, id.to_bytes());
        let foreign = RowScope::from_bytes(scope.namespace_id, [2; 16]);
        assert!(matches!(point(foreign), Err(OpError::NotFound { .. })));
        assert!(graph(foreign, true).nodes.is_empty());
    }

    fn shape(flags: u8) -> CursorShape {
        CursorShape {
            flags,
            validity: ValidityFilterWire::Any,
        }
    }

    fn positions() -> Vec<Position> {
        let entity: ByTypeKey = (7, [1u8; 16], 3, [0xAB; 16]);
        let stmt: StmtKey = (7, [1u8; 16], [0xAB; 16], 3, 0x00C0_FFEE, 1, [0x42; 16]);
        let memory: MemoryKey = (7, [1u8; 16], [0x55; 16]);
        vec![
            Position::Entities(entity),
            Position::Relations(entity, (9, [2; 16], [3; 16])),
            Position::Statements(stmt, StatementPart::Done),
            Position::Statements(stmt, StatementPart::Node),
            Position::Memories(memory, MemoryPart::Node),
            Position::Memories(memory, MemoryPart::Edge((3, [4; 16], [5; 16]))),
        ]
    }

    #[test]
    fn every_cursor_position_round_trips() {
        let shape = shape(FLAG_MEMORIES | FLAG_STATEMENTS);
        for at in positions() {
            let cursor = encode_cursor(&shape, &at);
            assert_eq!(decode_cursor(&cursor, &shape, caller_scope()).unwrap(), at);
        }
    }

    #[test]
    fn a_cursor_resumed_under_another_shape_is_stale() {
        let minted = shape(FLAG_MEMORIES);
        let cursor = encode_cursor(&minted, &positions()[0]);
        for other in [
            shape(FLAG_MEMORIES | FLAG_MEMORY_EDGES),
            CursorShape {
                flags: FLAG_MEMORIES,
                validity: ValidityFilterWire::AsOf { at_unix_nanos: 5 },
            },
        ] {
            let err = decode_cursor(&cursor, &other, caller_scope()).unwrap_err();
            assert!(matches!(err, OpError::InvalidRequest(m) if m.contains("stale")));
        }
    }

    #[test]
    fn a_cursor_naming_another_tenant_is_refused() {
        let shape = shape(FLAG_MEMORIES);
        for at in positions() {
            let cursor = encode_cursor(&shape, &at);
            for scope in [
                RowScope::from_bytes(8, [1u8; 16]),
                RowScope::from_bytes(0, [0u8; 16]),
            ] {
                let err = decode_cursor(&cursor, &shape, scope).unwrap_err();
                assert!(matches!(err, OpError::InvalidRequest(m) if m.contains("tenant")));
            }
        }
    }

    #[test]
    fn a_truncated_or_unknown_phase_cursor_is_malformed() {
        let shape = shape(0);
        let cursor = encode_cursor(&shape, &positions()[0]);
        assert!(decode_cursor(&cursor[..cursor.len() - 1], &shape, caller_scope()).is_err());
        let mut unknown = cursor.clone();
        unknown[SHAPE_LEN] = 9;
        assert!(decode_cursor(&unknown, &shape, caller_scope()).is_err());
    }

    #[test]
    fn builtin_edge_kinds_have_distinct_non_colliding_wire_bytes() {
        let typed = [
            GraphEdgeKindWire::Relation as u8,
            GraphEdgeKindWire::Fact as u8,
            GraphEdgeKindWire::HasStatement as u8,
            GraphEdgeKindWire::Mentions as u8,
        ];
        let mut seen = std::collections::HashSet::new();
        for k in [
            EdgeKind::Caused,
            EdgeKind::FollowedBy,
            EdgeKind::DerivedFrom,
            EdgeKind::SimilarTo,
            EdgeKind::Contradicts,
            EdgeKind::Supports,
            EdgeKind::References,
            EdgeKind::PartOf,
            EdgeKind::Supersedes,
            EdgeKind::ContinuedBy,
        ] {
            let byte = GraphEdgeKindWire::from(k) as u8;
            assert!(seen.insert(byte), "{k:?} duplicate wire byte {byte}");
            assert!(!typed.contains(&byte), "{k:?} collides with a typed edge");
            assert!(!builtin_edge_label(k).is_empty());
        }
    }

    #[test]
    fn snippet_truncates_long_text() {
        assert_eq!(snippet("Sarah Chen"), "Sarah Chen");
        let s = snippet(&"x".repeat(200));
        assert!(s.chars().count() <= 81);
        assert!(s.ends_with('…'));
    }
}
