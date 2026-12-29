//! Exact-space relation reads and relation-create request validation.

use brain_core::nodes::relation::{ValidityFilter, ValidityInterval};
use brain_core::{Cardinality, EntityId, MemoryId, Relation, RelationId, RelationTypeId};
use brain_metadata::relation::filter::RelationFilter;
use brain_metadata::relation::ops::{relation_get_scoped, relation_page, RelationOpError};
use brain_metadata::relation::qnames::RelationTypeQnames;
use brain_metadata::relation::traversal::{
    traverse, QualifiedEdges, StepDirection, TraversalConfig, TraversalDirection, MAX_DEPTH,
};
use brain_metadata::relation::types::relation_type_lookup_by_qname;
use brain_metadata::schema::store::schema_active;
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::{AssertionProjection, DeclScope, RowVisibility, VersionRead};
use brain_protocol::ops::relation::{
    typed_relation_qualification, RelationEvidence, RelationIdentity, StepDirectionWire,
    ValidityFilterWire, MAX_RELATION_EVIDENCE_SOURCES,
};
use brain_protocol::{
    RelationCreateRequest, RelationGetRequest, RelationGetResponse, RelationListFromRequest,
    RelationListFromResponseFrame, RelationListToRequest, RelationListToResponseFrame,
    RelationTraverseRequest, RelationTraverseResponseFrame, RelationView, TraversalNodeWire,
    TraversalPathWire, TraversalStepWire,
};

use crate::error::OpError;
use crate::handlers::entity::EntityCaptions;
use crate::handlers::limits::{check_byte_len, QNAME_MAX_BYTES, RELATION_PROPERTIES_MAX_BYTES};
use crate::metrics::read_degrade::{global as read_degrade_metrics, ReadDegradeReason};

const LIST_LIMIT_MAX: u32 = 1000;
const TRAVERSE_MAX_NODES: u32 = 1000;

// Upper bound on the `relation_types` filter of a traverse request. Each
// entry costs a per-qname schema-registry lookup, so cap the count to
// bound per-request I/O against a crafted payload. Mirrors RECALL's
// `MAX_PREDICATE_FILTER` rationale.
const MAX_RELATION_TYPE_FILTER: usize = 256;

/// relation's properties opened under `keys`. `follow_supersession` answers
/// RELATION_GET of one store's read transaction, walled to `scope`, with the
/// relation's properties opened under `keys`. `follow_supersession` answers
/// with the head of the relation's supersession chain.
///
/// # Errors
/// NotFound for an absent relation and for one another `(namespace, space)`
/// owns; PermanentFault for properties that do not open or a dangling chain;
/// SupersessionChainCycle for a chain over its hop cap.
pub fn relation_get_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: RelationGetRequest,
) -> Result<RelationGetResponse, OpError> {
    let id = RelationId::from(req.relation_id);

    let versions = VersionRead::open(rtxn, scope, None)
        .map_err(RelationOpError::from)
        .map_err(map_relation_op_error)?;
    let read = |id| {
        relation_get_scoped(&versions, scope, id, keys).map_err(|error| match error {
            RelationOpError::Properties(cause) => OpError::PermanentFault(cause.to_string()),
            other => map_relation_op_error(other),
        })
    };
    let current = read(id)?.ok_or_else(|| map_relation_op_error(RelationOpError::NotFound(id)))?;
    let (mut current, returned_via_supersession) = if req.follow_supersession {
        resolve_supersession_head(read, id, current)?
    } else {
        (current, false)
    };
    let properties = std::mem::take(&mut current.properties_blob);
    let mut view = project_view(
        rtxn,
        &mut RelationTypeQnames::new(),
        &mut EntityCaptions::new(keys, scope),
        &current,
    )?;
    view.properties_blob = properties;
    Ok(RelationGetResponse {
        relation: view,
        returned_via_supersession,
    })
}

/// RELATION_LIST_FROM of one store's read transaction: one keyset page of
/// `scope`'s relations leaving `from_entity` that pass the type, label and
/// validity filters, each edge's endpoints captioned from the same snapshot
/// with names opened by `keys`.
///
/// # Errors
/// InvalidRequest for an empty or unbounded validity window, a limit outside
/// `1..=1000`, a malformed type filter or label, or a cursor that is stale or
/// minted for another scope;
/// RelationTypeNotInSchema for an undeclared type under an active schema.
pub fn relation_list_from_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: RelationListFromRequest,
) -> Result<RelationListFromResponseFrame, OpError> {
    let filter = list_filter(req.validity, &req.label_filter)?;
    let (items, count, next_cursor) = run_list(
        rtxn,
        scope,
        &mut EntityCaptions::new(keys, scope),
        EntityId::from(req.from_entity),
        &req.relation_type_filter,
        &filter,
        (req.validity, &req.label_filter),
        req.include_superseded,
        req.include_tombstoned,
        req.limit,
        &req.cursor,
        /* from_side */ true,
    )?;
    Ok(RelationListFromResponseFrame {
        items,
        next_cursor,
        cumulative_count: count,
        is_final: true,
    })
}

/// RELATION_LIST_TO of one store's read transaction: one keyset page of
/// `scope`'s relations arriving at `to_entity`, captioned as
/// [`relation_list_from_in`] captions them.
///
/// # Errors
/// As [`relation_list_from_in`].
pub fn relation_list_to_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: RelationListToRequest,
) -> Result<RelationListToResponseFrame, OpError> {
    let filter = list_filter(req.validity, &req.label_filter)?;
    let (items, count, next_cursor) = run_list(
        rtxn,
        scope,
        &mut EntityCaptions::new(keys, scope),
        EntityId::from(req.to_entity),
        &req.relation_type_filter,
        &filter,
        (req.validity, &req.label_filter),
        req.include_superseded,
        req.include_tombstoned,
        req.limit,
        &req.cursor,
        /* from_side */ false,
    )?;
    Ok(RelationListToResponseFrame {
        items,
        next_cursor,
        cumulative_count: count,
        is_final: true,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_list(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    captions: &mut EntityCaptions<'_>,
    entity: EntityId,
    type_filter: &str,
    edge_filter: &RelationFilter,
    edge_filter_wire: (ValidityFilterWire, &str),
    include_superseded: bool,
    include_tombstoned: bool,
    limit: u32,
    cursor: &[u8],
    from_side: bool,
) -> Result<(Vec<RelationView>, u32, Vec<u8>), OpError> {
    if limit == 0 || limit > LIST_LIMIT_MAX {
        return Err(OpError::InvalidRequest("limit must be in 1..=1000".into()));
    }
    let filter_sig = relation_list_filter_signature(
        type_filter,
        edge_filter_wire,
        include_superseded,
        include_tombstoned,
        from_side,
    );
    let resume_key = decode_relation_cursor(cursor, scope, &filter_sig, entity)?;
    let caller_space = scope.space_id_bytes;

    let relation_type = if type_filter.is_empty() {
        None
    } else {
        validate_qname(type_filter)?;
        let (ns, name) = split_qname(type_filter)?;
        // Schema-strict: unknown qname → PredicateNotInSchema-style
        // error. Schemaless: short-circuit with empty result set (no
        // matching rows are possible).
        let active_version = schema_active(rtxn, DeclScope::space(ns, caller_space))
            .map_err(|e| OpError::Internal(format!("schema_active: {e}")))?;
        match relation_type_lookup_by_qname(rtxn, DeclScope::space(ns, caller_space), name)
            .map_err(OpError::from)?
        {
            Some(rt) => Some(rt.id),
            None => {
                if let Some(version) = active_version {
                    return Err(OpError::RelationTypeNotInSchema {
                        type_name: type_filter.to_string(),
                        namespace: ns.to_string(),
                        version,
                    });
                }
                return Ok((Vec::new(), 0, Vec::new()));
            }
        }
    };

    let versions = VersionRead::open(rtxn, scope, None)
        .map_err(RelationOpError::from)
        .map_err(map_relation_op_error)?;
    let visibility = match (!include_superseded, include_tombstoned) {
        (true, _) => RowVisibility::Current,
        (false, true) => RowVisibility::Retained,
        (false, false) => RowVisibility::Visible,
    };
    let page = relation_page(
        rtxn,
        &versions,
        entity,
        (relation_type, edge_filter, captions.keys()),
        visibility,
        (resume_key, limit as usize),
        from_side,
    )
    .map_err(map_relation_op_error)?;
    let mut qnames = RelationTypeQnames::new();
    let out = page
        .rows
        .iter()
        .map(|row| project_view(rtxn, &mut qnames, captions, row))
        .collect::<Result<Vec<_>, _>>()?;
    let next_cursor = page
        .last_key
        .filter(|_| page.has_more)
        .map_or_else(Vec::new, |key| {
            encode_relation_cursor(scope, &filter_sig, &key)
        });
    let count = out.len() as u32;
    Ok((out, count, next_cursor))
}

// ---------------------------------------------------------------------------
// RELATION_LIST_{FROM,TO} keyset-pagination cursor.
//
// Opaque bytes on the wire (a `bytes` field — the manifest is unchanged
// and no SDK parses it). Carries the owning scope (tenant reject), a
// signature of the query filters + direction (a mid-pagination change or
// a from/to mixup fails closed), and the raw edge-table key of the last
// row so the next page seeks strictly past it in-store.
// ---------------------------------------------------------------------------

/// `namespace_id(4) + space_id(16) + filter_sig(8)` then the
/// variable-length raw edge key.
const RELATION_CURSOR_HEADER: usize = 4 + 16 + 8;
fn relation_list_filter_signature(
    type_filter: &str,
    (validity, label): (ValidityFilterWire, &str),
    include_superseded: bool,
    include_tombstoned: bool,
    from_side: bool,
) -> [u8; 8] {
    let mut h = blake3::Hasher::new();
    h.update(&(type_filter.len() as u32).to_le_bytes());
    h.update(type_filter.as_bytes());
    h.update(&(label.len() as u32).to_le_bytes());
    h.update(label.as_bytes());
    let (tag, a, b) = match validity {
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
    h.update(&[tag]);
    h.update(&a.to_le_bytes());
    h.update(&b.to_le_bytes());
    h.update(&[
        u8::from(include_superseded),
        u8::from(include_tombstoned),
        u8::from(from_side),
    ]);
    let full = h.finalize();
    let mut out = [0u8; 8];
    out.copy_from_slice(&full.as_bytes()[..8]);
    out
}

fn encode_relation_cursor(scope: brain_metadata::RowScope, sig: &[u8; 8], key: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(RELATION_CURSOR_HEADER + key.len());
    out.extend_from_slice(&scope.namespace_id.to_le_bytes());
    out.extend_from_slice(&scope.space_id_bytes);
    out.extend_from_slice(sig);
    out.extend_from_slice(key);
    out
}

fn decode_relation_cursor<'a>(
    cursor: &'a [u8],
    scope: brain_metadata::RowScope,
    sig: &[u8; 8],
    anchor: EntityId,
) -> Result<Option<&'a [u8]>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    if cursor.len() <= RELATION_CURSOR_HEADER {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    let mut ns = [0u8; 4];
    ns.copy_from_slice(&cursor[..4]);
    if u32::from_le_bytes(ns) != scope.namespace_id || cursor[4..20] != scope.space_id_bytes {
        return Err(OpError::InvalidRequest(
            "cursor does not belong to the caller's tenant".into(),
        ));
    }
    if cursor[20..28] != *sig {
        return Err(OpError::InvalidRequest(
            "stale_cursor: filters changed between pages".into(),
        ));
    }
    let raw = &cursor[RELATION_CURSOR_HEADER..];
    let key = brain_metadata::tables::edge::EdgeKey::decode(raw)
        .map_err(|_| OpError::InvalidRequest("malformed cursor".into()))?;
    if key.from != brain_core::NodeRef::Entity(anchor)
        || !matches!(key.kind, brain_core::EdgeKindRef::Typed(_))
        || !matches!(key.to, brain_core::NodeRef::Entity(_))
    {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    Ok(Some(raw))
}

#[cfg(test)]
mod cursor_tests {
    use super::{decode_relation_cursor, encode_relation_cursor};
    use brain_core::{EdgeKindRef, EntityId, NodeRef};
    use brain_metadata::{tables::edge::EdgeKey, RowScope};

    #[test]
    fn relation_cursor_rejects_a_truncated_key() {
        let scope = RowScope::from_bytes(1, [2; 16]);
        let anchor = EntityId::from_bytes([3; 16]);
        let sig = [4; 8];
        let key = EdgeKey {
            from: NodeRef::Entity(anchor),
            kind: EdgeKindRef::Typed(1.into()),
            to: NodeRef::Entity(EntityId::from_bytes([5; 16])),
            disambiguator: [6; 16],
        }
        .encode();
        let cursor = encode_relation_cursor(scope, &sig, &key);
        assert_eq!(
            decode_relation_cursor(&cursor, scope, &sig, anchor).unwrap(),
            Some(key.as_slice())
        );
        assert!(decode_relation_cursor(&cursor[..cursor.len() - 1], scope, &sig, anchor).is_err());
    }
}

/// RELATION_TRAVERSE of one store's read transaction: the paths from
/// `start_entity` over `scope`'s current relations that pass the type,
/// label and validity filters, bounded by depth and node count, with every
/// entity on them named under `keys`.
///
/// # Errors
/// InvalidRequest for an empty or unbounded validity window, a depth, node
/// count, filter size or direction out of range, or a malformed type or
/// label; RelationTypeNotInSchema for an undeclared type under an active
/// schema.
pub fn relation_traverse_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: RelationTraverseRequest,
    now_unix_nanos: u64,
) -> Result<RelationTraverseResponseFrame, OpError> {
    relation_traverse(rtxn, scope, keys, req, now_unix_nanos)
}

fn relation_traverse(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: RelationTraverseRequest,
    now_unix_nanos: u64,
) -> Result<RelationTraverseResponseFrame, OpError> {
    if req.max_depth == 0 || req.max_depth > MAX_DEPTH as u32 {
        return Err(OpError::InvalidRequest(format!(
            "max_depth must be in 1..={MAX_DEPTH}"
        )));
    }
    if req.max_nodes == 0 || req.max_nodes > TRAVERSE_MAX_NODES {
        return Err(OpError::InvalidRequest(format!(
            "max_nodes must be in 1..={TRAVERSE_MAX_NODES}"
        )));
    }
    if req.relation_types.len() > MAX_RELATION_TYPE_FILTER {
        return Err(OpError::InvalidRequest(format!(
            "relation_types must have <= {MAX_RELATION_TYPE_FILTER} entries"
        )));
    }
    if req.labels.len() > MAX_RELATION_TYPE_FILTER {
        return Err(OpError::InvalidRequest(format!(
            "labels must have <= {MAX_RELATION_TYPE_FILTER} entries"
        )));
    }
    for label in &req.labels {
        validate_label(label)?;
    }
    let validity = req
        .validity
        .to_filter()
        .map_err(|e| OpError::InvalidRequest(format!("validity: {e}")))?;
    let direction = match req.direction {
        0 => TraversalDirection::Outgoing,
        1 => TraversalDirection::Incoming,
        2 => TraversalDirection::Both,
        other => {
            return Err(OpError::InvalidRequest(format!(
                "direction must be 0..=2; got {other}"
            )));
        }
    };

    let caller_space = scope.space_id_bytes;

    // Resolve type qnames → ids. Same dispatch as LIST: schemaless
    // unknown qnames just contribute zero matches; schema-strict
    // mode surfaces the typo to the client.
    let mut type_ids: Vec<RelationTypeId> = Vec::with_capacity(req.relation_types.len());
    let mut unknown_types = 0usize;
    for qname in &req.relation_types {
        validate_qname(qname)?;
        let (ns, name) = split_qname(qname)?;
        let active_version = schema_active(rtxn, DeclScope::space(ns, caller_space))
            .map_err(|e| OpError::Internal(format!("schema_active: {e}")))?;
        match relation_type_lookup_by_qname(rtxn, DeclScope::space(ns, caller_space), name)
            .map_err(OpError::from)?
        {
            Some(rt) => type_ids.push(rt.id),
            None => {
                if let Some(version) = active_version {
                    return Err(OpError::RelationTypeNotInSchema {
                        type_name: qname.clone(),
                        namespace: ns.to_string(),
                        version,
                    });
                }
                // Schemaless: no rows can match this qname.
                unknown_types += 1;
            }
        }
    }

    let start = EntityId::from(req.start_entity);
    let mut nodes = vec![traversal_node(rtxn, scope, keys, start)?];
    // Every named type is unknown to a schemaless space: no edge can match.
    if !req.relation_types.is_empty() && unknown_types == req.relation_types.len() {
        return Ok(RelationTraverseResponseFrame {
            paths: Vec::new(),
            nodes,
            total_paths: 0,
            truncated: false,
            is_final: true,
        });
    }

    // A plan comes to pass by the instant the walk is judged at: the as-of
    // instant when the request names one, else the time of the read.
    let qualified = if req.include_qualified {
        QualifiedEdges::Every
    } else {
        QualifiedEdges::ComeToPassBy(match validity {
            ValidityFilter::AsOf(at) => at,
            _ => now_unix_nanos,
        })
    };
    let config = TraversalConfig {
        max_depth: req.max_depth as u8,
        max_nodes: req.max_nodes,
        current_only: !req.include_superseded,
        filter: RelationFilter::new(validity, &req.labels),
        qualified,
    };
    let outcome = traverse(rtxn, scope, start, &type_ids, direction, &config)
        .map_err(map_relation_op_error)?;

    // Resolve type ids to canonical strings for the wire shape. One
    // resolver for the whole walk: a traversal crosses many edges over
    // few distinct types, and a step whose type row has gone must not
    // sink the paths around it.
    let mut qnames = RelationTypeQnames::new();
    let mut identities = std::collections::HashMap::new();
    let versions = VersionRead::open(rtxn, scope, None)
        .map_err(RelationOpError::from)
        .map_err(map_relation_op_error)?;
    let mut path_wires = Vec::with_capacity(outcome.paths.len());
    for p in outcome.paths {
        // A path reaches one new entity: its last step's end.
        if let Some(end) = p.end() {
            nodes.push(traversal_node(rtxn, scope, keys, end)?);
        }
        let mut steps = Vec::with_capacity(p.steps.len());
        for s in p.steps {
            let identity = match identities.get(&s.relation_id) {
                Some(identity) => Clone::clone(identity),
                None => {
                    let relation = versions
                        .read_relation(s.relation_id, RowVisibility::Visible, ValidityFilter::Any)
                        .map_err(RelationOpError::from)
                        .map_err(map_relation_op_error)?
                        .map(|row| {
                            brain_metadata::tables::relation::relation_from_metadata(
                                s.relation_id,
                                &row,
                            )
                        })
                        .ok_or_else(|| {
                            map_relation_op_error(RelationOpError::NotFound(s.relation_id))
                        })?;
                    let identity = relation_identity(rtxn, &mut qnames, &relation)?;
                    identities.insert(s.relation_id, identity.clone());
                    identity
                }
            };
            let qualification = typed_relation_qualification(s.polarity, s.modality);
            steps.push(TraversalStepWire {
                identity,
                from: s.from.to_bytes(),
                to: s.to.to_bytes(),
                direction: match s.direction {
                    StepDirection::Forward => StepDirectionWire::Forward,
                    StepDirection::Reverse => StepDirectionWire::Reverse,
                },
                polarity: qualification.polarity,
                modality: qualification.modality,
                recurrence: qualification.recurrence,
                depth: s.depth as u32,
            });
        }
        path_wires.push(TraversalPathWire { steps });
    }

    Ok(RelationTraverseResponseFrame {
        total_paths: path_wires.len() as u32,
        paths: path_wires,
        nodes,
        truncated: outcome.truncated,
        is_final: true,
    })
}

/// One entity of a traversal, named and kinded. An entity row that is gone
/// still appears, unnamed and without a kind, so no step names an id the
/// reply does not describe.
fn traversal_node(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<TraversalNodeWire, OpError> {
    let entity = brain_metadata::entity::ops::entity_get_scoped(
        rtxn,
        scope,
        keys,
        id,
        RowVisibility::Visible,
    )?
    .map(|(entity, _)| entity);
    Ok(TraversalNodeWire {
        entity_id: id.to_bytes(),
        name: entity.as_ref().and_then(|e| e.canonical_name.clone()),
        kind: entity
            .and_then(|e| e.kind)
            .map(|kind| kind.as_str().to_owned()),
    })
}

/// The edge filter of a relation list.
fn list_filter(validity: ValidityFilterWire, label: &str) -> Result<RelationFilter, OpError> {
    let validity = validity
        .to_filter()
        .map_err(|e| OpError::InvalidRequest(format!("validity: {e}")))?;
    if label.is_empty() {
        return Ok(RelationFilter::new::<&str>(validity, &[]));
    }
    validate_label(label)?;
    Ok(RelationFilter::new(validity, &[label]))
}

/// A label filter names wording: non-empty and as short as a qname.
fn validate_label(label: &str) -> Result<(), OpError> {
    if label.trim().is_empty() {
        return Err(OpError::InvalidRequest("label must be non-empty".into()));
    }
    check_byte_len("label", label.len(), QNAME_MAX_BYTES)
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// Hop cap for the `RELATION_GET` supersession walk.
///
/// A relation chain gains one row for every correction to the same edge.
/// Relation history is retained without a substrate-level chain length
/// limit, so the cap is deliberately well above any plausible correcting
/// workload while converting corrupted state into bounded point reads in
/// one transaction instead of an endless non-yielding loop.
const RELATION_SUPERSESSION_MAX_HOPS: usize = 1024;

/// Walk `superseded_by` from `start` to the head of its supersession
/// chain, returning the head row and whether any hop was taken.
///
/// Returns [`OpError::SupersessionChainCycle`] if the chain is longer
/// than [`RELATION_SUPERSESSION_MAX_HOPS`]. A write path cannot create
/// such a cycle, but a bounded failure prevents malformed state from
/// spinning forever inside a read that never yields to the executor.
fn resolve_supersession_head(
    read: impl Fn(RelationId) -> Result<Option<Relation>, OpError>,
    anchor: RelationId,
    start: Relation,
) -> Result<(Relation, bool), OpError> {
    let mut current = start;
    let mut followed = false;
    for _ in 0..=RELATION_SUPERSESSION_MAX_HOPS {
        let Some(succ) = current.superseded_by else {
            return Ok((current, followed));
        };
        followed = true;
        current = read(succ)?.ok_or_else(|| {
            OpError::PermanentFault(format!("chain dangling at {succ:?} from {anchor:?}"))
        })?;
    }
    Err(OpError::SupersessionChainCycle {
        what: "relation",
        detail: format!("{anchor:?}"),
    })
}

fn validate_qname(q: &str) -> Result<(), OpError> {
    if q.is_empty() {
        return Err(OpError::InvalidRequest(
            "relation_type must be non-empty".into(),
        ));
    }
    check_byte_len("relation_type qname", q.len(), QNAME_MAX_BYTES)?;
    if !q.contains(':') {
        return Err(OpError::InvalidRequest(
            "relation_type must use \"namespace:name\" form".into(),
        ));
    }
    Ok(())
}

/// Checks the relation name or open surface and definition, bounded confidence
/// and properties, and validity interval before reading the store.
///
/// # Errors
/// `InvalidRequest` or `InvalidField` naming the offending field.
pub fn validate_relation_create_request(req: &RelationCreateRequest) -> Result<(), OpError> {
    relation_create_interval(req).map(|_| ())
}

/// The validity interval of a well-formed RELATION_CREATE.
fn relation_create_interval(req: &RelationCreateRequest) -> Result<ValidityInterval, OpError> {
    if let Some(definition) = &req.definition {
        use brain_core::nodes::assertion::{MAX_PREDICATE_GLOSS_BYTES, MAX_PREDICATE_SPAN_BYTES};
        check_byte_len(
            "relation_type surface",
            req.relation_type.len(),
            MAX_PREDICATE_SPAN_BYTES,
        )?;
        check_byte_len(
            "relation definition",
            definition.len(),
            MAX_PREDICATE_GLOSS_BYTES,
        )?;
        for value in [&req.relation_type, definition] {
            if value.is_empty() || value.trim() != value || value.chars().any(char::is_control) {
                return Err(OpError::InvalidRequest(
                    "relation surface and definition must be non-empty, trimmed text".into(),
                ));
            }
        }
    } else {
        validate_qname(&req.relation_type)?;
    }
    if req.confidence.is_nan() || !(0.0..=1.0).contains(&req.confidence) {
        return Err(OpError::InvalidRequest(
            "confidence must be in [0, 1] and not NaN".into(),
        ));
    }
    check_byte_len(
        "properties_blob",
        req.properties_blob.len(),
        RELATION_PROPERTIES_MAX_BYTES,
    )?;
    ValidityInterval::new(
        (req.valid_from_unix_nanos != 0).then_some(req.valid_from_unix_nanos),
        (req.valid_to_unix_nanos != 0).then_some(req.valid_to_unix_nanos),
    )
    .map_err(|err| OpError::InvalidField {
        field: "valid_to_unix_nanos".into(),
        expected: Some(format!("greater than {}", req.valid_from_unix_nanos)),
        actual: Some(req.valid_to_unix_nanos.to_string()),
        reason: err.to_string(),
    })
}

fn split_qname(q: &str) -> Result<(&str, &str), OpError> {
    q.split_once(':')
        .ok_or_else(|| OpError::InvalidRequest("relation_type missing ':' separator".into()))
}

/// Project a brain-core `Relation` to a wire `RelationView` by
/// resolving the `RelationTypeId` to its canonical qname string and
/// captioning both endpoints with `captions`.
///
/// `qnames` is the caller's resolver, shared across a page. It memoises
/// the registry, so a projection loop costs one lookup per DISTINCT
/// relation type rather than one per row, and it names an unresolvable
/// type with the empty sentinel instead of failing. One edge whose type
/// row has gone would otherwise deny the caller every healthy edge
/// beside it.
///
/// The empty qname is unambiguous on this surface: `validate_qname`
/// rejects an empty `relation_type` on every write, so no healthy edge
/// can carry one, and a client reading it knows the vocabulary behind
/// the edge is gone rather than absent by design. The degraded edge is
/// counted into the degraded-row family, so an unnameable type is a rate an
/// operator can alert on and not only a log line.
fn project_view(
    rtxn: &redb::ReadTransaction,
    qnames: &mut RelationTypeQnames,
    captions: &mut EntityCaptions<'_>,
    r: &Relation,
) -> Result<RelationView, OpError> {
    let qname = qnames.resolve(rtxn, r.relation_type);
    // The resolver blanks a type it cannot name and memoises the answer, so
    // the row-level count lives here: an operator needs the rate of edges
    // reaching clients untyped, not the number of registry entries that went
    // missing.
    if qname.is_empty() {
        read_degrade_metrics().inc(ReadDegradeReason::RelationTypeQnameMissing);
    }
    let endpoints = [
        captions.caption(rtxn, r.from_entity)?,
        captions.caption(rtxn, r.to_entity)?,
    ];
    Ok(RelationView::from_relation(
        r,
        qname,
        relation_evidence(rtxn, r)?,
        endpoints,
    ))
}

/// The identity every relation read names `r` by: its type qname, direction
/// rule and evidence.
pub fn relation_identity(
    rtxn: &redb::ReadTransaction,
    qnames: &mut RelationTypeQnames,
    r: &Relation,
) -> Result<RelationIdentity, OpError> {
    let qname = qnames.resolve(rtxn, r.relation_type);
    Ok(RelationIdentity::of(r, qname, relation_evidence(rtxn, r)?))
}

/// The memories behind `r` and the assertions of them that projected it,
/// bounded by [`MAX_RELATION_EVIDENCE_SOURCES`].
pub fn relation_evidence(
    rtxn: &redb::ReadTransaction,
    r: &Relation,
) -> Result<RelationEvidence, OpError> {
    let listed = &r.evidence[..r.evidence.len().min(MAX_RELATION_EVIDENCE_SOURCES)];
    let assertions = AssertionProjection::Relation(r.id)
        .sources(rtxn, listed, MAX_RELATION_EVIDENCE_SOURCES)
        .map_err(|error| OpError::Internal(format!("relation evidence: {error}")))?;
    let mut evidence = RelationEvidence::new(&r.evidence, &assertions);
    evidence.assertion_times = cited_assertion_times(
        rtxn,
        AssertionProjection::Relation(r.id),
        listed.iter().copied(),
        MAX_RELATION_EVIDENCE_SOURCES,
    )?;
    Ok(evidence)
}

pub fn cited_assertion_times(
    txn: &redb::ReadTransaction,
    row: AssertionProjection,
    sources: impl IntoIterator<Item = MemoryId>,
    limit: usize,
) -> Result<Vec<brain_protocol::ops::statement::CitedAssertionTime>, OpError> {
    row.cited_times(txn, sources, limit)
        .map_err(|error| OpError::Internal(format!("assertion time: {error}")))
        .map(|times| {
            times
                .into_iter()
                .map(|time| brain_protocol::ops::statement::CitedAssertionTime {
                    assertion_id: time.assertion,
                    citation: time.citation,
                    time: time.time,
                    recorded_at_unix_nanos: time.recorded_at_unix_nanos,
                })
                .collect()
        })
}

/// BLAKE3 over the canonical RELATION_CREATE request fields. Excludes
/// `request_id` (cache key). Lets the writer detect a hash mismatch on
/// retried request_ids and surface `Conflict` instead of silently
/// returning a stale cached ack with different params.
fn cardinality_kind_str(c: Cardinality) -> &'static str {
    match c {
        Cardinality::OneToOne => "OneToOne",
        Cardinality::OneToMany => "OneToMany",
        Cardinality::ManyToOne => "ManyToOne",
        Cardinality::ManyToMany => "ManyToMany",
    }
}

/// The maximum number of current rows the cardinality permits per
/// `from` endpoint (or unbounded — surfaced as `u32::MAX`). Surfaced
/// to the client so they can build a sensible error message.
fn cardinality_limit(c: Cardinality) -> u32 {
    match c {
        Cardinality::OneToOne | Cardinality::ManyToOne => 1,
        Cardinality::OneToMany | Cardinality::ManyToMany => u32::MAX,
    }
}

fn map_relation_op_error(err: RelationOpError) -> OpError {
    match err {
        RelationOpError::NotFound(id) => OpError::NotFound {
            what: "relation",
            detail: format!("{id:?}"),
        },
        RelationOpError::AlreadyExists(id) => {
            OpError::Conflict(format!("relation {id:?} already exists"))
        }
        RelationOpError::UnknownRelationType(id) => {
            OpError::InvalidRequest(format!("unknown relation_type {id:?}"))
        }
        RelationOpError::UnknownEntity(id) => OpError::NotFound {
            what: "entity",
            detail: format!("{id:?}"),
        },
        RelationOpError::InvalidArgument(s) => OpError::InvalidRequest(s.to_string()),
        RelationOpError::AlreadySuperseded(id, by) => {
            OpError::Conflict(format!("relation {id:?} already superseded by {by:?}"))
        }
        RelationOpError::AlreadyTombstoned(id) => {
            OpError::Conflict(format!("relation {id:?} is tombstoned"))
        }
        RelationOpError::TypeMismatch { old, new } => OpError::InvalidRequest(format!(
            "relation_type mismatch on supersede: old={old:?} new={new:?}"
        )),
        RelationOpError::EndpointMismatch => {
            OpError::InvalidRequest("endpoints must match on supersede".into())
        }
        RelationOpError::CardinalityViolation {
            variant,
            conflicting,
        } => OpError::CardinalityViolation {
            relation_type: String::new(),
            kind: cardinality_kind_str(variant),
            existing: conflicting as u32,
            limit: cardinality_limit(variant),
        },
        // Declared `from` / `to` entity type violated. Same layer as
        // the cardinality arm above; surfaced as an invalid request
        // because the client fixes it by picking a conforming endpoint.
        e @ RelationOpError::EndpointTypeViolation { .. } => OpError::InvalidRequest(e.to_string()),
        RelationOpError::Storage(e) => OpError::Internal(format!("redb storage: {e}")),
        RelationOpError::Table(e) => OpError::Internal(format!("redb table: {e}")),
        RelationOpError::EdgeOp(e) => OpError::Internal(format!("edge op: {e}")),
        RelationOpError::EdgeKey(e) => {
            OpError::PermanentFault(format!("edge key decode (corruption?): {e}"))
        }
        RelationOpError::RelationTypeOp(e) => OpError::from(e),
        RelationOpError::EntityOp(e) => {
            OpError::Internal(format!("entity op forwarded from relation_ops: {e}"))
        }
        // A hierarchy edge decides contradiction for the whole namespace,
        // so the walk's refusals are the caller's to fix: an edge that
        // would close a cycle names both endpoints, and a type declared a
        // hierarchy below ASSERTED names the tier. Only the walk's own
        // failures are the engine's.
        // A property blob needs a contributing subject to seal it under, and
        // a subject's data key to do the sealing. Both are the caller's to
        // fix: send the write on a channel that names a subject, or send no
        // properties.
        RelationOpError::Properties(e) => OpError::InvalidRequest(e.to_string()),
        RelationOpError::Hierarchy(e) => {
            use brain_metadata::schema::hierarchy::HierarchyError as H;
            match &e {
                H::WouldCloseCycle { .. } | H::AlreadyCyclic { .. } | H::TierTooLow { .. } => {
                    OpError::InvalidRequest(e.to_string())
                }
                H::NotFound(id) => OpError::NotFound {
                    what: "relation_type",
                    detail: format!("{id:?}"),
                },
                H::SearchTooLarge(_) => OpError::PermanentFault(e.to_string()),
                H::Storage(_) | H::Table(_) | H::KeyDecode(_) => {
                    OpError::Internal(format!("hierarchy: {e}"))
                }
            }
        }
    }
}

#[cfg(test)]
mod validate_relation_tests {
    use super::{list_filter, validate_relation_create_request, RELATION_PROPERTIES_MAX_BYTES};
    use crate::error::OpError;
    use brain_protocol::ops::relation::ValidityFilterWire;
    use brain_protocol::{EvidenceRefWire, RelationCreateRequest};

    #[test]
    fn an_empty_or_unbounded_validity_window_is_refused() {
        for window in [
            ValidityFilterWire::Window {
                from_unix_nanos: None,
                to_unix_nanos: None,
            },
            ValidityFilterWire::Window {
                from_unix_nanos: Some(5),
                to_unix_nanos: Some(5),
            },
            ValidityFilterWire::Window {
                from_unix_nanos: Some(9),
                to_unix_nanos: Some(5),
            },
        ] {
            let err = list_filter(window, "").expect_err("an empty window selects nothing");
            assert!(matches!(err, OpError::InvalidRequest(m) if m.starts_with("validity")));
        }
        assert!(list_filter(ValidityFilterWire::AsOf { at_unix_nanos: 1 }, "").is_ok());
        assert!(list_filter(
            ValidityFilterWire::Window {
                from_unix_nanos: Some(1),
                to_unix_nanos: None
            },
            "works at"
        )
        .is_ok());
    }

    #[test]
    fn a_blank_label_filter_is_refused() {
        let err = list_filter(ValidityFilterWire::Any, "  ").expect_err("blank label");
        assert!(matches!(err, OpError::InvalidRequest(m) if m.contains("label")));
    }

    fn req(properties_blob: Vec<u8>) -> RelationCreateRequest {
        RelationCreateRequest {
            relation_type: "test:works_at".into(),
            definition: None,
            from_entity: [0u8; 16],
            to_entity: [1u8; 16],
            properties_blob,
            evidence: EvidenceRefWire::Inline(Vec::new()),
            extractor_id: 0,
            confidence: 0.9,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            session_id: 0,
            act_as: None,
        }
    }

    /// A stated window whose end does not pass its start is in force at no
    /// instant, so RELATION_CREATE refuses it and names `valid_to_unix_nanos`.
    #[test]
    fn a_relation_create_stating_an_empty_validity_window_is_refused() {
        for (from, to) in [(5, 5), (5, 4)] {
            let r = RelationCreateRequest {
                valid_from_unix_nanos: from,
                valid_to_unix_nanos: to,
                ..req(Vec::new())
            };
            let err = validate_relation_create_request(&r).expect_err("an empty window is refused");
            let OpError::InvalidField { field, .. } = err else {
                panic!("an empty window must name the offending field, got {err:?}");
            };
            assert_eq!(field, "valid_to_unix_nanos");
        }
        let r = RelationCreateRequest {
            valid_from_unix_nanos: 5,
            valid_to_unix_nanos: 6,
            ..req(Vec::new())
        };
        assert!(validate_relation_create_request(&r).is_ok());
    }

    /// A blob at the cap is accepted: the WAL decoder reads lengths up to and
    /// including `RESPONSE_BLOB_MAX`, so the boundary byte is legal.
    #[test]
    fn properties_blob_at_cap_is_accepted() {
        let r = req(vec![0u8; RELATION_PROPERTIES_MAX_BYTES]);
        assert!(validate_relation_create_request(&r).is_ok());
    }

    /// One byte past the cap is refused as a client-actionable error, so the
    /// caller can shrink and retry rather than storing a relation whose WAL
    /// record cannot be decoded on replay.
    #[test]
    fn properties_blob_over_cap_is_invalid_request() {
        let r = req(vec![0u8; RELATION_PROPERTIES_MAX_BYTES + 1]);
        let err = validate_relation_create_request(&r).expect_err("over-cap blob must be refused");
        let OpError::InvalidField { field, .. } = err else {
            panic!("an over-cap blob must name the offending field");
        };
        assert_eq!(field, "properties_blob");
    }
}

#[cfg(all(test, not(miri)))]
mod project_view_tests {
    use super::project_view;
    use crate::handlers::entity::EntityCaptions;
    use crate::metrics::read_degrade::{global as read_degrade_metrics, ReadDegradeReason};
    use brain_core::{Cardinality, EntityId, ExtractorId, Relation, RelationId, RelationTypeId};
    use brain_metadata::relation::qnames::RelationTypeQnames;
    use brain_metadata::relation::types::relation_type_intern;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, EntityKeys};
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::{DeclScope, MetadataDb};

    /// The degraded-row counters are process-wide, so a test reading them as a
    /// delta has to be the only one projecting while it does.
    static DEGRADE_COUNTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const NOW: u64 = 1_700_000_000_000_000_000;

    /// `MetadataDb::open` seeds the system schema, so every catalog table
    /// the projection reads already exists.
    fn fresh_db(dir: &tempfile::TempDir) -> MetadataDb {
        MetadataDb::open(dir.path().join("meta.redb")).expect("open metadata")
    }

    fn intern(db: &MetadataDb, name: &str) -> RelationTypeId {
        let wtxn = db.write_txn().expect("write txn");
        let id = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            name,
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            NOW,
        )
        .expect("intern relation type");
        wtxn.commit().expect("commit");
        id
    }

    /// A caption resolver over a scope that holds no entity.
    fn no_captions(keys: &dyn EntityKeys) -> EntityCaptions<'_> {
        EntityCaptions::new(keys, RowScope::from_bytes(0, [0; 16]))
    }

    fn relation(relation_type: RelationTypeId) -> Relation {
        Relation::new_root(
            RelationId::new(),
            relation_type,
            EntityId::new(),
            EntityId::new(),
            1.0,
            Vec::new(),
            ExtractorId::from(0u32),
            NOW,
            false,
        )
    }

    /// The healthy case, which the degraded one must leave alone.
    #[test]
    fn a_live_relation_type_reaches_the_view_as_its_qname() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let rt = intern(&db, "works_at");
        let rtxn = db.read_txn().expect("read txn");
        let view = project_view(
            &rtxn,
            &mut RelationTypeQnames::new(),
            &mut no_captions(&fixture_entity_keys()),
            &relation(rt),
        )
        .unwrap();
        assert_eq!(view.identity.relation_type, "acme:works_at");
    }

    /// A degraded row has to leave a trace an operator can alert on, because
    /// the projected row itself looks ordinary.
    #[test]
    fn a_relation_whose_type_row_is_gone_counts_a_degraded_row() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let rtxn = db.read_txn().expect("read txn");
        let before = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::RelationTypeQnameMissing);
        let view = project_view(
            &rtxn,
            &mut RelationTypeQnames::new(),
            &mut no_captions(&fixture_entity_keys()),
            &relation(RelationTypeId::from(4242)),
        )
        .unwrap();
        assert_eq!(view.identity.relation_type, "");
        let after = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::RelationTypeQnameMissing);
        assert!(
            after > before,
            "an unnameable relation type must raise the degraded-row count"
        );
    }

    /// A healthy row must not raise the alert, or the signal is worthless.
    #[test]
    fn a_live_relation_type_counts_no_degraded_row() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let rt = intern(&db, "works_at");
        let rtxn = db.read_txn().expect("read txn");
        let before = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::RelationTypeQnameMissing);
        let view = project_view(
            &rtxn,
            &mut RelationTypeQnames::new(),
            &mut no_captions(&fixture_entity_keys()),
            &relation(rt),
        )
        .unwrap();
        assert_eq!(view.identity.relation_type, "acme:works_at");
        let after = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::RelationTypeQnameMissing);
        assert_eq!(
            after, before,
            "a nameable relation type must not raise the degraded-row count"
        );
    }

    /// An edge pointing at a relation type the registry has no row for is a
    /// broken row, not a broken request. It projects with the empty qname —
    /// a value no healthy edge can carry, since `validate_qname` refuses an
    /// empty `relation_type` on every write.
    #[test]
    fn a_relation_whose_type_row_is_gone_still_projects() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let rtxn = db.read_txn().expect("read txn");
        let orphan = relation(RelationTypeId::from(4242));
        let view = project_view(
            &rtxn,
            &mut RelationTypeQnames::new(),
            &mut no_captions(&fixture_entity_keys()),
            &orphan,
        )
        .unwrap();
        assert_eq!(view.identity.relation_type, "");
        assert_eq!(view.identity.relation_id, orphan.id.to_bytes());
    }

    /// What RELATION_LIST_FROM / _TO do: one resolver over a page. An edge
    /// whose relation-type row is missing projects with an empty qname, so
    /// a single orphan does not deny the caller the healthy edges beside it.
    #[test]
    fn one_orphan_does_not_deny_the_rest_of_the_page() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let rt = intern(&db, "works_at");
        let page = [
            relation(rt),
            relation(RelationTypeId::from(4242)),
            relation(rt),
        ];
        let rtxn = db.read_txn().expect("read txn");
        let mut qnames = RelationTypeQnames::new();
        let names: Vec<String> = page
            .iter()
            .map(|r| {
                project_view(
                    &rtxn,
                    &mut qnames,
                    &mut no_captions(&fixture_entity_keys()),
                    r,
                )
                .unwrap()
                .identity
                .relation_type
            })
            .collect();
        assert_eq!(names, vec!["acme:works_at", "", "acme:works_at"]);
    }
}

#[cfg(all(test, not(miri)))]
mod supersession_walk_tests {
    use super::{map_relation_op_error, resolve_supersession_head, RELATION_SUPERSESSION_MAX_HOPS};
    use crate::error::OpError;
    use brain_core::{EntityId, ExtractorId, Relation, RelationId, RelationTypeId};
    use brain_metadata::relation::ops::relation_get;
    use brain_metadata::tables::relation::{metadata_from_relation, RELATION_METADATA_TABLE};
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::MetadataDb;

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn relation() -> Relation {
        Relation::new_root(
            RelationId::new(),
            RelationTypeId::from(1),
            EntityId::new(),
            EntityId::new(),
            1.0,
            Vec::new(),
            ExtractorId::from(0u32),
            NOW,
            false,
        )
    }

    fn insert_rows(db: &MetadataDb, rows: &[(Relation, Option<RelationId>)]) {
        let scope = RowScope::from_bytes(0, [0u8; 16]);
        let wtxn = db.write_txn().expect("write txn");
        {
            let mut table = wtxn
                .open_table(RELATION_METADATA_TABLE)
                .expect("relation metadata table");
            for (r, next) in rows {
                let mut metadata = metadata_from_relation(
                    r,
                    scope,
                    &brain_metadata::tables::relation::RelationAttribution::Unattributed,
                )
                .expect("a relation with no properties needs no subject");
                metadata.superseded_by_bytes = next.map(|id| id.to_bytes());
                table
                    .insert(&r.id.to_bytes(), &metadata)
                    .expect("insert relation row");
            }
        }
        wtxn.commit().expect("commit relation rows");
    }

    /// A malformed cycle terminates with a typed substrate error instead of
    /// monopolising the shard in a read loop that never yields.
    #[test]
    fn a_cyclic_chain_stops_instead_of_spinning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("meta.redb")).expect("open metadata");
        let first = relation();
        let second = relation();
        insert_rows(
            &db,
            &[
                (first.clone(), Some(second.id)),
                (second.clone(), Some(first.id)),
            ],
        );

        let rtxn = db.read_txn().expect("read txn");
        let start = relation_get(&rtxn, first.id)
            .expect("relation lookup")
            .expect("starting row");
        let err = resolve_supersession_head(
            |id| relation_get(&rtxn, id).map_err(map_relation_op_error),
            first.id,
            start,
        )
        .expect_err("a cyclic chain must stop with an error");
        assert!(matches!(
            err,
            OpError::SupersessionChainCycle {
                what: "relation",
                ..
            }
        ));
    }

    /// A long valid correction history reaches its terminal row at the hop
    /// cap, while an independent current row remains a zero-hop resolution.
    #[test]
    fn a_long_but_legal_chain_still_resolves() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("meta.redb")).expect("open metadata");
        let rows: Vec<Relation> = (0..=RELATION_SUPERSESSION_MAX_HOPS)
            .map(|_| relation())
            .collect();
        let links: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (r.clone(), rows.get(i + 1).map(|next| next.id)))
            .collect();
        insert_rows(&db, &links);
        let standalone = relation();
        insert_rows(&db, &[(standalone.clone(), None)]);

        let rtxn = db.read_txn().expect("read txn");
        let start = relation_get(&rtxn, rows[0].id)
            .expect("relation lookup")
            .expect("starting row");
        let (head, followed) = resolve_supersession_head(
            |id| relation_get(&rtxn, id).map_err(map_relation_op_error),
            rows[0].id,
            start,
        )
        .expect("legal chain resolves");
        assert_eq!(head.id, rows[RELATION_SUPERSESSION_MAX_HOPS].id);
        assert!(followed);

        let current = relation_get(&rtxn, standalone.id)
            .expect("relation lookup")
            .expect("standalone row");
        let (same, followed) = resolve_supersession_head(
            |id| relation_get(&rtxn, id).map_err(map_relation_op_error),
            standalone.id,
            current,
        )
        .expect("current row resolves");
        assert_eq!(same.id, standalone.id);
        assert!(!followed);
    }
}

#[cfg(all(test, not(miri)))]
mod traverse_tests {
    use super::relation_traverse_in;
    use brain_core::nodes::assertion::Modality as StoredModality;
    use brain_core::nodes::Modality;
    use brain_core::{
        Cardinality, EntityId, ExtractorId, MemoryId, NamespaceId, Relation, RelationId, SessionId,
    };
    use brain_metadata::entity::ops::{
        put_assertion_entity, MentionWrite, OPEN_ASSERTION_ENTITY_TYPE,
    };
    use brain_metadata::relation::ops::relation_create;
    use brain_metadata::relation::types::relation_type_intern;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::tables::relation::RelationAttribution;
    use brain_metadata::{DeclScope, MetadataDb, RowScope};
    use brain_protocol::ops::relation::{RelationTraverseRequest, ValidityFilterWire};

    const STARTS: u64 = 1_800_000_000_000_000_000;

    /// A store holding, per domain, one entity with a dated and an undated
    /// plan to two others: `(start, [(dated target, undated target)])`.
    fn plans(
        dir: &tempfile::TempDir,
        domains: &[(&str, &str, &str, StoredModality)],
    ) -> (MetadataDb, RowScope, Vec<(EntityId, EntityId, EntityId)>) {
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            NamespaceId::SYSTEM.raw(),
        );
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let keys = fixture_entity_keys();
        let ids = crate::test_support::publish_graph_fixture(&db, scope, 1, |txn| {
            let relation_type = relation_type_intern(
                txn,
                DeclScope::base("brain"),
                "plans_for",
                None,
                None,
                Cardinality::ManyToMany,
                false,
                1,
                "",
                1,
            )
            .unwrap();
            let entity = |name: &str| {
                let id = EntityId::new();
                put_assertion_entity(
                    txn,
                    &keys,
                    scope,
                    id,
                    OPEN_ASSERTION_ENTITY_TYPE,
                    None,
                    &MentionWrite::named(
                        FIXTURE_SUBJECT,
                        SessionId::NONE,
                        MemoryId::from_raw(1),
                        1,
                        name,
                    ),
                )
                .unwrap();
                id
            };
            let mut ids = Vec::new();
            for (from, to, undated, modality) in domains {
                let (from, to, undated) = (entity(from), entity(to), entity(undated));
                for (target, starts) in [(to, Some(STARTS)), (undated, None)] {
                    let mut plan = Relation::new_root(
                        RelationId::new(),
                        relation_type,
                        from,
                        target,
                        1.0,
                        Vec::new(),
                        ExtractorId::from(0u32),
                        1,
                        false,
                    );
                    plan.modality = *modality;
                    plan.valid_from_unix_nanos = starts;
                    relation_create(
                        txn,
                        scope,
                        &RelationAttribution::Unattributed,
                        SessionId::NONE,
                        &plan,
                        0,
                    )
                    .unwrap();
                }
                ids.push((from, to, undated));
            }
            ids
        });
        (db, scope, ids)
    }

    fn walk(
        db: &MetadataDb,
        scope: RowScope,
        start: EntityId,
        validity: ValidityFilterWire,
        include_qualified: bool,
        now: u64,
    ) -> Vec<([u8; 16], Modality)> {
        let rtxn = db.read_txn().unwrap();
        let mut reached: Vec<_> = relation_traverse_in(
            &rtxn,
            scope,
            &fixture_entity_keys(),
            RelationTraverseRequest {
                start_entity: start.to_bytes(),
                relation_types: Vec::new(),
                labels: Vec::new(),
                direction: 0,
                max_depth: 1,
                max_nodes: 10,
                validity,
                include_superseded: false,
                include_qualified,
                act_as: None,
            },
            now,
        )
        .unwrap()
        .paths
        .iter()
        .flat_map(|path| &path.steps)
        .map(|step| (step.to, step.modality))
        .collect();
        reached.sort_by_key(|(to, _)| *to);
        reached
    }

    #[test]
    fn a_traversal_walks_a_plan_once_its_start_has_come_and_every_plan_when_asked() {
        // A room move, a clinic referral and a shipment's next port.
        let domains = [
            (
                "team standup",
                "fourth-floor room",
                "quiet room",
                StoredModality::Scheduled,
            ),
            (
                "Ravi Kumar",
                "cardiology clinic",
                "sleep clinic",
                StoredModality::Planned,
            ),
            (
                "container MSCU-7",
                "Port of Rotterdam",
                "Port of Hamburg",
                StoredModality::Scheduled,
            ),
        ];
        let dir = tempfile::tempdir().unwrap();
        let (db, scope, ids) = plans(&dir, &domains);
        for ((_, _, _, stored), (from, to, undated)) in domains.iter().zip(ids) {
            let modality = match stored {
                StoredModality::Planned => Modality::Intended,
                _ => Modality::Scheduled,
            };
            // Read before the start: nothing by default, even as of the past.
            assert!(walk(&db, scope, from, ValidityFilterWire::Any, false, STARTS - 1).is_empty());
            // Read after the start, or as of an instant after it: the dated plan, as a plan.
            let dated = vec![(to.to_bytes(), modality)];
            assert_eq!(
                walk(&db, scope, from, ValidityFilterWire::Any, false, STARTS),
                dated
            );
            let as_of = ValidityFilterWire::AsOf {
                at_unix_nanos: STARTS + 1,
            };
            assert_eq!(walk(&db, scope, from, as_of, false, STARTS - 1), dated);
            // Asked for, every plan is walked before its start, dated or not.
            let mut every = vec![(to.to_bytes(), modality), (undated.to_bytes(), modality)];
            every.sort_by_key(|(to, _)| *to);
            assert_eq!(
                walk(&db, scope, from, ValidityFilterWire::Any, true, STARTS - 1),
                every
            );
        }
    }
}
