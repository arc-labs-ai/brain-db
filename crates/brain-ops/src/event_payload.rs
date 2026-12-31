//! The node-and-edge fields a subscribe event carries, projected from the
//! graph the write touched. The writer's post-commit publish and the
//! subscribe replay both build envelopes from here, so a replayed event
//! equals the one published live.

use brain_core::{MemoryId, NodeRef};
use brain_protocol::envelope::response::EdgeEventPayload;

/// Project a [`brain_core::NodeRef`] + [`brain_core::EdgeKindRef`]
/// pair plus optional relation ids into a wire [`EdgeEventPayload`].
///
/// `origin` mirrors `EdgeData.origin` so subscribers can filter
/// explicit vs auto-derived edges (`brain_metadata::tables::edge::origin::*`).
pub fn edge_payload_to_event(
    from: brain_core::NodeRef,
    to: brain_core::NodeRef,
    kind: brain_core::EdgeKindRef,
    weight: f32,
    relation_id: Option<brain_core::RelationId>,
    superseded: Option<brain_core::RelationId>,
    origin: u8,
) -> EdgeEventPayload {
    let (edge_kind_tag, edge_kind_byte, relation_type_id) = match kind {
        brain_core::EdgeKindRef::Builtin(k) => (0u8, k as u8, None),
        brain_core::EdgeKindRef::Mentions => (1u8, 0u8, None),
        brain_core::EdgeKindRef::Typed(rt) => {
            let raw = rt.raw();
            // Stash the low byte in `edge_kind_byte` for cheap filter
            // checks; the full id lives in `relation_type_id`.
            #[allow(clippy::cast_possible_truncation)]
            let low = (raw & 0xFF) as u8;
            (2u8, low, Some(raw))
        }
    };
    EdgeEventPayload {
        from_kind: from.tag(),
        from_id: from.id_bytes(),
        to_kind: to.tag(),
        to_id: to.id_bytes(),
        edge_kind_tag,
        edge_kind_byte,
        relation_type_id,
        weight,
        relation_id: relation_id.map(|r| r.to_bytes()),
        superseded_relation_id: superseded.map(|r| r.to_bytes()),
        origin,
    }
}

/// The memory an edge event names: the edge's source when it is a memory,
/// otherwise [`MemoryId::NULL`].
pub fn memory_id_from_node_ref(n: NodeRef) -> MemoryId {
    match n {
        NodeRef::Memory(m) => m,
        // For edges between non-memory nodes (entity↔entity, etc.)
        // the envelope's `memory_id` field is informational — the
        // edge_payload carries the real source/target. Substrate
        // events historically zero this field for non-memory edges.
        _ => MemoryId::NULL,
    }
}
