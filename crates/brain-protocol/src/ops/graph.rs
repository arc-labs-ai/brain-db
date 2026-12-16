//! `GRAPH_FETCH` — paginated export of the caller's typed graph.
//!
//! A read-only projection over the typed-graph state a `(namespace, space)`
//! already owns: entities, the relations and entity-object facts that link
//! them, and — behind opt-in layers — value-object statements and the
//! memories that mention entities. It is the "see my whole memory as a
//! graph" read: no cue, no ranking, no relevance suppression.
//!
//! Pagination spines on the subject-anchored statement index (the one
//! typed-graph index that is `(namespace, space)`-prefixed), so the entity
//! set is *derived from traversal* rather than a dedicated entity index.
//! Because an entity can be reached on more than one page, the response
//! contract is **completeness, not disjointness**: every node and edge
//! appears in at least one page, may repeat across pages, and carries a
//! stable id so the client accumulates them into a set. This is the
//! standard graph-render pattern and is what lets the cursor stay a single
//! keyset position instead of a growing "seen" set.

use brain_core::nodes::{Modality, Polarity, Recurrence};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::assertion_read::{ModalityCodec, PolarityCodec, RecurrenceCodec};
use super::memory::ActAs;
use super::relation::RelationIdentity;

// ============================================================
// GRAPH_FETCH — full-space graph export
// ============================================================

/// Kind of a graph node. The id width is uniform (16 bytes) across kinds;
/// this byte is what disambiguates which id-space it belongs to.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum GraphNodeKindWire {
    /// A canonical entity. `label` is its canonical name, `type_qname` its
    /// declared type.
    Entity = 0,
    /// A reified value-object statement (an attribute/preference/event whose
    /// object is a literal, not another entity). Only emitted when the
    /// request sets `include_statements`. `label` is `predicate: value`.
    Statement = 1,
    /// A source memory. Emitted when the request sets `include_memories`
    /// (as the source of a `Mentions` edge) or, with
    /// `include_memory_edges`, as the far endpoint of a memory↔memory
    /// edge. `label` is a text snippet.
    Memory = 2,
}

/// Kind of a graph edge.
///
/// The first four variants are the typed-graph projections. The next
/// nine are the stored memory↔memory edge kinds, one variant each, so a
/// `SimilarTo` link is distinguishable from a `FollowedBy` link by the
/// single `kind` byte alone — no companion field. Their discriminants are
/// `4 + brain_core::EdgeKind as u8`, i.e. they preserve `EdgeKind`'s own
/// ordering.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum GraphEdgeKindWire {
    /// Entity→entity link with a scoped generic or typed relation identity.
    Relation = 0,
    /// Entity→entity link derived from a statement whose object is an
    /// entity (a `Fact`/`Event`/`Preference`-kind statement). `label` is the
    /// predicate's canonical name.
    Fact = 1,
    /// Entity→statement link from a mentioned entity to a value-object
    /// statement node. Only present with `include_statements`. `label` is
    /// the predicate.
    HasStatement = 2,
    /// Memory→entity provenance link. Only present with `include_memories`.
    /// `label` is empty.
    Mentions = 3,
    /// Memory→memory: the source memory caused the target. Only present
    /// with `include_memory_edges`; `label` is `"caused"`.
    Caused = 4,
    /// Memory→memory: the source memory happened before the target.
    /// `label` is `"followed_by"`.
    FollowedBy = 5,
    /// Memory→memory: the target was derived from the source (consolidation,
    /// summarisation). `label` is `"derived_from"`.
    DerivedFrom = 6,
    /// Memory↔memory similarity (symmetric; emitted once per pair).
    /// `label` is `"similar_to"`.
    SimilarTo = 7,
    /// Memory↔memory contradiction (symmetric; emitted once per pair).
    /// `label` is `"contradicts"`.
    Contradicts = 8,
    /// Memory→memory: the source is evidence for the target. `label` is
    /// `"supports"`.
    Supports = 9,
    /// Memory→memory citation/link. `label` is `"references"`.
    References = 10,
    /// Memory→memory: the source is part of the target. `label` is
    /// `"part_of"`.
    PartOf = 11,
    /// Memory→memory: the source states a newer value of a fact the target
    /// stated. `label` is `"supersedes"`.
    Supersedes = 12,
}

/// One graph node. `id` is the 16-byte entity / statement / memory id; the
/// `kind` byte says which id-space it is.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GraphNode {
    #[serde(with = "crate::cbor::byte_array16")]
    pub id: [u8; 16],
    /// 0 = Entity, 1 = Statement, 2 = Memory (see [`GraphNodeKindWire`]).
    pub kind: u8,
    /// Human-facing label: entity canonical name, `predicate: value` for a
    /// statement, or a memory text snippet.
    pub label: String,
    /// Entity type qname (e.g. `acme:Person`); empty for non-entity nodes.
    pub type_qname: String,
}

/// One graph edge between two nodes, identified by their 16-byte ids.
/// Relation edges carry their projection identity and all three qualifiers.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphEdge {
    pub from_id: [u8; 16],
    pub to_id: [u8; 16],
    /// 0 = Relation, 1 = Fact, 2 = HasStatement, 3 = Mentions, 4..=11 = the
    /// memory↔memory builtin kinds (see [`GraphEdgeKindWire`]).
    pub kind: u8,
    /// Display label, empty for `Mentions`.
    pub label: String,
    pub relation: Option<RelationIdentity>,
    pub polarity: Option<Polarity>,
    pub modality: Option<Modality>,
    pub recurrence: Option<Recurrence>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "GraphEdge", deny_unknown_fields)]
struct GraphEdgeFields {
    #[serde(with = "crate::cbor::byte_array16")]
    from_id: [u8; 16],
    #[serde(with = "crate::cbor::byte_array16")]
    to_id: [u8; 16],
    kind: u8,
    label: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_present"
    )]
    relation: Option<RelationIdentity>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "optional_polarity"
    )]
    polarity: Option<Polarity>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "optional_modality"
    )]
    modality: Option<Modality>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "optional_recurrence"
    )]
    recurrence: Option<Recurrence>,
}

fn deserialize_present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

macro_rules! optional_qualifier {
    ($module:ident, $value:ty, $codec:literal) => {
        mod $module {
            use super::*;

            #[derive(Serialize, Deserialize)]
            struct Wire(#[serde(with = $codec)] $value);

            pub fn serialize<S: Serializer>(
                value: &Option<$value>,
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                value.map(Wire).serialize(serializer)
            }

            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Option<$value>, D::Error> {
                Wire::deserialize(deserializer).map(|wire| Some(wire.0))
            }
        }
    };
}

optional_qualifier!(optional_polarity, Polarity, "PolarityCodec");
optional_qualifier!(optional_modality, Modality, "ModalityCodec");
optional_qualifier!(optional_recurrence, Recurrence, "RecurrenceCodec");

#[derive(Debug, thiserror::Error)]
enum GraphEdgeQualificationError {
    #[error("relation graph edges require an identity, polarity, modality and recurrence")]
    Missing,
    #[error("only relation graph edges can carry a relation identity or qualification")]
    Unexpected,
}

impl GraphEdge {
    fn validate_qualification(&self) -> Result<(), GraphEdgeQualificationError> {
        let is_relation = self.kind == GraphEdgeKindWire::Relation as u8;
        match (
            is_relation,
            &self.relation,
            self.polarity,
            self.modality,
            self.recurrence,
        ) {
            (true, Some(_), Some(_), Some(_), Some(_)) | (false, None, None, None, None) => Ok(()),
            (true, ..) => Err(GraphEdgeQualificationError::Missing),
            (false, ..) => Err(GraphEdgeQualificationError::Unexpected),
        }
    }
}

impl Serialize for GraphEdge {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate_qualification()
            .map_err(serde::ser::Error::custom)?;
        GraphEdgeFields::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for GraphEdge {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let edge = GraphEdgeFields::deserialize(deserializer)?;
        edge.validate_qualification()
            .map_err(serde::de::Error::custom)?;
        Ok(edge)
    }
}

/// `GRAPH_FETCH` (`0x0163`) — a paginated export of the caller's
/// `(namespace, space)` typed graph.
///
/// The default layer is the *concept map*: entity nodes plus the
/// `Relation` and `Fact` edges that link them. `include_statements` adds
/// value-object statement nodes (attributes / preferences with literal
/// objects) and their `HasStatement` edges; `include_memories` adds source
/// memory nodes and their `Mentions` edges; `include_memory_edges` adds the
/// stored memory↔memory links between those memories.
///
/// The cursor is opaque and signed: it encodes the active layer toggles and
/// the last statement-index key seen. Echoing a cursor back after changing a
/// toggle is rejected (`stale_cursor`), because the resumed page would
/// otherwise belong to a differently-shaped export.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GraphFetchRequest {
    /// Page size (nodes are unbounded per statement, but the statement spine
    /// is capped): validated server-side to `1..=500`.
    pub limit: u32,
    /// Empty on the first page; otherwise the opaque `next_cursor` from a
    /// previous response.
    pub cursor: Vec<u8>,
    /// Emit value-object statement nodes + their `HasStatement` edges.
    pub include_statements: bool,
    /// Emit source memory nodes + their `Mentions` edges.
    pub include_memories: bool,
    /// Emit the stored memory↔memory edges (`SimilarTo`, `FollowedBy`, …)
    /// incident to the memory nodes on the page, one `GraphEdgeKindWire`
    /// variant per kind. Requires `include_memories`: memory edges hang off
    /// memory nodes, and emitting them without the layer that produces those
    /// nodes would return edges whose endpoints the client cannot render.
    /// Setting this without `include_memories` is rejected.
    ///
    /// The far endpoint of such an edge is emitted as a `Memory` node even
    /// when it is not itself mentioned by a page entity, so no edge dangles.
    /// The walk is one hop — the far memory's own memory-edges are not
    /// followed from here.
    pub include_memory_edges: bool,
    /// Include tombstoned statements/relations in the export. Default false.
    pub include_tombstoned: bool,
    /// Effective identity this export runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, omitted
    /// on the wire) runs as the connection's own key-bound identity. The
    /// export is scoped to the effective `(namespace, space)`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// Response body for `GRAPH_FETCH` (`0x01E3`). One frame carries a page of
/// nodes + edges. Empty `next_cursor` means the export is exhausted; a
/// non-empty `next_cursor` is the opaque token to resume from. Nodes/edges
/// may repeat across pages (completeness, not disjointness) — dedup by id.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GraphFetchResponseFrame {
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    /// Empty when exhausted; otherwise the keyset token to resume with.
    pub next_cursor: Vec<u8>,
    pub is_final: bool,
}

impl GraphFetchResponseFrame {
    /// True for the final tail frame. Mirrors the body-side `is_final`
    /// signal used by the other streaming list responses.
    #[must_use]
    pub fn is_final(&self) -> bool {
        self.is_final
    }
}

#[cfg(test)]
mod strict_kind_tests {
    use super::{GraphEdgeKindWire, GraphNodeKindWire};

    #[test]
    fn graph_kinds_refuse_unassigned_discriminants() {
        let input = [0x18, 0xff];
        assert!(ciborium::from_reader::<GraphNodeKindWire, _>(input.as_slice()).is_err());
        assert!(ciborium::from_reader::<GraphEdgeKindWire, _>(input.as_slice()).is_err());
    }
}
