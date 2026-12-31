//! `GRAPH_FETCH` — paginated export of the caller's typed graph.
//!
//! A read-only projection over the typed-graph state a `(namespace, space)`
//! already owns: entities, the relations and entity-object facts that link
//! them, and — behind opt-in layers — value-object statements and the
//! memories that mention entities. It is the "see my whole memory as a
//! graph" read: no cue, no ranking, no relevance suppression.
//!
//! The export is one ordered sequence of rows — nodes and edges — walked
//! over the space's own `(namespace, space)`-prefixed indexes: entity nodes,
//! then relation edges by source entity, then statements, then memories with
//! their edges. A page holds at most `limit` rows and the cursor is the
//! keyset position of its last row, so every row appears on exactly one page
//! and no page repeats another's. An edge may name a node delivered on an
//! earlier or later page; the client joins them by id.

use brain_core::nodes::{Modality, Polarity, Recurrence};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::assertion_read::{ModalityCodec, PolarityCodec, RecurrenceCodec};
use super::memory::ActAs;
use super::relation::{RelationIdentity, ValidityFilterWire};
use crate::shared::enums::ClaimStateWire;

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
    /// A canonical entity. `label` is its canonical name, `kind` its open
    /// kind and `type_qname` its declared type when it has one.
    Entity = 0,
    /// A reified value-object statement (an attribute/preference/event whose
    /// object is a literal, or an entity-object statement whose object is its
    /// own subject). Only emitted when the request sets `include_statements`.
    /// `label` is `predicate: value` with the readable predicate; `state` is
    /// the claim's state.
    Statement = 1,
    /// A source memory of the space. Emitted when the request sets
    /// `include_memories`. `label` is a text snippet.
    Memory = 2,
}

/// Kind of a graph edge.
///
/// The first four variants are the typed-graph projections. The next
/// ten are the stored memory↔memory edge kinds, one variant each, so a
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
    /// `label` is the open label's text, or the relation type when the edge
    /// has no open label.
    Relation = 0,
    /// Entity→entity link derived from one statement whose object is another
    /// entity. One edge per statement, so two facts between one pair are two
    /// edges. `label` is the readable predicate; `statement` names the
    /// statement, its predicate id and its state.
    Fact = 1,
    /// Entity→statement link from a subject to its value-object statement
    /// node. Only present with `include_statements`. `label` is the readable
    /// predicate; `statement` as for `Fact`.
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
    /// Memory→memory: the target is the next memory of the source's thread
    /// (the same subject's events, the same fact, or the same relation
    /// between the same two entities). `label` is `"continued_by"`.
    ContinuedBy = 13,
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
    /// Declared entity type qname (e.g. `acme:Person`); `None` for an entity
    /// of open type and for every other node.
    pub type_qname: Option<String>,
    /// Open entity kind (`person`, `organization`, …); `None` for an entity
    /// created without labelled evidence and for every other node.
    pub entity_kind: Option<String>,
    /// A statement node's claim state; `None` for every other node.
    pub state: Option<ClaimStateWire>,
}

/// The statement a `Fact` or `HasStatement` edge projects.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphStatementRef {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: [u8; 16],
    /// The predicate's registry qname, e.g. `brain:move_to--0a1b2c3d4e5f6071`.
    pub predicate: String,
    /// The claim's state: `Current` or `Contested` unless the request
    /// included tombstoned rows.
    pub state: ClaimStateWire,
    /// Whether the source affirms the claim or denies it; a denied claim is
    /// never a value of its subject.
    #[serde(with = "crate::ops::assertion_read::PolarityCodec")]
    pub polarity: brain_core::nodes::Polarity,
}

/// One graph edge between two nodes, identified by their 16-byte ids.
/// Relation edges carry their projection identity and all three qualifiers;
/// statement edges carry the statement they project.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphEdge {
    pub from_id: [u8; 16],
    pub to_id: [u8; 16],
    /// 0 = Relation, 1 = Fact, 2 = HasStatement, 3 = Mentions, 4..=11 = the
    /// memory↔memory builtin kinds (see [`GraphEdgeKindWire`]).
    pub kind: u8,
    /// Display label, empty for `Mentions`.
    pub label: String,
    pub statement: Option<GraphStatementRef>,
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
    statement: Option<GraphStatementRef>,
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
    #[error("fact and has_statement graph edges carry their statement, and only they do")]
    Statement,
}

impl GraphEdge {
    fn validate_qualification(&self) -> Result<(), GraphEdgeQualificationError> {
        let is_relation = self.kind == GraphEdgeKindWire::Relation as u8;
        let is_statement = self.kind == GraphEdgeKindWire::Fact as u8
            || self.kind == GraphEdgeKindWire::HasStatement as u8;
        if is_statement != self.statement.is_some() {
            return Err(GraphEdgeQualificationError::Statement);
        }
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
/// The cursor is opaque: it encodes the active layer toggles, the validity
/// filter and the keyset position of the last row returned. Echoing a cursor
/// back after changing a toggle or the filter is rejected, because the
/// resumed page would otherwise belong to a differently-shaped export.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphFetchRequest {
    /// Most rows — nodes plus edges — on one page, in `1..=500`.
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
    /// Each edge is emitted once, from its source memory; a symmetric kind
    /// (`SimilarTo`, `Contradicts`) once per pair.
    pub include_memory_edges: bool,
    /// Include tombstoned statements/relations in the export. Default false.
    pub include_tombstoned: bool,
    /// Keep only relations and statements whose validity window passes this
    /// filter. Entity and memory nodes are not filtered.
    pub validity: ValidityFilterWire,
    /// Effective identity this export runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, omitted
    /// on the wire) runs as the connection's own key-bound identity. The
    /// export is scoped to the effective `(namespace, space)`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// Response body for `GRAPH_FETCH` (`0x01E3`). One frame carries a page of
/// at most `limit` nodes + edges. Empty `next_cursor` means the export is
/// exhausted; a non-empty `next_cursor` is the opaque token to resume from.
/// No row appears on two pages.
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
