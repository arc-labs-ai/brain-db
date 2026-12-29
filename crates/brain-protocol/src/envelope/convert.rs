//! Conversions for native wire values.
//!
//! The primitive-aliased conversions (`MemoryId ⇄ WireMemoryId`,
//! `SessionId ⇄ WireSessionId`, `SpaceId / RequestId / TxnId ⇄ WireUuid`)
//! live in `brain_core` rather than here — the wire-domain aliases are
//! type-aliases for primitives, so the From impls must live where the
//! domain types are local (orphan rules).
//!
use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::{EdgeKind, MemoryKind};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::envelope::request::{EdgeKindWire, MemoryKindWire};
use crate::ops::assertion_read::CreatedAtView;
use crate::ops::graph::GraphEdgeKindWire;
use crate::ops::memory::EncodeGraphEdge;

/// Decode optional source creation time at its supplied precision and zone.
pub fn deserialize_created_at<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<CreatedAtView>, D::Error> {
    let created_at = Option::<CreatedAtView>::deserialize(deserializer)?;
    if let Some(time) = &created_at {
        time.validate().map_err(serde::de::Error::custom)?;
    }
    Ok(created_at)
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "EncodeGraphEdge")]
struct EncodeGraphEdgeFields {
    #[serde(with = "crate::cbor::byte_array16")]
    source: [u8; 16],
    #[serde(with = "crate::cbor::byte_array16")]
    target: [u8; 16],
    predicate: String,
    kind: String,
    confidence: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    event_at_unix_nanos: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_qualifier"
    )]
    polarity: Option<Polarity>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_qualifier"
    )]
    modality: Option<Modality>,
}

fn deserialize_qualifier<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

#[derive(Debug, thiserror::Error)]
enum EncodeGraphQualificationError {
    #[error("relation stage edges require polarity and modality")]
    Missing,
    #[error("only relation stage edges can carry polarity or modality")]
    Unexpected,
}

impl EncodeGraphEdge {
    fn validate_qualification(&self) -> Result<(), EncodeGraphQualificationError> {
        // protocol-token: wire statement kind
        match (self.kind == "relation", self.polarity, self.modality) {
            (true, Some(_), Some(_)) | (false, None, None) => Ok(()),
            (true, _, _) => Err(EncodeGraphQualificationError::Missing),
            (false, _, _) => Err(EncodeGraphQualificationError::Unexpected),
        }
    }
}

impl Serialize for EncodeGraphEdge {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate_qualification()
            .map_err(serde::ser::Error::custom)?;
        EncodeGraphEdgeFields::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for EncodeGraphEdge {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let edge = EncodeGraphEdgeFields::deserialize(deserializer)?;
        edge.validate_qualification()
            .map_err(serde::de::Error::custom)?;
        Ok(edge)
    }
}

// ---------------------------------------------------------------------------
// MemoryKind  ⇄  MemoryKindWire
// ---------------------------------------------------------------------------

impl From<MemoryKind> for MemoryKindWire {
    #[inline]
    fn from(k: MemoryKind) -> Self {
        match k {
            MemoryKind::Episodic => Self::Episodic,
            MemoryKind::Semantic => Self::Semantic,
            MemoryKind::Consolidated => Self::Consolidated,
        }
    }
}

impl From<MemoryKindWire> for MemoryKind {
    #[inline]
    fn from(k: MemoryKindWire) -> Self {
        match k {
            MemoryKindWire::Episodic => Self::Episodic,
            MemoryKindWire::Semantic => Self::Semantic,
            MemoryKindWire::Consolidated => Self::Consolidated,
        }
    }
}

// ---------------------------------------------------------------------------
// EdgeKind  ⇄  EdgeKindWire
// ---------------------------------------------------------------------------

impl From<EdgeKind> for EdgeKindWire {
    #[inline]
    fn from(k: EdgeKind) -> Self {
        match k {
            EdgeKind::Caused => Self::Caused,
            EdgeKind::FollowedBy => Self::FollowedBy,
            EdgeKind::DerivedFrom => Self::DerivedFrom,
            EdgeKind::SimilarTo => Self::SimilarTo,
            EdgeKind::Contradicts => Self::Contradicts,
            EdgeKind::Supports => Self::Supports,
            EdgeKind::References => Self::References,
            EdgeKind::PartOf => Self::PartOf,
            EdgeKind::Supersedes => Self::Supersedes,
            EdgeKind::ContinuedBy => Self::ContinuedBy,
        }
    }
}

impl From<EdgeKindWire> for EdgeKind {
    #[inline]
    fn from(k: EdgeKindWire) -> Self {
        match k {
            EdgeKindWire::Caused => Self::Caused,
            EdgeKindWire::FollowedBy => Self::FollowedBy,
            EdgeKindWire::DerivedFrom => Self::DerivedFrom,
            EdgeKindWire::SimilarTo => Self::SimilarTo,
            EdgeKindWire::Contradicts => Self::Contradicts,
            EdgeKindWire::Supports => Self::Supports,
            EdgeKindWire::References => Self::References,
            EdgeKindWire::PartOf => Self::PartOf,
            EdgeKindWire::Supersedes => Self::Supersedes,
            EdgeKindWire::ContinuedBy => Self::ContinuedBy,
        }
    }
}

// ---------------------------------------------------------------------------
// EdgeKind  →  GraphEdgeKindWire
// ---------------------------------------------------------------------------

/// One-way: `GraphEdgeKindWire` is a superset (it also carries the typed-graph
/// projections `Relation` / `Fact` / `HasStatement` / `Mentions`, which have no
/// `EdgeKind` counterpart), so only the memory↔memory direction is total.
impl From<EdgeKind> for GraphEdgeKindWire {
    #[inline]
    fn from(k: EdgeKind) -> Self {
        match k {
            EdgeKind::Caused => Self::Caused,
            EdgeKind::FollowedBy => Self::FollowedBy,
            EdgeKind::DerivedFrom => Self::DerivedFrom,
            EdgeKind::SimilarTo => Self::SimilarTo,
            EdgeKind::Contradicts => Self::Contradicts,
            EdgeKind::Supports => Self::Supports,
            EdgeKind::References => Self::References,
            EdgeKind::PartOf => Self::PartOf,
            EdgeKind::Supersedes => Self::Supersedes,
            EdgeKind::ContinuedBy => Self::ContinuedBy,
        }
    }
}

#[cfg(test)]
mod tests {
    use brain_core::{EdgeKind, MemoryId, MemoryKind, RequestId, SessionId, SpaceId, TxnId};

    use super::*;
    use crate::envelope::request::{WireMemoryId, WireSessionId, WireUuid};

    #[test]
    fn encode_graph_edge_ids_require_exactly_16_bytes() {
        use ciborium::Value;

        use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
        use crate::ProtocolError;

        let edge = EncodeGraphEdge {
            source: [1; 16],
            target: [2; 16],
            predicate: "similar_to".into(),
            kind: "similar_to".into(),
            confidence: 1.0,
            event_at_unix_nanos: None,
            polarity: None,
            modality: None,
        };
        let bytes = to_cbor_bytes(&edge);
        for field in ["source", "target"] {
            let decoded = from_cbor_bytes::<EncodeGraphEdge>(&bytes)
                .unwrap_or_else(|err| panic!("{field}: valid body failed to decode: {err}"));
            assert_eq!(
                to_cbor_bytes(&decoded),
                bytes,
                "{field}: round-trip changed bytes"
            );

            for (case, replacement) in [
                (
                    "integer array",
                    Value::Array(vec![Value::Integer(1.into()); 16]),
                ),
                ("15-byte string", Value::Bytes(vec![1; 15])),
                ("17-byte string", Value::Bytes(vec![1; 17])),
            ] {
                let mut body: Value = ciborium::from_reader(bytes.as_slice())
                    .unwrap_or_else(|err| panic!("{field}: invalid CBOR fixture: {err}"));
                let Value::Map(entries) = &mut body else {
                    panic!("{field}: expected a CBOR map");
                };
                let (_, value) = entries
                    .iter_mut()
                    .find(|(key, _)| key.as_text() == Some(field))
                    .unwrap_or_else(|| panic!("{field}: missing from CBOR map"));
                *value = replacement;
                let altered = to_cbor_bytes(&body);
                let result = from_cbor_bytes::<EncodeGraphEdge>(&altered);
                assert!(
                    matches!(result, Err(ProtocolError::MalformedPayload(_))),
                    "{field}: expected MalformedPayload for {case}, got {result:?}"
                );
            }
        }
    }

    #[test]
    fn memory_id_round_trips_via_wire() {
        let id = MemoryId::pack(7, 0x1234_5678, 42);
        let wire: WireMemoryId = id.into();
        let back: MemoryId = wire.into();
        assert_eq!(back, id);
        assert_eq!(back.namespace(), brain_core::NamespaceId::from(7));
        assert_eq!(back.slot(), 0x1234_5678);
        assert_eq!(back.version(), 42);
    }

    #[test]
    fn session_id_round_trips_via_wire() {
        let id = SessionId(0x0123_4567_89AB_CDEF);
        let wire: WireSessionId = id.into();
        let back: SessionId = wire.into();
        assert_eq!(back, id);
    }

    #[test]
    fn space_request_txn_round_trip_via_wire() {
        let space = SpaceId::new();
        let request = RequestId::new();
        let txn = TxnId::new();

        let space_wire: WireUuid = space.into();
        let request_wire: WireUuid = request.into();
        let txn_wire: WireUuid = txn.into();

        assert_eq!(SpaceId::from(space_wire), space);
        assert_eq!(RequestId::from(request_wire), request);
        assert_eq!(TxnId::from(txn_wire), txn);
    }

    #[test]
    fn memory_kind_round_trips_each_variant() {
        for k in [
            MemoryKind::Episodic,
            MemoryKind::Semantic,
            MemoryKind::Consolidated,
        ] {
            let wire: MemoryKindWire = k.into();
            let back: MemoryKind = wire.into();
            assert_eq!(back, k);
        }
    }

    #[test]
    fn edge_kind_round_trips_each_variant() {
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
            let wire: EdgeKindWire = k.into();
            let back: EdgeKind = wire.into();
            assert_eq!(back, k);
        }
    }

    /// Each memory↔memory kind must land on its own `GraphEdgeKindWire`
    /// byte, disjoint from the four typed-graph projections. This is what
    /// lets a client tell `SimilarTo` from `FollowedBy` off the single
    /// `GraphEdge.kind` byte, with no companion field.
    #[test]
    fn edge_kind_maps_to_distinct_graph_edge_kind_bytes() {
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
            let wire: GraphEdgeKindWire = k.into();
            assert_eq!(wire as u8, 4 + k as u8, "{k:?} discriminant offset");
            assert!(seen.insert(wire as u8), "{k:?} collides");
        }
        for projection in [
            GraphEdgeKindWire::Relation,
            GraphEdgeKindWire::Fact,
            GraphEdgeKindWire::HasStatement,
            GraphEdgeKindWire::Mentions,
        ] {
            assert!(
                !seen.contains(&(projection as u8)),
                "{projection:?} collides with a memory-edge kind"
            );
        }
    }
}
