//! `MEMORY_INSPECT` handler — return the durable write-artifact bundle for one
//! memory, so any memory can be inspected in a friendly per-stage view (not just
//! the one just written via the ENCODE trace).
//!
//! Read-only. It resolves the memory under the caller's `(namespace, space)`
//! scope, then returns the memory text plus the stored artifact bundle.
//!
//! An id that does not exist — or belongs to another `(namespace, space)`,
//! which is deliberately indistinguishable to this caller — is
//! `MemoryNotFound`, the same `NotFound` category every sibling read
//! answers with.
//!
//! The bundle is populated incrementally by the write path + async workers; a
//! memory whose bundle has not been written yet is still a success, with an
//! empty artifact. That is a different condition from the memory being
//! absent, and keeping the two apart is the point.
//!
//! The edge view is capped per direction. The response carries the full count
//! of edges to live peers and a truncation flag.
//! Both the view and the count exclude edges to missing or tombstoned peers.
//! This applies at the FORGET acknowledgment, before the cascade deletes the rows.

use brain_core::{EdgeKind, MemoryId};
use brain_metadata::tables::edge::{list_memory_edges_from, list_memory_edges_to, MemoryEdgePage};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::{ArtifactReader, GenerationReadKeys, TextReader};
use brain_planner::executor::ResidentSpaceRead;
use brain_protocol::envelope::response::EncodeStageArtifact;
use brain_protocol::shared::primitives::EdgeKindWire;
use brain_protocol::{EdgeDirectionWire, MemoryEdgeWire, MemoryInspectResponse};
use redb::ReadableTable;

use crate::error::OpError;
use crate::memory_artifact::{
    InspectArtifactProjection, InspectArtifactSource, InspectPageRequest,
};

/// Worst-case CBOR size of one `MemoryEdgeWire` carrying no annotation: the map
/// header, six text keys with their head bytes, a `u128` peer encoded as a
/// bignum, an `f32` weight, a `u64` timestamp, two one-byte enums, and a null
/// annotation. Those parts sum under 128 bytes. No write path sets an
/// annotation on a memory-to-memory edge — the extractor's annotated edges
/// anchor on entities, which this view excludes — but the wire type permits
/// one, so this is a worst case for the rows this verb can actually return and
/// not for the type.
const MEMORY_EDGE_WIRE_MAX_BYTES: usize = 128;

/// Edges per direction a frame could carry if the response held nothing else.
/// It holds a great deal else, so this is a ceiling the per-direction cap must
/// stay under, never the cap itself.
const FRAME_EDGE_CEILING_PER_DIRECTION: usize =
    brain_protocol::MAX_PAYLOAD_BYTES / MEMORY_EDGE_WIRE_MAX_BYTES / 2;

/// Per-direction cap on the memory-to-memory edges this verb returns.
///
/// Policy. The frame is a real ceiling but not a usable bound: `text` and the
/// whole encode `artifact` — the embedding vector included — share this
/// response's frame and neither is capped here, so an edge count derived from
/// the frame alone would promise a fit it cannot deliver, at a width that turns
/// a single-shot diagnostic into a sixteen-megabyte walk. Two hundred and
/// fifty-six per direction is what this view shows; `edge_total_count` and
/// `edges_truncated` report what it did not, and `GRAPH_FETCH` paginates the
/// rest. The budget is spent per direction rather than across the pair so that
/// a memory with thousands of outgoing edges still shows its incoming ones; a
/// single combined cap consumed in walk order would answer with an all-outgoing
/// list and let a reader conclude the memory has no incoming edges at all.
const MAX_EDGES_PER_DIRECTION: usize = 256;

const _: () = assert!(MAX_EDGES_PER_DIRECTION <= FRAME_EDGE_CEILING_PER_DIRECTION);

/// Project an inspection through one read permit on the caller's generation.
pub fn inspect_resident(
    memory_id: MemoryId,
    resident: &ResidentSpaceRead,
    keys: &GenerationReadKeys,
    page: Option<InspectPageRequest>,
    lexical: Option<&dyn brain_index::LexicalRetriever>,
    derivation_timing: impl FnOnce(u64) -> Option<brain_protocol::ops::memory::InspectDerivationTiming>,
) -> Result<MemoryInspectResponse, OpError> {
    resident.with_scoped_snapshot(inspect_storage, |txn, scope| {
        let row =
            crate::memory_artifact::inspect_live_row(txn, scope, memory_id)?.ok_or_else(|| {
                OpError::NotFound {
                    what: "memory",
                    detail: format!("memory {} does not exist", memory_id.raw()),
                }
            })?;
        let payload_key = keys.payload_key(row.subject()).map_err(inspect_storage)?;
        let text = TextReader::open(txn, Some(payload_key.as_ref()), scope)
            .and_then(|reader| reader.get_string_of_row(&row))
            .map_err(inspect_storage)?
            .unwrap_or_default();
        if text.len() != row.text_size as usize {
            return Err(inspect_storage(
                brain_metadata::MemoryPayloadError::Unreadable,
            ));
        }
        let (vector, _) =
            resident.with_frame_reader(txn, 0, |reader| reader.read(&row, payload_key.as_ref()));
        let mut artifact = ArtifactReader::open(txn, Some(payload_key.as_ref()), scope)
            .and_then(|reader| reader.get(memory_id))
            .map_err(inspect_storage)?
            .and_then(|bytes| serde_json::from_slice::<EncodeStageArtifact>(&bytes).ok())
            .unwrap_or_default();
        artifact.vector = vector
            .map_err(inspect_storage)?
            .map_or_else(Vec::new, |v| v.to_vec());
        artifact.receipt = None;
        let (source_context, assertion_inspect, diagnostics) = if let Some(page) = page {
            let InspectArtifactProjection {
                source_context,
                assertion_inspect,
                mut diagnostics,
            } = InspectArtifactSource::new(txn, scope, resident.identity(), keys, &row, &text)
                .project(&mut artifact, lexical, page)?;
            diagnostics.derivation_timing = derivation_timing(row.encoded_at_lsn);
            (source_context, assertion_inspect, Some(diagnostics))
        } else {
            (None, None, None)
        };
        let outgoing = list_memory_edges_from(txn, memory_id, None, MAX_EDGES_PER_DIRECTION)
            .map_err(inspect_storage)?;
        let incoming = list_memory_edges_to(txn, memory_id, None, MAX_EDGES_PER_DIRECTION)
            .map_err(inspect_storage)?;
        let memories = txn.open_table(MEMORIES_TABLE).map_err(inspect_storage)?;
        for (_, peer, _) in outgoing.rows.iter().chain(&incoming.rows) {
            let owned = memories
                .get(peer.to_be_bytes())
                .map_err(inspect_storage)?
                .is_some_and(|row| {
                    let row = row.value();
                    peer.namespace() == scope.namespace()
                        && row.memory_id() == *peer
                        && scope.owns(row.namespace_id, row.space_id_bytes)
                });
            if !owned {
                return Err(inspect_storage(
                    "edge peer belongs to a different records owner",
                ));
            }
        }
        let (edges, edge_total_count, edges_truncated) = bounded_edges(outgoing, incoming);
        Ok(MemoryInspectResponse {
            memory_id: memory_id.raw(),
            text,
            artifact,
            source_context: source_context.as_ref().map(Into::into),
            assertion_inspect,
            edges,
            edge_total_count: Some(edge_total_count),
            edges_truncated,
            diagnostics,
        })
    })
}

fn inspect_storage(error: impl std::fmt::Display) -> OpError {
    OpError::NamespaceStorageUnavailable {
        detail: error.to_string(),
    }
}

/// Project capped edge reads onto the wire and report the full count of edges
/// to live peers alongside whether any visible edges were left out.
///
/// The count is of the whole set, not of what fits, so a caller reading
/// `edges_truncated` learns both that the view is partial and how much it is
/// missing. Rows are taken in the order the walk yields them, which is redb
/// key order and therefore stable across calls but not a ranking — the
/// returned subset is arbitrary with respect to weight or age.
fn bounded_edges(
    outgoing: MemoryEdgePage,
    incoming: MemoryEdgePage,
) -> (Vec<MemoryEdgeWire>, u32, bool) {
    let total = outgoing.total.saturating_add(incoming.total);
    let edge_total_count = total.try_into().unwrap_or(u32::MAX);
    let edges_truncated =
        outgoing.total > outgoing.rows.len() as u64 || incoming.total > incoming.rows.len() as u64;
    let mut edges = Vec::with_capacity(outgoing.rows.len() + incoming.rows.len());

    for (kind, peer, data) in outgoing.rows {
        edges.push(MemoryEdgeWire {
            kind: edge_kind_to_wire(kind),
            direction: EdgeDirectionWire::Outgoing,
            peer: peer.raw(),
            weight: data.weight,
            created_at_unix_nanos: data.created_at_unix_nanos,
            annotation: data.annotation,
        });
    }
    for (kind, peer, data) in incoming.rows {
        edges.push(MemoryEdgeWire {
            kind: edge_kind_to_wire(kind),
            direction: EdgeDirectionWire::Incoming,
            peer: peer.raw(),
            weight: data.weight,
            created_at_unix_nanos: data.created_at_unix_nanos,
            annotation: data.annotation,
        });
    }

    (edges, edge_total_count, edges_truncated)
}

/// Total mapping, written out rather than cast from the discriminant so that
/// adding a kind to either enum fails this match instead of silently
/// renumbering every edge a client sees.
fn edge_kind_to_wire(kind: EdgeKind) -> EdgeKindWire {
    match kind {
        EdgeKind::Caused => EdgeKindWire::Caused,
        EdgeKind::FollowedBy => EdgeKindWire::FollowedBy,
        EdgeKind::DerivedFrom => EdgeKindWire::DerivedFrom,
        EdgeKind::SimilarTo => EdgeKindWire::SimilarTo,
        EdgeKind::Contradicts => EdgeKindWire::Contradicts,
        EdgeKind::Supports => EdgeKindWire::Supports,
        EdgeKind::References => EdgeKindWire::References,
        EdgeKind::PartOf => EdgeKindWire::PartOf,
    }
}

#[cfg(test)]
mod tests {
    use brain_metadata::tables::edge::EdgeData;

    use super::*;

    /// `edge_kind_to_wire` must agree with the two enums' discriminants.
    ///
    /// The mapping is written out by hand so that adding a kind fails to
    /// compile rather than shifting numbers silently. This asserts the hand
    /// mapping is also *correct*: a transposed arm would compile fine and
    /// quietly relabel every edge a client reads — a `contradicts` edge
    /// arriving as `supports` inverts its meaning.
    #[test]
    fn edge_kind_mapping_preserves_the_discriminant() {
        let all = [
            EdgeKind::Caused,
            EdgeKind::FollowedBy,
            EdgeKind::DerivedFrom,
            EdgeKind::SimilarTo,
            EdgeKind::Contradicts,
            EdgeKind::Supports,
            EdgeKind::References,
            EdgeKind::PartOf,
        ];
        for kind in all {
            let wire = edge_kind_to_wire(kind);
            assert_eq!(
                kind as u8, wire as u8,
                "{kind:?} mapped to {wire:?}, which has a different discriminant",
            );
        }
        // And the arms are distinct — a duplicated arm would pass the check
        // above for one kind while losing another.
        let mapped: Vec<u8> = all.iter().map(|k| edge_kind_to_wire(*k) as u8).collect();
        let mut sorted = mapped.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            all.len(),
            "mapping is not injective: {mapped:?}"
        );
    }

    fn edge_row(slot: u128) -> (EdgeKind, MemoryId, EdgeData) {
        (
            EdgeKind::Caused,
            MemoryId::from_raw(slot),
            EdgeData::new(0.5, 1, 2, slot as u64),
        )
    }

    /// A complete page: every admitted edge fit, so `total` matches `rows`.
    fn edge_page(rows: Vec<(EdgeKind, MemoryId, EdgeData)>) -> MemoryEdgePage {
        let total = rows.len() as u64;
        MemoryEdgePage { rows, total }
    }

    /// The page a capped read returns when `admitted` edges were anchored at
    /// the memory: the first [`MAX_EDGES_PER_DIRECTION`] rows, and a `total`
    /// that still counts the ones the read declined to materialise.
    fn capped_page(admitted: Vec<(EdgeKind, MemoryId, EdgeData)>) -> MemoryEdgePage {
        let total = admitted.len() as u64;
        let rows = admitted
            .into_iter()
            .take(MAX_EDGES_PER_DIRECTION)
            .collect::<Vec<_>>();
        MemoryEdgePage { rows, total }
    }

    #[test]
    fn an_edge_set_within_the_cap_is_returned_whole() {
        let outgoing = [edge_row(1), edge_row(2), edge_row(3)];
        let incoming = [edge_row(4), edge_row(5)];

        let (edges, total, truncated) =
            bounded_edges(edge_page(outgoing.to_vec()), edge_page(incoming.to_vec()));

        assert_eq!(edges.len(), 5);
        assert!(edges[..3]
            .iter()
            .all(|edge| edge.direction == EdgeDirectionWire::Outgoing));
        assert!(edges[3..]
            .iter()
            .all(|edge| edge.direction == EdgeDirectionWire::Incoming));
        assert_eq!(total, 5);
        assert!(!truncated);
    }

    /// A flooded direction cannot starve the other, because a reader who sees
    /// no incoming edges concludes the memory has none.
    #[test]
    fn each_direction_is_capped_independently() {
        let outgoing: Vec<_> = (0..(MAX_EDGES_PER_DIRECTION + 44))
            .map(|slot| edge_row(slot as u128))
            .collect();
        let incoming: Vec<_> = (1000..1005).map(edge_row).collect();

        let (edges, _, truncated) = bounded_edges(capped_page(outgoing), capped_page(incoming));

        assert_eq!(
            edges
                .iter()
                .filter(|edge| edge.direction == EdgeDirectionWire::Outgoing)
                .count(),
            MAX_EDGES_PER_DIRECTION
        );
        assert_eq!(
            edges
                .iter()
                .filter(|edge| edge.direction == EdgeDirectionWire::Incoming)
                .count(),
            5
        );
        assert!(truncated);
    }

    /// The caller can always tell a partial view from a complete one.
    #[test]
    fn the_total_count_reports_the_edges_left_out() {
        let outgoing: Vec<_> = (0..(MAX_EDGES_PER_DIRECTION + 1))
            .map(|slot| edge_row(slot as u128))
            .collect();
        let incoming: Vec<_> = (1000..(1000 + MAX_EDGES_PER_DIRECTION + 2))
            .map(|slot| edge_row(slot as u128))
            .collect();

        let (edges, total, truncated) = bounded_edges(capped_page(outgoing), capped_page(incoming));

        assert_eq!(edges.len(), 2 * MAX_EDGES_PER_DIRECTION);
        assert_eq!(total, (2 * MAX_EDGES_PER_DIRECTION + 3) as u32);
        assert!(truncated);
    }

    #[test]
    fn an_edge_wire_carries_every_field_of_its_row() {
        let mut row = edge_row(42);
        row.0 = EdgeKind::Supports;
        row.2.weight = 0.9375;
        row.2.created_at_unix_nanos = 987654321;
        row.2.annotation = Some("diagnostic edge".to_owned());

        let (edges, total, truncated) = bounded_edges(edge_page(vec![row]), edge_page(Vec::new()));
        let edge = &edges[0];

        assert_eq!(edge.kind, EdgeKindWire::Supports);
        assert_eq!(edge.direction, EdgeDirectionWire::Outgoing);
        assert_eq!(edge.peer, 42);
        assert_eq!(edge.weight, 0.9375);
        assert_eq!(edge.created_at_unix_nanos, 987654321);
        assert_eq!(edge.annotation.as_deref(), Some("diagnostic edge"));
        assert_eq!(total, 1);
        assert!(!truncated);
    }
}
