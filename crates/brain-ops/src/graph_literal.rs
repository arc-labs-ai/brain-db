//! The node id a literal statement object takes in a rendered memory graph.

/// Deterministic synthetic node id for a literal-object statement edge:
/// `blake3("encode_graph_literal:" || source_entity_id || predicate ||
/// literal_text)` truncated to the leading 16 bytes. The same fact —
/// same subject, predicate, and literal text — always hashes to the same
/// id, so inspecting the same write's graph twice (or the same literal
/// value appearing on more than one statement in one write) converges on
/// one node rather than minting a fresh one each time.
///
/// Shared by both graph renderers — the live ENCODE trace
/// (`handlers::encode`) and the durable `MEMORY_INSPECT` bundle
/// (`memory_artifact`) — so one fact carries one literal node id no
/// matter which path surfaced it.
pub fn literal_node_id(source: &[u8; 16], predicate: &str, literal_text: &str) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"encode_graph_literal:");
    hasher.update(source);
    hasher.update(b"\0");
    hasher.update(predicate.as_bytes());
    hasher.update(b"\0");
    hasher.update(literal_text.as_bytes());
    let digest = hasher.finalize();
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest.as_bytes()[..16]);
    id
}
