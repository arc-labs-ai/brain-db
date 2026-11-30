//! What a resident space costs, in bytes, and which model computed it.
//!
//! A resident space's cost is its own HNSW graph: one full-precision vector per
//! memory plus that node's edge lists. The graph is RAM-only and derived, so it
//! is the one resident artifact a per-space eviction reclaims. A space's row
//! store, lexical index and retrieval-aid cache are per namespace, not per
//! space, so none is charged to a space or reclaimed by evicting one. A charge
//! is comparable only to a limit set under the same model, so the model version
//! travels with every charge.

use brain_embed::VECTOR_DIM;

/// The cost model this build charges under.
pub const COST_MODEL: u16 = 1;

/// Bytes one resident vector occupies in a space's own graph: the
/// full-precision vector plus that node's edge lists at the shipped graph
/// degree.
///
/// This is the shard's own per-node accounting unit. `brain-ops`'s
/// `semantic_retriever` module holds the same quantity as a private
/// `SPACE_HNSW_BYTES_PER_NODE`; the two must stay equal, and the next change to
/// either makes this one the single definition.
pub const BYTES_PER_RESIDENT_VECTOR: u64 = (VECTOR_DIM as u64) * 4 + 1024;

/// The per-space cost that is not proportional to its vectors — the graph's
/// own allocation overhead and the handles held open for it.
///
/// Zero, because it has never been measured. A fabricated value would make the
/// byte ceiling bind on a number nobody can defend. What bounds a namespace of
/// many tiny spaces until this is measured is the resident-space **count**
/// ceiling, not this constant.
pub const SPACE_FIXED_RESIDENT_BYTES: u64 = 0;

/// What a space of `vector_count` vectors costs to keep resident.
#[must_use]
pub fn space_resident_bytes(vector_count: u64) -> u64 {
    SPACE_FIXED_RESIDENT_BYTES
        .saturating_add(vector_count.saturating_mul(BYTES_PER_RESIDENT_VECTOR))
}

/// What activating a space will make resident, and under which model.
///
/// The estimate is in **bytes**, not in time. Every activation records its
/// wall time and the space's vector count (`brain_space_activation_ms`,
/// `brain_space_activation_vectors`); a time model is fitted from those once
/// they hold data, and not before. Until then there is
/// no measured spread of actual against estimated duration, and a
/// latency this module invented would be a promise with no basis. A caller is
/// told what will become resident; it is not told how long that will take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActivationEstimate {
    /// What this activation makes resident.
    pub bytes: u64,
    /// The vectors `bytes` was computed from.
    pub vector_count: u64,
    /// The model `bytes` was computed under. A charge is comparable only to a
    /// limit set under the same model.
    pub cost_model: u16,
}

impl ActivationEstimate {
    /// Builds the byte estimate for a space.
    #[must_use]
    pub fn for_space(vector_count: u64) -> Self {
        Self {
            bytes: space_resident_bytes(vector_count),
            vector_count,
            cost_model: COST_MODEL,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resident_spaces_cost_is_proportional_to_its_vectors() {
        assert_eq!(space_resident_bytes(0), SPACE_FIXED_RESIDENT_BYTES);
        assert_eq!(
            space_resident_bytes(2) - space_resident_bytes(1),
            BYTES_PER_RESIDENT_VECTOR
        );
    }

    #[test]
    fn the_per_node_cost_matches_the_shards_own_graph_accounting() {
        // This is VECTOR_DIM * 4 + 1024 at the production 1024-dimension embedder and must be re-derived if the embedding width changes.
        assert_eq!(BYTES_PER_RESIDENT_VECTOR, 5120);
    }

    /// This pins an intended absence. Setting it to a guessed non-zero value is
    /// the change this test stops; measuring it is the change that updates it.
    #[test]
    fn the_per_space_fixed_resident_cost_is_unmeasured_and_therefore_zero() {
        assert_eq!(SPACE_FIXED_RESIDENT_BYTES, 0);
    }

    /// There is deliberately no duration field, because §15's activation-
    /// estimate error bound has never been measured and an unmeasured bound on
    /// a promise to a caller is a broken contract rather than a slow path.
    #[test]
    fn an_activation_estimate_carries_bytes_and_never_a_duration() {
        let estimate = ActivationEstimate::for_space(3);
        assert_eq!(estimate.bytes, space_resident_bytes(3));
        assert_eq!(estimate.vector_count, 3);
        assert_eq!(estimate.cost_model, COST_MODEL);
    }
}
