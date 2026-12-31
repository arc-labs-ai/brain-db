//! Routing.
//!
//! Pure functions that map a NAMESPACE to the `ShardId` that owns the request.
//!
//! BLAKE3 hash of the namespace's UTF-8 bytes, modulo `shard_count`.
//! Optionally overridden via a startup-time map for VIP / extra-large
//! namespaces.
//!
//! A namespace lives on exactly one shard, and a space never spans shards
//! (architecture §3a). The routing key is therefore the namespace and never
//! the space: a namespace that straddled shards would mint colliding
//! `MemoryId`s, because the id carries `namespace | slot | version` with no
//! shard and each shard allocates arena slots from its own cursor, so two
//! spaces of one namespace on two shards both receive slot 1 and a
//! cross-shard merge — which dedups by id — silently drops one of them. The
//! slot space a namespace draws from is the SHARD's, not the space's, so this
//! holds only while one shard owns the whole namespace.
//!
//! The cost is accepted rather than worked around: a deployment holding one
//! namespace collapses onto one shard, whatever `shard_count` says.
//!
//! A `MemoryId` is unique within the shard that owns its namespace, and not
//! beyond it: the id's namespace field is a per-shard interned `u32`, so two
//! namespaces that are each the first on their own shard carry the same one.
//!
//! Not implemented here:
//!   - Multi-shard namespaces: a namespace maps to exactly one shard.
//!   - "WrongShard" handling — the connection layer's concern.
//!   - Consistent hashing: changing `shard_count` re-routes every namespace.

use std::collections::HashMap;

use brain_core::ShardId;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum RoutingError {
    #[error("shard_count must be >= 1, got 0")]
    ZeroShardCount,

    #[error(
        "override for namespace {namespace:?} maps to shard {shard}, \
         which is out of range [0, {shard_count})"
    )]
    OverrideOutOfRange {
        namespace: String,
        shard: ShardId,
        shard_count: u16,
    },
}

// ---------------------------------------------------------------------------
// RoutingTable
// ---------------------------------------------------------------------------

/// Immutable after `new`. The table is built at startup and never
/// mutated: there is no dynamic shard reconfiguration.
#[derive(Clone, Debug)]
pub struct RoutingTable {
    shard_count: u16,
    overrides: HashMap<String, ShardId>,
}

impl RoutingTable {
    /// Construct + validate. Rejects `shard_count == 0` and any
    /// override whose target is `>= shard_count`.
    pub fn new(
        shard_count: u16,
        overrides: HashMap<String, ShardId>,
    ) -> Result<Self, RoutingError> {
        if shard_count == 0 {
            return Err(RoutingError::ZeroShardCount);
        }
        for (namespace, &shard) in &overrides {
            if shard >= shard_count {
                return Err(RoutingError::OverrideOutOfRange {
                    namespace: namespace.clone(),
                    shard,
                    shard_count,
                });
            }
        }
        Ok(Self {
            shard_count,
            overrides,
        })
    }

    #[must_use]
    pub fn shard_count(&self) -> u16 {
        self.shard_count
    }

    /// Resolve the shard that owns a namespace: overrides first, then
    /// BLAKE3 modulo `shard_count`.
    ///
    /// Every space of the namespace resolves to this one shard.
    #[must_use]
    pub fn shard_for_namespace(&self, namespace: &str) -> ShardId {
        if let Some(&s) = self.overrides.get(namespace) {
            return s;
        }
        hash_namespace_to_shard(namespace, self.shard_count)
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// BLAKE3-of-namespace-bytes modulo `shard_count`.
///
/// Panics if `shard_count == 0` (precondition; the typed `RoutingTable`
/// constructor enforces this — direct callers must validate first).
#[must_use]
pub fn hash_namespace_to_shard(namespace: &str, shard_count: u16) -> ShardId {
    assert!(shard_count > 0, "shard_count must be > 0");
    let h = blake3::hash(namespace.as_bytes());
    let prefix: [u8; 8] = h.as_bytes()[..8]
        .try_into()
        .expect("BLAKE3 output is 32 bytes; first 8 always fit");
    let hi = u64::from_le_bytes(prefix);
    (hi % u64::from(shard_count)) as ShardId
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::SpaceId;

    #[test]
    fn hash_namespace_to_shard_is_deterministic() {
        let s1 = hash_namespace_to_shard("acme", 8);
        let s2 = hash_namespace_to_shard("acme", 8);
        let s3 = hash_namespace_to_shard("acme", 8);
        assert_eq!(s1, s2);
        assert_eq!(s2, s3);
    }

    #[test]
    fn hash_namespace_to_shard_respects_shard_count() {
        // For each shard count, every result must be in [0, shard_count).
        for &shard_count in &[1u16, 2, 4, 8, 16, 256, 1024, 65535] {
            for seed in 0..1000u64 {
                let ns = format!("tenant-{seed}");
                let s = hash_namespace_to_shard(&ns, shard_count);
                assert!(
                    s < shard_count,
                    "shard {s} out of range for shard_count {shard_count}"
                );
            }
        }
    }

    #[test]
    fn hash_namespace_to_shard_distributes_uniformly() {
        // 10k namespaces across 16 shards. Each shard's count should be
        // within [0.5 × mean, 1.5 × mean] = [312, 938] of the mean 625.
        // BLAKE3 distribution is much tighter than this in practice;
        // the wide band makes the test flake-free.
        const N: u64 = 10_000;
        const SHARDS: u16 = 16;
        let mut buckets = [0u64; SHARDS as usize];
        for seed in 0..N {
            let ns = format!("tenant-{seed}");
            let s = hash_namespace_to_shard(&ns, SHARDS) as usize;
            buckets[s] += 1;
        }
        let mean = N / u64::from(SHARDS);
        let lo = mean / 2;
        let hi = mean + mean / 2;
        for (i, &c) in buckets.iter().enumerate() {
            assert!(
                c >= lo && c <= hi,
                "shard {i} got {c} namespaces, expected within [{lo}, {hi}]"
            );
        }
    }

    /// §3a: "A namespace lives on exactly one shard. A space never spans
    /// shards." The routing table enforces that BY CONSTRUCTION — a space is
    /// not an input to shard resolution at all — so what this layer can prove
    /// is that no space-keyed resolution survives to disagree with the
    /// namespace's. The behavioural half (every call site routes a request by
    /// its namespace, so two spaces of one namespace reach the same shard)
    /// lives in `dispatch`'s
    /// `two_spaces_of_one_namespace_dispatch_to_the_same_shard`.
    #[test]
    fn space_id_is_not_a_routing_input() {
        const SHARDS: u16 = 8;
        let table = RoutingTable::new(SHARDS, HashMap::new()).unwrap();
        let owner = table.shard_for_namespace("acme");
        // A thousand distinct spaces of one namespace, derived the way
        // ingress derives them. Their ids differ; the owning shard does not.
        let mut ids = std::collections::HashSet::new();
        for i in 0..1000 {
            let derived = SpaceId::derive_from_string("acme", &format!("space-{i}"));
            assert!(ids.insert(derived), "ingress derivation collided at {i}");
            // The hash of the SPACE would scatter these across shards; the
            // namespace's owner is the same for all of them.
            assert_eq!(table.shard_for_namespace("acme"), owner);
        }
        // Proof the space ids really would have scattered: hashing them the
        // way the old space-keyed router did reaches more than one shard.
        let scattered: std::collections::HashSet<ShardId> = ids
            .iter()
            .map(|s| {
                let b = s.0.as_bytes();
                let h = blake3::hash(b);
                let prefix: [u8; 8] = h.as_bytes()[..8].try_into().unwrap();
                (u64::from_le_bytes(prefix) % u64::from(SHARDS)) as ShardId
            })
            .collect();
        assert!(
            scattered.len() > 1,
            "test is not exercising the hazard: these spaces would not have \
             straddled shards under space-keyed routing either"
        );
    }

    /// The same rule from the other side: a namespace maps to exactly one
    /// shard, and the mapping is total and in range for every shard count.
    #[test]
    fn a_namespace_maps_to_exactly_one_shard() {
        for &shard_count in &[1u16, 2, 7, 256] {
            let table = RoutingTable::new(shard_count, HashMap::new()).unwrap();
            for ns in ["acme", "globex", "initech", "", "a-very-long-tenant-name"] {
                let resolved: std::collections::HashSet<ShardId> =
                    (0..32).map(|_| table.shard_for_namespace(ns)).collect();
                assert_eq!(
                    resolved.len(),
                    1,
                    "namespace {ns:?} resolved to more than one shard: {resolved:?}"
                );
                let one = table.shard_for_namespace(ns);
                assert!(one < shard_count, "shard {one} out of range");
            }
        }
    }

    /// Two namespaces are free to land on different shards — the rule bounds
    /// a namespace to one shard, it does not collapse the cluster.
    #[test]
    fn distinct_namespaces_can_land_on_distinct_shards() {
        const SHARDS: u16 = 8;
        let table = RoutingTable::new(SHARDS, HashMap::new()).unwrap();
        let spread: std::collections::HashSet<ShardId> = (0..200)
            .map(|i| table.shard_for_namespace(&format!("tenant-{i}")))
            .collect();
        assert!(
            spread.len() > 1,
            "200 namespaces across {SHARDS} shards all landed on one shard: {spread:?}"
        );
    }

    #[test]
    fn routing_table_honors_override() {
        let natural = hash_namespace_to_shard("acme", 8);
        // Pick an override that's not equal to the natural hash so
        // we know the override path actually executed.
        let forced: ShardId = if natural == 3 { 5 } else { 3 };
        let mut overrides = HashMap::new();
        overrides.insert("acme".to_owned(), forced);
        let table = RoutingTable::new(8, overrides).unwrap();
        assert_eq!(table.shard_for_namespace("acme"), forced);
        // An overridden namespace is still ONE shard for every space in it.
        assert_eq!(table.shard_for_namespace("acme"), forced);
        // A namespace with no override is unaffected.
        assert_eq!(
            table.shard_for_namespace("globex"),
            hash_namespace_to_shard("globex", 8)
        );
    }

    #[test]
    fn routing_table_falls_back_to_hash_when_no_override() {
        let table = RoutingTable::new(8, HashMap::new()).unwrap();
        assert_eq!(
            table.shard_for_namespace("initech"),
            hash_namespace_to_shard("initech", 8)
        );
    }

    #[test]
    fn routing_table_rejects_zero_shard_count() {
        let err = RoutingTable::new(0, HashMap::new()).unwrap_err();
        assert!(matches!(err, RoutingError::ZeroShardCount));
    }

    #[test]
    fn routing_table_rejects_override_out_of_range() {
        let mut overrides = HashMap::new();
        overrides.insert("acme".to_owned(), 8); // shard_count = 4; 8 is out of range.
        let err = RoutingTable::new(4, overrides).unwrap_err();
        match err {
            RoutingError::OverrideOutOfRange {
                namespace,
                shard,
                shard_count,
            } => {
                assert_eq!(namespace, "acme");
                assert_eq!(shard, 8);
                assert_eq!(shard_count, 4);
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn shard_count_accessor() {
        let table = RoutingTable::new(7, HashMap::new()).unwrap();
        assert_eq!(table.shard_count(), 7);
    }

    /// The `RoutingTable` is published via `ArcSwap`
    /// in production (`Topology.routing`). This test confirms a
    /// follow-up `store()` is visible to a fresh `load_full()`
    /// without restarting the server.
    #[test]
    fn arc_swap_publishes_a_new_routing_table_atomically() {
        use arc_swap::ArcSwap;
        use std::sync::Arc;

        let initial = RoutingTable::new(2, HashMap::new()).unwrap();
        let swap = Arc::new(ArcSwap::from_pointee(initial));
        let pre = swap.load_full();
        assert_eq!(pre.shard_count(), 2);

        // A "cluster reconfiguration" doubles the shard count.
        let updated = RoutingTable::new(8, HashMap::new()).unwrap();
        swap.store(Arc::new(updated));

        let post = swap.load_full();
        assert_eq!(post.shard_count(), 8);

        // The previously-acquired `pre` Arc still observes the old
        // table — readers in flight see a coherent snapshot until
        // they drop their Arc "the reader's
        // load_full() returns an Arc; while held, the Arc keeps the
        // state alive".
        assert_eq!(pre.shard_count(), 2);
    }
}
