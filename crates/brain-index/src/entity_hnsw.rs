//! `EntityHnswIndex` — per-shard HNSW over entity embeddings.
//!
//! Distinct from the substrate's [`crate::HnswIndex`]
//! over memory embeddings:
//!
//! | Index | M | ef_construction | ef_search | capacity_hint |
//! |---|---|---|---|---|
//! | Memory | 16 | 200 | 64 | 1024 |
//! | Entity (this module) | 16 | **100** | 64 | **256** |
//!
//! Entity counts are typically
//! 10–100× smaller than memory counts per shard, so the index is
//! initialized smaller and its `ef_construction` is lower.
//!
//! - In-memory only; no `entity.hnsw` persistence.
//! - Single-owner; no concurrency wrapper.
//! - Inlined `EntityId ↔ u32` mapping (Vec + HashMap) — does NOT
//!   reuse the substrate's `MemoryId`-typed [`crate::IdMap`].

use std::collections::HashMap;
use std::path::Path;

use brain_core::EntityId;
use hnsw_rs::prelude::{DistCosine, Hnsw};
use thiserror::Error;

use crate::flat::UnitDirection;
use crate::params::{IndexParamsError, MAX_LAYER, VECTOR_DIM};
use crate::persistence::{
    load_derived_snapshot, save_derived_snapshot, ParamsFingerprint, SnapshotError,
};
use crate::tombstones::TombstoneBitmap;

/// Over-fetch multiplier used to amortise post-hoc tombstone
/// filtering. Mirrors `crate::hnsw::OVER_FACTOR` but isolated here
/// so future tuning can diverge.
const OVER_FACTOR: usize = 2;

// ---------------------------------------------------------------------------
// EntityHnswParams.
// ---------------------------------------------------------------------------

/// HNSW knobs for the entity index. Defaults from
/// [`Self::default`]: `M=16, ef_construction=100, ef_search=64`,
/// capacity hint 256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntityHnswParams {
    /// Max edges per non-bottom-layer node. Range 4..=64, the same
    /// range the memory HNSW accepts.
    pub m: usize,
    /// Search width during insertion. Range 50..=500.
    /// Entity HNSW uses 100 (lower than memory's 200) — entities are
    /// fewer per shard, the marginal gain of a wider construction
    /// search is small.
    pub ef_construction: usize,
    /// Default search width per query. Range 10..=500. Per-query
    /// overrides are clamped to `[k, ef_search_max]`.
    pub ef_search: usize,
    /// Cap on per-query `ef_search` overrides.
    pub ef_search_max: usize,
    /// Initial `max_elements` hint to `hnsw_rs::Hnsw::new`. The crate
    /// uses this only to pre-size internal tables and it does not cap
    /// insert count, so undersizing costs performance, never
    /// correctness. The default `256` is a small-test footprint; a
    /// shard holding many entities should raise it.
    pub capacity_hint: usize,
}

impl EntityHnswParams {
    /// Validate fields lie in the ranges (entity HNSW
    /// inherits the same range envelope as memory HNSW).
    pub fn validate(&self) -> Result<(), IndexParamsError> {
        if !(4..=64).contains(&self.m) {
            return Err(IndexParamsError::MOutOfRange(self.m));
        }
        if !(50..=500).contains(&self.ef_construction) {
            return Err(IndexParamsError::EfConstructionOutOfRange(
                self.ef_construction,
            ));
        }
        if !(10..=500).contains(&self.ef_search) {
            return Err(IndexParamsError::EfSearchOutOfRange(self.ef_search));
        }
        if self.ef_search_max < self.ef_search {
            return Err(IndexParamsError::EfSearchMaxBelowDefault {
                ef_search: self.ef_search,
                ef_search_max: self.ef_search_max,
            });
        }
        Ok(())
    }
}

impl Default for EntityHnswParams {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 100, // ← vs memory's 200
            ef_search: 64,
            ef_search_max: 500,
            capacity_hint: 256, // ← vs memory's 1024
        }
    }
}

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum EntityHnswError {
    #[error("invalid params: {0}")]
    InvalidParams(#[from] IndexParamsError),

    /// `entity_id` was already inserted — duplicate
    /// inserts are caller bugs; we detect rather than letting
    /// hnsw_rs silently overwrite the embedding.
    #[error("duplicate entity_id {0:?}")]
    DuplicateEntity(EntityId),

    /// `entity_id` is not present in the index — returned by
    /// [`EntityHnswIndex::mark_tombstoned`] when called on a
    /// nonexistent id.
    #[error("entity {0:?} not present in the index")]
    UnknownEntity(EntityId),

    /// `ef_search` override exceeded `ef_search_max`.
    #[error("ef_search {ef} above ef_search_max {max}")]
    EfSearchTooLarge { ef: usize, max: usize },

    #[error("snapshot: {0}")]
    Snapshot(#[from] SnapshotError),
}

// ---------------------------------------------------------------------------
// RebuildReport.
// ---------------------------------------------------------------------------

/// Outcome of [`EntityHnswIndex::rebuild`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RebuildReport {
    /// Number of entities re-inserted from the input iterator.
    pub inserted: usize,
    /// Number of input entries skipped because the caller passed a
    /// duplicate EntityId in the rebuild iterator.
    pub duplicates_skipped: usize,
}

// ---------------------------------------------------------------------------
// EntityHnswIndex.
// ---------------------------------------------------------------------------

/// Per-shard HNSW over entity embeddings (1024-dim stored vectors).
///
/// **Single-writer** by `&mut self` discipline.
pub struct EntityHnswIndex {
    inner: Hnsw<'static, f32, DistCosine>,
    params: EntityHnswParams,
    /// Internal u32 id → EntityId. `None` only after rebuild drops a
    /// slot (or initial state).
    forward: Vec<Option<EntityId>>,
    /// EntityId → internal u32 id (the value used by `inner`).
    reverse: HashMap<EntityId, u32>,
    tombstones: TombstoneBitmap,
}

impl EntityHnswIndex {
    fn fingerprint(params: EntityHnswParams) -> ParamsFingerprint {
        ParamsFingerprint {
            m: u32::try_from(params.m).expect("invariant: m fits in u32"),
            ef_construction: u32::try_from(params.ef_construction)
                .expect("invariant: ef_construction fits in u32"),
            ef_search: u32::try_from(params.ef_search).expect("invariant: ef_search fits in u32"),
            ef_search_max: u32::try_from(params.ef_search_max)
                .expect("invariant: ef_search_max fits in u32"),
            vector_dim: u32::try_from(VECTOR_DIM).expect("invariant: vector dim fits in u32"),
        }
    }

    /// Saves the non-empty index and returns whether a snapshot was written.
    ///
    /// `Ok(false)` means the index was empty and nothing was written. The
    /// `<basename>.brain` wrapper is written last, so a crash mid-save leaves a
    /// snapshot that cannot load.
    pub fn save_snapshot(
        &self,
        dir: &Path,
        basename: &str,
        taken_at_lsn: u64,
        shard_uuid: [u8; 16],
        source_digest: &[u8; 32],
    ) -> Result<bool, EntityHnswError> {
        if self.is_empty() {
            return Ok(false);
        }
        let keys: Vec<[u8; 16]> = self
            .forward
            .iter()
            .map(|id| {
                id.map(EntityId::to_bytes).ok_or_else(|| {
                    EntityHnswError::Snapshot(SnapshotError::Corrupt(
                        "entity forward mapping is missing".into(),
                    ))
                })
            })
            .collect::<Result<_, _>>()?;
        let refs: Vec<&[u8]> = keys.iter().map(|key| key.as_slice()).collect();
        let header = Self::fingerprint(self.params).header(
            shard_uuid,
            taken_at_lsn,
            u64::try_from(self.forward.len()).expect("invariant: node count fits in u64"),
        );
        save_derived_snapshot(
            &self.inner,
            dir,
            basename,
            header,
            &refs,
            &self.tombstones,
            source_digest,
        )?;
        Ok(true)
    }

    /// Loads an index after validating its source digest, shard, parameters, and files.
    pub fn load_snapshot(
        dir: &Path,
        basename: &str,
        shard_uuid: [u8; 16],
        params: EntityHnswParams,
        source_digest: &[u8; 32],
    ) -> Result<(Self, u64), EntityHnswError> {
        params.validate()?;
        let loaded = load_derived_snapshot(
            dir,
            basename,
            16,
            shard_uuid,
            source_digest,
            Self::fingerprint(params),
        )?;
        let mut forward = Vec::with_capacity(loaded.forward_keys.len());
        let mut reverse = HashMap::with_capacity(loaded.forward_keys.len());
        for (internal, key) in loaded.forward_keys.into_iter().enumerate() {
            let id =
                EntityId::from_bytes(key.try_into().expect("invariant: parsed entity key width"));
            let internal_id = u32::try_from(internal).expect("invariant: node count fits in u32");
            forward.push(Some(id));
            reverse.insert(id, internal_id);
        }
        Ok((
            Self {
                inner: loaded.inner,
                params,
                forward,
                reverse,
                tombstones: loaded.tombstones,
            },
            loaded.taken_at_lsn,
        ))
    }

    /// Returns sorted keys for live points; the caller compares them with
    /// authoritative row keys before persisting, so drift from redb is never saved.
    #[must_use]
    pub fn live_keys(&self) -> Vec<[u8; 16]> {
        let mut keys: Vec<[u8; 16]> = self
            .forward
            .iter()
            .enumerate()
            .filter_map(|(i, id)| {
                let internal = u32::try_from(i).expect("invariant: node count fits in u32");
                id.filter(|_| !self.tombstones.is_set(internal))
                    .map(EntityId::to_bytes)
            })
            .collect();
        keys.sort();
        keys
    }

    /// Construct an empty index with the given parameters.
    pub fn new(params: EntityHnswParams) -> Result<Self, EntityHnswError> {
        params.validate()?;
        let inner = Hnsw::<f32, DistCosine>::new(
            params.m,
            params.capacity_hint,
            MAX_LAYER,
            params.ef_construction,
            DistCosine,
        );
        Ok(Self {
            inner,
            params,
            forward: Vec::new(),
            reverse: HashMap::new(),
            tombstones: TombstoneBitmap::new(),
        })
    }

    /// Insert `vector` under `entity_id`.
    ///
    /// Returns [`EntityHnswError::DuplicateEntity`] if `entity_id` is
    /// already present (and the index is left unchanged — no
    /// internal id is burned).
    /// Vectors without a searchable direction leave the index unchanged.
    pub fn insert(
        &mut self,
        entity_id: EntityId,
        vector: &[f32; VECTOR_DIM],
    ) -> Result<(), EntityHnswError> {
        if self.reverse.contains_key(&entity_id) {
            return Err(EntityHnswError::DuplicateEntity(entity_id));
        }
        let Some(direction) = UnitDirection::new(vector) else {
            return Ok(());
        };
        let internal_id = u32::try_from(self.forward.len())
            .expect("invariant: entity count per shard never reaches u32::MAX");
        self.forward.push(Some(entity_id));
        self.reverse.insert(entity_id, internal_id);
        self.inner
            .insert_slice((direction.as_slice(), internal_id as usize));
        Ok(())
    }

    /// Search the top-`k` nearest entities to `query`. Returns
    /// `(EntityId, similarity)` tuples sorted by descending
    /// similarity, then ascending ID. When a tie crosses the result limit,
    /// the lowest IDs among the candidates found are kept. A fetch
    /// covering the graph scores every live point by cosine similarity.
    /// Similarity is in `[-1, 1]`, with `1.0` for identical directions.
    ///
    /// Tombstoned entries are always excluded.
    /// Queries without a searchable direction return no hits.
    pub fn search(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
    ) -> Result<Vec<(EntityId, f32)>, EntityHnswError> {
        self.search_with_ef(query, k, None)
    }

    /// Variant of [`Self::search`] with an explicit `ef_search`
    /// override. Passing `None` uses [`EntityHnswParams::ef_search`];
    /// `Some(v)` is clamped to `[k, ef_search_max]`.
    pub fn search_with_ef(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
    ) -> Result<Vec<(EntityId, f32)>, EntityHnswError> {
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }
        let ef = match ef {
            None => self.params.ef_search,
            Some(v) => {
                if v > self.params.ef_search_max {
                    return Err(EntityHnswError::EfSearchTooLarge {
                        ef: v,
                        max: self.params.ef_search_max,
                    });
                }
                v.max(k)
            }
        };
        let Some(direction) = UnitDirection::new(query) else {
            return Ok(Vec::new());
        };

        // Widen the search when too few live hits remain or the fetch
        // window may cut through a tie at the result limit.
        let total_nodes = self.forward.len();
        let mut ef = ef.min(self.params.ef_search_max);
        let mut fetch_k = k.saturating_mul(OVER_FACTOR).min(total_nodes);
        let mut out: Vec<(EntityId, f32)> = Vec::new();
        // Widening ends at the node count; ef is capped at ef_search_max.
        loop {
            let covered = fetch_k >= total_nodes;
            out.clear();
            out.reserve_exact(fetch_k);
            let neighbours = if covered {
                Vec::new()
            } else {
                self.inner.search(
                    direction.as_slice(),
                    fetch_k,
                    ef.max(fetch_k).min(self.params.ef_search_max),
                )
            };
            let boundary_score = if neighbours.len() == fetch_k {
                neighbours
                    .last()
                    .map(|n| 1.0 - n.distance)
                    .filter(|score| score.is_finite())
            } else {
                None
            };
            let exact = covered
                .then(|| self.inner.get_point_indexation())
                .into_iter()
                .flatten()
                .filter_map(|point| {
                    let Ok(vector) = <&[f32; VECTOR_DIM]>::try_from(point.get_v()) else {
                        return None;
                    };
                    let stored = UnitDirection::new(vector)?;
                    Some((point.get_origin_id(), direction.cosine(&stored)))
                });
            let approximate = neighbours.into_iter().map(|n| (n.d_id, 1.0 - n.distance));
            for (internal_id, score) in exact.chain(approximate) {
                let Ok(internal_id) = u32::try_from(internal_id) else {
                    continue;
                };
                if self.tombstones.is_set(internal_id) {
                    continue;
                }
                let Some(Some(entity_id)) = self.forward.get(internal_id as usize) else {
                    tracing::warn!(
                        internal_id,
                        "entity HNSW returned an internal id with no EntityId mapping; dropping"
                    );
                    continue;
                };
                if score.is_finite() {
                    out.push((*entity_id, score));
                }
            }

            out.sort_unstable_by(|(id_a, score_a), (id_b, score_b)| {
                score_b.total_cmp(score_a).then_with(|| id_a.cmp(id_b))
            });
            let live_boundary_score = out.get(k - 1).map(|(_, score)| *score);
            if out.len() >= k && live_boundary_score != boundary_score {
                break;
            }
            let next_fetch_k = fetch_k.saturating_mul(2).min(total_nodes);
            if next_fetch_k == fetch_k {
                break;
            }
            fetch_k = next_fetch_k;
            ef = ef.saturating_mul(2).min(self.params.ef_search_max);
        }
        out.truncate(k);
        Ok(out)
    }

    /// Mark `entity_id` as tombstoned. Search results filter
    /// tombstoned entries out; the underlying HNSW graph is
    /// unaffected until [`Self::rebuild`].
    pub fn mark_tombstoned(&mut self, entity_id: EntityId) -> Result<(), EntityHnswError> {
        let internal_id = self
            .reverse
            .get(&entity_id)
            .copied()
            .ok_or(EntityHnswError::UnknownEntity(entity_id))?;
        self.tombstones.set(internal_id);
        Ok(())
    }

    #[must_use]
    pub fn is_tombstoned(&self, entity_id: EntityId) -> bool {
        match self.reverse.get(&entity_id).copied() {
            Some(internal_id) => self.tombstones.is_set(internal_id),
            None => false,
        }
    }

    #[must_use]
    pub fn contains(&self, entity_id: EntityId) -> bool {
        self.reverse.contains_key(&entity_id)
    }

    /// Number of mapped entities (including tombstoned).
    #[must_use]
    pub fn len(&self) -> usize {
        self.reverse.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reverse.is_empty()
    }

    /// Count of currently tombstoned entries.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        self.tombstones.count()
    }

    #[must_use]
    pub fn params(&self) -> EntityHnswParams {
        self.params
    }

    /// Discard the current index and re-insert each searchable `(EntityId,
    /// vector)` from `entities`. Tombstones are cleared; the
    /// underlying `hnsw_rs::Hnsw` is replaced with a fresh instance.
    ///
    /// Duplicate EntityIds in the input are skipped (counted in the
    /// returned report). Callers should pre-filter tombstoned
    /// entities; this function does NOT honor any prior tombstone
    /// state.
    pub fn rebuild<I>(&mut self, entities: I) -> Result<RebuildReport, EntityHnswError>
    where
        I: IntoIterator<Item = (EntityId, [f32; VECTOR_DIM])>,
    {
        // Fresh HNSW + fresh mappings.
        self.inner = Hnsw::<f32, DistCosine>::new(
            self.params.m,
            self.params.capacity_hint,
            MAX_LAYER,
            self.params.ef_construction,
            DistCosine,
        );
        self.forward.clear();
        self.reverse.clear();
        self.tombstones.clear();

        let mut report = RebuildReport::default();
        for (id, vector) in entities {
            if self.reverse.contains_key(&id) {
                report.duplicates_skipped += 1;
                continue;
            }
            let Some(direction) = UnitDirection::new(&vector) else {
                continue;
            };
            let internal_id = u32::try_from(self.forward.len())
                .expect("invariant: rebuilt entity count never reaches u32::MAX");
            self.forward.push(Some(id));
            self.reverse.insert(id, internal_id);
            self.inner
                .insert_slice((direction.as_slice(), internal_id as usize));
            report.inserted += 1;
        }
        Ok(report)
    }
}

/// Read-only entity vector search as the resolve handler (tier 3) needs it.
///
/// Abstracts the concrete per-shard [`EntityHnswIndex`] behind an object-safe
/// trait so `brain-ops` can query the index without owning its lock or the
/// `hnsw_rs` types. The query is a plain `&[f32]` (the caller's embedding, of
/// [`VECTOR_DIM`]); implementations return `(entity, cosine)` pairs descending
/// by score and yield an empty vec when the index is empty or the query is the
/// wrong width — the resolver treats "no in-band hit" and "no index" the same
/// (fall through to the create fallback).
pub trait EntityVectorIndex: Send + Sync {
    /// Top-`k` nearest live entities to `query` (cosine, descending).
    fn search(&self, query: &[f32], k: usize) -> Vec<(EntityId, f32)>;

    /// Insert `(entity_id, vector)` into the index unless the entity is already
    /// present. Best-effort: a wrong-width vector or an insert error leaves the
    /// entity durable but tier-3-unreachable until a rebuild (implementations
    /// log and move on rather than failing the caller's write). Lets the write
    /// path keep explicitly-created entities embedding-resolvable, matching the
    /// extraction path which already stages entity vectors into the index.
    fn insert(&self, entity_id: EntityId, vector: &[f32]);
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn zeros() -> [f32; VECTOR_DIM] {
        [0.0; VECTOR_DIM]
    }

    /// Build a normalized 1024-dim vector with a single "1.0" peak at
    /// index `seed % VECTOR_DIM` for deterministic, well-spaced
    /// fixtures. (The embedder's outputs are L2-normalised; one-hot is the
    /// simplest reasonable approximation for unit-tests.)
    fn one_hot(seed: usize) -> [f32; VECTOR_DIM] {
        let mut v = zeros();
        v[seed % VECTOR_DIM] = 1.0;
        v
    }

    #[test]
    fn equal_scores_at_the_k_boundary_keep_the_lowest_ids_whatever_the_insertion_order() {
        let id = |n| {
            let mut bytes = [0; 16];
            bytes[15] = n;
            EntityId::from_bytes(bytes)
        };
        let forward: Vec<u8> = (1..=9).collect();
        let reverse: Vec<u8> = (1..=9).rev().collect();
        for order in [forward, reverse] {
            let mut index = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
            for n in order {
                let mut vector = zeros();
                (vector[0], vector[usize::from(n)]) = if n == 9 {
                    (0.9, (1.0_f32 - 0.9_f32.powi(2)).sqrt())
                } else {
                    (0.8, 0.6)
                };
                index.insert(id(n), &vector).unwrap();
            }
            let hits: Vec<_> = index
                .search(&one_hot(0), 3)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            assert_eq!(hits, [id(9), id(1), id(2)]);
        }
    }

    /// The query / anchor vector the widening tests probe with.
    fn query() -> [f32; VECTOR_DIM] {
        one_hot(0)
    }

    /// A vector in a tight cluster around [`query`]: a dominant query
    /// component plus a unique perturbation of magnitude `mag` on dimension
    /// `1 + seed`. Cosine to the query is ~1.0 and every such point occupies
    /// a distinct location (no duplicate cluster to trap the traversal), so
    /// the small graphs stay well-connected and HNSW returns them with
    /// essentially full recall. `mag` sets the (small) distance from the
    /// query: smaller = nearer. The tests never depend on HNSW surfacing
    /// genuinely far nodes, which it does not guarantee on tiny graphs.
    fn near_at(seed: usize, mag: f32) -> [f32; VECTOR_DIM] {
        let mut v = zeros();
        v[0] = 1.0;
        v[1 + (seed % (VECTOR_DIM - 1))] = mag;
        v
    }

    // The params / insert / search / tombstone / rebuild matrix is covered
    // by the strictly-richer suite in `statement_hnsw.rs`. Only the
    // entity-specific `is_tombstoned` round-trip and the search-widening
    // escalation live here.

    #[test]
    fn is_tombstoned_round_trip() {
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        let id = EntityId::new();
        idx.insert(id, &one_hot(0)).unwrap();
        assert!(!idx.is_tombstoned(id));
        idx.mark_tombstoned(id).unwrap();
        assert!(idx.is_tombstoned(id));
    }

    #[test]
    fn search_widens_past_tombstone_attrition() {
        // A dense hub of 24 tombstoned entities occupies the query's nearest
        // ring — far more than the initial fetch window (k*OVER_FACTOR =
        // 5*2 = 10) — so a single fixed fetch lands entirely on tombstoned
        // neighbours and collapses to zero live results. A comfortable
        // surplus of 12 live entities sits in a slightly farther ring of the
        // same tight cluster (each ~cosine 1.0 to the query, all on distinct
        // dimensions so the graph is densely connected and HNSW recalls them
        // reliably). Escalation must widen the fetch past the tombstoned
        // front until the k live results survive.
        //
        // Density is load-bearing: a large, well-connected cluster (as in the
        // reliable statement-question widening test) lets the widened search
        // reach the live ring; a sparse handful of points can leave the far
        // ring unreachable on the approximate graph.
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        let tombstoned: Vec<EntityId> = (0..24).map(|_| EntityId::new()).collect();
        for (i, id) in tombstoned.iter().enumerate() {
            idx.insert(*id, &near_at(i, 0.01)).unwrap();
        }
        let live: Vec<EntityId> = (0..12).map(|_| EntityId::new()).collect();
        for (i, id) in live.iter().enumerate() {
            idx.insert(*id, &near_at(30 + i, 0.02)).unwrap();
        }
        for id in &tombstoned {
            idx.mark_tombstoned(*id).unwrap();
        }

        let r = idx.search(&query(), 5).unwrap();
        assert_eq!(r.len(), 5, "escalation should still return k live results");
        let got: Vec<EntityId> = r.iter().map(|(id, _)| *id).collect();
        for id in &tombstoned {
            assert!(!got.contains(id), "tombstoned id surfaced after widening");
        }
        for id in &got {
            assert!(live.contains(id), "unexpected non-live entity in results");
        }
    }

    #[test]
    fn search_exhausts_cleanly_when_fewer_than_k_live() {
        // Only 3 live of 6 total; search(k=5) can never reach k, so it must
        // terminate cleanly (no infinite escalation loop) and return only live
        // survivors — never fabricate up to k, never leak a tombstoned entry.
        // The 3 live entities sit in a tight cluster around the query (cosine
        // ~1.0) while the 3 tombstoned entities are orthogonal to it (cosine
        // ~0, distinct far dimensions), so the live trio is unambiguously the
        // query's nearest neighbourhood.
        //
        // The assertions bound the exhaustion behaviour — a non-empty subset
        // of the live set, strictly fewer than k, with no tombstoned leak —
        // rather than demanding exact full recall. Exactly how many of the
        // few live points HNSW surfaces from a tiny graph is an approximate-
        // recall property of the index itself (even ef widened to its maximum
        // occasionally drops one node on a near-degenerate graph), not of the
        // exhaustion/termination logic this test exists to pin down.
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        let live: Vec<EntityId> = (0..3).map(|_| EntityId::new()).collect();
        for (i, id) in live.iter().enumerate() {
            idx.insert(*id, &near_at(i, 0.01)).unwrap();
        }
        let tombstoned: Vec<EntityId> = (0..3).map(|_| EntityId::new()).collect();
        for (i, id) in tombstoned.iter().enumerate() {
            idx.insert(*id, &one_hot(100 + i)).unwrap();
            idx.mark_tombstoned(*id).unwrap();
        }

        let r = idx.search(&query(), 5).unwrap();
        assert!(!r.is_empty(), "live survivors must remain reachable");
        assert!(
            r.len() <= live.len(),
            "must not return more than the live count on exhaustion"
        );
        assert!(
            r.len() < 5,
            "cannot reach k when fewer than k live entries exist"
        );
        let got: Vec<EntityId> = r.iter().map(|(id, _)| *id).collect();
        for id in &got {
            assert!(live.contains(id), "returned id must be a live survivor");
        }
        for id in &tombstoned {
            assert!(!got.contains(id), "tombstoned id must not surface");
        }
    }

    #[test]
    fn snapshot_round_trips_and_search_survives() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        let ids: Vec<EntityId> = (0..3).map(|_| EntityId::new()).collect();
        for (i, id) in ids.iter().enumerate() {
            idx.insert(*id, &one_hot(i)).unwrap();
        }
        idx.mark_tombstoned(ids[1]).unwrap();
        let before = idx.search(&one_hot(0), 1).unwrap();
        assert!(idx
            .save_snapshot(dir.path(), "entity", 7, [1; 16], &[9; 32])
            .unwrap());
        let (loaded, lsn) = EntityHnswIndex::load_snapshot(
            dir.path(),
            "entity",
            [1; 16],
            EntityHnswParams::default(),
            &[9; 32],
        )
        .unwrap();
        assert_eq!(lsn, 7);
        assert_eq!(loaded.len(), idx.len());
        assert_eq!(loaded.tombstone_count(), 1);
        assert!(loaded.is_tombstoned(ids[1]));
        assert!(!loaded
            .search(&one_hot(1), 3)
            .unwrap()
            .iter()
            .any(|(id, _)| *id == ids[1]));
        assert_eq!(loaded.search(&one_hot(0), 1).unwrap()[0].0, before[0].0);
    }

    #[test]
    fn snapshot_of_an_empty_index_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        assert!(!idx
            .save_snapshot(dir.path(), "empty", 0, [0; 16], &[0; 32])
            .unwrap());
        assert!(!dir.path().join("empty.brain").exists());
    }

    #[test]
    fn load_refuses_a_stale_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        idx.insert(EntityId::new(), &one_hot(0)).unwrap();
        idx.save_snapshot(dir.path(), "entity", 0, [1; 16], &[1; 32])
            .unwrap();
        assert!(matches!(
            EntityHnswIndex::load_snapshot(
                dir.path(),
                "entity",
                [1; 16],
                EntityHnswParams::default(),
                &[2; 32]
            ),
            Err(EntityHnswError::Snapshot(SnapshotError::Stale))
        ));
    }

    #[test]
    fn load_refuses_a_foreign_shard_uuid() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        idx.insert(EntityId::new(), &one_hot(0)).unwrap();
        idx.save_snapshot(dir.path(), "entity", 0, [1; 16], &[1; 32])
            .unwrap();
        assert!(matches!(
            EntityHnswIndex::load_snapshot(
                dir.path(),
                "entity",
                [2; 16],
                EntityHnswParams::default(),
                &[1; 32]
            ),
            Err(EntityHnswError::Snapshot(SnapshotError::Corrupt(_)))
        ));
    }

    #[test]
    fn load_refuses_changed_params() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        idx.insert(EntityId::new(), &one_hot(0)).unwrap();
        idx.save_snapshot(dir.path(), "entity", 0, [1; 16], &[1; 32])
            .unwrap();
        let mut changed = EntityHnswParams::default();
        changed.ef_construction += 1;
        assert!(matches!(
            EntityHnswIndex::load_snapshot(dir.path(), "entity", [1; 16], changed, &[1; 32]),
            Err(EntityHnswError::Snapshot(
                SnapshotError::ParamsMismatch { .. }
            ))
        ));
    }

    #[test]
    fn load_refuses_a_corrupt_wrapper() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        idx.insert(EntityId::new(), &one_hot(0)).unwrap();
        idx.save_snapshot(dir.path(), "entity", 0, [1; 16], &[1; 32])
            .unwrap();
        let path = dir.path().join("entity.brain");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[70] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            EntityHnswIndex::load_snapshot(
                dir.path(),
                "entity",
                [1; 16],
                EntityHnswParams::default(),
                &[1; 32]
            ),
            Err(EntityHnswError::Snapshot(SnapshotError::Corrupt(_)))
        ));
    }

    #[test]
    fn load_refuses_a_corrupt_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        idx.insert(EntityId::new(), &one_hot(0)).unwrap();
        idx.save_snapshot(dir.path(), "entity", 0, [1; 16], &[1; 32])
            .unwrap();
        let path = dir.path().join("entity.hnsw.data");
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        let error = EntityHnswIndex::load_snapshot(
            dir.path(),
            "entity",
            [1; 16],
            EntityHnswParams::default(),
            &[1; 32],
        )
        .err()
        .expect("corrupt sibling must be rejected");
        assert!(error.to_string().contains("data"));
        assert!(matches!(
            error,
            EntityHnswError::Snapshot(SnapshotError::Corrupt(_))
        ));
    }

    #[test]
    fn load_without_a_wrapper_is_an_io_error() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        idx.insert(EntityId::new(), &one_hot(0)).unwrap();
        idx.save_snapshot(dir.path(), "entity", 0, [1; 16], &[1; 32])
            .unwrap();
        std::fs::remove_file(dir.path().join("entity.brain")).unwrap();
        assert!(matches!(
            EntityHnswIndex::load_snapshot(
                dir.path(),
                "entity",
                [1; 16],
                EntityHnswParams::default(),
                &[1; 32]
            ),
            Err(EntityHnswError::Snapshot(SnapshotError::Io(_)))
        ));
    }

    #[test]
    fn live_keys_excludes_tombstoned_points_and_is_sorted() {
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        let a = EntityId::new();
        let b = EntityId::new();
        idx.insert(a, &one_hot(0)).unwrap();
        idx.insert(b, &one_hot(1)).unwrap();
        idx.mark_tombstoned(a).unwrap();
        let keys = idx.live_keys();
        assert_eq!(keys, vec![b.to_bytes()]);
        assert!(keys.windows(2).all(|w| w[0] <= w[1]));
    }
}
