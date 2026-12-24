//! `HnswIndex` — full-precision HNSW over memory embeddings.
//!
//! Stores the 1024-dim vectors directly in the graph under
//! cosine distance. Mirrors [`crate::entity_hnsw::EntityHnswIndex`] and
//! [`crate::statement_hnsw::StatementHnswIndex`].
//!
//! Search scores every stored point when the fetch window covers the graph.
//! Smaller windows use the HNSW graph to select candidates.
//!
//! **Single-writer:** `insert` takes `&mut self`.

use std::{collections::HashMap, path::Path};

use brain_core::MemoryId;
use hnsw_rs::prelude::{DistCosine, Hnsw};
use thiserror::Error;

use crate::flat::UnitDirection;
use crate::idmap::{IdMap, IdMapError};
use crate::params::{IndexParams, IndexParamsError, DEFAULT_CAPACITY_HINT, MAX_LAYER, VECTOR_DIM};
use crate::tombstones::TombstoneBitmap;

/// First-pass candidate multiplier for filtered searches.
const OVER_FACTOR: usize = 2;

/// Per-shard HNSW over memory embeddings (full-precision, cosine).
///
/// **Single-writer** by `&mut self` discipline.
pub struct HnswIndex {
    inner: Hnsw<'static, f32, DistCosine>,
    params: IndexParams,
    id_map: IdMap,
    tombstones: TombstoneBitmap,
}

#[derive(Default)]
struct SearchWork {
    admission_checks: usize,
    traversals: usize,
}

#[derive(Debug, Error)]
pub enum HnswError {
    #[error("invalid params: {0}")]
    InvalidParams(#[from] IndexParamsError),

    #[error("duplicate memory_id: {memory_id_bytes:?}")]
    DuplicateMemoryId { memory_id_bytes: [u8; 16] },

    #[error("id_map exhausted: u32::MAX internal ids allocated")]
    IdMapExhausted,

    #[error("memory_id not found in id_map: {memory_id_bytes:?}")]
    MemoryIdNotFound { memory_id_bytes: [u8; 16] },

    #[error("snapshot I/O: {0}")]
    SnapshotIo(#[from] std::io::Error),

    #[error("invalid snapshot: {0}")]
    SnapshotCorrupt(String),

    #[error(
        "snapshot graph uses M={snapshot_m}, ef_construction={snapshot_ef_construction}; configured M={configured_m}, ef_construction={configured_ef_construction}"
    )]
    SnapshotParamsMismatch {
        snapshot_m: usize,
        configured_m: usize,
        snapshot_ef_construction: usize,
        configured_ef_construction: usize,
    },
}

impl From<IdMapError> for HnswError {
    fn from(e: IdMapError) -> Self {
        match e {
            IdMapError::AlreadyInserted { memory_id_bytes } => {
                HnswError::DuplicateMemoryId { memory_id_bytes }
            }
            IdMapError::Exhausted => HnswError::IdMapExhausted,
        }
    }
}

pub fn compare_hits(a: &(MemoryId, f32), b: &(MemoryId, f32)) -> std::cmp::Ordering {
    if a.1 == b.1 {
        a.0.raw().cmp(&b.0.raw())
    } else {
        b.1.total_cmp(&a.1)
    }
}

impl HnswIndex {
    /// Build a fresh empty index with the given parameters.
    pub fn new(params: IndexParams) -> Result<Self, HnswError> {
        Self::with_capacity_hint(params, DEFAULT_CAPACITY_HINT)
    }

    /// Build a fresh empty index pre-sized for `capacity_hint` vectors.
    ///
    /// The hint sizes `hnsw_rs`' internal tables only. It caps nothing: any
    /// number of vectors may be inserted whatever the hint said, and a hint of
    /// zero is accepted. A caller that knows its corpus size passes it so a
    /// large build does not grow those tables repeatedly.
    pub fn with_capacity_hint(
        params: IndexParams,
        capacity_hint: usize,
    ) -> Result<Self, HnswError> {
        params.validate()?;
        let inner = Hnsw::<f32, DistCosine>::new(
            params.m,
            capacity_hint,
            MAX_LAYER,
            params.ef_construction,
            DistCosine,
        );
        Ok(Self {
            inner,
            params,
            id_map: IdMap::new(),
            tombstones: TombstoneBitmap::new(),
        })
    }

    fn stored_lanes(vector: &[f32; VECTOR_DIM]) -> Option<UnitDirection> {
        UnitDirection::new(vector)
    }

    fn direction_from_stored_lanes(lanes: &[f32]) -> Option<UnitDirection> {
        let Ok(lanes) = <&[f32; VECTOR_DIM]>::try_from(lanes) else {
            return None;
        };
        UnitDirection::new(lanes)
    }

    /// Direction used for exact scoring after the vector is stored.
    pub fn stored_scoring_direction(vector: &[f32; VECTOR_DIM]) -> Option<UnitDirection> {
        Self::direction_from_stored_lanes(Self::stored_lanes(vector)?.as_slice())
    }

    /// Insert a full-precision vector under `memory_id`.
    /// Vectors without a searchable direction are accepted without adding a node.
    pub fn insert(
        &mut self,
        memory_id: MemoryId,
        vector: &[f32; VECTOR_DIM],
    ) -> Result<(), HnswError> {
        let Some(direction) = Self::stored_lanes(vector) else {
            return Ok(());
        };
        let internal_id = self.id_map.insert(memory_id)?;
        self.inner
            .insert_slice((direction.as_slice(), internal_id as usize));
        Ok(())
    }

    /// Search the `k` nearest memories to `query`, returning
    /// `(MemoryId, cosine_similarity)` sorted by descending similarity,
    /// then ascending id. Tombstoned and filtered-out ids are excluded.
    /// A fetch window covering every node scores the stored directions directly.
    ///
    /// A search applies the caller's filter to at most `ef_search_max` live
    /// candidates in nearest-first order. Covered passes break admission ties
    /// by ascending id. The beam can widen past tombstones and widens when
    /// a full graph pass ends with the same score as the kth hit, within
    /// the raw window and admission limits.
    #[must_use]
    pub fn search<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        filter: F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    {
        self.search_with_work(query, k, ef, filter).0
    }

    fn search_with_work<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        filter: F,
    ) -> (Vec<(MemoryId, f32)>, SearchWork)
    where
        F: Fn(MemoryId) -> bool,
    {
        self.search_live_with_work(query, k, ef, 0, |_| false, filter)
    }

    /// Search a published graph with an upper bound on externally hidden nodes.
    /// Hidden nodes skip admission. The filter sees nearest candidates first,
    /// with ascending-id ties on covered passes. A full graph pass widens if
    /// its worst score ties with the kth hit, within the search limits.
    pub fn search_live(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        hidden_count: usize,
        is_hidden: impl Fn(MemoryId) -> bool,
        filter: impl Fn(MemoryId) -> bool,
    ) -> Vec<(MemoryId, f32)> {
        self.search_live_with_work(query, k, ef, hidden_count, is_hidden, filter)
            .0
    }

    fn search_live_with_work(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        hidden_count: usize,
        is_hidden: impl Fn(MemoryId) -> bool,
        filter: impl Fn(MemoryId) -> bool,
    ) -> (Vec<(MemoryId, f32)>, SearchWork) {
        let node_count = self.len();
        let tombstone_count = self.tombstone_count();
        let ceiling = node_count
            .saturating_sub(tombstone_count)
            .min(self.params.ef_search_max);
        let k = k.min(ceiling);
        let mut work = SearchWork::default();
        if k == 0 {
            return (Vec::new(), work);
        }

        let Some(direction) = UnitDirection::new(query) else {
            return (Vec::new(), work);
        };

        let raw_ceiling = ceiling
            .saturating_add(tombstone_count)
            .saturating_add(hidden_count)
            .min(node_count);
        let mut window = self
            .resolve_ef(k, ef)
            .max(k.saturating_mul(OVER_FACTOR))
            .min(ceiling);
        let mut verdicts = HashMap::with_capacity(window);
        let mut results = Vec::with_capacity(k);
        loop {
            results.clear();
            let covered = window >= node_count;
            let neighbours = if covered {
                Vec::new()
            } else {
                work.traversals += 1;
                self.inner.search(direction.as_slice(), window, window)
            };
            let boundary_score = if neighbours.len() == window {
                neighbours.last().map(|n| 1.0 - n.distance)
            } else {
                None
            };
            let live_id = |internal_id| {
                let Ok(internal_id) = u32::try_from(internal_id) else {
                    return None;
                };
                if self.tombstones.is_set(internal_id) {
                    return None;
                }
                let Some(memory_id) = self.id_map.lookup_reverse(internal_id) else {
                    tracing::warn!(
                        internal_id,
                        "hnsw_rs returned an internal id with no MemoryId mapping; dropping",
                    );
                    return None;
                };
                (!is_hidden(memory_id)).then_some((internal_id, memory_id))
            };
            let mut exact = Vec::new();
            if covered {
                exact.extend(
                    self.inner
                        .get_point_indexation()
                        .into_iter()
                        .filter_map(|point| {
                            let (internal_id, memory_id) = live_id(point.get_origin_id())?;
                            let stored = Self::direction_from_stored_lanes(point.get_v())?;
                            let score = direction.cosine(&stored);
                            score
                                .is_finite()
                                .then_some((internal_id, (memory_id, score)))
                        }),
                );
                exact.sort_unstable_by(|(_, a), (_, b)| compare_hits(a, b));
            }
            let approximate = neighbours.into_iter().filter_map(|n| {
                let score = 1.0 - n.distance;
                if !score.is_finite() {
                    return None;
                }
                let (internal_id, memory_id) = live_id(n.d_id)?;
                Some((internal_id, (memory_id, score)))
            });
            for (internal_id, (memory_id, score)) in exact.into_iter().chain(approximate) {
                let admitted = match verdicts.get(&internal_id) {
                    Some(&verdict) => verdict,
                    None if verdicts.len() < ceiling => {
                        let verdict = filter(memory_id);
                        verdicts.insert(internal_id, verdict);
                        verdict
                    }
                    None => false,
                };
                if admitted {
                    results.push((memory_id, score));
                }
            }
            results.sort_unstable_by(compare_hits);
            let enough_hits = results
                .get(k - 1)
                .is_some_and(|hit| Some(hit.1) != boundary_score);
            if enough_hits || window == raw_ceiling || verdicts.len() == ceiling {
                break;
            }
            window = if window < ceiling {
                ceiling
            } else {
                window.saturating_mul(2).min(raw_ceiling)
            };
        }
        results.truncate(k);
        work.admission_checks = verdicts.len();
        tracing::debug!(
            admission_checks = work.admission_checks as u64,
            traversals = work.traversals as u64,
            "hnsw search work"
        );
        (results, work)
    }

    /// Convenience: search with no extra filter.
    #[must_use]
    pub fn search_all(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
    ) -> Vec<(MemoryId, f32)> {
        self.search(query, k, ef, |_| true)
    }

    /// Mark a memory as tombstoned. Search skips tombstoned candidates
    /// implicitly. Returns [`HnswError::MemoryIdNotFound`] if the id
    /// was never inserted.
    pub fn mark_tombstoned(&mut self, memory_id: MemoryId) -> Result<(), HnswError> {
        let internal_id =
            self.id_map
                .lookup_forward(memory_id)
                .ok_or(HnswError::MemoryIdNotFound {
                    memory_id_bytes: memory_id.to_be_bytes(),
                })?;
        self.tombstones.set(internal_id);
        Ok(())
    }

    /// `true` if `memory_id` is currently tombstoned. Returns `false`
    /// for unknown ids (read-only paths are fail-soft).
    #[must_use]
    pub fn is_tombstoned(&self, memory_id: MemoryId) -> bool {
        self.id_map
            .lookup_forward(memory_id)
            .is_some_and(|internal| self.tombstones.is_set(internal))
    }

    /// True iff `memory_id` was inserted (regardless of tombstone state).
    #[must_use]
    pub fn contains(&self, memory_id: MemoryId) -> bool {
        self.id_map.lookup_forward(memory_id).is_some()
    }

    /// Total nodes in the HNSW (tombstoned or not).
    #[must_use]
    pub fn len(&self) -> usize {
        self.id_map.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id_map.len() == 0
    }

    /// Number of tombstoned entries — bits set in the local
    /// tombstone bitmap.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        self.tombstones.count()
    }

    /// The configured params.
    #[must_use]
    pub fn params(&self) -> IndexParams {
        self.params
    }

    /// Apply query settings to a graph built with matching construction parameters.
    pub fn with_configured_params(mut self, configured: IndexParams) -> Result<Self, HnswError> {
        configured.validate()?;
        if self.params.m != configured.m
            || self.params.ef_construction != configured.ef_construction
        {
            return Err(HnswError::SnapshotParamsMismatch {
                snapshot_m: self.params.m,
                configured_m: configured.m,
                snapshot_ef_construction: self.params.ef_construction,
                configured_ef_construction: configured.ef_construction,
            });
        }
        self.params = configured;
        Ok(self)
    }

    /// Append vectors for requested, searchable nodes in this graph.
    pub fn append_searchable_vectors(
        &self,
        ids: &std::collections::HashSet<MemoryId>,
        out: &mut Vec<(MemoryId, [f32; VECTOR_DIM])>,
    ) {
        if ids.is_empty() || self.is_empty() {
            return;
        }
        for point in self.inner.get_point_indexation() {
            let Ok(internal) = u32::try_from(point.get_origin_id()) else {
                continue;
            };
            let Some(id) = self.id_map.lookup_reverse(internal) else {
                continue;
            };
            if ids.contains(&id) && !self.tombstones.is_set(internal) {
                if let Ok(vector) = <[f32; VECTOR_DIM]>::try_from(point.get_v()) {
                    out.push((id, vector));
                }
            }
        }
    }

    /// Borrow the internal id-map. Snapshot writers need this to
    /// serialise the forward direction + `next_id`.
    #[must_use]
    pub fn id_map(&self) -> &IdMap {
        &self.id_map
    }

    /// Borrow the internal tombstone bitmap. Snapshot writers need
    /// this to serialise the bitmap and its set-count.
    #[must_use]
    pub fn tombstones(&self) -> &TombstoneBitmap {
        &self.tombstones
    }

    /// Resolve the effective `ef_search` for a single query.
    ///
    /// An explicit per-query `ef` wins; otherwise the wider of the configured
    /// `ef_search` and `k * ef_factor` is used. `ef_factor` defaults to 1, so
    /// this reproduces the previous `max(ef_search, k)` exactly until an
    /// operator raises it.
    fn resolve_ef(&self, k: usize, ef: Option<usize>) -> usize {
        let derived = k.saturating_mul(self.params.ef_factor);
        let requested = ef.unwrap_or_else(|| self.params.ef_search.max(derived));
        requested.max(k).min(self.params.ef_search_max)
    }

    /// Dump the inner `hnsw_rs` graph to `<dir>/<basename>.hnsw.{graph,data}`.
    /// Wraps [`hnsw_rs::api::AnnT::file_dump`]. Caller ensures `dir` exists.
    pub fn file_dump(&self, dir: &Path, basename: &str) -> Result<String, HnswError> {
        use hnsw_rs::api::AnnT;
        self.inner
            .file_dump(dir, basename)
            .map_err(|e| HnswError::SnapshotIo(std::io::Error::other(format!("file_dump: {e}"))))
    }

    /// Rehydrate from persisted parts. Used by snapshot-load: the
    /// `inner` Hnsw graph is reloaded via `hnsw_rs::HnswIo`, and the
    /// id_map/tombstones are reconstructed from the wrapper body.
    #[must_use]
    pub fn from_persisted_parts(
        params: IndexParams,
        inner: Hnsw<'static, f32, DistCosine>,
        id_map: IdMap,
        tombstones: TombstoneBitmap,
    ) -> Self {
        Self {
            inner,
            params,
            id_map,
            tombstones,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configured_params_apply_only_to_a_compatible_graph() {
        let built = IndexParams::default();
        let configured = IndexParams {
            ef_search: 32,
            ef_search_max: 128,
            ef_factor: 3,
            ..built
        };
        let index = HnswIndex::new(built)
            .unwrap()
            .with_configured_params(configured)
            .unwrap();
        assert_eq!(index.params(), configured);

        for incompatible in [
            IndexParams { m: 8, ..configured },
            IndexParams {
                ef_construction: 100,
                ..configured
            },
        ] {
            assert!(matches!(
                HnswIndex::new(built)
                    .unwrap()
                    .with_configured_params(incompatible),
                Err(HnswError::SnapshotParamsMismatch { .. })
            ));
        }
        assert!(matches!(
            index.with_configured_params(IndexParams {
                ef_factor: 0,
                ..configured
            }),
            Err(HnswError::InvalidParams(_))
        ));
    }

    /// Build a normalized 1024-dim vector with a single "1.0" peak at
    /// index `seed % VECTOR_DIM`, matching the entity/statement HNSW
    /// fixtures (the embedder's outputs are L2-normalised; one-hot approximates it).
    fn one_hot(seed: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v[seed % VECTOR_DIM] = 1.0;
        v
    }

    fn mid(n: u64) -> MemoryId {
        MemoryId::pack(1, n, 1)
    }

    /// A corpus with real distance structure, for the over-fetch tests.
    ///
    /// `one_hot` makes every vector mutually orthogonal, so under cosine
    /// EVERY non-exact match sits at distance 1.0 — identical. A greedy graph
    /// walk then has no gradient to follow and the result rests entirely on
    /// how `hnsw_rs` happened to assign layers, which it seeds with
    /// `StdRng::from_os_rng()` — a fresh OS seed on every single run. That is
    /// not a corpus the over-fetch logic can be measured against; it made
    /// `search_fills_k_through_a_selective_filter` return 1 of 10 in CI while
    /// passing 14,120 consecutive local runs.
    ///
    /// Here every vector shares one axis with the query and tilts away from it
    /// by a distinct amount, so cosine similarity is strictly decreasing in
    /// `n` and every pair is distinguishable. That is also the shape of the
    /// real input: the embedder's outputs are L2-normalised and clustered, never
    /// mutually orthogonal. Unit norm holds exactly, since
    /// `(1 - t^2) + t^2 == 1`.
    fn graded(n: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        // t stays well under 1 for the corpus sizes used below, so the shared
        // component never vanishes and the ordering never degenerates.
        let t = n as f32 / 128.0;
        v[0] = (1.0 - t * t).sqrt();
        v[1 + (n % (VECTOR_DIM - 1))] = t;
        v
    }

    #[test]
    fn tiny_directions_survive_hnsw_insert_and_search() {
        let mut index = HnswIndex::new(IndexParams::default()).unwrap();
        for n in 0..10 {
            index.insert(mid(n as u64), &graded(n)).unwrap();
        }
        for (id, n) in [(100, 0), (101, 3)] {
            let tiny = graded(n).map(|lane| lane * 1e-21);
            index.insert(mid(id), &tiny).unwrap();

            for scale in [1e-21, 1e-22] {
                let query = graded(n).map(|lane| lane * scale);
                let hits = index.search_all(&query, 12, None);
                assert!(hits.iter().all(|(_, score)| score.is_finite()));
                let (_, score) = hits.iter().find(|(hit, _)| *hit == mid(id)).unwrap();
                assert!((score - 1.0).abs() < 1e-5, "{hits:?}");
            }
        }
    }

    /// End-to-end scenario over the live `HnswIndex`: insert →
    /// contains → search returns it → tombstone excludes → tombstone
    /// of an unknown id errors. Mirrors the entity/statement HNSW
    /// matrix against `MemoryId`. (`HnswIndex` has no in-place
    /// `rebuild`; tombstone compaction happens via snapshot reload.)
    #[test]
    fn insert_search_tombstone_rebuild_scenario() {
        let mut idx = HnswIndex::new(IndexParams::default()).unwrap();

        let a = mid(1);
        let b = mid(2);
        let c = mid(3);
        idx.insert(a, &one_hot(0)).unwrap();
        idx.insert(b, &one_hot(1)).unwrap();
        idx.insert(c, &one_hot(2)).unwrap();

        // contains
        assert!(idx.contains(a));
        assert!(!idx.contains(mid(99)));
        assert_eq!(idx.len(), 3);

        // search returns the self-match with ~1.0 similarity
        let r = idx.search_all(&one_hot(1), 1, None);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0, b);
        assert!(
            r[0].1 > 0.99,
            "self-search similarity should be ~1.0; got {}",
            r[0].1
        );

        // tombstone excludes from search
        idx.mark_tombstoned(b).unwrap();
        assert!(idx.is_tombstoned(b));
        assert_eq!(idx.tombstone_count(), 1);
        let r = idx.search_all(&one_hot(1), 3, None);
        let ids: Vec<MemoryId> = r.iter().map(|(id, _)| *id).collect();
        assert!(!ids.contains(&b), "tombstoned id surfaced in search");

        // tombstone on an unknown id errors
        let err = idx.mark_tombstoned(mid(99)).expect_err("unknown id");
        assert!(matches!(err, HnswError::MemoryIdNotFound { .. }));
    }

    // ── ef derivation ──────────────────────────────────────────────────────

    /// At the shipped default `ef_factor = 1`, `resolve_ef` yields
    /// `max(ef_search, k)`, so the knob costs nothing until an operator raises it.
    #[test]
    fn default_ef_factor_reproduces_prior_behaviour() {
        let idx = HnswIndex::new(IndexParams::default()).unwrap();
        let p = IndexParams::default();
        assert_eq!(p.ef_factor, 1, "the shipped default must be a no-op");

        // k below ef_search -> ef_search wins, as before.
        assert_eq!(idx.resolve_ef(10, None), p.ef_search);
        // k above ef_search -> floored on k, as before.
        assert_eq!(idx.resolve_ef(200, None), 200);
        // an explicit ef still wins, still clamped to [k, max].
        assert_eq!(idx.resolve_ef(10, Some(300)), 300);
        assert_eq!(idx.resolve_ef(10, Some(5)), 10, "clamped up to k");
        assert_eq!(
            idx.resolve_ef(10, Some(9_000)),
            p.ef_search_max,
            "clamped down to the ceiling"
        );
    }

    /// With a factor set, `ef` scales with `k` and still respects the ceiling.
    /// Weaviate's equivalent factor is 8 against the same 500 cap.
    #[test]
    fn ef_factor_scales_with_k_and_respects_the_ceiling() {
        let params = IndexParams {
            ef_factor: 8,
            ..IndexParams::default()
        };
        params.validate().expect("factor 8 is in range");
        let idx = HnswIndex::new(params).unwrap();

        // 10 * 8 = 80, which beats ef_search (64).
        assert_eq!(idx.resolve_ef(10, None), 80);
        // 64 * 8 = 512 -> clamped to ef_search_max.
        assert_eq!(idx.resolve_ef(64, None), params.ef_search_max);
        // An explicit per-query ef still overrides the derivation.
        assert_eq!(idx.resolve_ef(10, Some(100)), 100);
    }

    #[test]
    fn ef_factor_is_validated() {
        for bad in [0usize, 17] {
            let p = IndexParams {
                ef_factor: bad,
                ..IndexParams::default()
            };
            assert!(
                matches!(p.validate(), Err(IndexParamsError::EfFactorOutOfRange(n)) if n == bad),
                "ef_factor={bad} should be rejected"
            );
        }
    }

    #[test]
    fn capacity_hinted_index_inserts_and_searches() {
        let mut idx = HnswIndex::with_capacity_hint(IndexParams::default(), 4096).unwrap();
        for n in 1..=40u64 {
            idx.insert(mid(n), &graded(n as usize)).unwrap();
        }
        assert_eq!(idx.len(), 40);
        let hits = idx.search_all(&graded(1), 10, None);
        assert_eq!(hits.len(), 10);
        assert_eq!(hits[0].0, mid(1));
        assert_distinct_and_ordered(&hits);
    }

    /// The hint carries no correctness weight: an index built with a hint of
    /// zero still accepts inserts and still answers searches, so a caller that
    /// cannot size its corpus is never wrong to pass what it has.
    #[test]
    fn a_zero_capacity_hint_still_inserts_and_searches() {
        let mut idx = HnswIndex::with_capacity_hint(IndexParams::default(), 0).unwrap();
        for n in 1..=8u64 {
            idx.insert(mid(n), &graded(n as usize)).unwrap();
        }
        let hits = idx.search_all(&graded(1), 3, None);
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].0, mid(1));
    }

    #[test]
    fn capacity_hinted_index_validates_params() {
        let err = HnswIndex::with_capacity_hint(
            IndexParams {
                ef_factor: 0,
                ..IndexParams::default()
            },
            4096,
        );
        assert!(matches!(err, Err(HnswError::InvalidParams(..))));
    }

    /// A beam that covers the corpus returns the requested number of live hits.
    #[test]
    fn search_returns_all_live_matches_when_over_fetching() {
        let mut idx = HnswIndex::new(IndexParams::default()).unwrap();
        for n in 1..=40u64 {
            idx.insert(mid(n), &graded(n as usize)).unwrap();
        }
        // The first pass covers all 40 nodes for this request.
        let hits = idx.search_all(&graded(1), 20, None);
        assert_eq!(hits.len(), 20, "a full beam returns a full result set");
        // The exact match must rank first.
        assert_eq!(hits[0].0, mid(1));
        assert_distinct_and_ordered(&hits);
    }

    fn assert_distinct_and_ordered(hits: &[(MemoryId, f32)]) {
        let mut distinct = std::collections::HashSet::new();
        for &(id, _) in hits {
            assert!(distinct.insert(id), "duplicate hit: {id:?}");
        }
        assert!(
            hits.windows(2).all(|w| w[0].1 >= w[1].1),
            "similarity must be non-increasing: {hits:?}",
        );
    }

    /// A selective filter can fill the result set within two passes at most,
    /// with the search width capped at the candidate ceiling.
    #[test]
    fn search_fills_k_through_a_selective_filter() {
        let mut idx = HnswIndex::new(IndexParams::default()).unwrap();
        for n in 1..=60u64 {
            idx.insert(mid(n), &graded(n as usize)).unwrap();
        }
        let hits = idx.search(&graded(0), 10, Some(10), |m| m.slot().is_multiple_of(2));
        assert_eq!(hits.len(), 10, "search must fill k past the filter");
        assert!(hits.iter().all(|(m, _)| m.slot().is_multiple_of(2)));
        assert_distinct_and_ordered(&hits);
    }

    fn walk_fixture() -> HnswIndex {
        let mut idx = HnswIndex::new(IndexParams::default()).unwrap();
        for n in 1..=2_000u64 {
            idx.insert(mid(n), &graded((n % 120) as usize)).unwrap();
        }
        idx
    }

    #[test]
    fn scoped_search_admits_each_candidate_once() {
        let idx = walk_fixture();
        let seen = std::cell::RefCell::new(std::collections::HashSet::new());
        let (hits, work) = idx.search_with_work(&graded(0), 10, Some(20), |id| {
            assert!(seen.borrow_mut().insert(id), "duplicate admission: {id:?}");
            false
        });
        assert!(hits.is_empty());
        assert_eq!(work.traversals, 2);
        assert_eq!(work.admission_checks, seen.into_inner().len());
        assert!((1..=idx.params.ef_search_max).contains(&work.admission_checks));
    }

    #[test]
    fn scoped_search_runs_at_most_two_traversals() {
        let idx = walk_fixture();
        let (_, widened) = idx.search_with_work(&graded(0), 10, Some(20), |_| false);
        assert_eq!(widened.traversals, 2);

        let (_, filled) = idx.search_with_work(&graded(0), 1, Some(20), |_| true);
        assert_eq!(filled.traversals, 1);

        let ceiling = idx.params.ef_search_max;
        let (_, saturated) = idx.search_with_work(&graded(0), ceiling, Some(20), |_| false);
        assert_eq!(saturated.traversals, 1);
    }
}
