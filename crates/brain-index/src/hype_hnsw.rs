//! `HypeHnswIndex` — per-shard HNSW over hypothetical-question
//! embeddings (HyPE: Hypothetical Prompt Embeddings).
//!
//! At write time an LLM generates several diverse questions whose answer
//! is a given memory; each question is embedded and inserted here as one
//! point. At read time the user's query vector probes this pool, and a
//! hit maps back to the memory the question was generated for — bridging
//! the query↔memory phrasing gap that the direct passage embedding
//! misses.
//!
//! It differs from [`crate::entity_hnsw::EntityHnswIndex`] in one
//! structural way: the mapping is **many-to-one**. A single memory owns
//! several question points, so there is no by-memory dedup on insert and
//! [`HypeHnswIndex::search`] collapses the raw question hits to the best
//! similarity per memory before returning.
//!
//! - In-memory only; the vectors persist in redb (`hype_question_vectors`
//!   table) and this index is a derived structure rebuilt on boot.
//! - Single-owner; no concurrency wrapper (the shard wraps it in an
//!   `Arc<RwLock<_>>` like the entity index).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use brain_core::MemoryId;
use hnsw_rs::prelude::{DistCosine, Hnsw};
use thiserror::Error;

use crate::entity_hnsw::EntityHnswParams;
use crate::flat::UnitDirection;
use crate::params::{MAX_LAYER, VECTOR_DIM};
use crate::persistence::{
    load_derived_snapshot, save_derived_snapshot, ParamsFingerprint, SnapshotError,
};
use crate::tombstones::TombstoneBitmap;

/// Over-fetch multiplier for `search`. Higher than the entity index's
/// `2` because several question points collapse to one memory: to return
/// `k` distinct memories we must pull enough raw points that `k` survive
/// the per-memory dedup. Sized for the ~5–8 questions a memory typically
/// owns.
const OVER_FACTOR: usize = 8;

/// Default HNSW knobs for the HyPE pool. Reuses [`EntityHnswParams`] (the
/// knobs are index-agnostic) but with a larger `capacity_hint`: the pool
/// holds several points per memory, so it is bigger than either the
/// entity or memory index.
#[must_use]
pub fn hype_default_params() -> EntityHnswParams {
    EntityHnswParams {
        m: 16,
        ef_construction: 100,
        ef_search: 64,
        ef_search_max: 500,
        capacity_hint: 4096,
    }
}

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum HypeHnswError {
    #[error("invalid params: {0}")]
    InvalidParams(#[from] crate::params::IndexParamsError),

    /// `ef_search` override exceeded `ef_search_max`.
    #[error("ef_search {ef} above ef_search_max {max}")]
    EfSearchTooLarge { ef: usize, max: usize },

    #[error("snapshot: {0}")]
    Snapshot(#[from] SnapshotError),
}

// ---------------------------------------------------------------------------
// RebuildReport.
// ---------------------------------------------------------------------------

/// Outcome of [`HypeHnswIndex::rebuild`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RebuildReport {
    /// Number of question points re-inserted from the input iterator.
    pub inserted: usize,
    /// Number of distinct memories represented by those points.
    pub memories: usize,
}

// ---------------------------------------------------------------------------
// HypeHnswIndex.
// ---------------------------------------------------------------------------

const QUESTION_KEY_BYTES: usize = 25;

/// Identifies one question within a memory revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HypeQuestionId {
    memory_id: MemoryId,
    revision: u64,
    ordinal: u8,
}

impl HypeQuestionId {
    #[must_use]
    pub const fn new(memory_id: MemoryId, revision: u64, ordinal: u8) -> Self {
        Self {
            memory_id,
            revision,
            ordinal,
        }
    }

    #[must_use]
    pub const fn memory_id(self) -> MemoryId {
        self.memory_id
    }

    #[must_use]
    pub const fn revision(self) -> u64 {
        self.revision
    }

    #[must_use]
    pub const fn ordinal(self) -> u8 {
        self.ordinal
    }

    fn to_key(self) -> [u8; QUESTION_KEY_BYTES] {
        let mut key = [0; QUESTION_KEY_BYTES];
        key[..16].copy_from_slice(&self.memory_id.to_be_bytes());
        key[16..24].copy_from_slice(&self.revision.to_be_bytes());
        key[24] = self.ordinal;
        key
    }

    fn from_key(key: [u8; QUESTION_KEY_BYTES]) -> Self {
        Self::new(
            MemoryId::from_be_bytes(key[..16].try_into().expect("fixed memory key width")),
            u64::from_be_bytes(key[16..24].try_into().expect("fixed revision key width")),
            key[24],
        )
    }
}

/// Per-shard HNSW over hypothetical-question embeddings (1024-dim stored
/// vectors). Many question points map to one [`MemoryId`].
///
/// **Single-writer** by `&mut self` discipline.
pub struct HypeHnswIndex {
    inner: Hnsw<'static, f32, DistCosine>,
    params: EntityHnswParams,
    /// Internal point id → question identity. Includes tombstoned points.
    forward: Vec<HypeQuestionId>,
    /// `MemoryId` → the internal point ids it owns. Supports
    /// [`Self::mark_memory_tombstoned`] (drop every question of a
    /// forgotten memory) and [`Self::contains_memory`].
    by_memory: HashMap<MemoryId, Vec<u32>>,
    tombstones: TombstoneBitmap,
}

impl HypeHnswIndex {
    /// Captures the graph parameters checked when loading a snapshot.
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
    ) -> Result<bool, HypeHnswError> {
        if self.is_empty() {
            return Ok(false);
        }
        let keys: Vec<[u8; QUESTION_KEY_BYTES]> =
            self.forward.iter().map(|id| id.to_key()).collect();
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

    /// Loads an index only when its source digest, shard, parameters, and files validate.
    pub fn load_snapshot(
        dir: &Path,
        basename: &str,
        shard_uuid: [u8; 16],
        params: EntityHnswParams,
        source_digest: &[u8; 32],
    ) -> Result<(Self, u64), HypeHnswError> {
        params.validate()?;
        let loaded = load_derived_snapshot(
            dir,
            basename,
            QUESTION_KEY_BYTES,
            shard_uuid,
            source_digest,
            Self::fingerprint(params),
        )?;
        let mut forward = Vec::with_capacity(loaded.forward_keys.len());
        let mut by_memory = HashMap::new();
        for (internal, key) in loaded.forward_keys.into_iter().enumerate() {
            let question = HypeQuestionId::from_key(
                key.try_into()
                    .expect("invariant: parsed question key width"),
            );
            let internal_id = u32::try_from(internal).expect("invariant: node count fits in u32");
            forward.push(question);
            if !loaded.tombstones.is_set(internal_id) {
                by_memory
                    .entry(question.memory_id())
                    .or_insert_with(Vec::new)
                    .push(internal_id);
            }
        }
        Ok((
            Self {
                inner: loaded.inner,
                params,
                forward,
                by_memory,
                tombstones: loaded.tombstones,
            },
            loaded.taken_at_lsn,
        ))
    }

    /// Returns one sorted key for every live point; owners with several points
    /// therefore appear several times. Callers compare these keys with redb
    /// rows before persisting, so drift is never saved.
    #[must_use]
    pub fn live_keys(&self) -> Vec<[u8; QUESTION_KEY_BYTES]> {
        let mut keys: Vec<[u8; QUESTION_KEY_BYTES]> = self
            .forward
            .iter()
            .enumerate()
            .filter_map(|(i, id)| {
                let internal = u32::try_from(i).expect("invariant: node count fits in u32");
                (!self.tombstones.is_set(internal)).then_some(id.to_key())
            })
            .collect();
        keys.sort();
        keys
    }

    /// Construct an empty index with the given parameters.
    pub fn new(params: EntityHnswParams) -> Result<Self, HypeHnswError> {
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
            by_memory: HashMap::new(),
            tombstones: TombstoneBitmap::new(),
        })
    }

    /// Insert or replace the vector for this exact question identity.
    /// A vector without a searchable direction retires any existing point for this identity.
    pub fn insert(&mut self, question: HypeQuestionId, vector: &[f32; VECTOR_DIM]) {
        self.remove(question);
        let Some(direction) = UnitDirection::new(vector) else {
            return;
        };
        let internal_id = u32::try_from(self.forward.len())
            .expect("invariant: HyPE point count per shard never reaches u32::MAX");
        self.forward.push(question);
        self.by_memory
            .entry(question.memory_id())
            .or_default()
            .push(internal_id);
        self.inner
            .insert_slice((direction.as_slice(), internal_id as usize));
    }

    /// Tombstone the point for this question, if present.
    pub fn remove(&mut self, question: HypeQuestionId) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) =
            self.by_memory.entry(question.memory_id())
        {
            let ids = entry.get_mut();
            if let Some(pos) = ids
                .iter()
                .position(|&id| self.forward[id as usize] == question)
            {
                self.tombstones.set(ids.swap_remove(pos));
            }
            if ids.is_empty() {
                entry.remove();
            }
        }
    }

    /// Return the best matching question per memory, ordered by descending
    /// similarity, then ascending memory id. Widen a full fetch when it
    /// may cut a tie at the result limit. A fetch covering the graph scores
    /// every live point by cosine similarity.
    /// Resolve revisions from the caller's committed memory snapshot.
    /// A missing revision excludes the memory.
    /// Queries without a searchable direction return no hits.
    pub fn search(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        committed_revision: impl FnMut(MemoryId) -> Option<u64>,
    ) -> Result<Vec<(HypeQuestionId, f32)>, HypeHnswError> {
        self.search_with_ef(query, k, None, committed_revision)
    }

    /// Search with an optional `ef_search` override.
    pub fn search_with_ef(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        mut committed_revision: impl FnMut(MemoryId) -> Option<u64>,
    ) -> Result<Vec<(HypeQuestionId, f32)>, HypeHnswError> {
        if k == 0 || self.forward.is_empty() {
            return Ok(Vec::new());
        }
        // Pull enough raw points that `k` distinct memories survive the
        // per-memory collapse below.
        let node_count = self.forward.len();
        let mut fetch_k = k.saturating_mul(OVER_FACTOR).min(node_count);
        let ef = match ef {
            None => self.params.ef_search.max(fetch_k),
            Some(v) => {
                if v > self.params.ef_search_max {
                    return Err(HypeHnswError::EfSearchTooLarge {
                        ef: v,
                        max: self.params.ef_search_max,
                    });
                }
                v.max(fetch_k)
            }
        };
        let Some(direction) = UnitDirection::new(query) else {
            return Ok(Vec::new());
        };

        // Best similarity per memory.
        let mut best = HashMap::<MemoryId, (Option<u64>, Option<(HypeQuestionId, f32)>)>::new();
        let mut visited = HashSet::with_capacity(fetch_k);
        let mut out = Vec::new();
        // Widening ends when the fetch window covers all nodes.
        loop {
            let covered = fetch_k >= node_count;
            if covered {
                // Keep the committed revisions and recompute the best hits.
                for (_, hit) in best.values_mut() {
                    *hit = None;
                }
            }
            let neighbours = if covered {
                Vec::new()
            } else {
                self.inner.search(
                    direction.as_slice(),
                    fetch_k,
                    ef.max(fetch_k).min(node_count),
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
            let approximate = neighbours
                .into_iter()
                .filter(|n| visited.insert(n.d_id))
                .map(|n| (n.d_id, 1.0 - n.distance));
            for (internal_id, score) in exact.chain(approximate) {
                let Ok(internal_id) = u32::try_from(internal_id) else {
                    continue;
                };
                if self.tombstones.is_set(internal_id) {
                    continue;
                }
                let Some(question) = self.forward.get(internal_id as usize).copied() else {
                    tracing::warn!(
                        internal_id,
                        "HyPE HNSW returned an internal id with no question identity; dropping"
                    );
                    continue;
                };
                if !score.is_finite() {
                    continue;
                }
                let (revision, hit) = best
                    .entry(question.memory_id())
                    .or_insert_with(|| (committed_revision(question.memory_id()), None));
                if *revision != Some(question.revision()) {
                    continue;
                }
                if hit.as_ref().is_none_or(|(current, current_score)| {
                    score > *current_score
                        || (score == *current_score && question.ordinal() < current.ordinal())
                }) {
                    *hit = Some((question, score));
                }
            }
            out.clear();
            out.reserve_exact(fetch_k);
            out.extend(best.values().filter_map(|(_, hit)| *hit));
            out.sort_unstable_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| a.0.memory_id().raw().cmp(&b.0.memory_id().raw()))
            });
            let live_boundary_score = out.get(k - 1).map(|hit| hit.1);
            if out.len() >= k && live_boundary_score != boundary_score {
                break;
            }
            let next_fetch_k = fetch_k.saturating_mul(2).min(node_count);
            if next_fetch_k == fetch_k {
                break;
            }
            fetch_k = next_fetch_k;
        }
        out.truncate(k);
        Ok(out)
    }

    /// Replace a memory's indexed points with the given revision's questions.
    /// An empty batch retires the memory's points.
    pub fn refresh_memory(
        &mut self,
        memory_id: MemoryId,
        revision: u64,
        vectors: &[(u8, [f32; VECTOR_DIM])],
    ) {
        self.mark_memory_tombstoned(memory_id);
        for (ordinal, vector) in vectors {
            self.insert(HypeQuestionId::new(memory_id, revision, *ordinal), vector);
        }
    }

    /// Tombstone all questions owned by this memory.
    pub fn mark_memory_tombstoned(&mut self, memory_id: MemoryId) {
        if let Some(ids) = self.by_memory.remove(&memory_id) {
            for id in ids {
                self.tombstones.set(id);
            }
        }
    }

    #[must_use]
    pub fn contains_memory(&self, memory_id: MemoryId) -> bool {
        self.by_memory.contains_key(&memory_id)
    }

    /// Number of question points (including tombstoned).
    #[must_use]
    pub fn len(&self) -> usize {
        self.forward.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.forward.is_empty()
    }

    /// Number of distinct memories with at least one point.
    #[must_use]
    pub fn memory_count(&self) -> usize {
        self.by_memory.len()
    }

    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        self.tombstones.count()
    }

    #[must_use]
    pub fn params(&self) -> EntityHnswParams {
        self.params
    }

    /// Rebuild the graph from stored question identities and vectors.
    /// The input must exclude retired memories and superseded revisions.
    pub fn rebuild<I>(&mut self, points: I) -> RebuildReport
    where
        I: IntoIterator<Item = (HypeQuestionId, [f32; VECTOR_DIM])>,
    {
        self.inner = Hnsw::<f32, DistCosine>::new(
            self.params.m,
            self.params.capacity_hint,
            MAX_LAYER,
            self.params.ef_construction,
            DistCosine,
        );
        self.forward.clear();
        self.by_memory.clear();
        self.tombstones.clear();

        for (question, vector) in points {
            self.insert(question, &vector);
        }
        RebuildReport {
            inserted: self.len(),
            memories: self.by_memory.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn one_hot(seed: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v[seed % VECTOR_DIM] = 1.0;
        v
    }

    fn mem(slot: u64) -> MemoryId {
        MemoryId::pack(0, slot, 0)
    }

    #[test]
    fn equal_scores_across_fetch_windows_keep_the_lowest_ids() {
        // Keep the entire tied group within the bottom layer's edge budget.
        let params = EntityHnswParams {
            m: 32,
            ..hype_default_params()
        };
        for seeds in [(1..=40).collect::<Vec<_>>(), (1..=40).rev().collect()] {
            let mut idx = HypeHnswIndex::new(params).unwrap();
            for seed in seeds {
                let mut vector = [0.0; VECTOR_DIM];
                vector[0] = 0.8;
                vector[seed] = 0.6;
                idx.insert(HypeQuestionId::new(mem(seed as u64), 1, 0), &vector);
            }
            let ids: Vec<_> = idx
                .search(&one_hot(0), 3, |_| Some(1))
                .unwrap()
                .into_iter()
                .map(|(question, _)| question.memory_id())
                .collect();
            assert_eq!(ids, [mem(1), mem(2), mem(3)]);
        }
    }

    #[test]
    fn memories_hype_index_question_identity() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let memory = mem(1);
        let old = HypeQuestionId::new(memory, 7, 1);
        let weaker = HypeQuestionId::new(memory, 8, 0);
        let best = HypeQuestionId::new(memory, 8, 1);
        let query = one_hot(0);
        let mut near = query;
        near[1] = 0.5;
        idx.rebuild([(old, query), (weaker, one_hot(2)), (best, near)]);

        let hits = idx.search(&query, 4, |_| Some(8)).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, best);
        assert!(hits[0].1 > 0.8 && hits[0].1 < 1.0);
        assert!(idx.search(&query, 4, |_| None).unwrap().is_empty());

        idx.remove(best);
        let hits = idx.search(&query, 4, |_| Some(8)).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, weaker);
        assert_eq!(idx.search(&query, 4, |_| Some(7)).unwrap()[0].0, old);
    }

    #[test]
    fn insert_allows_many_points_per_memory() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let m = mem(1);
        idx.insert(HypeQuestionId::new(m, 1, 0), &one_hot(0));
        idx.insert(HypeQuestionId::new(m, 1, 1), &one_hot(1));
        idx.insert(HypeQuestionId::new(m, 1, 2), &one_hot(2));
        assert_eq!(idx.len(), 3, "three question points");
        assert_eq!(idx.memory_count(), 1, "one owning memory");
        assert!(idx.contains_memory(m));
    }

    #[test]
    fn search_collapses_to_best_per_memory() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let m = mem(7);
        // Two questions for the same memory; one is the exact query.
        idx.insert(HypeQuestionId::new(m, 1, 7), &one_hot(7));
        idx.insert(HypeQuestionId::new(m, 1, 200), &one_hot(200));
        let r = idx.search(&one_hot(7), 5, |_| Some(1)).unwrap();
        assert_eq!(r.len(), 1, "one memory despite two points");
        assert_eq!(r[0].0.memory_id(), m);
        assert!(
            r[0].1 > 0.99,
            "best (self) similarity surfaces; got {}",
            r[0].1
        );
    }

    #[test]
    fn search_returns_k_distinct_memories() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        for slot in 0..10u64 {
            // Two points each.
            idx.insert(
                HypeQuestionId::new(mem(slot), 1, 0),
                &one_hot(slot as usize),
            );
            idx.insert(
                HypeQuestionId::new(mem(slot), 1, 1),
                &one_hot(slot as usize + 300),
            );
        }
        let r = idx.search(&one_hot(0), 5, |_| Some(1)).unwrap();
        assert!(r.len() <= 5, "k bounds distinct memories: {}", r.len());
        let mut seen = std::collections::HashSet::new();
        for (id, _) in &r {
            assert!(
                seen.insert(id.memory_id()),
                "memories are distinct in the result"
            );
        }
    }

    #[test]
    fn search_empty_returns_empty() {
        let idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        assert!(idx.search(&one_hot(0), 5, |_| Some(1)).unwrap().is_empty());
    }

    #[test]
    fn tombstone_drops_all_questions_of_a_memory() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let a = mem(1);
        let b = mem(2);
        idx.insert(HypeQuestionId::new(a, 1, 0), &one_hot(0));
        idx.insert(HypeQuestionId::new(a, 1, 1), &one_hot(1));
        idx.insert(HypeQuestionId::new(b, 1, 2), &one_hot(2));
        idx.mark_memory_tombstoned(a);
        assert_eq!(idx.tombstone_count(), 2);
        let r = idx.search(&one_hot(0), 5, |_| Some(1)).unwrap();
        let ids: Vec<MemoryId> = r.iter().map(|(id, _)| id.memory_id()).collect();
        assert!(!ids.contains(&a), "tombstoned memory's questions excluded");
    }

    #[test]
    fn search_with_ef_above_max_errors() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        idx.insert(HypeQuestionId::new(mem(1), 1, 0), &one_hot(0));
        let err = idx
            .search_with_ef(&one_hot(0), 5, Some(1000), |_| Some(1))
            .expect_err("over max");
        assert!(matches!(
            err,
            HypeHnswError::EfSearchTooLarge { ef: 1000, max: 500 }
        ));
    }

    #[test]
    fn refresh_memory_replaces_points_and_survives_repeat() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let m = mem(3);
        // First generation: question embeds near one_hot(0).
        idx.refresh_memory(m, 1, &[(0, one_hot(0)), (1, one_hot(1))]);
        let r = idx.search(&one_hot(0), 5, |_| Some(1)).unwrap();
        assert_eq!(r[0].0.memory_id(), m);
        assert!(r[0].1 > 0.99, "first-gen point surfaces");

        // Second refresh (neighborhood grew): new questions near one_hot(50).
        // The OLD points must be retired and the NEW ones live.
        idx.refresh_memory(m, 2, &[(0, one_hot(50)), (1, one_hot(51))]);
        let r_new = idx.search(&one_hot(50), 5, |_| Some(2)).unwrap();
        assert_eq!(r_new[0].0.memory_id(), m, "second-gen point surfaces");
        assert!(r_new[0].1 > 0.99);

        // The crux: a THIRD refresh must not have re-tombstoned the live
        // second-gen points (the by_memory reset guards this). After it, the
        // third-gen points are live and queryable.
        idx.refresh_memory(m, 3, &[(0, one_hot(120))]);
        let r3 = idx.search(&one_hot(120), 5, |_| Some(3)).unwrap();
        assert_eq!(
            r3[0].0.memory_id(),
            m,
            "third-gen point live after repeated refresh"
        );
        assert!(r3[0].1 > 0.99);
        // And the memory still resolves to exactly its latest batch.
        assert!(idx.contains_memory(m));
    }

    #[test]
    fn refresh_memory_empty_retires_memory() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let m = mem(9);
        idx.refresh_memory(m, 1, &[(0, one_hot(0))]);
        assert!(idx.contains_memory(m));
        idx.refresh_memory(m, 1, &[]);
        assert!(!idx.contains_memory(m), "empty refresh retires the memory");
        let r = idx.search(&one_hot(0), 5, |_| Some(1)).unwrap();
        assert!(
            !r.iter().any(|(id, _)| id.memory_id() == m),
            "retired memory does not surface"
        );
    }

    #[test]
    fn snapshot_round_trips_and_search_survives() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let a = mem(1);
        let b = mem(2);
        idx.insert(HypeQuestionId::new(a, 1, 0), &one_hot(0));
        idx.insert(HypeQuestionId::new(a, 1, 1), &one_hot(1));
        idx.insert(HypeQuestionId::new(b, 1, 2), &one_hot(2));
        idx.mark_memory_tombstoned(a);
        let before = idx.search(&one_hot(2), 1, |_| Some(1)).unwrap();
        assert!(idx
            .save_snapshot(dir.path(), "hype", 4, [1; 16], &[9; 32])
            .unwrap());
        let (loaded, lsn) = HypeHnswIndex::load_snapshot(
            dir.path(),
            "hype",
            [1; 16],
            hype_default_params(),
            &[9; 32],
        )
        .unwrap();
        assert_eq!(lsn, 4);
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded.tombstone_count(), 2);
        assert_eq!(
            loaded.search(&one_hot(2), 1, |_| Some(1)).unwrap()[0].0,
            before[0].0
        );
    }

    #[test]
    fn snapshot_of_an_empty_index_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        assert!(!idx
            .save_snapshot(dir.path(), "empty", 0, [0; 16], &[0; 32])
            .unwrap());
        assert!(!dir.path().join("empty.brain").exists());
    }

    #[test]
    fn load_refuses_a_stale_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        idx.insert(HypeQuestionId::new(mem(1), 1, 0), &one_hot(0));
        idx.save_snapshot(dir.path(), "hype", 0, [1; 16], &[1; 32])
            .unwrap();
        assert!(matches!(
            HypeHnswIndex::load_snapshot(
                dir.path(),
                "hype",
                [1; 16],
                hype_default_params(),
                &[2; 32]
            ),
            Err(HypeHnswError::Snapshot(SnapshotError::Stale))
        ));
    }

    #[test]
    fn load_refuses_a_foreign_shard_uuid() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        idx.insert(HypeQuestionId::new(mem(1), 1, 0), &one_hot(0));
        idx.save_snapshot(dir.path(), "hype", 0, [1; 16], &[1; 32])
            .unwrap();
        assert!(matches!(
            HypeHnswIndex::load_snapshot(
                dir.path(),
                "hype",
                [2; 16],
                hype_default_params(),
                &[1; 32]
            ),
            Err(HypeHnswError::Snapshot(SnapshotError::Corrupt(_)))
        ));
    }

    #[test]
    fn load_refuses_changed_params() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        idx.insert(HypeQuestionId::new(mem(1), 1, 0), &one_hot(0));
        idx.save_snapshot(dir.path(), "hype", 0, [1; 16], &[1; 32])
            .unwrap();
        let mut changed = hype_default_params();
        changed.ef_construction += 1;
        assert!(matches!(
            HypeHnswIndex::load_snapshot(dir.path(), "hype", [1; 16], changed, &[1; 32]),
            Err(HypeHnswError::Snapshot(
                SnapshotError::ParamsMismatch { .. }
            ))
        ));
    }

    #[test]
    fn load_refuses_a_corrupt_wrapper() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        idx.insert(HypeQuestionId::new(mem(1), 1, 0), &one_hot(0));
        idx.save_snapshot(dir.path(), "hype", 0, [1; 16], &[1; 32])
            .unwrap();
        let path = dir.path().join("hype.brain");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[70] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            HypeHnswIndex::load_snapshot(
                dir.path(),
                "hype",
                [1; 16],
                hype_default_params(),
                &[1; 32]
            ),
            Err(HypeHnswError::Snapshot(SnapshotError::Corrupt(_)))
        ));
    }

    #[test]
    fn load_refuses_a_corrupt_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        idx.insert(HypeQuestionId::new(mem(1), 1, 0), &one_hot(0));
        idx.save_snapshot(dir.path(), "hype", 0, [1; 16], &[1; 32])
            .unwrap();
        let path = dir.path().join("hype.hnsw.data");
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        let error = HypeHnswIndex::load_snapshot(
            dir.path(),
            "hype",
            [1; 16],
            hype_default_params(),
            &[1; 32],
        )
        .err()
        .expect("corrupt sibling must be rejected");
        assert!(error.to_string().contains("data"));
        assert!(matches!(
            error,
            HypeHnswError::Snapshot(SnapshotError::Corrupt(_))
        ));
    }

    #[test]
    fn load_without_a_wrapper_is_an_io_error() {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        idx.insert(HypeQuestionId::new(mem(1), 1, 0), &one_hot(0));
        idx.save_snapshot(dir.path(), "hype", 0, [1; 16], &[1; 32])
            .unwrap();
        std::fs::remove_file(dir.path().join("hype.brain")).unwrap();
        assert!(matches!(
            HypeHnswIndex::load_snapshot(
                dir.path(),
                "hype",
                [1; 16],
                hype_default_params(),
                &[1; 32]
            ),
            Err(HypeHnswError::Snapshot(SnapshotError::Io(_)))
        ));
    }

    #[test]
    fn live_keys_excludes_tombstoned_points_and_is_sorted() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        let a = mem(1);
        let b = mem(2);
        idx.insert(HypeQuestionId::new(a, 1, 0), &one_hot(0));
        idx.insert(HypeQuestionId::new(a, 1, 1), &one_hot(1));
        idx.insert(HypeQuestionId::new(b, 1, 2), &one_hot(2));
        idx.mark_memory_tombstoned(a);
        let keys = idx.live_keys();
        assert_eq!(keys, vec![HypeQuestionId::new(b, 1, 2).to_key()]);
        assert!(keys.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn rebuild_resets_and_reinserts() {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        idx.insert(HypeQuestionId::new(mem(1), 1, 0), &one_hot(0));
        idx.mark_memory_tombstoned(mem(1));
        let report = idx.rebuild(vec![
            (HypeQuestionId::new(mem(5), 1, 5), one_hot(5)),
            (HypeQuestionId::new(mem(5), 1, 6), one_hot(6)),
            (HypeQuestionId::new(mem(6), 1, 7), one_hot(7)),
        ]);
        assert_eq!(report.inserted, 3);
        assert_eq!(report.memories, 2);
        assert_eq!(idx.tombstone_count(), 0);
        assert!(!idx.contains_memory(mem(1)));
        assert!(idx.contains_memory(mem(5)));
    }
}
