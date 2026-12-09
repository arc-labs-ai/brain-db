//! Exact (flat) cosine vector index for one space's in-memory vectors.
//!
//! Rows live in one contiguous `Vec<f32>` of `VECTOR_DIM`-lane vectors with
//! parallel key, partition, model and norm arrays. Removal is swap-remove, so
//! every array stays dense and row `i` of each array describes the same entry.
//!
//! An index holds at most [`FLAT_INDEX_MAX_ROWS`] rows; a space past that cap
//! is served by an approximate index behind the same [`SpaceVectorIndex`]
//! trait. A query scores every row: O(n · `VECTOR_DIM`) multiply-adds for
//! n rows, and allocates only the returned top-k vector.

use crate::params::VECTOR_DIM;

/// The most rows a [`FlatVectorIndex`] can be sized for.
pub const FLAT_INDEX_MAX_ROWS: usize = 4096;

/// Rows reserved by the first insert; later growth doubles up to the capacity.
const MIN_RESERVED_ROWS: usize = 64;

/// An opaque 16-byte tag a query filters on (a subject partition or an
/// embedding-model fingerprint).
pub type VectorTag = [u8; 16];

/// An insert refused because the index already holds `capacity` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("flat vector index is full at {capacity} rows")]
pub struct FlatIndexFull {
    pub capacity: usize,
}

/// A capacity above [`FLAT_INDEX_MAX_ROWS`] was requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("flat vector index capacity {requested} exceeds the maximum of {max} rows")]
pub struct FlatCapacityTooLarge {
    pub requested: usize,
    pub max: usize,
}

/// A per-space vector index answering exact-or-better top-k cosine queries.
///
/// Keys are unique: inserting an existing key replaces its row. Results are
/// ordered by descending score, ties by ascending key; a row whose score is not
/// finite is never returned.
pub trait SpaceVectorIndex<K: Copy + Ord> {
    type InsertError;

    /// Insert or replace the row for `key`.
    fn insert(
        &mut self,
        key: K,
        partition: VectorTag,
        model: VectorTag,
        vector: &[f32; VECTOR_DIM],
    ) -> Result<(), Self::InsertError>;

    /// Remove the row for `key`; `false` when it was absent.
    fn remove(&mut self, key: K) -> bool;

    /// The `k` best rows for `query` among rows whose `(partition, model)`
    /// pass `filter`.
    fn top_k<F>(&self, query: &[f32; VECTOR_DIM], k: usize, filter: F) -> Vec<(K, f32)>
    where
        F: FnMut(&VectorTag, &VectorTag) -> bool;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Heap bytes the index has reserved.
    fn bytes(&self) -> usize;
}

/// Exact cosine index over at most `capacity` rows.
#[derive(Debug, Clone)]
pub struct FlatVectorIndex<K> {
    capacity: usize,
    reserved_rows: usize,
    vectors: Vec<f32>,
    keys: Vec<K>,
    partitions: Vec<VectorTag>,
    models: Vec<VectorTag>,
    norms: Vec<f32>,
}

impl<K: Copy + Ord> FlatVectorIndex<K> {
    /// Heap bytes one reserved row occupies across the parallel arrays.
    pub const ROW_BYTES: usize = VECTOR_DIM * size_of::<f32>()
        + size_of::<K>()
        + 2 * size_of::<VectorTag>()
        + size_of::<f32>();

    /// An empty index that refuses inserts beyond `capacity` rows. Memory is
    /// reserved as rows arrive, never beyond `capacity`.
    pub fn with_capacity(capacity: usize) -> Result<Self, FlatCapacityTooLarge> {
        if capacity > FLAT_INDEX_MAX_ROWS {
            return Err(FlatCapacityTooLarge {
                requested: capacity,
                max: FLAT_INDEX_MAX_ROWS,
            });
        }
        Ok(Self {
            capacity,
            reserved_rows: 0,
            vectors: Vec::new(),
            keys: Vec::new(),
            partitions: Vec::new(),
            models: Vec::new(),
            norms: Vec::new(),
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn position(&self, key: K) -> Option<usize> {
        self.keys.iter().position(|k| *k == key)
    }

    fn row(&self, row: usize) -> &[f32] {
        &self.vectors[row * VECTOR_DIM..(row + 1) * VECTOR_DIM]
    }

    fn reserve_one(&mut self) {
        let len = self.keys.len();
        if len < self.reserved_rows {
            return;
        }
        let target = (self.reserved_rows * 2)
            .max(MIN_RESERVED_ROWS)
            .min(self.capacity);
        let extra = target - len;
        self.vectors.reserve_exact(extra * VECTOR_DIM);
        self.keys.reserve_exact(extra);
        self.partitions.reserve_exact(extra);
        self.models.reserve_exact(extra);
        self.norms.reserve_exact(extra);
        self.reserved_rows = target;
    }
}

impl<K: Copy + Ord> SpaceVectorIndex<K> for FlatVectorIndex<K> {
    type InsertError = FlatIndexFull;

    fn insert(
        &mut self,
        key: K,
        partition: VectorTag,
        model: VectorTag,
        vector: &[f32; VECTOR_DIM],
    ) -> Result<(), FlatIndexFull> {
        let norm = dot(vector, vector).sqrt();
        if let Some(row) = self.position(key) {
            self.vectors[row * VECTOR_DIM..(row + 1) * VECTOR_DIM].copy_from_slice(vector);
            self.partitions[row] = partition;
            self.models[row] = model;
            self.norms[row] = norm;
            return Ok(());
        }
        if self.keys.len() >= self.capacity {
            return Err(FlatIndexFull {
                capacity: self.capacity,
            });
        }
        self.reserve_one();
        self.vectors.extend_from_slice(vector);
        self.keys.push(key);
        self.partitions.push(partition);
        self.models.push(model);
        self.norms.push(norm);
        Ok(())
    }

    fn remove(&mut self, key: K) -> bool {
        let Some(row) = self.position(key) else {
            return false;
        };
        let last = self.keys.len() - 1;
        if row != last {
            self.vectors
                .copy_within(last * VECTOR_DIM..(last + 1) * VECTOR_DIM, row * VECTOR_DIM);
        }
        self.vectors.truncate(last * VECTOR_DIM);
        self.keys.swap_remove(row);
        self.partitions.swap_remove(row);
        self.models.swap_remove(row);
        self.norms.swap_remove(row);
        true
    }

    fn top_k<F>(&self, query: &[f32; VECTOR_DIM], k: usize, mut filter: F) -> Vec<(K, f32)>
    where
        F: FnMut(&VectorTag, &VectorTag) -> bool,
    {
        let query_norm = dot(query, query).sqrt();
        if k == 0 || !usable_norm(query_norm) {
            return Vec::new();
        }
        let mut best: Vec<(K, f32)> = Vec::with_capacity(k.min(self.keys.len()));
        for row in 0..self.keys.len() {
            let norm = self.norms[row];
            if !usable_norm(norm) || !filter(&self.partitions[row], &self.models[row]) {
                continue;
            }
            let score = dot(query, self.row(row)) / (query_norm * norm);
            if !score.is_finite() {
                continue;
            }
            let candidate = (self.keys[row], score);
            if best.len() == k {
                if !ranks_before(candidate, best[k - 1]) {
                    continue;
                }
                best.pop();
            }
            let at = best.partition_point(|held| ranks_before(*held, candidate));
            best.insert(at, candidate);
        }
        best
    }

    fn len(&self) -> usize {
        self.keys.len()
    }

    fn bytes(&self) -> usize {
        self.reserved_rows * Self::ROW_BYTES
    }
}

/// Cosine similarity of two vectors; `None` when either has a zero or
/// non-finite norm or the result is not finite.
pub fn cosine(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> Option<f32> {
    let norm_a = dot(a, a).sqrt();
    let norm_b = dot(b, b).sqrt();
    if !usable_norm(norm_a) || !usable_norm(norm_b) {
        return None;
    }
    let score = dot(a, b) / (norm_a * norm_b);
    score.is_finite().then_some(score)
}

fn usable_norm(norm: f32) -> bool {
    norm.is_finite() && norm > 0.0
}

/// Higher score first; equal scores order by ascending key.
fn ranks_before<K: Ord>(a: (K, f32), b: (K, f32)) -> bool {
    a.1 > b.1 || (a.1 == b.1 && a.0 < b.0)
}

/// Dot product with eight independent accumulators, combined in a fixed order.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let mut acc = [0.0f32; LANES];
    let (a_chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();
    for (ca, cb) in a_chunks.iter().zip(b_chunks) {
        for lane in 0..LANES {
            acc[lane] += ca[lane] * cb[lane];
        }
    }
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    const P0: VectorTag = [0; 16];
    const P1: VectorTag = [1; 16];
    const M0: VectorTag = [0xA0; 16];
    const M1: VectorTag = [0xA1; 16];

    /// Deterministic pseudo-random vector (xorshift), lanes in [-1, 1).
    fn random_vector(seed: u64) -> [f32; VECTOR_DIM] {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v = [0.0f32; VECTOR_DIM];
        for lane in &mut v {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = f32::from(u16::try_from(state >> 48).unwrap()) / 65536.0;
            *lane = unit * 2.0 - 1.0;
        }
        v
    }

    fn axis(lane: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0f32; VECTOR_DIM];
        v[lane] = 1.0;
        v
    }

    fn brute_force(
        rows: &[(u32, [f32; VECTOR_DIM])],
        query: &[f32; VECTOR_DIM],
        k: usize,
    ) -> Vec<(u32, f32)> {
        let mut all: Vec<(u32, f32)> = rows
            .iter()
            .filter_map(|(key, v)| cosine(query, v).map(|s| (*key, s)))
            .collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all
    }

    #[test]
    fn flat_top_k_matches_brute_force() {
        let rows: Vec<(u32, [f32; VECTOR_DIM])> = (0..300u32)
            .map(|key| (key * 7 % 1000, random_vector(u64::from(key) + 1)))
            .collect();
        let mut index = FlatVectorIndex::with_capacity(FLAT_INDEX_MAX_ROWS).unwrap();
        for (key, v) in &rows {
            index.insert(*key, P0, M0, v).unwrap();
        }
        for q in 0..10u64 {
            let query = random_vector(10_000 + q);
            for k in [1, 5, 32, 300, 500] {
                let got = index.top_k(&query, k, |_, _| true);
                let want = brute_force(&rows, &query, k);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g.0, w.0);
                    assert!((g.1 - w.1).abs() < 1e-5, "{g:?} vs {w:?}");
                }
            }
        }
    }

    #[test]
    fn flat_filters_on_partition_and_model() {
        let mut index = FlatVectorIndex::with_capacity(8).unwrap();
        let v = axis(0);
        index.insert(1u32, P0, M0, &v).unwrap();
        index.insert(2, P1, M0, &v).unwrap();
        index.insert(3, P0, M1, &v).unwrap();
        index.insert(4, P1, M1, &v).unwrap();

        let keys = |f: &dyn Fn(&VectorTag, &VectorTag) -> bool| -> Vec<u32> {
            index.top_k(&v, 10, f).into_iter().map(|(k, _)| k).collect()
        };
        assert_eq!(keys(&|p, _| *p == P0), vec![1, 3]);
        assert_eq!(keys(&|_, m| *m == M1), vec![3, 4]);
        assert_eq!(keys(&|p, m| *p == P1 && *m == M0), vec![2]);
        assert_eq!(keys(&|_, _| false), Vec::<u32>::new());
        assert_eq!(keys(&|_, _| true), vec![1, 2, 3, 4]);
    }

    #[test]
    fn flat_refuses_past_capacity() {
        assert_eq!(
            FlatVectorIndex::<u32>::with_capacity(FLAT_INDEX_MAX_ROWS + 1).unwrap_err(),
            FlatCapacityTooLarge {
                requested: FLAT_INDEX_MAX_ROWS + 1,
                max: FLAT_INDEX_MAX_ROWS,
            }
        );
        let mut index = FlatVectorIndex::with_capacity(3).unwrap();
        for key in 0..3u32 {
            index.insert(key, P0, M0, &axis(key as usize)).unwrap();
        }
        assert_eq!(
            index.insert(9, P0, M0, &axis(9)),
            Err(FlatIndexFull { capacity: 3 })
        );
        assert_eq!(index.len(), 3);
        assert!(index
            .top_k(&axis(9), 3, |_, _| true)
            .iter()
            .all(|(key, score)| *key != 9 && *score == 0.0));

        // Replacing an existing key at capacity is not a new row.
        index.insert(1, P1, M1, &axis(9)).unwrap();
        assert_eq!(index.len(), 3);
        assert_eq!(index.top_k(&axis(9), 1, |_, _| true)[0].0, 1);

        assert!(index.remove(0));
        index.insert(9, P0, M0, &axis(10)).unwrap();
        assert_eq!(index.len(), 3);
    }

    #[test]
    fn flat_full_capacity_holds_max_rows() {
        let mut index = FlatVectorIndex::with_capacity(FLAT_INDEX_MAX_ROWS).unwrap();
        for key in 0..FLAT_INDEX_MAX_ROWS {
            index.insert(key, P0, M0, &axis(key % VECTOR_DIM)).unwrap();
        }
        assert_eq!(
            index.insert(FLAT_INDEX_MAX_ROWS, P0, M0, &axis(0)),
            Err(FlatIndexFull {
                capacity: FLAT_INDEX_MAX_ROWS
            })
        );
        assert_eq!(
            index.bytes(),
            FLAT_INDEX_MAX_ROWS * FlatVectorIndex::<usize>::ROW_BYTES
        );
    }

    #[test]
    fn flat_swap_remove_keeps_keys_consistent() {
        let mut index = FlatVectorIndex::with_capacity(16).unwrap();
        for key in 0..8u32 {
            let partition = [u8::try_from(key).unwrap(); 16];
            index
                .insert(key, partition, M0, &axis(key as usize))
                .unwrap();
        }
        assert!(index.remove(2));
        assert!(index.remove(0));
        assert!(index.remove(7));
        assert!(!index.remove(2));
        assert_eq!(index.len(), 5);
        for key in [1u32, 3, 4, 5, 6] {
            let hit = index.top_k(&axis(key as usize), 1, |_, _| true);
            assert_eq!(hit, vec![(key, 1.0)], "key {key}");
            let own = [u8::try_from(key).unwrap(); 16];
            let by_partition = index.top_k(&axis(key as usize), 8, |p, _| *p == own);
            assert_eq!(by_partition, vec![(key, 1.0)], "partition of key {key}");
        }
        for key in [0u32, 2, 7] {
            let hits = index.top_k(&axis(key as usize), 8, |_, _| true);
            assert!(hits.iter().all(|(_, s)| *s == 0.0), "removed key {key}");
            assert!(hits.iter().all(|(k, _)| *k != key));
        }
        assert!(index.remove(1));
        assert!(index.remove(3));
        assert!(index.remove(4));
        assert!(index.remove(5));
        assert!(index.remove(6));
        assert!(index.is_empty());
        assert!(index.top_k(&axis(1), 4, |_, _| true).is_empty());
    }

    #[test]
    fn flat_nan_and_zero_vectors_never_score() {
        let zero = [0.0f32; VECTOR_DIM];
        let mut nan = axis(0);
        nan[5] = f32::NAN;
        let mut inf = axis(0);
        inf[6] = f32::INFINITY;

        assert_eq!(cosine(&zero, &axis(0)), None);
        assert_eq!(cosine(&axis(0), &zero), None);
        assert_eq!(cosine(&nan, &axis(0)), None);
        assert_eq!(cosine(&inf, &axis(0)), None);
        assert_eq!(cosine(&axis(0), &axis(0)), Some(1.0));
        assert_eq!(cosine(&axis(0), &axis(1)), Some(0.0));

        let mut index = FlatVectorIndex::with_capacity(8).unwrap();
        index.insert(1u32, P0, M0, &zero).unwrap();
        index.insert(2, P0, M0, &nan).unwrap();
        index.insert(3, P0, M0, &inf).unwrap();
        index.insert(4, P0, M0, &axis(0)).unwrap();
        assert_eq!(index.top_k(&axis(0), 8, |_, _| true), vec![(4, 1.0)]);
        assert!(index.top_k(&zero, 8, |_, _| true).is_empty());
        assert!(index.top_k(&nan, 8, |_, _| true).is_empty());
        assert!(index.top_k(&axis(0), 0, |_, _| true).is_empty());
    }

    #[test]
    fn flat_bytes_match_layout() {
        assert_eq!(
            FlatVectorIndex::<u64>::ROW_BYTES,
            VECTOR_DIM * 4 + 8 + 16 + 16 + 4
        );
        let mut index = FlatVectorIndex::with_capacity(100).unwrap();
        assert_eq!(index.bytes(), 0);
        index.insert(0u64, P0, M0, &axis(0)).unwrap();
        assert_eq!(index.bytes(), 64 * FlatVectorIndex::<u64>::ROW_BYTES);
        assert!(index.vectors.capacity() >= 64 * VECTOR_DIM);
        for key in 1..65u64 {
            index.insert(key, P0, M0, &axis(0)).unwrap();
        }
        // Growth doubles but never reserves beyond the capacity.
        assert_eq!(index.bytes(), 100 * FlatVectorIndex::<u64>::ROW_BYTES);
        for key in 65..100u64 {
            index.insert(key, P0, M0, &axis(0)).unwrap();
        }
        assert_eq!(index.bytes(), 100 * FlatVectorIndex::<u64>::ROW_BYTES);
        assert_eq!(index.vectors.len(), 100 * VECTOR_DIM);
        assert!(index.keys.capacity() >= 100);
        assert!(index.norms.capacity() >= 100);
    }

    #[test]
    fn flat_top_k_ties_break_by_key_deterministically() {
        let v = random_vector(42);
        let keys: [u32; 10] = [17, 3, 99, 8, 42, 1, 64, 23, 5, 70];
        let mut forward = FlatVectorIndex::with_capacity(16).unwrap();
        let mut backward = FlatVectorIndex::with_capacity(16).unwrap();
        for key in keys {
            forward.insert(key, P0, M0, &v).unwrap();
        }
        for key in keys.iter().rev() {
            backward.insert(*key, P0, M0, &v).unwrap();
        }
        let a = forward.top_k(&v, 4, |_, _| true);
        let b = backward.top_k(&v, 4, |_, _| true);
        assert_eq!(
            a.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec![1, 3, 5, 8]
        );
        assert_eq!(a, b);
        assert_eq!(a, forward.top_k(&v, 4, |_, _| true));
        assert!(a.windows(2).all(|w| w[0].1 == w[1].1));
    }
}
