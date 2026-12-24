//! `CompactHnsw`: an HNSW graph over memory vectors that keeps each node's one-bit RaBitQ
//! code instead of its vector.
//!
//! A node holds the sign of every lane of its direction after a seeded random rotation
//! (`VECTOR_DIM / 8` bytes, the one-bit RaBitQ code against a zero centroid) and the code's
//! alignment. [`bytes_per_node`] is what one node charges.
//!
//! **Construction** compares two codes. Each rotated lane is a hyperplane through the origin
//! drawn by a uniformly random rotation, so two directions at angle θ differ in a lane's sign
//! with probability θ/π, and the graph orders neighbours by `1 − cos(π · hamming / D)`
//! (Charikar, STOC'02, §3).
//!
//! **A probe** compares the exact rotated query with each code by RaBitQ's estimator
//! `⟨o, q⟩ ≈ ⟨x̄, q′⟩ / (‖x̄‖ · alignment)`, whose error lies within the code's half-width
//! at confidence ε₀ ([`crate::rabitq::BOUND_EPSILON0`]; RaBitQ, arXiv 2405.12497, Thm 3.2).
//!
//! **Rescore depth.** A probe for `k` candidates returns every node whose estimate is within
//! `2·W` of the k-th smallest estimate it found, `W` the widest half-width among the graph's
//! codes. When every top-k node's estimate lies within its interval, each of them qualifies:
//! the k-th smallest estimate is at least `d_k − W` and a top-k node's estimate at most
//! `d_k + W`, `d_k` the k-th smallest true distance. A node lies outside its interval at the
//! two-sided normal tail of ε₀, so the expected share of the top k the rule loses is at most
//! that tail (2·(1 − Φ(1.9)) ≈ 5.7%), plus what the graph search itself misses. The window the
//! graph searches doubles from `k` until its farthest estimate is past the threshold, up to
//! `max(k, ef_search_max)` nodes; the repeated searches cost at most twice the final window.
//!
//! The probe never vouches for a node: callers re-read and re-score every returned id
//! exactly, so the final ranking over the returned candidates is exact.
//!
//! **Single-writer:** `insert` takes `&mut self`.

use std::num::NonZeroUsize;

use brain_core::MemoryId;
use hnsw_rs::prelude::{Distance, Hnsw};
use thiserror::Error;

use crate::idmap::{IdMap, IdMapError};
use crate::params::{IndexParams, IndexParamsError, DEFAULT_CAPACITY_HINT, MAX_LAYER, VECTOR_DIM};
use crate::rabitq::{CodeBits, RabitqEncoder, RabitqError, RotatedCentroid, Rotation};
use crate::tombstones::TombstoneBitmap;

/// Bytes of a one-bit code: one sign bit per lane.
const SIGN_BYTES: usize = VECTOR_DIM / u8::BITS as usize;

/// The one-bit grid vector has every lane at ±1/2, so its length is √D / 2.
const GRID_NORM: f32 = 0.5 * VECTOR_DIM.isqrt() as f32;

const _: () = assert!(
    VECTOR_DIM.isqrt() * VECTOR_DIM.isqrt() == VECTOR_DIM,
    "the grid norm is computed from an exact square root of the lane count"
);

/// The cosine distance between opposite directions, the largest any comparison returns.
const MAX_DISTANCE: f32 = 2.0;

/// A probe's lookup table groups four lanes, one nibble of a code byte (the 4-bit shuffle
/// grouping of FastScan, André et al., VLDB'15, §4): 16 partial sums per group.
const GROUP_LANES: usize = 4;
const GROUPS: usize = VECTOR_DIM / GROUP_LANES;
const GROUP_PATTERNS: usize = 1 << GROUP_LANES;

/// One layer-0 neighbour entry: a 4-byte internal id, a 4-byte distance and an 8-byte pointer
/// to the shared neighbour record.
pub const NEIGHBOUR_ENTRY_BYTES: u64 = 16;

/// Bytes one node keeps resident: its code record (the `VECTOR_DIM / 8` sign bytes, the
/// alignment and the record's variant tag, padded to its alignment) plus its layer-0
/// neighbour list of `2·m` entries of [`NEIGHBOUR_ENTRY_BYTES`]. Upper layers hold a
/// geometrically shrinking share of nodes and are covered by the entry rounding. At
/// `VECTOR_DIM` 1024 and `m` 16 that is 136 + 512 = 648 bytes, against 4,096 bytes for the
/// node's `f32` vector alone.
#[must_use]
pub fn bytes_per_node(params: IndexParams) -> u64 {
    let code = std::mem::size_of::<GraphPoint>() as u64;
    code + 2 * params.m as u64 * NEIGHBOUR_ENTRY_BYTES
}

#[derive(Debug, Error)]
pub enum CompactHnswError {
    #[error("invalid params: {0}")]
    InvalidParams(#[from] IndexParamsError),

    #[error("duplicate memory_id: {memory_id_bytes:?}")]
    DuplicateMemoryId { memory_id_bytes: [u8; 16] },

    #[error("id_map exhausted: u32::MAX internal ids allocated")]
    IdMapExhausted,

    #[error("memory_id not found in id_map: {memory_id_bytes:?}")]
    MemoryIdNotFound { memory_id_bytes: [u8; 16] },

    #[error("the vector has no direction")]
    NoDirection,

    #[error("the vector cannot be coded: {0}")]
    Code(#[from] RabitqError),
}

impl From<IdMapError> for CompactHnswError {
    fn from(e: IdMapError) -> Self {
        match e {
            IdMapError::AlreadyInserted { memory_id_bytes } => {
                Self::DuplicateMemoryId { memory_id_bytes }
            }
            IdMapError::Exhausted => Self::IdMapExhausted,
        }
    }
}

/// What the graph stores and compares: a node's code, or the query a probe compares with it.
#[derive(Clone)]
enum GraphPoint {
    Node(SignCode),
    Query(Box<RotatedQuery>),
}

/// The one-bit RaBitQ code of a direction: lane `i`'s sign bit is bit `i % 8` of byte `i / 8`.
#[derive(Clone, Copy)]
struct SignCode {
    signs: [u8; SIGN_BYTES],
    /// Cosine between the code's grid vector and the rotated direction it codes, in (0, 1].
    alignment: f32,
}

impl SignCode {
    /// `1 − cos(π · hamming / D)`: the cosine distance of the angle the sign disagreements
    /// estimate.
    fn angle_distance(&self, other: &Self) -> f32 {
        let hamming: u32 = self
            .signs
            .iter()
            .zip(&other.signs)
            .map(|(a, b)| (a ^ b).count_ones())
            .sum();
        let angle = std::f64::consts::PI * f64::from(hamming) / VECTOR_DIM as f64;
        (1.0 - angle.cos()) as f32
    }

    /// RaBitQ's estimate of the cosine distance from `query`: the grid vector's projection on
    /// the rotated unit query, divided by the grid length and the alignment. One table lookup
    /// per nibble sums the query lanes whose sign bits are set.
    fn estimate(&self, query: &RotatedQuery) -> f32 {
        let mut positive = 0.0_f32;
        for (pair, &signs) in query.sums.as_chunks::<2>().0.iter().zip(&self.signs) {
            positive += pair[0][usize::from(signs & 0x0F)] + pair[1][usize::from(signs >> 4)];
        }
        // Set lanes sit at +1/2 and clear lanes at −1/2.
        let projection = positive - 0.5 * query.sum;
        let inner = (projection / (GRID_NORM * self.alignment)).clamp(-1.0, 1.0);
        if inner.is_finite() {
            1.0 - inner
        } else {
            MAX_DISTANCE
        }
    }
}

/// A probe's query under the graph's rotation: for each group of four lanes, the sum of the
/// unit query's lanes selected by every 4-bit pattern, and the sum of all its lanes.
#[derive(Clone)]
struct RotatedQuery {
    sums: [[f32; GROUP_PATTERNS]; GROUPS],
    sum: f32,
}

impl RotatedQuery {
    fn new(lanes: &[f32; VECTOR_DIM]) -> Self {
        let mut sums = [[0.0_f32; GROUP_PATTERNS]; GROUPS];
        for (table, group) in sums.iter_mut().zip(lanes.as_chunks::<GROUP_LANES>().0) {
            for pattern in 1..GROUP_PATTERNS {
                table[pattern] =
                    table[pattern & (pattern - 1)] + group[pattern.trailing_zeros() as usize];
            }
        }
        Self {
            sums,
            sum: lanes.iter().sum(),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CodeDistance;

impl Distance<GraphPoint> for CodeDistance {
    fn eval(&self, a: &[GraphPoint], b: &[GraphPoint]) -> f32 {
        match (a.first(), b.first()) {
            (Some(GraphPoint::Node(a)), Some(GraphPoint::Node(b))) => a.angle_distance(b),
            (Some(GraphPoint::Query(query)), Some(GraphPoint::Node(code)))
            | (Some(GraphPoint::Node(code)), Some(GraphPoint::Query(query))) => {
                code.estimate(query)
            }
            // The graph stores nodes only, so it never compares two queries or an empty point.
            _ => MAX_DISTANCE,
        }
    }
}

/// HNSW over one-bit codes of memory vectors. Every returned id is a candidate to re-score.
pub struct CompactHnsw {
    inner: Hnsw<'static, GraphPoint, CodeDistance>,
    params: IndexParams,
    encoder: RabitqEncoder,
    origin: RotatedCentroid,
    id_map: IdMap,
    tombstones: TombstoneBitmap,
    /// The widest inner-product half-width among the inserted codes.
    widest: f32,
}

impl CompactHnsw {
    /// An empty graph whose codes use the rotation of `seed`.
    pub fn new(params: IndexParams, seed: u64) -> Result<Self, CompactHnswError> {
        params.validate()?;
        let rotation = Rotation::from_seed(seed);
        let origin = RotatedCentroid::new(&rotation, &[0.0; VECTOR_DIM])?;
        let encoder = RabitqEncoder::new(rotation, CodeBits::new(1)?);
        let inner = Hnsw::new(
            params.m,
            DEFAULT_CAPACITY_HINT,
            MAX_LAYER,
            params.ef_construction,
            CodeDistance,
        );
        Ok(Self {
            inner,
            params,
            encoder,
            origin,
            id_map: IdMap::new(),
            tombstones: TombstoneBitmap::new(),
            widest: 0.0,
        })
    }

    /// Insert the code of `vector`'s direction under `memory_id`.
    pub fn insert(
        &mut self,
        memory_id: MemoryId,
        vector: &[f32; VECTOR_DIM],
    ) -> Result<(), CompactHnswError> {
        if self.id_map.contains(memory_id) {
            return Err(CompactHnswError::DuplicateMemoryId {
                memory_id_bytes: memory_id.to_be_bytes(),
            });
        }
        let code = self.encoder.encode(vector, &self.origin)?;
        if code.residual_length() == 0.0 {
            return Err(CompactHnswError::NoDirection);
        }
        let mut signs = [0_u8; SIGN_BYTES];
        signs.copy_from_slice(code.planes());
        let node = GraphPoint::Node(SignCode {
            signs,
            alignment: code.alignment(),
        });
        let internal = self.id_map.insert(memory_id)?;
        self.inner
            .insert_slice((std::slice::from_ref(&node), internal as usize));
        self.widest = self.widest.max(code.inner_product_half_width() as f32);
        Ok(())
    }

    /// The candidates for the `k` nodes nearest `query`, nearest estimate first, under the
    /// module's rescore-depth rule; tombstoned nodes are never returned.
    #[must_use]
    pub fn probe(&self, query: &[f32; VECTOR_DIM], k: NonZeroUsize) -> Vec<MemoryId> {
        let nodes = self.len();
        if nodes == 0 {
            return Vec::new();
        }
        let Some(query) = self.rotated_query(query) else {
            return Vec::new();
        };
        let point = [GraphPoint::Query(Box::new(query))];
        let cap = nodes.min(self.params.ef_search_max.max(k.get()));
        let mut window = k.get().min(cap);
        loop {
            let mut found = self.inner.search(&point, window, window);
            found.sort_by(|a, b| a.distance.total_cmp(&b.distance));
            let live: Vec<(MemoryId, f32)> = found
                .iter()
                .filter_map(|n| {
                    let internal = u32::try_from(n.d_id).ok()?;
                    if self.tombstones.is_set(internal) {
                        return None;
                    }
                    Some((self.id_map.lookup_reverse(internal)?, n.distance))
                })
                .collect();
            let threshold = live
                .get(k.get() - 1)
                .map_or(f32::INFINITY, |&(_, kth)| kth + 2.0 * self.widest);
            let reach = found.last().map_or(f32::INFINITY, |n| n.distance);
            if found.len() == window && window < cap && reach <= threshold {
                window = window.saturating_mul(2).min(cap);
                continue;
            }
            return live
                .into_iter()
                .take_while(|&(_, estimate)| estimate <= threshold)
                .map(|(id, _)| id)
                .collect();
        }
    }

    /// Mark a memory as tombstoned; probes skip it.
    pub fn mark_tombstoned(&mut self, memory_id: MemoryId) -> Result<(), CompactHnswError> {
        let internal =
            self.id_map
                .lookup_forward(memory_id)
                .ok_or(CompactHnswError::MemoryIdNotFound {
                    memory_id_bytes: memory_id.to_be_bytes(),
                })?;
        self.tombstones.set(internal);
        Ok(())
    }

    /// `true` if `memory_id` is tombstoned; `false` for an id never inserted.
    #[must_use]
    pub fn is_tombstoned(&self, memory_id: MemoryId) -> bool {
        self.id_map
            .lookup_forward(memory_id)
            .is_some_and(|internal| self.tombstones.is_set(internal))
    }

    /// True iff `memory_id` was inserted, tombstoned or not.
    #[must_use]
    pub fn contains(&self, memory_id: MemoryId) -> bool {
        self.id_map.contains(memory_id)
    }

    /// Nodes inserted, tombstoned or not.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id_map.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id_map.is_empty()
    }

    #[must_use]
    pub fn params(&self) -> IndexParams {
        self.params
    }

    /// `query`'s unit direction under the graph's rotation; `None` when it has none.
    fn rotated_query(&self, query: &[f32; VECTOR_DIM]) -> Option<RotatedQuery> {
        let norm = query
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return None;
        }
        let mut lanes = query.map(|x| (f64::from(x) / norm) as f32);
        self.encoder.rotation().apply(&mut lanes);
        if lanes.iter().any(|x| !x.is_finite()) {
            return None;
        }
        Some(RotatedQuery::new(&lanes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat::cosine;

    /// A deterministic stream of standard normal draws (splitmix64, Box-Muller).
    struct Normal(u64);

    impl Normal {
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            // The top 53 bits, shifted into (0, 1].
            ((z >> 11) as f64 + 1.0) / (1_u64 << 53) as f64
        }

        fn draw(&mut self) -> f32 {
            let (u, v) = (self.uniform(), self.uniform());
            ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
        }

        fn unit(&mut self) -> [f32; VECTOR_DIM] {
            let mut v = [0.0_f32; VECTOR_DIM];
            v.iter_mut().for_each(|x| *x = self.draw());
            normalise(v)
        }

        /// `center` plus noise of expected length `spread`, normalised.
        fn near(&mut self, center: &[f32; VECTOR_DIM], spread: f32) -> [f32; VECTOR_DIM] {
            let scale = spread / (VECTOR_DIM as f32).sqrt();
            let mut v = *center;
            v.iter_mut().for_each(|x| *x += scale * self.draw());
            normalise(v)
        }
    }

    fn normalise(mut v: [f32; VECTOR_DIM]) -> [f32; VECTOR_DIM] {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    fn id(n: u64) -> MemoryId {
        MemoryId::from_be_bytes(u128::from(n).to_be_bytes())
    }

    /// The `k` ids of `ids` with the highest exact cosine to `query`.
    fn exact_top(
        rows: &[(MemoryId, [f32; VECTOR_DIM])],
        ids: impl IntoIterator<Item = MemoryId>,
        query: &[f32; VECTOR_DIM],
        k: usize,
    ) -> Vec<MemoryId> {
        let mut scored: Vec<(f32, MemoryId)> = ids
            .into_iter()
            .map(|id| {
                let vector = &rows.iter().find(|(row, _)| *row == id).unwrap().1;
                (cosine(query, vector).unwrap(), id)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.truncate(k);
        scored.into_iter().map(|(_, id)| id).collect()
    }

    #[test]
    fn a_node_holds_its_one_bit_code_and_neighbour_list_not_its_vector() {
        let params = IndexParams::default();
        assert_eq!(SIGN_BYTES, CodeBits::new(1).unwrap().code_bytes());
        assert_eq!(bytes_per_node(params), 136 + 2 * 16 * NEIGHBOUR_ENTRY_BYTES);
        assert_eq!(bytes_per_node(params), 648);
        assert!(bytes_per_node(params) < (VECTOR_DIM * std::mem::size_of::<f32>()) as u64);
    }

    /// Recall@10 of a probe re-scored exactly, against the exact top 10, over a generated set
    /// where half the rows crowd ten tight clusters: at least one minus the code interval's
    /// two-sided tail at ε₀ (2·(1 − Φ(1.9)) ≈ 0.0574, standard normal table).
    #[test]
    fn exactly_rescored_probes_keep_recall_at_10_within_the_code_interval_bound() {
        const TAIL: f64 = 0.0574;
        let k = NonZeroUsize::new(10).unwrap();
        let mut normal = Normal(0x5EED);
        let centers: Vec<_> = (0..10).map(|_| normal.unit()).collect();
        let rows: Vec<(MemoryId, [f32; VECTOR_DIM])> = (0..1_500_u64)
            .map(|n| {
                let vector = if n % 2 == 0 {
                    normal.near(&centers[(n / 2 % 10) as usize], 0.5)
                } else {
                    normal.unit()
                };
                (id(n), vector)
            })
            .collect();
        let mut graph = CompactHnsw::new(IndexParams::default(), 7).unwrap();
        for (id, vector) in &rows {
            graph.insert(*id, vector).unwrap();
        }

        let queries: Vec<_> = (0..40)
            .map(|q| {
                if q % 4 == 3 {
                    rows[q * 37].1
                } else {
                    normal.near(&centers[q % 10], 0.5)
                }
            })
            .collect();
        let mut found = 0;
        for query in &queries {
            let truth = exact_top(&rows, rows.iter().map(|(id, _)| *id), query, k.get());
            let probed = graph.probe(query, k);
            let rescored = exact_top(&rows, probed, query, k.get());
            found += truth.iter().filter(|id| rescored.contains(id)).count();
        }
        let recall = found as f64 / (queries.len() * k.get()) as f64;
        assert!(recall >= 1.0 - TAIL, "recall@10 {recall}");
    }

    #[test]
    fn a_tombstoned_node_is_never_probed_and_the_rest_still_are() {
        let mut normal = Normal(11);
        let rows: Vec<_> = (0..64_u64).map(|n| (id(n), normal.unit())).collect();
        let mut graph = CompactHnsw::new(IndexParams::default(), 3).unwrap();
        for (id, vector) in &rows {
            graph.insert(*id, vector).unwrap();
        }
        for (id, _) in rows.iter().step_by(3) {
            graph.mark_tombstoned(*id).unwrap();
        }
        let all = NonZeroUsize::new(rows.len()).unwrap();
        for (id, vector) in &rows {
            let probed = graph.probe(vector, all);
            assert_eq!(probed.contains(id), !graph.is_tombstoned(*id));
            assert!(probed.iter().all(|probed| !graph.is_tombstoned(*probed)));
        }
    }

    #[test]
    fn a_vector_without_a_direction_is_refused_and_takes_no_id() {
        let mut graph = CompactHnsw::new(IndexParams::default(), 1).unwrap();
        assert!(matches!(
            graph.insert(id(1), &[0.0; VECTOR_DIM]),
            Err(CompactHnswError::NoDirection)
        ));
        assert!(graph.is_empty());
        assert!(graph
            .probe(&[0.0; VECTOR_DIM], NonZeroUsize::MIN)
            .is_empty());
    }
}
