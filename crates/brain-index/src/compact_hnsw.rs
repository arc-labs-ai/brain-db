//! `CompactHnsw`: an HNSW graph over memory vectors that keeps each node's eight-bit RaBitQ
//! code instead of its vector.
//!
//! A node holds its direction after a seeded random rotation, coded on the Extended RaBitQ grid
//! at [`NODE_CODE_BITS`] bits per lane against a zero centroid (one level byte per lane), the
//! level sum, the grid vector's length and the code's estimator scale. [`bytes_per_node`] is what
//! one node charges.
//!
//! **Code width.** A code's interval half-width on the inner product with an exact unit query is
//! `ε₀ · √(1 − a²) / (a · √(D − 1))`, `a` the cosine between the grid vector and the direction it
//! codes (RaBitQ, arXiv 2405.12497, Thm 3.2). Each extra bit per lane roughly halves
//! `√(1 − a²) / a` (Extended RaBitQ, arXiv 2409.09913, §3). At `D` = 1024 a one-bit code's
//! half-width is near 0.045 in cosine distance, wider than the spacing of near-duplicate
//! memories; at eight bits, the widest grid a level byte holds ([`CodeBits::MAX`]), it is about
//! 128 times narrower, so the rows a probe re-scores past `k` stay few on near-duplicates. A node
//! is `VECTOR_DIM` level bytes plus its factors and neighbour list, about a third of a node
//! holding its `f32` vector.
//!
//! **Construction** compares two codes by the cosine of their grid vectors, which at eight bits
//! is within the code interval of the cosine of the directions they code.
//!
//! **A probe** compares the exact rotated query with each code by RaBitQ's estimator
//! `⟨o, q⟩ ≈ ⟨ȳ, q⟩ / (‖ȳ‖ · a)`, whose error lies within the code's own half-width at
//! confidence ε₀ ([`crate::rabitq::BOUND_EPSILON0`]).
//!
//! **Rescore depth.** Each node found carries the interval `[estimate − w, estimate + w]` of its
//! cosine distance, `w` its own half-width. A probe for `k` candidates returns every node whose
//! interval's lower end is at most the k-th smallest upper end it found. When every top-k node's
//! distance lies within its interval, each of them qualifies: at least `k` nodes have upper ends
//! at most `d_k`, the k-th smallest true distance, and a top-k node's lower end is at most its
//! distance. A node lies outside its interval at the two-sided normal tail of ε₀, so the expected
//! share of the top k the rule loses is at most that tail (2·(1 − Φ(1.9)) ≈ 5.7%), plus what the
//! graph search itself misses. A node outside the top k is re-scored only when its interval
//! overlaps the k-th's, so the rows a probe re-scores beyond `k` shrink with the code width. The
//! window the graph searches doubles from `k` while a node it has not reached could still
//! qualify (the farthest estimate found, less the widest half-width, is within the threshold), up
//! to `max(k, ef_search_max)` nodes; the repeated searches cost at most twice the final window.
//!
//! The probe never vouches for a node: callers re-read and re-score every returned id
//! exactly, so the final ranking over the returned candidates is exact.
//!
//! **Single-writer:** `insert` takes `&mut self`.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};

use brain_core::MemoryId;
use hnsw_rs::prelude::{Distance, Hnsw};
use thiserror::Error;

use crate::idmap::{IdMap, IdMapError};
use crate::params::{IndexParams, IndexParamsError, DEFAULT_CAPACITY_HINT, MAX_LAYER, VECTOR_DIM};
use crate::rabitq::{interval_half_width, CodeBits, RabitqError, Rotation};
use crate::tombstones::TombstoneBitmap;

/// Bits per lane of a node's code: the widest Extended RaBitQ grid a level byte holds
/// ([`CodeBits::MAX`]), which keeps the code interval narrower than the distances between
/// near-duplicate memories (module docs, "Code width").
pub const NODE_CODE_BITS: u8 = CodeBits::MAX;

/// The cosine distance between opposite directions, the largest any comparison returns.
const MAX_DISTANCE: f32 = 2.0;

/// One layer-0 neighbour entry: a 4-byte internal id, a 4-byte distance and an 8-byte pointer
/// to the shared neighbour record.
pub const NEIGHBOUR_ENTRY_BYTES: u64 = 16;

/// Bytes one node keeps resident: its code record (the `VECTOR_DIM` level bytes, the grid length
/// and estimator scale and the record's variant tag, padded to its alignment), its interval
/// half-width, and its layer-0 neighbour list of `2·m` entries of [`NEIGHBOUR_ENTRY_BYTES`].
/// Upper layers hold a geometrically shrinking share of nodes and are covered by the entry
/// rounding. At `VECTOR_DIM` 1024 and `m` 16 that is 1,040 + 4 + 512 = 1,556 bytes, against
/// 4,608 bytes for a node holding its `f32` vector.
#[must_use]
pub fn bytes_per_node(params: IndexParams) -> u64 {
    let code = std::mem::size_of::<GraphPoint>() as u64;
    let width = std::mem::size_of::<f32>() as u64;
    code + width + 2 * params.m as u64 * NEIGHBOUR_ENTRY_BYTES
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
/// Every stored point is a node, held inline so a node costs its code record and no allocation;
/// the transient query is boxed.
#[derive(Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "the graph stores only the large variant, so boxing it adds a pointer and an allocation per node"
)]
enum GraphPoint {
    Node(LevelCode),
    Query(Box<RotatedQuery>),
}

/// The Extended RaBitQ code of a direction: lane `i`'s grid value is `levels[i] − offset`,
/// `offset` = `(2^bits − 1) / 2` of the graph's code width.
#[derive(Clone)]
struct LevelCode {
    levels: [u8; VECTOR_DIM],
    /// Sum of the levels.
    level_sum: u32,
    /// Length of the grid vector.
    norm: f32,
    /// `1 / (norm · alignment)`, alignment the cosine between the grid vector and the rotated
    /// direction it codes, in (0, 1].
    scale: f32,
}

impl LevelCode {
    /// The code of the rotated unit direction `unit` on the grid of `bits` per lane, and its
    /// alignment.
    ///
    /// A lane of magnitude `|u|` takes grid magnitude `m + 1/2` with
    /// `m = min(⌊t·|u|⌋, 2^(bits−1) − 1)` and `u`'s sign; the rescaling `t` is the one whose grid
    /// vector is closest in direction to `unit` (Extended RaBitQ, arXiv 2409.09913, §3.2). Below
    /// `1 / max|u|` and above `(2^(bits−1) − 1) / min|u|` every lane holds one magnitude, so the
    /// search runs a golden-section search on `ln t` between them, keeping the best rescaling it
    /// evaluates, until the bracket's ends code every lane within one magnitude step of each
    /// other. One evaluation is one pass over the lanes. The code's interval is computed from the
    /// alignment it reached, so a rescaling short of the optimum widens the interval and never
    /// breaks it.
    fn new(unit: &[f32; VECTOR_DIM], bits: CodeBits) -> (Self, f32) {
        let top = 1_u32 << (bits.get() - 1);
        let ceiling = f64::from(top - 1);
        let magnitude = |t: f64, lane: f32| (t * f64::from(lane.abs())).floor().min(ceiling);
        let cosine = |t: f64| {
            let (mut dot, mut squared) = (0.0_f64, 0.0_f64);
            for &lane in unit {
                let grid = magnitude(t, lane) + 0.5;
                dot += grid * f64::from(lane.abs());
                squared += grid * grid;
            }
            dot / squared.sqrt()
        };
        let (largest, smallest) = unit
            .iter()
            .map(|lane| f64::from(lane.abs()))
            .filter(|&lane| lane > 0.0)
            .fold((0.0_f64, f64::INFINITY), |(hi, lo), lane| {
                (hi.max(lane), lo.min(lane))
            });
        let mut best = (0.0_f64, cosine(0.0));
        if top > 1 && largest > 0.0 {
            let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
            let (mut lo, mut hi) = ((1.0 / largest).ln(), (ceiling / smallest).ln());
            let probe = |log_t: f64, best: &mut (f64, f64)| {
                let value = cosine(log_t.exp());
                if value > best.1 {
                    *best = (log_t.exp(), value);
                }
                value
            };
            let mut left = hi - ratio * (hi - lo);
            let mut right = lo + ratio * (hi - lo);
            let (mut at_left, mut at_right) = (probe(left, &mut best), probe(right, &mut best));
            while (hi.exp() - lo.exp()) * largest >= 1.0 {
                if at_left < at_right {
                    lo = left;
                    left = right;
                    at_left = at_right;
                    right = lo + ratio * (hi - lo);
                    at_right = probe(right, &mut best);
                } else {
                    hi = right;
                    right = left;
                    at_right = at_left;
                    left = hi - ratio * (hi - lo);
                    at_left = probe(left, &mut best);
                }
            }
        }
        let (t, alignment) = best;
        let mut levels = [0_u8; VECTOR_DIM];
        let (mut squared, mut level_sum) = (0.0_f64, 0_u32);
        for (level, &lane) in levels.iter_mut().zip(unit) {
            let m = magnitude(t, lane) as u32;
            let stored = if lane >= 0.0 { top + m } else { top - 1 - m };
            // A level is below 2^bits ≤ 256.
            *level = stored as u8;
            level_sum += stored;
            let grid = f64::from(m) + 0.5;
            squared += grid * grid;
        }
        let norm = squared.sqrt() as f32;
        let alignment = alignment.min(1.0) as f32;
        let code = Self {
            levels,
            level_sum,
            norm,
            scale: 1.0 / (norm * alignment),
        };
        (code, alignment)
    }

    /// `1 − cos` of the two grid vectors.
    fn grid_distance(&self, other: &Self, offset: f32) -> f32 {
        let mut dot = 0_u32;
        for (&a, &b) in self.levels.iter().zip(&other.levels) {
            dot += u32::from(a) * u32::from(b);
        }
        // Σ (a − o)(b − o) = Σ ab − o · Σ (a + b) + D · o².
        let offset = f64::from(offset);
        let sum = f64::from(self.level_sum) + f64::from(other.level_sum);
        let grid = f64::from(dot) - offset * sum + VECTOR_DIM as f64 * offset * offset;
        let cosine = grid / (f64::from(self.norm) * f64::from(other.norm));
        if cosine.is_finite() {
            (1.0 - cosine.clamp(-1.0, 1.0)) as f32
        } else {
            MAX_DISTANCE
        }
    }

    /// RaBitQ's estimate of the cosine distance from `query`: the grid vector's projection on
    /// the rotated unit query, divided by the grid length and the alignment.
    fn estimate(&self, query: &RotatedQuery, offset: f32) -> f32 {
        let dot: f32 = self
            .levels
            .iter()
            .zip(query.lanes.iter())
            .map(|(&level, &lane)| f32::from(level) * lane)
            .sum();
        let inner = ((dot - offset * query.sum) * self.scale).clamp(-1.0, 1.0);
        if inner.is_finite() {
            1.0 - inner
        } else {
            MAX_DISTANCE
        }
    }
}

/// A probe's query under the graph's rotation: its unit lanes and their sum.
#[derive(Clone)]
struct RotatedQuery {
    lanes: [f32; VECTOR_DIM],
    sum: f32,
}

/// Compares codes and queries on the grid of one code width.
#[derive(Clone, Copy)]
struct CodeDistance {
    /// `(2^bits − 1) / 2`: a stored level minus this is its grid value.
    offset: f32,
}

impl Distance<GraphPoint> for CodeDistance {
    fn eval(&self, a: &[GraphPoint], b: &[GraphPoint]) -> f32 {
        match (a.first(), b.first()) {
            (Some(GraphPoint::Node(a)), Some(GraphPoint::Node(b))) => {
                a.grid_distance(b, self.offset)
            }
            (Some(GraphPoint::Query(query)), Some(GraphPoint::Node(code)))
            | (Some(GraphPoint::Node(code)), Some(GraphPoint::Query(query))) => {
                code.estimate(query, self.offset)
            }
            // The graph stores nodes only, so it never compares two queries or an empty point.
            _ => MAX_DISTANCE,
        }
    }
}

/// HNSW over eight-bit codes of memory vectors. Every returned id is a candidate to re-score.
pub struct CompactHnsw {
    inner: Hnsw<'static, GraphPoint, CodeDistance>,
    params: IndexParams,
    rotation: Rotation,
    bits: CodeBits,
    id_map: IdMap,
    tombstones: TombstoneBitmap,
    /// Each node's cosine-distance half-width, by internal id.
    widths: Vec<f32>,
    /// The widest half-width among the inserted codes.
    widest: f32,
}

impl CompactHnsw {
    /// An empty graph whose codes use the rotation of `seed`.
    pub fn new(params: IndexParams, seed: u64) -> Result<Self, CompactHnswError> {
        Self::with_code_bits(params, seed, CodeBits::new(NODE_CODE_BITS)?)
    }

    fn with_code_bits(
        params: IndexParams,
        seed: u64,
        bits: CodeBits,
    ) -> Result<Self, CompactHnswError> {
        params.validate()?;
        let rotation = Rotation::from_seed(seed);
        let offset = (f32::from(1_u16 << bits.get()) - 1.0) / 2.0;
        let inner = Hnsw::new(
            params.m,
            DEFAULT_CAPACITY_HINT,
            MAX_LAYER,
            params.ef_construction,
            CodeDistance { offset },
        );
        Ok(Self {
            inner,
            params,
            rotation,
            bits,
            id_map: IdMap::new(),
            tombstones: TombstoneBitmap::new(),
            widths: Vec::new(),
            widest: 0.0,
        })
    }

    /// Insert the code of `vector`'s direction under `memory_id`.
    pub fn insert(
        &mut self,
        memory_id: MemoryId,
        vector: &[f32; VECTOR_DIM],
    ) -> Result<(), CompactHnswError> {
        self.insert_batch(&[(memory_id, vector)], NonZeroUsize::MIN)
            .pop()
            .expect("one result per row")
    }

    /// Insert the code of each row's direction under its id, on at most `workers` threads, the
    /// calling thread among them. Every row is coded first, then the coded rows join the graph
    /// together; each step hands each thread the next row no thread has taken. A row is
    /// refused exactly as [`Self::insert`] refuses it, takes no id when refused, and the
    /// results come back in `rows`' order. Rows inserted together form one HNSW over the
    /// graph's nodes; which neighbours a node keeps depends on the order the threads reach
    /// it, and the probe rule holds for any of them.
    pub fn insert_batch(
        &mut self,
        rows: &[(MemoryId, &[f32; VECTOR_DIM])],
        workers: NonZeroUsize,
    ) -> Vec<Result<(), CompactHnswError>> {
        let coded = in_parallel(rows, workers, |(_, vector)| self.code(vector));
        let mut results = Vec::with_capacity(rows.len());
        let mut nodes = Vec::with_capacity(rows.len());
        for (&(memory_id, _), coded) in rows.iter().zip(coded) {
            results.push(coded.and_then(|(code, width)| {
                let internal = self.id_map.insert(memory_id)?;
                let slot = internal as usize;
                if self.widths.len() <= slot {
                    self.widths.resize(slot + 1, 0.0);
                }
                self.widths[slot] = width;
                self.widest = self.widest.max(width);
                nodes.push((GraphPoint::Node(code), slot));
                Ok(())
            }));
        }
        let inner = &self.inner;
        in_parallel(&nodes, workers, |(node, slot)| {
            inner.insert_slice((std::slice::from_ref(node), *slot));
        });
        results
    }

    /// The code of `vector`'s direction and its interval half-width.
    fn code(&self, vector: &[f32; VECTOR_DIM]) -> Result<(LevelCode, f32), CompactHnswError> {
        if let Some(lane) = vector.iter().position(|x| !x.is_finite()) {
            return Err(RabitqError::NonFiniteLane { lane }.into());
        }
        let unit = self
            .rotated_unit(vector)
            .ok_or(CompactHnswError::NoDirection)?;
        let (code, alignment) = LevelCode::new(&unit, self.bits);
        Ok((code, interval_half_width(alignment) as f32))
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
            let live: Vec<(MemoryId, f32, f32)> = found
                .iter()
                .filter_map(|n| {
                    let internal = u32::try_from(n.d_id).ok()?;
                    if self.tombstones.is_set(internal) {
                        return None;
                    }
                    let width = *self.widths.get(n.d_id)?;
                    Some((self.id_map.lookup_reverse(internal)?, n.distance, width))
                })
                .collect();
            let threshold = kth_upper_end(&live, k);
            // A node the search has not reached estimates no nearer than the farthest it found.
            let unreached = found
                .last()
                .map_or(f32::NEG_INFINITY, |n| n.distance - self.widest);
            if found.len() == window && window < cap && unreached <= threshold {
                window = window.saturating_mul(2).min(cap);
                continue;
            }
            return live
                .into_iter()
                .filter(|&(_, estimate, width)| estimate - width <= threshold)
                .map(|(id, _, _)| id)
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

    /// `vector`'s unit direction under the graph's rotation; `None` when it has none.
    fn rotated_unit(&self, vector: &[f32; VECTOR_DIM]) -> Option<[f32; VECTOR_DIM]> {
        let norm = vector
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return None;
        }
        let mut lanes = vector.map(|x| (f64::from(x) / norm) as f32);
        self.rotation.apply(&mut lanes);
        lanes.iter().all(|x| x.is_finite()).then_some(lanes)
    }

    fn rotated_query(&self, query: &[f32; VECTOR_DIM]) -> Option<RotatedQuery> {
        let lanes = self.rotated_unit(query)?;
        Some(RotatedQuery {
            lanes,
            sum: lanes.iter().sum(),
        })
    }
}

/// `work` applied to every item, on at most `workers` threads with the calling thread among
/// them, each thread taking the next item no thread has taken; the results in `items`' order.
fn in_parallel<T: Sync, R: Send>(
    items: &[T],
    workers: NonZeroUsize,
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let threads = workers.get().min(items.len());
    if threads <= 1 {
        return items.iter().map(work).collect();
    }
    let next = AtomicUsize::new(0);
    let claim = || {
        let mut done = Vec::new();
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(index) else {
                return done;
            };
            done.push((index, work(item)));
        }
    };
    let parts = std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads).map(|_| scope.spawn(claim)).collect();
        let mut parts = vec![claim()];
        for other in others {
            parts.push(
                other
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
            );
        }
        parts
    });
    let mut ordered: Vec<Option<R>> = std::iter::repeat_with(|| None).take(items.len()).collect();
    for (index, result) in parts.into_iter().flatten() {
        ordered[index] = Some(result);
    }
    ordered
        .into_iter()
        .map(|result| result.expect("every item is taken by exactly one thread"))
        .collect()
}

/// The k-th smallest upper end `estimate + width` among `live`; infinite when fewer than `k`
/// nodes are live, so every live node qualifies.
fn kth_upper_end(live: &[(MemoryId, f32, f32)], k: NonZeroUsize) -> f32 {
    if live.len() < k.get() {
        return f32::INFINITY;
    }
    let mut upper: Vec<f32> = live.iter().map(|&(_, e, w)| e + w).collect();
    let (_, kth, _) = upper.select_nth_unstable_by(k.get() - 1, f32::total_cmp);
    *kth
}

#[cfg(test)]
#[path = "compact_hnsw_tests.rs"]
mod tests;
