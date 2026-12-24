//! RaBitQ codes: compressed vectors whose distance estimates carry an error
//! bound.
//!
//! A vector `v` is coded against a centroid `c` (its IVF list's centroid). The
//! unit residual `o = (v - c) / |v - c|` is rotated by a seeded random
//! orthogonal transform and quantized to `bits` per lane on the grid of
//! Extended RaBitQ: each lane takes one of `2^bits` values
//! `-(2^bits - 1)/2 + u`, `u = 0..2^bits`, and the code is the grid point whose
//! direction is closest to the rotated residual. One bit per lane is the
//! original RaBitQ code (the sign of each rotated lane).
//!
//! A code stores the residual length `|v - c|` and its alignment `<ō, o>`,
//! where `ō` is the code's unit direction. For a query `q` coded against the
//! same centroid, `<ō, q'> / <ō, o>` estimates `<o, q'>` (`q'` the unit query
//! residual), and the true value lies within
//! `sqrt(1 - <ō,o>^2) / <ō,o> * EPSILON0 / sqrt(D - 1)` of it except with
//! probability at most `2 exp(-c0 EPSILON0^2)` over the rotation.
//! Sources: RaBitQ, Gao & Long, SIGMOD'24, arXiv 2405.12497, Thm 3.2 and §4;
//! Extended RaBitQ, Gao et al., SIGMOD'25, arXiv 2409.09913, §3 and Eq. 4.
//!
//! Distances are squared Euclidean. For unit vectors, cosine is `1 - d²/2`.

use std::num::NonZeroUsize;

use crate::params::VECTOR_DIM;
use crate::seeded::SeededStream;

const _: () = assert!(
    VECTOR_DIM.is_power_of_two() && VECTOR_DIM.is_multiple_of(8),
    "the Walsh-Hadamard rotation needs a power-of-two lane count, and codes pack whole bytes"
);

/// Rounds of (random sign flip, normalised Walsh-Hadamard transform) in the
/// rotation. Three rounds `H D3 H D2 H D1` is the pseudo-random rotation of
/// the cross-polytope LSH of Andoni et al., NeurIPS'15 (arXiv 1509.02897,
/// §4), which reports it behaves as a uniformly random rotation.
const ROTATION_ROUNDS: usize = 3;

/// The confidence parameter of the error bound. RaBitQ fixes it at 1.9 "in
/// pursuit of nearly perfect confidence" (arXiv 2405.12497, Thm 3.2 and §5);
/// the bound fails with probability at most `2 exp(-c0 * 1.9^2)`.
pub const BOUND_EPSILON0: f32 = 1.9;

/// The derivation context of rotation sign bits.
const ROTATION_CONTEXT: &str = "brain-index rabitq rotation signs";

/// Refusals of RaBitQ coding and estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RabitqError {
    #[error("a code holds 1 to {max} bits per lane, not {bits}", max = CodeBits::MAX)]
    BitsOutOfRange { bits: u8 },
    #[error("vector lane {lane} is not finite")]
    NonFiniteLane { lane: usize },
    #[error("a {code}-bit code cannot be scored by a {query}-bit query")]
    BitsMismatch { code: u8, query: u8 },
    #[error("a {bits}-bit code packs {expected} bytes, not {actual}")]
    PackedLength {
        bits: u8,
        expected: usize,
        actual: usize,
    },
    #[error("a code's residual length must be finite and non-negative")]
    ResidualLength,
    #[error("a code's alignment must lie in (0, 1]")]
    Alignment,
}

/// Bits per lane of a code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CodeBits(u8);

impl CodeBits {
    /// A lane's level is read as one byte (`u8`), so a code holds at most 8
    /// bits per lane: a quarter of the `f32` vector it replaces.
    pub const MAX: u8 = 8;

    pub fn new(bits: u8) -> Result<Self, RabitqError> {
        if (1..=Self::MAX).contains(&bits) {
            Ok(Self(bits))
        } else {
            Err(RabitqError::BitsOutOfRange { bits })
        }
    }

    pub fn get(self) -> u8 {
        self.0
    }

    /// Bytes of one packed code: `VECTOR_DIM * bits / 8`.
    pub fn code_bytes(self) -> usize {
        VECTOR_DIM * usize::from(self.0) / 8
    }

    /// Distinct magnitudes a lane may take, `2^(bits - 1)`.
    fn magnitudes(self) -> u16 {
        1_u16 << (self.0 - 1)
    }

    /// The grid offset `(2^bits - 1) / 2` between a stored level and its
    /// signed grid value.
    fn offset(self) -> f32 {
        (f32::from(1_u16 << self.0) - 1.0) / 2.0
    }
}

/// A seeded random orthogonal transform of `VECTOR_DIM`-lane vectors,
/// `H D3 H D2 H D1`: each round flips lane signs by seeded bits, then applies
/// the normalised Walsh-Hadamard transform. O(D log D) per vector.
#[derive(Debug, Clone)]
pub struct Rotation {
    seed: u64,
    signs: Box<[[f32; VECTOR_DIM]; ROTATION_ROUNDS]>,
}

impl Rotation {
    /// The rotation of `seed`; the same seed always yields the same transform.
    pub fn from_seed(seed: u64) -> Self {
        let mut stream = SeededStream::new(ROTATION_CONTEXT, seed);
        let mut bits = [0_u8; VECTOR_DIM / 8];
        let mut signs = Box::new([[1.0_f32; VECTOR_DIM]; ROTATION_ROUNDS]);
        for round in signs.iter_mut() {
            stream.fill(&mut bits);
            for (lane, sign) in round.iter_mut().enumerate() {
                if bits[lane / 8] >> (lane % 8) & 1 == 1 {
                    *sign = -1.0;
                }
            }
        }
        Self { seed, signs }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Rotate `vector` in place. Lengths and inner products are preserved.
    pub fn apply(&self, vector: &mut [f32; VECTOR_DIM]) {
        for round in self.signs.iter() {
            for (lane, sign) in vector.iter_mut().zip(round) {
                *lane *= sign;
            }
            walsh_hadamard(vector);
        }
    }
}

/// The normalised fast Walsh-Hadamard transform, in place: an orthogonal,
/// symmetric transform in `D log2 D` additions.
fn walsh_hadamard(vector: &mut [f32; VECTOR_DIM]) {
    let mut half = 1;
    while half < VECTOR_DIM {
        for block in vector.chunks_exact_mut(half * 2) {
            let (low, high) = block.split_at_mut(half);
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let (x, y) = (*a, *b);
                *a = x + y;
                *b = x - y;
            }
        }
        half *= 2;
    }
    // Each of the log2 D butterfly stages scales lengths by sqrt 2.
    let scale = 1.0 / (VECTOR_DIM as f32).sqrt();
    for lane in vector.iter_mut() {
        *lane *= scale;
    }
}

/// One vector's code against its centroid.
#[derive(Debug, Clone, PartialEq)]
pub struct RabitqCode {
    bits: CodeBits,
    packed: Box<[u8]>,
    residual_length: f32,
    alignment: f32,
}

impl RabitqCode {
    /// A code from its stored parts, refusing parts no encoder produces.
    pub fn from_parts(
        bits: CodeBits,
        packed: Box<[u8]>,
        residual_length: f32,
        alignment: f32,
    ) -> Result<Self, RabitqError> {
        if packed.len() != bits.code_bytes() {
            return Err(RabitqError::PackedLength {
                bits: bits.get(),
                expected: bits.code_bytes(),
                actual: packed.len(),
            });
        }
        if !residual_length.is_finite() || residual_length < 0.0 {
            return Err(RabitqError::ResidualLength);
        }
        if !(alignment > 0.0 && alignment <= 1.0) {
            return Err(RabitqError::Alignment);
        }
        Ok(Self {
            bits,
            packed,
            residual_length,
            alignment,
        })
    }

    pub fn bits(&self) -> CodeBits {
        self.bits
    }

    /// The packed lane levels, `bits` per lane, lane `i` at bit `i * bits`
    /// (least significant bit first).
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    /// `|v - c|`.
    pub fn residual_length(&self) -> f32 {
        self.residual_length
    }

    /// `<ō, o>`: the cosine between the code's direction and the rotated unit
    /// residual.
    pub fn alignment(&self) -> f32 {
        self.alignment
    }

    /// Half-width of the inner-product bound, in units of the unit residuals.
    fn bound_width(&self) -> f32 {
        let a = self.alignment;
        (1.0 - a * a).max(0.0).sqrt() / a * BOUND_EPSILON0 / ((VECTOR_DIM - 1) as f32).sqrt()
    }
}

/// Codes vectors and queries against centroids under one rotation and width.
#[derive(Debug, Clone)]
pub struct RabitqEncoder {
    rotation: Rotation,
    bits: CodeBits,
}

impl RabitqEncoder {
    pub fn new(rotation: Rotation, bits: CodeBits) -> Self {
        Self { rotation, bits }
    }

    pub fn rotation(&self) -> &Rotation {
        &self.rotation
    }

    pub fn bits(&self) -> CodeBits {
        self.bits
    }

    /// The code of `vector` against `centroid`.
    ///
    /// Cost: one rotation, plus for more than one bit a sort of
    /// `D * (2^(bits-1) - 1)` rescaling events (Extended RaBitQ's exact search
    /// for the closest grid direction).
    pub fn encode(
        &self,
        vector: &[f32; VECTOR_DIM],
        centroid: &[f32; VECTOR_DIM],
    ) -> Result<RabitqCode, RabitqError> {
        let (mut unit, length) = unit_residual(vector, centroid)?;
        let mut packed = vec![0_u8; self.bits.code_bytes()].into_boxed_slice();
        if length == 0.0 {
            // A vector at its centroid: every estimate is exact, whatever the levels.
            return RabitqCode::from_parts(self.bits, packed, 0.0, 1.0);
        }
        self.rotation.apply(&mut unit);
        let magnitudes = closest_magnitudes(&unit, self.bits);
        let top = self.bits.magnitudes();
        let mut dot = 0.0_f64;
        let mut squared = 0.0_f64;
        for (lane, (&value, &magnitude)) in unit.iter().zip(magnitudes.iter()).enumerate() {
            let level = if value >= 0.0 {
                top + magnitude
            } else {
                top - 1 - magnitude
            };
            write_level(&mut packed, self.bits, lane, level);
            let grid = f64::from(magnitude) + 0.5;
            dot += grid * f64::from(value.abs());
            squared += grid * grid;
        }
        let alignment = (dot / squared.sqrt()).min(1.0) as f32;
        RabitqCode::from_parts(self.bits, packed, length, alignment)
    }

    /// The query side of `query` against `centroid`, scoring every code coded
    /// against the same centroid with this encoder's rotation and width.
    pub fn query(
        &self,
        query: &[f32; VECTOR_DIM],
        centroid: &[f32; VECTOR_DIM],
    ) -> Result<RabitqQuery, RabitqError> {
        let (mut unit, length) = unit_residual(query, centroid)?;
        if length > 0.0 {
            self.rotation.apply(&mut unit);
        }
        Ok(RabitqQuery {
            bits: self.bits,
            rotated: Box::new(unit),
            residual_length: length,
        })
    }
}

/// `(v - c) / |v - c|` and `|v - c|`; the zero vector and 0 when `v == c`.
fn unit_residual(
    vector: &[f32; VECTOR_DIM],
    centroid: &[f32; VECTOR_DIM],
) -> Result<([f32; VECTOR_DIM], f32), RabitqError> {
    let mut residual = [0.0_f32; VECTOR_DIM];
    let mut squared = 0.0_f64;
    for (lane, ((out, &v), &c)) in residual.iter_mut().zip(vector).zip(centroid).enumerate() {
        let difference = v - c;
        if !difference.is_finite() {
            return Err(RabitqError::NonFiniteLane { lane });
        }
        *out = difference;
        squared += f64::from(difference) * f64::from(difference);
    }
    let length = squared.sqrt();
    if length == 0.0 {
        return Ok((residual, 0.0));
    }
    for lane in residual.iter_mut() {
        *lane = (f64::from(*lane) / length) as f32;
    }
    Ok((residual, length as f32))
}

/// Per lane, the magnitude index `m` (grid magnitude `m + 1/2`) of the grid
/// point whose direction is closest to `rotated`, the lane signs following
/// `rotated`'s.
///
/// At a rescaling `t`, lane `i` takes `m_i = min(floor(t |o_i|), 2^(bits-1) - 1)`.
/// `m_i` steps up at `t = m / |o_i|`; sweeping those events in ascending
/// order while tracking `<y, |o|>` and `|y|^2` visits every distinct grid
/// point the rescalings reach, and the best cosine among them is the optimum
/// (Extended RaBitQ, Algorithm 1). One bit has no events: the sign code.
fn closest_magnitudes(rotated: &[f32; VECTOR_DIM], bits: CodeBits) -> Vec<u16> {
    let mut magnitudes = vec![0_u16; VECTOR_DIM];
    let steps = bits.magnitudes() - 1;
    if steps == 0 {
        return magnitudes;
    }
    let mut events: Vec<(f32, u32)> = Vec::with_capacity(VECTOR_DIM * usize::from(steps));
    for (lane, value) in rotated.iter().enumerate() {
        let magnitude = value.abs();
        if magnitude > 0.0 {
            for step in 1..=steps {
                events.push((f32::from(step) / magnitude, lane as u32));
            }
        }
    }
    events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let absolute = |lane: usize| f64::from(rotated[lane].abs());
    let mut dot: f64 = (0..VECTOR_DIM).map(absolute).sum::<f64>() * 0.5;
    let mut squared = VECTOR_DIM as f64 * 0.25;
    let mut best = dot / squared.sqrt();
    let mut best_events = 0;
    for (taken, &(_, lane)) in events.iter().enumerate() {
        let lane = lane as usize;
        let before = magnitudes[lane];
        magnitudes[lane] = before + 1;
        // (m + 3/2)^2 - (m + 1/2)^2 = 2m + 2.
        dot += absolute(lane);
        squared += 2.0 * f64::from(before) + 2.0;
        let cosine = dot / squared.sqrt();
        if cosine > best {
            best = cosine;
            best_events = taken + 1;
        }
    }
    magnitudes.iter_mut().for_each(|m| *m = 0);
    for &(_, lane) in &events[..best_events] {
        magnitudes[lane as usize] += 1;
    }
    magnitudes
}

fn write_level(packed: &mut [u8], bits: CodeBits, lane: usize, level: u16) {
    let width = usize::from(bits.get());
    let offset = lane * width;
    let wide = u32::from(level) << (offset % 8);
    let byte = offset / 8;
    packed[byte] |= wide as u8;
    if let Some(next) = packed.get_mut(byte + 1) {
        *next |= (wide >> 8) as u8;
    }
}

fn read_level(packed: &[u8], bits: CodeBits, lane: usize) -> u16 {
    let width = usize::from(bits.get());
    let offset = lane * width;
    let byte = offset / 8;
    let low = u16::from(packed[byte]);
    let high = packed.get(byte + 1).map_or(0, |b| u16::from(*b));
    let mask = (1_u16 << width) - 1;
    ((high << 8 | low) >> (offset % 8)) & mask
}

/// A query's unit residual, rotated, against one centroid.
#[derive(Debug, Clone)]
pub struct RabitqQuery {
    bits: CodeBits,
    rotated: Box<[f32; VECTOR_DIM]>,
    residual_length: f32,
}

/// A code's squared distance to the query: the estimate and the interval the
/// true distance lies in, except with the bound's failure probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceBounds {
    pub estimate: f32,
    pub lower: f32,
    pub upper: f32,
}

impl RabitqQuery {
    /// `|q - c|`.
    pub fn residual_length(&self) -> f32 {
        self.residual_length
    }

    /// The estimated squared distance from the query to `code`'s vector, with
    /// its bounds. O(D) per code.
    pub fn estimate(&self, code: &RabitqCode) -> Result<DistanceBounds, RabitqError> {
        if code.bits != self.bits {
            return Err(RabitqError::BitsMismatch {
                code: code.bits.get(),
                query: self.bits.get(),
            });
        }
        let r_o = code.residual_length;
        let r_q = self.residual_length;
        let base = r_o * r_o + r_q * r_q;
        if r_o == 0.0 || r_q == 0.0 {
            // One residual is zero, so |v - q|^2 = |v - c|^2 + |q - c|^2 exactly.
            return Ok(DistanceBounds {
                estimate: base,
                lower: base,
                upper: base,
            });
        }
        let offset = self.bits.offset();
        let mut dot = 0.0_f32;
        let mut squared = 0.0_f32;
        for (lane, &q) in self.rotated.iter().enumerate() {
            let grid = f32::from(read_level(&code.packed, self.bits, lane)) - offset;
            dot += grid * q;
            squared += grid * grid;
        }
        // An inner product of unit vectors lies in [-1, 1].
        let estimate_ip = (dot / squared.sqrt() / code.alignment).clamp(-1.0, 1.0);
        let width = code.bound_width();
        let high_ip = (estimate_ip + width).min(1.0);
        let low_ip = (estimate_ip - width).max(-1.0);
        let scale = 2.0 * r_o * r_q;
        Ok(DistanceBounds {
            estimate: (base - scale * estimate_ip).max(0.0),
            lower: (base - scale * high_ip).max(0.0),
            upper: (base - scale * low_ip).max(0.0),
        })
    }
}

/// The candidates to rerank with exact distances for a top-`k` query: every
/// candidate whose lower bound does not exceed the `k`-th smallest upper bound.
/// A candidate outside the set cannot be in the top `k` unless a bound failed
/// (RaBitQ §4). Indices into `bounds`, ascending.
pub fn rerank_candidates(bounds: &[DistanceBounds], k: NonZeroUsize) -> Vec<usize> {
    if bounds.len() <= k.get() {
        return (0..bounds.len()).collect();
    }
    let mut uppers: Vec<f32> = bounds.iter().map(|b| b.upper).collect();
    let (_, kth, _) = uppers.select_nth_unstable_by(k.get() - 1, f32::total_cmp);
    let threshold = *kth;
    bounds
        .iter()
        .enumerate()
        .filter(|(_, b)| b.lower <= threshold)
        .map(|(index, _)| index)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A uniform value in `[0, 1)` from the top 53 bits of a draw.
    fn unit(stream: &mut SeededStream) -> f64 {
        let mut bytes = [0_u8; 8];
        stream.fill(&mut bytes);
        (u64::from_le_bytes(bytes) >> 11) as f64 * (f64::EPSILON / 2.0)
    }

    /// A standard normal draw (Box-Muller).
    fn normal(stream: &mut SeededStream) -> f32 {
        let u = 1.0 - unit(stream);
        let v = unit(stream);
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    fn gaussian(stream: &mut SeededStream, spread: f32) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v.iter_mut()
            .for_each(|lane| *lane = normal(stream) * spread);
        v
    }

    /// Unit vectors clustered around a few anchors, as embeddings are.
    fn clustered(stream: &mut SeededStream, rows: usize) -> Vec<[f32; VECTOR_DIM]> {
        let anchors: Vec<_> = (0..4).map(|_| gaussian(stream, 1.0)).collect();
        (0..rows)
            .map(|row| {
                let noise = gaussian(stream, 0.6);
                let mut v = anchors[row % anchors.len()];
                v.iter_mut().zip(noise).for_each(|(a, n)| *a += n);
                normalise(v)
            })
            .collect()
    }

    fn normalise(mut v: [f32; VECTOR_DIM]) -> [f32; VECTOR_DIM] {
        let length = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() as f32;
        v.iter_mut().for_each(|x| *x /= length);
        v
    }

    fn mean(rows: &[[f32; VECTOR_DIM]]) -> [f32; VECTOR_DIM] {
        let mut c = [0.0_f32; VECTOR_DIM];
        for row in rows {
            c.iter_mut()
                .zip(row)
                .for_each(|(c, x)| *c += x / rows.len() as f32);
        }
        c
    }

    fn exact(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
            .sum()
    }

    /// `P(|Z| > EPSILON0)` for a standard normal `Z`: the bound's failure rate
    /// when the code's off-residual component projects as a uniform sphere
    /// coordinate, which is normal in the limit of many lanes. Simpson's rule.
    fn two_sided_tail() -> f64 {
        let end = f64::from(BOUND_EPSILON0);
        let steps = 2000;
        let h = end / f64::from(steps);
        let pdf = |x: f64| (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt();
        let mut sum = pdf(0.0) + pdf(end);
        for i in 1..steps {
            sum += pdf(f64::from(i) * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        1.0 - 2.0 * sum * h / 3.0
    }

    /// Hoeffding's allowance above an expected rate over `trials`
    /// independent events, at a one-in-a-million false-alarm probability.
    fn hoeffding(trials: usize) -> f64 {
        ((1e6_f64).ln() / (2.0 * trials as f64)).sqrt()
    }

    fn encoder(seed: u64, bits: u8) -> RabitqEncoder {
        RabitqEncoder::new(Rotation::from_seed(seed), CodeBits::new(bits).unwrap())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(6))]

        #[test]
        fn the_estimate_stays_within_its_bound_over_generated_vectors(
            seed in any::<u64>(),
            bits in 1_u8..=4,
        ) {
            let mut stream = SeededStream::new("rabitq bound test", seed);
            let rows = clustered(&mut stream, 192);
            let queries = clustered(&mut stream, 32);
            let centroid = mean(&rows);
            let encoder = encoder(seed, bits);
            let codes: Vec<_> = rows.iter().map(|r| encoder.encode(r, &centroid).unwrap()).collect();
            let mut outside = 0_usize;
            let mut trials = 0_usize;
            for query in &queries {
                let side = encoder.query(query, &centroid).unwrap();
                for (row, code) in rows.iter().zip(&codes) {
                    let bounds = side.estimate(code).unwrap();
                    let truth = exact(row, query);
                    prop_assert!(bounds.lower <= bounds.estimate && bounds.estimate <= bounds.upper);
                    trials += 1;
                    if truth < f64::from(bounds.lower) || truth > f64::from(bounds.upper) {
                        outside += 1;
                    }
                }
            }
            let rate = outside as f64 / trials as f64;
            prop_assert!(
                rate <= two_sided_tail() + hoeffding(trials),
                "{outside} of {trials} pairs outside the bound"
            );
        }

        #[test]
        fn the_true_nearest_neighbour_reaches_rerank_whenever_its_list_is_probed(
            seed in any::<u64>(),
            bits in 1_u8..=4,
        ) {
            let mut stream = SeededStream::new("rabitq rerank test", seed);
            let rows = clustered(&mut stream, 256);
            let queries = clustered(&mut stream, 48);
            let centroid = mean(&rows);
            let encoder = encoder(seed, bits);
            let codes: Vec<_> = rows.iter().map(|r| encoder.encode(r, &centroid).unwrap()).collect();
            let one = NonZeroUsize::MIN;
            let mut missed = 0_usize;
            for query in &queries {
                let side = encoder.query(query, &centroid).unwrap();
                let bounds: Vec<_> = codes.iter().map(|c| side.estimate(c).unwrap()).collect();
                let nearest = (0..rows.len())
                    .min_by(|&a, &b| exact(&rows[a], query).total_cmp(&exact(&rows[b], query)))
                    .unwrap();
                if !rerank_candidates(&bounds, one).contains(&nearest) {
                    missed += 1;
                }
            }
            // The neighbour is left out only when a bound fails: its own lower
            // bound, or the upper bound of a candidate that undercuts it.
            let rate = missed as f64 / queries.len() as f64;
            prop_assert!(
                rate <= two_sided_tail() + hoeffding(queries.len()),
                "the nearest neighbour missed rerank for {missed} of {} queries",
                queries.len()
            );
        }

        #[test]
        fn the_rotation_preserves_inner_products(seed in any::<u64>()) {
            let mut stream = SeededStream::new("rabitq rotation test", seed);
            let (a, b) = (gaussian(&mut stream, 1.0), gaussian(&mut stream, 1.0));
            let dot = |x: &[f32; VECTOR_DIM], y: &[f32; VECTOR_DIM]| {
                x.iter().zip(y).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum::<f64>()
            };
            let rotation = Rotation::from_seed(seed);
            let (mut ra, mut rb) = (a, b);
            rotation.apply(&mut ra);
            rotation.apply(&mut rb);
            let scale = dot(&a, &a).sqrt() * dot(&b, &b).sqrt();
            prop_assert!((dot(&ra, &rb) - dot(&a, &b)).abs() <= scale * 1e-5);
            prop_assert!((dot(&ra, &ra) - dot(&a, &a)).abs() <= dot(&a, &a) * 1e-5);
        }

        #[test]
        fn a_wider_code_never_aligns_worse(seed in any::<u64>()) {
            // The b-bit grid's magnitudes are a subset of the (b+1)-bit grid's,
            // so the closest (b+1)-bit direction is at least as close.
            let mut stream = SeededStream::new("rabitq alignment test", seed);
            let vector = gaussian(&mut stream, 1.0);
            let centroid = [0.0; VECTOR_DIM];
            let mut previous = 0.0_f32;
            for bits in 1..=CodeBits::MAX {
                let alignment = encoder(seed, bits).encode(&vector, &centroid).unwrap().alignment();
                prop_assert!(alignment >= previous - 1e-6, "{bits} bits: {alignment} < {previous}");
                previous = alignment;
            }
        }
    }

    #[test]
    fn levels_round_trip_through_packing_at_every_width() {
        for bits in 1..=CodeBits::MAX {
            let width = CodeBits::new(bits).unwrap();
            let mut packed = vec![0_u8; width.code_bytes()];
            let level = |lane: usize| (lane * 7 + 3) as u16 % (1 << bits);
            for lane in 0..VECTOR_DIM {
                write_level(&mut packed, width, lane, level(lane));
            }
            for lane in 0..VECTOR_DIM {
                assert_eq!(
                    read_level(&packed, width, lane),
                    level(lane),
                    "{bits} bits, lane {lane}"
                );
            }
        }
    }

    #[test]
    fn a_vector_at_its_centroid_or_query_estimates_exactly() {
        let mut stream = SeededStream::new("rabitq centroid test", 7);
        let (centroid, other) = (gaussian(&mut stream, 1.0), gaussian(&mut stream, 1.0));
        let encoder = encoder(7, 1);
        let truth = exact(&other, &centroid) as f32;
        let at_centroid = encoder.encode(&centroid, &centroid).unwrap();
        let bounds = encoder
            .query(&other, &centroid)
            .unwrap()
            .estimate(&at_centroid)
            .unwrap();
        assert!((bounds.lower - truth).abs() <= truth * 1e-5 && bounds.lower == bounds.upper);
        let code = encoder.encode(&other, &centroid).unwrap();
        let bounds = encoder
            .query(&centroid, &centroid)
            .unwrap()
            .estimate(&code)
            .unwrap();
        assert!((bounds.upper - truth).abs() <= truth * 1e-5 && bounds.lower == bounds.upper);
    }

    #[test]
    fn coding_refuses_what_no_code_can_hold() {
        assert_eq!(
            CodeBits::new(0),
            Err(RabitqError::BitsOutOfRange { bits: 0 })
        );
        assert!(CodeBits::new(CodeBits::MAX + 1).is_err());
        let encoder = encoder(1, 1);
        let mut vector = [0.0; VECTOR_DIM];
        vector[5] = f32::NAN;
        assert_eq!(
            encoder.encode(&vector, &[0.0; VECTOR_DIM]),
            Err(RabitqError::NonFiniteLane { lane: 5 })
        );
        let code = encoder
            .encode(&[1.0; VECTOR_DIM], &[0.0; VECTOR_DIM])
            .unwrap();
        let wider = RabitqEncoder::new(Rotation::from_seed(1), CodeBits::new(2).unwrap());
        assert_eq!(
            wider
                .query(&[1.0; VECTOR_DIM], &[0.0; VECTOR_DIM])
                .unwrap()
                .estimate(&code),
            Err(RabitqError::BitsMismatch { code: 1, query: 2 })
        );
        let width = CodeBits::new(1).unwrap();
        assert!(RabitqCode::from_parts(width, vec![0; 3].into(), 1.0, 0.5).is_err());
        assert!(
            RabitqCode::from_parts(width, vec![0; width.code_bytes()].into(), 1.0, 0.0).is_err()
        );
        assert!(
            RabitqCode::from_parts(width, vec![0; width.code_bytes()].into(), -1.0, 0.5).is_err()
        );
    }

    #[test]
    fn the_rerank_set_holds_every_candidate_that_may_beat_the_kth_upper_bound() {
        let b = |lower, upper| DistanceBounds {
            estimate: lower,
            lower,
            upper,
        };
        let bounds = [
            b(0.1, 0.3),
            b(0.2, 0.5),
            b(0.31, 0.9),
            b(0.6, 0.8),
            b(0.5, 0.55),
        ];
        assert_eq!(rerank_candidates(&bounds, NonZeroUsize::MIN), vec![0, 1]);
        assert_eq!(
            rerank_candidates(&bounds, NonZeroUsize::new(2).unwrap()),
            vec![0, 1, 2, 4]
        );
        assert_eq!(
            rerank_candidates(&bounds[..1], NonZeroUsize::new(3).unwrap()),
            vec![0]
        );
    }
}
