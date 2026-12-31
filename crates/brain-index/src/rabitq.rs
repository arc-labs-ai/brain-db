//! RaBitQ codes with per-code confidence intervals for distance estimates.
//!
//! A vector `v` is coded against a centroid `c` (its IVF list's centroid). The
//! unit residual `o = (v - c) / |v - c|` is rotated by a seeded random
//! orthogonal transform and quantized to `bits` per lane on the grid of
//! Extended RaBitQ: each lane takes one of `2^bits` values
//! `-(2^bits - 1)/2 + u`, `u = 0..2^bits`, and the code is the grid point whose
//! direction is closest to the rotated residual. One bit per lane is the
//! original RaBitQ code (the sign of each rotated lane).
//!
//! A code stores the residual length, alignment and rotated centroid projection.
//! One lookup table per query estimates the projection onto the rotated query
//! for every list. The interval includes the code and query quantisation widths.
//! At ε₀ = 1.9 the two-sided normal tail is about 5.7%, or one code in seventeen.
//! The outside rate measured on generated and real embedding vectors was
//! 3.8–5.7%. Rerank completeness is a rate property.
//! Sources: RaBitQ, Gao & Long, SIGMOD'24, arXiv 2405.12497, Thm 3.2 and §4;
//! Extended RaBitQ, Gao et al., SIGMOD'25, arXiv 2409.09913, §3 and Eq. 4.
//!
//! Distances are squared Euclidean. For unit vectors, cosine is `1 - d²/2`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::num::NonZeroUsize;

use crate::params::VECTOR_DIM;
use crate::seeded::SeededStream;

mod fastscan;

const _: () = assert!(
    VECTOR_DIM.is_power_of_two() && VECTOR_DIM.is_multiple_of(8),
    "the Walsh-Hadamard rotation needs a power-of-two lane count, and codes pack whole bytes"
);

/// Rounds of (random sign flip, normalised Walsh-Hadamard transform) in the
/// rotation. Three rounds `H D3 H D2 H D1` is the pseudo-random rotation of
/// the cross-polytope LSH of Andoni et al., NeurIPS'15 (arXiv 1509.02897,
/// §4), which reports it behaves as a uniformly random rotation.
const ROTATION_ROUNDS: usize = 3;

/// Standard deviations in the per-code confidence interval (RaBitQ, arXiv
/// 2405.12497, Thm 3.2 and §5). At 1.9 the two-sided normal tail is about 5.7%,
/// or one code in seventeen. The outside rate measured on generated and real
/// embedding vectors was 3.8–5.7%. Rerank completeness is a rate property.
pub const BOUND_EPSILON0: f32 = 1.9;

/// One 4-bit FastScan shuffle step covers 32 codes in two 16-entry lanes.
/// See André et al., VLDB'15, §4 (<https://vldb.org/pvldb/vol9/p288-andre.pdf>)
/// and RaBitQ §3.3.2 (<https://arxiv.org/abs/2405.12497>).
pub const BLOCK_CODES: usize = 32;

/// Query resolution from RaBitQ §3.3.1 (https://arxiv.org/abs/2405.12497)
/// and the 4-bit shuffle width of PQ FastScan (André et al., VLDB'15, §4).
const QUERY_BITS: u8 = 4;

/// A shuffle index selects any subset of the lanes in one nibble.
const GROUP_LANES: usize = 4;
const GROUPS: usize = VECTOR_DIM / GROUP_LANES;
const LUT_ENTRIES: usize = 1 << GROUP_LANES;
/// Two codes' nibbles per byte within a block group.
const GROUP_BYTES: usize = BLOCK_CODES / 2;
const PLANE_BYTES: usize = VECTOR_DIM / u8::BITS as usize;

/// The derivation context of rotation sign bits.
const ROTATION_CONTEXT: &str = "brain-index rabitq rotation signs";

/// Refusals of RaBitQ coding and estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RabitqError {
    #[error("a code holds 1 to {max} bits per lane, not {bits}", max = CodeBits::MAX)]
    BitsOutOfRange { bits: u8 },
    #[error("vector lane {lane} is not finite")]
    NonFiniteLane { lane: usize },
    #[error("a {code}-bit code cannot be stored in a {block}-bit block")]
    BitsMismatch { code: u8, block: u8 },
    #[error("rotation seeds differ: {code} for the centroid, {query} for the vector or query")]
    RotationMismatch { code: u64, query: u64 },
    #[error("a {bits}-bit code packs {expected} bytes, not {actual}")]
    PackedLength {
        bits: u8,
        expected: usize,
        actual: usize,
    },
    #[error("a residual length must be finite and non-negative")]
    ResidualLength,
    #[error("a code's alignment must lie in (0, 1]")]
    Alignment,
    #[error("a code's centroid projection and grid norm must be finite, with a positive norm")]
    Factor,
    #[error("a {bits}-bit block holds {expected} bytes, found {actual}")]
    BlockLength {
        bits: u8,
        expected: usize,
        actual: usize,
    },
    #[error("a block holds 1 to {BLOCK_CODES} live codes, found {live}")]
    BlockCount { live: usize },
    #[error("a block has {live} live codes but received {factors} code factors")]
    BlockFactors { live: usize, factors: usize },
    #[error("code slot {slot} is outside the block's {live} live codes")]
    BlockSlot { slot: usize, live: usize },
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
        PLANE_BYTES * usize::from(self.0)
    }

    /// Bytes of a full block, including its padding.
    pub fn block_bytes(self) -> usize {
        self.code_bytes() * BLOCK_CODES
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

    /// The one-bit format implies a grid norm of √D/2 because every lane
    /// has magnitude 1/2. Wider codes store their norm.
    pub fn implicit_code_norm(self) -> Option<f32> {
        (self.0 == 1).then(|| (VECTOR_DIM as f32).sqrt() * self.offset())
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

/// A list centroid in the rotation shared by its encoders and queries.
#[derive(Debug)]
pub struct RotatedCentroid {
    seed: u64,
    rotated: Box<[f32; VECTOR_DIM]>,
}

impl RotatedCentroid {
    pub fn new(rotation: &Rotation, centroid: &[f32; VECTOR_DIM]) -> Result<Self, RabitqError> {
        Ok(Self {
            seed: rotation.seed(),
            rotated: Box::new(rotate_finite(rotation, centroid)?),
        })
    }

    pub fn rotated(&self) -> &[f32; VECTOR_DIM] {
        &self.rotated
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    fn check_seed(&self, query: u64) -> Result<(), RabitqError> {
        if self.seed != query {
            return Err(RabitqError::RotationMismatch {
                code: self.seed,
                query,
            });
        }
        Ok(())
    }
}

fn rotate_finite(
    rotation: &Rotation,
    vector: &[f32; VECTOR_DIM],
) -> Result<[f32; VECTOR_DIM], RabitqError> {
    fn check_lanes(vector: &[f32; VECTOR_DIM]) -> Result<(), RabitqError> {
        if let Some(lane) = vector.iter().position(|x| !x.is_finite()) {
            return Err(RabitqError::NonFiniteLane { lane });
        }
        Ok(())
    }

    check_lanes(vector)?;
    let mut rotated = *vector;
    rotation.apply(&mut rotated);
    check_lanes(&rotated)?;
    Ok(rotated)
}

fn residual_norm(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The validated scalar factors of a code against its centroid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CodeFactors {
    residual_length: f32,
    alignment: f32,
    xbar_rc: f32,
    code_norm: f32,
}

impl CodeFactors {
    pub fn new(
        residual_length: f32,
        alignment: f32,
        xbar_rc: f32,
        code_norm: f32,
    ) -> Result<Self, RabitqError> {
        if !residual_length.is_finite() || residual_length < 0.0 {
            return Err(RabitqError::ResidualLength);
        }
        if !(alignment > 0.0 && alignment <= 1.0) {
            return Err(RabitqError::Alignment);
        }
        if !xbar_rc.is_finite() || !code_norm.is_finite() || code_norm <= 0.0 {
            return Err(RabitqError::Factor);
        }
        Ok(Self {
            residual_length,
            alignment,
            xbar_rc,
            code_norm,
        })
    }

    /// Residual length |v − c|.
    pub fn residual_length(&self) -> f32 {
        self.residual_length
    }

    /// Cosine between the grid vector and the rotated residual.
    pub fn alignment(&self) -> f32 {
        self.alignment
    }

    /// Inner product of the grid vector with the rotated centroid.
    pub fn xbar_rc(&self) -> f32 {
        self.xbar_rc
    }

    /// Length of the grid vector.
    pub fn code_norm(&self) -> f32 {
        self.code_norm
    }

    /// Half-width of the code's interval in inner-product units.
    fn bound_width(&self) -> f64 {
        interval_half_width(self.alignment)
    }
}

/// Half-width of the confidence interval, in inner-product units, of the estimate a code of
/// `alignment` (the cosine between its grid vector and the unit residual it codes) gives for
/// the inner product of that residual with an exact unit query: RaBitQ Thm 3.2 at
/// [`BOUND_EPSILON0`], `ε₀ · √(1 − a²) / (a · √(D − 1))`.
#[must_use]
pub fn interval_half_width(alignment: f32) -> f64 {
    let a = f64::from(alignment);
    (1.0 - a * a).max(0.0).sqrt() / a * f64::from(BOUND_EPSILON0) / ((VECTOR_DIM - 1) as f64).sqrt()
}

/// Owned code for one vector against its centroid.
#[derive(Debug, Clone, PartialEq)]
pub struct RabitqCode {
    bits: CodeBits,
    planes: Box<[u8]>,
    factors: CodeFactors,
}

impl RabitqCode {
    pub fn from_parts(
        bits: CodeBits,
        planes: Box<[u8]>,
        residual_length: f32,
        alignment: f32,
        xbar_rc: f32,
        code_norm: f32,
    ) -> Result<Self, RabitqError> {
        if planes.len() != bits.code_bytes() {
            return Err(RabitqError::PackedLength {
                bits: bits.get(),
                expected: bits.code_bytes(),
                actual: planes.len(),
            });
        }
        let mut factors = CodeFactors::new(residual_length, alignment, xbar_rc, code_norm)?;
        if let Some(norm) = bits.implicit_code_norm() {
            factors.code_norm = norm;
        }
        Ok(Self {
            bits,
            planes,
            factors,
        })
    }

    pub fn bits(&self) -> CodeBits {
        self.bits
    }

    /// Plane j stores bit j of each lane, with the low bit first in each byte.
    pub fn planes(&self) -> &[u8] {
        &self.planes
    }

    pub fn residual_length(&self) -> f32 {
        self.factors.residual_length()
    }

    pub fn alignment(&self) -> f32 {
        self.factors.alignment()
    }

    pub fn xbar_rc(&self) -> f32 {
        self.factors.xbar_rc()
    }

    pub fn code_norm(&self) -> f32 {
        self.factors.code_norm()
    }

    /// Half-width of the code's confidence interval on the inner product of its unit residual
    /// with an exact unit query: RaBitQ Thm 3.2 at [`BOUND_EPSILON0`].
    pub fn inner_product_half_width(&self) -> f64 {
        self.factors.bound_width()
    }
}

/// Codes vectors against rotated centroids under one rotation and width.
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
        centroid: &RotatedCentroid,
    ) -> Result<RabitqCode, RabitqError> {
        centroid.check_seed(self.rotation.seed())?;
        let mut rotated = rotate_finite(&self.rotation, vector)?;
        let center = centroid.rotated();
        let length = residual_norm(&rotated, center);
        let mut planes = vec![0_u8; self.bits.code_bytes()].into_boxed_slice();
        let offset = f64::from(self.bits.offset());
        if length == 0.0 {
            // Level zero represents −offset in every lane.
            let xbar_rc = -offset * center.iter().map(|&x| f64::from(x)).sum::<f64>();
            let norm = offset * (VECTOR_DIM as f64).sqrt();
            return RabitqCode::from_parts(
                self.bits,
                planes,
                0.0,
                1.0,
                xbar_rc as f32,
                norm as f32,
            );
        }
        for (lane, &c) in rotated.iter_mut().zip(center) {
            *lane = ((f64::from(*lane) - f64::from(c)) / length) as f32;
        }
        let magnitudes = closest_magnitudes(&rotated, self.bits);
        let top = self.bits.magnitudes();
        let mut dot = 0.0_f64;
        let mut squared = 0.0_f64;
        let mut xbar_rc = 0.0_f64;
        for (lane, (&value, &magnitude)) in rotated.iter().zip(&magnitudes).enumerate() {
            let level = if value >= 0.0 {
                top + magnitude
            } else {
                top - 1 - magnitude
            };
            write_level(&mut planes, self.bits, lane, level);
            let grid = f64::from(level) - offset;
            dot += grid * f64::from(value);
            squared += grid * grid;
            xbar_rc += grid * f64::from(center[lane]);
        }
        let norm = squared.sqrt();
        let alignment = (dot / norm).min(1.0) as f32;
        RabitqCode::from_parts(
            self.bits,
            planes,
            length as f32,
            alignment,
            xbar_rc as f32,
            norm as f32,
        )
    }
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

fn write_level(planes: &mut [u8], bits: CodeBits, lane: usize, level: u16) {
    for plane in 0..usize::from(bits.get()) {
        let bit = ((level >> plane) & 1) as u8;
        planes[plane * PLANE_BYTES + lane / 8] |= bit << (lane % 8);
    }
}

fn check_block_count(live: usize) -> Result<(), RabitqError> {
    if !(1..=BLOCK_CODES).contains(&live) {
        return Err(RabitqError::BlockCount { live });
    }
    Ok(())
}

/// Append one block of codes, padding unused slots with zero levels.
///
/// Layout is plane-major, then group-major. Each group holds the nibbles for
/// four consecutive lanes. Byte t holds code t in its low nibble and code
/// t + BLOCK_CODES/2 in its high nibble.
pub fn write_block(
    bits: CodeBits,
    codes: &[&RabitqCode],
    out: &mut Vec<u8>,
) -> Result<(), RabitqError> {
    check_block_count(codes.len())?;
    for code in codes {
        if code.bits != bits {
            return Err(RabitqError::BitsMismatch {
                code: code.bits.get(),
                block: bits.get(),
            });
        }
    }
    let start = out.len();
    out.resize(start + bits.block_bytes(), 0);
    let (groups, _) = out[start..].as_chunks_mut::<GROUP_BYTES>();
    for (group, block) in groups.iter_mut().enumerate() {
        let shift = (group % 2) * GROUP_LANES;
        for (slot, code) in codes.iter().enumerate() {
            let nibble = (code.planes[group / 2] >> shift) & (LUT_ENTRIES as u8 - 1);
            block[slot % GROUP_BYTES] |= nibble << (slot / GROUP_BYTES * GROUP_LANES);
        }
    }
    Ok(())
}

/// A borrowed block with a live prefix of up to BLOCK_CODES codes.
#[derive(Debug, Clone, Copy)]
pub struct CodeBlock<'a> {
    bits: CodeBits,
    bytes: &'a [u8],
    live: usize,
}

impl<'a> CodeBlock<'a> {
    pub fn new(bits: CodeBits, bytes: &'a [u8], live: usize) -> Result<Self, RabitqError> {
        if bytes.len() != bits.block_bytes() {
            return Err(RabitqError::BlockLength {
                bits: bits.get(),
                expected: bits.block_bytes(),
                actual: bytes.len(),
            });
        }
        check_block_count(live)?;
        Ok(Self { bits, bytes, live })
    }

    pub fn bits(&self) -> CodeBits {
        self.bits
    }

    pub fn live(&self) -> usize {
        self.live
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn code(self, slot: usize, factors: CodeFactors) -> Result<CodeView<'a>, RabitqError> {
        if slot >= self.live {
            return Err(RabitqError::BlockSlot {
                slot,
                live: self.live,
            });
        }
        Ok(CodeView {
            block: self,
            slot,
            factors,
        })
    }

    fn nibble(&self, slot: usize, plane: usize, group: usize) -> u8 {
        let at = (plane * GROUPS + group) * GROUP_BYTES + slot % GROUP_BYTES;
        let shift = slot / GROUP_BYTES * GROUP_LANES;
        (self.bytes[at] >> shift) & (LUT_ENTRIES as u8 - 1)
    }
}

/// A code's packed levels borrowed from a block, with its scalar factors.
#[derive(Debug, Clone, Copy)]
pub struct CodeView<'a> {
    block: CodeBlock<'a>,
    slot: usize,
    factors: CodeFactors,
}

#[cfg(test)]
impl<'a> CodeView<'a> {
    pub fn block_bytes(&self) -> &'a [u8] {
        self.block.bytes()
    }
}

/// One width-independent lookup table for a rotated and quantised query.
#[derive(Debug)]
pub struct RabitqQuery {
    rotated: Box<[f32; VECTOR_DIM]>,
    lut: Box<[[u8; LUT_ENTRIES]]>,
    low: f64,
    delta: f64,
    sum_quantised: f64,
    seed: u64,
}

impl RabitqQuery {
    pub fn new(query: &[f32; VECTOR_DIM], rotation: &Rotation) -> Result<Self, RabitqError> {
        let rotated = Box::new(rotate_finite(rotation, query)?);
        let (low, high) = rotated
            .iter()
            .copied()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), x| {
                (low.min(x), high.max(x))
            });
        let low = f64::from(low);
        let max_level = f64::from((1_u8 << QUERY_BITS) - 1);
        let delta = (f64::from(high) - low) / max_level;
        let mut lut = vec![[0_u8; LUT_ENTRIES]; GROUPS].into_boxed_slice();
        let mut sum_lanes = 0_u32;
        if delta != 0.0 {
            let (groups, _) = rotated.as_chunks::<GROUP_LANES>();
            for (table, group) in lut.iter_mut().zip(groups) {
                let lanes: [u8; GROUP_LANES] = std::array::from_fn(|i| {
                    ((f64::from(group[i]) - low) / delta)
                        .round()
                        .clamp(0.0, max_level) as u8
                });
                for pattern in 1..LUT_ENTRIES {
                    let lane = pattern.trailing_zeros() as usize;
                    table[pattern] = table[pattern & (pattern - 1)] + lanes[lane];
                }
                sum_lanes += u32::from(table[LUT_ENTRIES - 1]);
            }
        }
        Ok(Self {
            rotated,
            lut,
            low,
            delta,
            sum_quantised: VECTOR_DIM as f64 * low + delta * f64::from(sum_lanes),
            seed: rotation.seed(),
        })
    }
}

/// One list's residual length and quantisation width for a shared query.
#[derive(Debug)]
pub struct ListQuery<'q> {
    query: &'q RabitqQuery,
    residual_length: f32,
    quantisation_width: f64,
}

impl<'q> ListQuery<'q> {
    /// Bind a query to a centroid in O(D) without rebuilding its lookup table.
    pub fn new(query: &'q RabitqQuery, centroid: &RotatedCentroid) -> Result<Self, RabitqError> {
        centroid.check_seed(query.seed)?;
        let residual_length = residual_norm(&query.rotated, centroid.rotated()) as f32;
        if !residual_length.is_finite() {
            return Err(RabitqError::ResidualLength);
        }
        let quantisation_width = if residual_length == 0.0 {
            0.0
        } else {
            f64::from(BOUND_EPSILON0) * query.delta / (12.0_f64.sqrt() * f64::from(residual_length))
        };
        Ok(Self {
            query,
            residual_length,
            quantisation_width,
        })
    }

    pub fn residual_length(&self) -> f32 {
        self.residual_length
    }

    /// Score one code from this list by its plane nibbles, in squared distance.
    ///
    /// Nearest-level rounding leaves each lane an error in [−delta/2, delta/2],
    /// with standard deviation delta/√12 under the uniform rounding-error
    /// model. The weighted sum has standard deviation ‖ȳ‖·delta/√12 under
    /// independent lane errors. Multiplying by ε₀ uses the code interval's
    /// confidence scale (RaBitQ §3.3, <https://arxiv.org/abs/2405.12497>).
    /// Dividing by ‖ȳ‖·r_q·alignment gives the inner-product half-width
    /// ε₀·delta/(√12·r_q·alignment), added to the code's half-width.
    pub fn score(&self, code: &CodeView<'_>) -> DistanceBounds {
        self.finisher(code.block.bits).score(
            code.factors,
            (0..code.block.bits.get()).map(|plane| {
                let mut sum = 0_u32;
                let mut popcount = 0_u32;
                for (group, lut) in self.query.lut.iter().enumerate() {
                    let nibble = code.block.nibble(code.slot, usize::from(plane), group);
                    sum += u32::from(lut[usize::from(nibble)]);
                    popcount += nibble.count_ones();
                }
                (sum, popcount)
            }),
        )
    }

    fn finisher(&self, bits: CodeBits) -> ScoreFinisher {
        let r_q = f64::from(self.residual_length);
        ScoreFinisher {
            r_q,
            r_q_squared: r_q * r_q,
            delta: self.query.delta,
            low: self.query.low,
            grid_offset: f64::from(bits.offset()) * self.query.sum_quantised,
            quantisation_width: self.quantisation_width,
        }
    }
}

/// Query and list constants shared by the codes scored at one width.
struct ScoreFinisher {
    r_q: f64,
    r_q_squared: f64,
    delta: f64,
    low: f64,
    grid_offset: f64,
    quantisation_width: f64,
}

impl ScoreFinisher {
    fn score(
        &self,
        factors: CodeFactors,
        plane_totals: impl Iterator<Item = (u32, u32)>,
    ) -> DistanceBounds {
        let r_o = f64::from(factors.residual_length);
        let r_q = self.r_q;
        let base = r_o * r_o + self.r_q_squared;
        if r_o == 0.0 || r_q == 0.0 {
            let exact = base as f32;
            return DistanceBounds {
                estimate: exact,
                lower: exact,
                upper: exact,
            };
        }

        let mut level_dot = 0.0;
        for (plane, (sum, popcount)) in plane_totals.enumerate() {
            level_dot += f64::from(1_u16 << plane)
                * (self.delta * f64::from(sum) + self.low * f64::from(popcount));
        }
        let grid_dot = level_dot - self.grid_offset;
        let alignment = f64::from(factors.alignment);
        let estimate_ip = ((grid_dot - f64::from(factors.xbar_rc))
            / (f64::from(factors.code_norm) * r_q * alignment))
            .clamp(-1.0, 1.0);
        let width = factors.bound_width() + self.quantisation_width / alignment;
        let scale = 2.0 * r_o * r_q;
        let distance = |ip: f64| (base - scale * ip).max(0.0) as f32;
        DistanceBounds {
            estimate: distance(estimate_ip),
            lower: distance((estimate_ip + width).min(1.0)),
            upper: distance((estimate_ip - width).max(-1.0)),
        }
    }
}

/// An estimated squared distance with a per-code confidence interval. At
/// ε₀ = 1.9 the two-sided normal tail is about 5.7%, or one code in seventeen.
/// The outside rate measured on generated and real embedding vectors was
/// 3.8–5.7%. Rerank completeness is a rate property.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceBounds {
    pub estimate: f32,
    pub lower: f32,
    pub upper: f32,
}

#[derive(Clone, Copy)]
struct UpperBound(f32);

impl PartialEq for UpperBound {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for UpperBound {}

impl PartialOrd for UpperBound {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for UpperBound {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Streams candidates for a top-k query. The k-th smallest upper bound can
/// only decrease, so a discarded lower bound cannot qualify at the end.
///
/// The heap holds at most k upper bounds and costs O(log k) per update.
/// The candidate buffer is pruned once its length exceeds twice the previous
/// prune's survivor count and reaches at least 2k entries. At least half of
/// the entries scanned were appended since the last prune, so pruning costs
/// amortised O(1) per push. The doubling rule bounds candidate capacity by
/// O(k + the largest survivor count across prunes). Pruning retains that
/// capacity for reuse.
pub struct RerankSet<K> {
    k: NonZeroUsize,
    uppers: BinaryHeap<UpperBound>,
    candidates: Vec<(K, DistanceBounds)>,
    last_survivors: usize,
}

impl<K> RerankSet<K> {
    pub fn new(k: NonZeroUsize) -> Self {
        Self {
            k,
            uppers: BinaryHeap::new(),
            candidates: Vec::new(),
            last_survivors: 0,
        }
    }

    pub fn push(&mut self, bounds: DistanceBounds, key: K) {
        let upper = UpperBound(bounds.upper);
        let k = self.k.get();
        if self.uppers.len() < k {
            self.uppers.push(upper);
        } else {
            let mut largest = self
                .uppers
                .peek_mut()
                .expect("a full heap holds k upper bounds");
            if upper < *largest {
                *largest = upper;
            }
        }
        let threshold = self.kth_upper();
        if bounds.lower <= threshold {
            self.candidates.push((key, bounds));
        }
        let count = self.candidates.len();
        if count >= k.saturating_mul(2) && count > self.last_survivors.saturating_mul(2) {
            self.prune(threshold);
        }
    }

    pub fn kth_upper(&self) -> f32 {
        if self.uppers.len() < self.k.get() {
            f32::INFINITY
        } else {
            self.uppers
                .peek()
                .expect("a full heap holds k upper bounds")
                .0
        }
    }

    /// The final candidates ordered by `f32::total_cmp` on their lower bounds,
    /// with ties in push order.
    pub fn finish(mut self) -> Vec<(K, DistanceBounds)> {
        self.prune(self.kth_upper());
        self.candidates
            .sort_by(|(_, a), (_, b)| a.lower.total_cmp(&b.lower));
        self.candidates
    }

    fn prune(&mut self, threshold: f32) {
        self.candidates.retain(|(_, b)| b.lower <= threshold);
        self.last_survivors = self.candidates.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ivf::chunk::{self, ChunkRow, DecodedChunk};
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

    fn read_level(planes: &[u8], bits: CodeBits, lane: usize) -> u16 {
        (0..usize::from(bits.get()))
            .map(|plane| {
                let byte = planes[plane * PLANE_BYTES + lane / 8];
                u16::from((byte >> (lane % 8)) & 1) << plane
            })
            .sum()
    }

    fn unquantised_estimate(
        query: &[f32; VECTOR_DIM],
        centroid: &[f32; VECTOR_DIM],
        rotation: &Rotation,
        code: &RabitqCode,
    ) -> f32 {
        let mut residual: [f32; VECTOR_DIM] = std::array::from_fn(|i| query[i] - centroid[i]);
        let norm = residual
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        let r_o = code.residual_length();
        let r_q = norm as f32;
        let base = r_o * r_o + r_q * r_q;
        if r_o == 0.0 || r_q == 0.0 {
            return base;
        }
        for lane in &mut residual {
            *lane = (f64::from(*lane) / norm) as f32;
        }
        rotation.apply(&mut residual);
        let mut dot = 0.0_f32;
        let mut squared = 0.0_f32;
        for (i, &q) in residual.iter().enumerate() {
            let grid = f32::from(read_level(code.planes(), code.bits(), i)) - code.bits().offset();
            dot += grid * q;
            squared += grid * grid;
        }
        let ip = (dot / squared.sqrt() / code.alignment()).clamp(-1.0, 1.0);
        (base - 2.0 * r_o * r_q * ip).max(0.0)
    }

    fn chunk_rows(
        encoder: &RabitqEncoder,
        centroid: &RotatedCentroid,
        vectors: &[[f32; VECTOR_DIM]],
    ) -> Vec<ChunkRow> {
        vectors
            .iter()
            .enumerate()
            .map(|(i, vector)| ChunkRow {
                key: (i as u128).to_le_bytes(),
                code: encoder.encode(vector, centroid).unwrap(),
            })
            .collect()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(6))]

        #[test]
        fn the_estimate_falls_outside_its_bound_no_more_often_than_its_interval_allows(
            seed in any::<u64>(),
            bits in 1_u8..=4,
        ) {
            let mut stream = SeededStream::new("rabitq bound test", seed);
            let rows = clustered(&mut stream, 192);
            let queries = clustered(&mut stream, 32);
            let encoder = encoder(seed, bits);
            let centroid = RotatedCentroid::new(encoder.rotation(), &mean(&rows)).unwrap();
            let chunk_rows = chunk_rows(&encoder, &centroid, &rows);
            let chunk = DecodedChunk::from_plaintext(
                chunk::encode(encoder.bits(), &chunk_rows).unwrap()
            ).unwrap();
            let mut outside = 0_usize;
            let mut trials = 0_usize;
            for query in &queries {
                let lut = RabitqQuery::new(query, encoder.rotation()).unwrap();
                let list = ListQuery::new(&lut, &centroid).unwrap();
                for (row, (_, code)) in rows.iter().zip(chunk.codes()) {
                    let bounds = list.score(&code);
                    let truth = exact(row, query);
                    prop_assert!(bounds.lower <= bounds.estimate && bounds.estimate <= bounds.upper);
                    trials += 1;
                    if truth < f64::from(bounds.lower) || truth > f64::from(bounds.upper) {
                        outside += 1;
                    }
                }
            }
            prop_assert_eq!(trials, rows.len() * queries.len());
            let rate = outside as f64 / trials as f64;
            prop_assert!(
                rate <= two_sided_tail() + hoeffding(trials),
                "{outside} of {trials} pairs outside the bound"
            );
        }

        #[test]
        fn a_list_query_scores_like_a_query_built_against_the_centroid(
            seed in any::<u64>(),
            bits in 1_u8..=CodeBits::MAX,
        ) {
            let mut stream = SeededStream::new("rabitq query rounding test", seed);
            let rows = clustered(&mut stream, 24);
            let queries = clustered(&mut stream, 8);
            let center = mean(&rows);
            let encoder = encoder(seed, bits);
            let rotation = encoder.rotation();
            let centroid = RotatedCentroid::new(rotation, &center).unwrap();
            let chunk_rows = chunk_rows(&encoder, &centroid, &rows);
            let chunk = DecodedChunk::from_plaintext(
                chunk::encode(encoder.bits(), &chunk_rows).unwrap()
            ).unwrap();
            let offset = encoder.bits().offset();
            for query in &queries {
                let lut = RabitqQuery::new(query, rotation).unwrap();
                let list = ListQuery::new(&lut, &centroid).unwrap();
                for (i, row) in chunk_rows.iter().enumerate() {
                    let code = &row.code;
                    let r_o = f64::from(code.residual_length());
                    let r_q = f64::from(list.residual_length());
                    let l1 = (0..VECTOR_DIM).map(|lane| {
                        f64::from((f32::from(read_level(code.planes(), code.bits(), lane)) - offset).abs())
                    }).sum::<f64>();
                    let rounding = r_o * l1 * lut.delta
                        / (f64::from(code.code_norm()) * f64::from(code.alignment()));
                    // Allow for floating-point rotation and reduction error in the scalar oracle.
                    let allowance = 1e-4 * (r_o * r_o + r_q * r_q);
                    let estimate = list.score(&chunk.code(i)).estimate;
                    let oracle = unquantised_estimate(query, &center, rotation, code);
                    prop_assert!(
                        f64::from((estimate - oracle).abs()) <= rounding + allowance,
                        "row {i}: estimate {estimate}, oracle {oracle}, maximum error {}",
                        rounding + allowance,
                    );
                }
            }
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
            let rotation = Rotation::from_seed(seed);
            let centroid = RotatedCentroid::new(&rotation, &[0.0; VECTOR_DIM]).unwrap();
            let mut previous = 0.0_f32;
            for bits in 1..=CodeBits::MAX {
                let alignment = encoder(seed, bits).encode(&vector, &centroid).unwrap().alignment();
                prop_assert!(alignment >= previous - 1e-6, "{bits} bits: {alignment} < {previous}");
                previous = alignment;
            }
        }
    }

    proptest! {
        #[test]
        fn the_streaming_rerank_set_equals_the_batch_rule(
            intervals in proptest::collection::vec((0_u16..500, 0_u16..500), 0..300),
            k in 1_usize..20,
        ) {
            let bounds: Vec<_> = intervals.into_iter().map(|(lower, width)| DistanceBounds {
                estimate: f32::from(lower),
                lower: f32::from(lower),
                upper: f32::from(lower + width),
            }).collect();
            let mut set = RerankSet::new(NonZeroUsize::new(k).unwrap());
            for (key, &bounds) in bounds.iter().enumerate() {
                set.push(bounds, key);
            }
            let mut uppers: Vec<_> = bounds.iter().map(|bounds| bounds.upper).collect();
            uppers.sort_by(f32::total_cmp);
            let threshold = uppers.get(k - 1).copied().unwrap_or(f32::INFINITY);
            prop_assert_eq!(set.kth_upper(), threshold);
            let mut expected: Vec<_> = bounds.into_iter().enumerate().filter(|(_, bounds)| {
                bounds.lower <= threshold
            }).collect();
            expected.sort_by(|(_, a), (_, b)| a.lower.total_cmp(&b.lower));
            let actual = set.finish();
            prop_assert!(actual.windows(2).all(|w| w[0].1.lower <= w[1].1.lower));
            prop_assert_eq!(actual, expected);
        }
    }

    #[test]
    fn levels_round_trip_through_packing_at_every_width() {
        for bits in 1..=CodeBits::MAX {
            let width = CodeBits::new(bits).unwrap();
            let mut planes = vec![0_u8; width.code_bytes()];
            let level = |lane: usize| (lane * 7 + 3) as u16 % (1 << bits);
            for lane in 0..VECTOR_DIM {
                write_level(&mut planes, width, lane, level(lane));
            }
            for lane in 0..VECTOR_DIM {
                assert_eq!(
                    read_level(&planes, width, lane),
                    level(lane),
                    "{bits} bits, lane {lane}"
                );
            }
            let (packed_planes, _) = planes.as_chunks::<PLANE_BYTES>();
            for (plane, bytes) in packed_planes.iter().enumerate() {
                for (byte, &value) in bytes.iter().enumerate() {
                    let expected = (0..8)
                        .map(|bit| (((level(byte * 8 + bit) >> plane) & 1) as u8) << bit)
                        .sum::<u8>();
                    assert_eq!(value, expected, "{bits} bits, plane {plane}, byte {byte}");
                }
            }
        }
    }

    #[test]
    fn a_vector_at_its_centroid_or_query_estimates_exactly() {
        let mut stream = SeededStream::new("rabitq centroid test", 7);
        let (center, other) = (gaussian(&mut stream, 1.0), gaussian(&mut stream, 1.0));
        let encoder = encoder(7, 1);
        let rotation = encoder.rotation();
        let centroid = RotatedCentroid::new(rotation, &center).unwrap();
        let truth = exact(&other, &center) as f32;
        let rows = chunk_rows(&encoder, &centroid, &[center, other]);
        let chunk =
            DecodedChunk::from_plaintext(chunk::encode(encoder.bits(), &rows).unwrap()).unwrap();
        let at_center = &rows[0].code;
        assert!(at_center.planes().iter().all(|&byte| byte == 0));
        assert_eq!(at_center.residual_length(), 0.0);
        assert_eq!(at_center.alignment(), 1.0);
        assert_eq!(at_center.code_norm(), (VECTOR_DIM as f32).sqrt() / 2.0);
        let zero_level_projection = -0.5
            * centroid
                .rotated()
                .iter()
                .map(|&x| f64::from(x))
                .sum::<f64>();
        assert_eq!(at_center.xbar_rc(), zero_level_projection as f32);
        for (row, query) in [other, center].iter().enumerate() {
            let lut = RabitqQuery::new(query, rotation).unwrap();
            let bounds = ListQuery::new(&lut, &centroid)
                .unwrap()
                .score(&chunk.code(row));
            assert!((bounds.estimate - truth).abs() <= truth * 1e-5);
            assert_eq!(bounds.estimate, bounds.lower);
            assert_eq!(bounds.estimate, bounds.upper);
        }
    }

    #[test]
    fn a_constant_rotated_query_has_zero_quantisation_error() {
        let rotation = Rotation::from_seed(7);
        // Invert the rotation to prepare a query with a constant, nonzero Rq.
        let mut query = [1.0; VECTOR_DIM];
        for round in rotation.signs.iter().rev() {
            walsh_hadamard(&mut query);
            for (lane, sign) in query.iter_mut().zip(round) {
                *lane *= sign;
            }
        }
        let lut = RabitqQuery::new(&query, &rotation).unwrap();
        assert_eq!(lut.low, 1.0);
        assert_eq!(lut.delta, 0.0);
        assert_eq!(lut.sum_quantised, VECTOR_DIM as f64);
        assert!(lut.lut.iter().flatten().all(|&entry| entry == 0));
        let centroid = RotatedCentroid::new(&rotation, &[0.0; VECTOR_DIM]).unwrap();
        let list = ListQuery::new(&lut, &centroid).unwrap();
        assert_eq!(list.quantisation_width, 0.0);
    }

    #[test]
    fn coding_refuses_what_no_code_can_hold() {
        assert_eq!(
            CodeBits::new(0),
            Err(RabitqError::BitsOutOfRange { bits: 0 })
        );
        assert!(CodeBits::new(CodeBits::MAX + 1).is_err());
        let encoder = encoder(1, 1);
        let zero = [0.0; VECTOR_DIM];
        let rotation = encoder.rotation();
        let centroid = RotatedCentroid::new(rotation, &zero).unwrap();
        let mut vector = zero;
        vector[5] = f32::NAN;
        let error = RabitqError::NonFiniteLane { lane: 5 };
        assert_eq!(encoder.encode(&vector, &centroid), Err(error));
        assert_eq!(RotatedCentroid::new(rotation, &vector).unwrap_err(), error);
        assert_eq!(RabitqQuery::new(&vector, rotation).unwrap_err(), error);

        let other_centroid = RotatedCentroid::new(&Rotation::from_seed(2), &zero).unwrap();
        let mismatch = RabitqError::RotationMismatch { code: 2, query: 1 };
        let query = RabitqQuery::new(&zero, rotation).unwrap();
        assert_eq!(encoder.encode(&zero, &other_centroid), Err(mismatch));
        assert_eq!(
            ListQuery::new(&query, &other_centroid).unwrap_err(),
            mismatch
        );

        let width = encoder.bits();
        let norm = width.implicit_code_norm().unwrap();
        assert_eq!(
            RabitqCode::from_parts(width, vec![0; 3].into(), 1.0, 0.5, 0.0, norm),
            Err(RabitqError::PackedLength {
                bits: 1,
                expected: width.code_bytes(),
                actual: 3
            })
        );
        let code = |residual, alignment, xbar_rc, code_norm| {
            RabitqCode::from_parts(
                width,
                vec![0; width.code_bytes()].into(),
                residual,
                alignment,
                xbar_rc,
                code_norm,
            )
        };
        for invalid in [-1.0, f32::INFINITY, f32::NAN] {
            assert_eq!(
                code(invalid, 0.5, 0.0, norm),
                Err(RabitqError::ResidualLength)
            );
        }
        for invalid in [0.0, 2.0, f32::NAN] {
            assert_eq!(code(1.0, invalid, 0.0, norm), Err(RabitqError::Alignment));
        }
        for invalid in [f32::INFINITY, f32::NAN] {
            assert_eq!(code(1.0, 0.5, invalid, norm), Err(RabitqError::Factor));
        }
        for invalid in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            assert_eq!(code(1.0, 0.5, 0.0, invalid), Err(RabitqError::Factor));
        }
    }

    #[test]
    fn blocks_store_plane_groups_with_zero_padding_and_refuse_invalid_views() {
        let bits = CodeBits::new(2).unwrap();
        let code = |planes| RabitqCode::from_parts(bits, planes, 1.0, 1.0, 0.0, 1.0).unwrap();
        let low = code(vec![0b1010_0101; bits.code_bytes()].into());
        let high = code(vec![0b0011_1100; bits.code_bytes()].into());
        let mut codes = vec![&low; GROUP_BYTES];
        codes.push(&high);
        let mut out = vec![0xff];
        write_block(bits, &codes, &mut out).unwrap();
        assert_eq!(out[0], 0xff);
        let bytes = &out[1..];
        let block = CodeBlock::new(bits, bytes, codes.len()).unwrap();
        let (groups, _) = block.bytes().as_chunks::<GROUP_BYTES>();
        for (i, group) in groups.iter().enumerate() {
            let (pair, rest) = if i.is_multiple_of(2) {
                (0xc5, 0x05)
            } else {
                (0x3a, 0x0a)
            };
            assert_eq!(group[0], pair);
            assert!(group[1..].iter().all(|&byte| byte == rest));
        }

        assert_eq!(
            block.code(codes.len(), low.factors).unwrap_err(),
            RabitqError::BlockSlot {
                slot: codes.len(),
                live: codes.len(),
            }
        );
        assert!(matches!(
            CodeBlock::new(bits, &bytes[1..], 1),
            Err(RabitqError::BlockLength { .. })
        ));
        for live in [0, BLOCK_CODES + 1] {
            assert_eq!(
                CodeBlock::new(bits, bytes, live).unwrap_err(),
                RabitqError::BlockCount { live }
            );
            assert_eq!(
                write_block(bits, &vec![&low; live], &mut Vec::new()),
                Err(RabitqError::BlockCount { live })
            );
        }
        let len = out.len();
        assert_eq!(
            write_block(CodeBits::new(1).unwrap(), &codes, &mut out),
            Err(RabitqError::BitsMismatch { code: 2, block: 1 })
        );
        assert_eq!(out.len(), len);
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
        let run = |count, k| {
            let mut set = RerankSet::new(NonZeroUsize::new(k).unwrap());
            for (key, &bounds) in bounds[..count].iter().enumerate() {
                if key < k {
                    assert_eq!(set.kth_upper(), f32::INFINITY);
                }
                set.push(bounds, key);
            }
            set.finish()
                .into_iter()
                .map(|(key, _)| key)
                .collect::<Vec<_>>()
        };
        assert_eq!(run(5, 1), vec![0, 1]);
        assert_eq!(run(5, 2), vec![0, 1, 2, 4]);
        assert_eq!(run(1, 3), vec![0]);
    }

    #[test]
    fn rerank_orders_signed_zero_stably_and_discards_nan_lower_bounds() {
        let mut set = RerankSet::new(NonZeroUsize::MIN);
        for (key, lower) in [0.0, f32::NAN, -0.0, 0.0, -0.0].into_iter().enumerate() {
            set.push(
                DistanceBounds {
                    estimate: 0.0,
                    lower,
                    upper: 1.0,
                },
                key,
            );
        }
        assert!(set
            .finish()
            .into_iter()
            .map(|(key, _)| key)
            .eq([2, 4, 0, 3]));
    }

    #[test]
    fn rerank_prunes_after_the_candidate_buffer_doubles() {
        let mut set = RerankSet::new(NonZeroUsize::new(2).unwrap());
        let far = DistanceBounds {
            estimate: 10.0,
            lower: 10.0,
            upper: 10.0,
        };
        let near = DistanceBounds {
            estimate: 1.0,
            lower: 0.0,
            upper: 1.0,
        };
        for i in 0..4 {
            set.push(far, i);
        }
        assert_eq!(set.last_survivors, 4);
        for i in 4..8 {
            set.push(near, i);
        }
        assert_eq!(set.kth_upper(), 1.0);
        assert_eq!(set.candidates.len(), 8);
        set.candidates.reserve(1);
        let capacity = set.candidates.capacity();
        set.push(near, 8);
        assert_eq!(set.last_survivors, 5);
        assert_eq!(set.candidates.len(), 5);
        assert_eq!(set.candidates.capacity(), capacity);
        assert!(set.finish().into_iter().map(|(key, _)| key).eq(4..9));
    }
}
