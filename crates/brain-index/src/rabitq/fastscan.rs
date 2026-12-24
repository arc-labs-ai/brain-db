//! Integer lookup totals for the transposed bit-planes of a code block.

use crate::ivf::chunk::BlockFactors;

use super::{
    CodeBits, CodeBlock, CodeFactors, DistanceBounds, ListQuery, RabitqError, BLOCK_CODES, GROUPS,
    GROUP_BYTES, GROUP_LANES, LUT_ENTRIES, QUERY_BITS, VECTOR_DIM,
};

type Plane = [[u8; GROUP_BYTES]; GROUPS];
type QueryLut = [[u8; LUT_ENTRIES]; GROUPS];

/// Each query lane is quantised to the unsigned QUERY_BITS range.
const MAX_LUT_ENTRY: usize = GROUP_LANES * ((1 << QUERY_BITS) - 1);
const _: () = {
    assert!(VECTOR_DIM.is_multiple_of(GROUP_LANES));
    assert!(MAX_LUT_ENTRY <= u8::MAX as usize);
    assert!(GROUPS * MAX_LUT_ENTRY <= u16::MAX as usize);
    assert!(VECTOR_DIM <= u16::MAX as usize);
};

/// Maximum groups per byte accumulator before widening their totals.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
const SUM_GROUPS: usize = u8::MAX as usize / MAX_LUT_ENTRY;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
const POPCOUNT_GROUPS: usize = u8::MAX as usize / GROUP_LANES;

/// A group lookup index selects a subset of its lanes.
const NIBBLE_MASK: u8 = (LUT_ENTRIES - 1) as u8;
/// Each lookup index contributes one to the popcount for every lane it selects.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
const NIBBLE_POPCOUNT: [u8; LUT_ENTRIES] = {
    let mut counts = [0; LUT_ENTRIES];
    let mut index = 0;
    while index < LUT_ENTRIES {
        counts[index] = index.count_ones() as u8;
        index += 1;
    }
    counts
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PlaneTotals {
    sums: [u16; BLOCK_CODES],
    popcounts: [u16; BLOCK_CODES],
}

impl PlaneTotals {
    fn at(&self, slot: usize) -> (u32, u32) {
        (u32::from(self.sums[slot]), u32::from(self.popcounts[slot]))
    }
}

impl ListQuery<'_> {
    /// Score the live codes in block order, leaving output padding untouched.
    /// Each live slot needs its corresponding code factors.
    pub fn score_block(
        &self,
        block: CodeBlock<'_>,
        factors: &[CodeFactors],
        out: &mut [DistanceBounds; BLOCK_CODES],
    ) -> Result<(), RabitqError> {
        self.score_block_iter(block, factors.iter().copied(), out)
    }

    /// Score a block using the corresponding validated factor columns from its chunk.
    pub fn score_block_from_columns(
        &self,
        block: CodeBlock<'_>,
        factors: &BlockFactors<'_>,
        out: &mut [DistanceBounds; BLOCK_CODES],
    ) -> Result<(), RabitqError> {
        if factors.bits() != block.bits() {
            return Err(RabitqError::BitsMismatch {
                code: factors.bits().get(),
                block: block.bits().get(),
            });
        }
        self.score_block_iter(
            block,
            factors.values().map(
                |[residual_length, alignment, xbar_rc, code_norm]| CodeFactors {
                    residual_length,
                    alignment,
                    xbar_rc,
                    code_norm,
                },
            ),
            out,
        )
    }

    fn score_block_iter(
        &self,
        block: CodeBlock<'_>,
        factors: impl ExactSizeIterator<Item = CodeFactors>,
        out: &mut [DistanceBounds; BLOCK_CODES],
    ) -> Result<(), RabitqError> {
        let live = block.live();
        if factors.len() != live {
            return Err(RabitqError::BlockFactors {
                live,
                factors: factors.len(),
            });
        }

        let lut = self
            .query
            .lut
            .as_ref()
            .try_into()
            .expect("one LUT per group");
        let (groups, _) = block.bytes().as_chunks::<GROUP_BYTES>();
        let (planes, _) = groups.as_chunks::<GROUPS>();
        let finish = self.finisher(block.bits());
        let rows = factors.zip(out.iter_mut()).enumerate();
        match planes {
            [plane] => {
                let total = if self.residual_length != 0.0 {
                    scan(plane, lut)
                } else {
                    PlaneTotals::default()
                };
                for (slot, (factor, distance)) in rows {
                    *distance = finish.score(factor, std::iter::once(total.at(slot)));
                }
            }
            planes => {
                let mut totals = [PlaneTotals::default(); CodeBits::MAX as usize];
                let totals = &mut totals[..planes.len()];
                if self.residual_length != 0.0 {
                    for (total, plane) in totals.iter_mut().zip(planes) {
                        *total = scan(plane, lut);
                    }
                }
                for (slot, (factor, distance)) in rows {
                    *distance = finish.score(factor, totals.iter().map(|plane| plane.at(slot)));
                }
            }
        }
        Ok(())
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
fn portable(plane: &Plane, lut: &QueryLut) -> PlaneTotals {
    let mut totals = PlaneTotals::default();
    for (group, table) in plane.iter().zip(lut) {
        for (slot, &byte) in group.iter().enumerate() {
            let low = usize::from(byte & NIBBLE_MASK);
            let high = usize::from(byte >> GROUP_LANES);
            totals.sums[slot] += u16::from(table[low]);
            totals.sums[slot + GROUP_BYTES] += u16::from(table[high]);
            totals.popcounts[slot] += u16::from(NIBBLE_POPCOUNT[low]);
            totals.popcounts[slot + GROUP_BYTES] += u16::from(NIBBLE_POPCOUNT[high]);
        }
    }
    totals
}

#[cfg(target_arch = "x86_64")]
use avx2::scan;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use neon::scan;
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
)))]
use portable as scan;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(unsafe_code)]
mod neon {
    use std::arch::aarch64::*;

    use super::{
        Plane, PlaneTotals, QueryLut, BLOCK_CODES, GROUP_BYTES, GROUP_LANES, NIBBLE_MASK,
        POPCOUNT_GROUPS, SUM_GROUPS,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    fn load(bytes: &[u8; 16]) -> uint8x16_t {
        // SAFETY: NEON is enabled for this target and the array contains 16 readable bytes.
        unsafe { vld1q_u8(bytes.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn accumulate(lanes: &mut [uint16x8_t; 4], low: uint8x16_t, high: uint8x16_t) {
        lanes[0] = vaddw_u8(lanes[0], vget_low_u8(low));
        lanes[1] = vaddw_high_u8(lanes[1], low);
        lanes[2] = vaddw_u8(lanes[2], vget_low_u8(high));
        lanes[3] = vaddw_high_u8(lanes[3], high);
    }

    #[target_feature(enable = "neon")]
    fn store(lanes: [uint16x8_t; 4], output: &mut [u16; BLOCK_CODES]) {
        let (groups, _) = output.as_chunks_mut::<{ GROUP_BYTES / 2 }>();
        for (group, lanes) in groups.iter_mut().zip(lanes) {
            // SAFETY: NEON is enabled and each output group holds eight writable u16 lanes.
            unsafe { vst1q_u16(group.as_mut_ptr(), lanes) };
        }
    }

    pub fn scan(plane: &Plane, lut: &QueryLut) -> PlaneTotals {
        // SAFETY: This module is compiled only when the target has NEON enabled.
        unsafe { scan_neon(plane, lut) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn sum_batch(
        groups: &[[u8; GROUP_BYTES]],
        tables: &[[u8; GROUP_BYTES]],
        mask: uint8x16_t,
        popcounts: &mut [uint8x16_t; 2],
    ) -> [uint8x16_t; 2] {
        let mut sums = [vdupq_n_u8(0); 2];
        for (group, table) in groups.iter().zip(tables) {
            let packed = load(group);
            let table = load(table);
            let low = vandq_u8(packed, mask);
            let high = vshrq_n_u8::<{ GROUP_LANES as i32 }>(packed);
            sums[0] = vaddq_u8(sums[0], vqtbl1q_u8(table, low));
            sums[1] = vaddq_u8(sums[1], vqtbl1q_u8(table, high));
            popcounts[0] = vaddq_u8(popcounts[0], vcntq_u8(low));
            popcounts[1] = vaddq_u8(popcounts[1], vcntq_u8(high));
        }
        sums
    }

    #[target_feature(enable = "neon")]
    fn scan_neon(plane: &Plane, lut: &QueryLut) -> PlaneTotals {
        let mask = vdupq_n_u8(NIBBLE_MASK);
        let mut sums = [vdupq_n_u16(0); 4];
        let mut popcounts = [vdupq_n_u16(0); 4];
        for (groups, tables) in plane
            .chunks(POPCOUNT_GROUPS)
            .zip(lut.chunks(POPCOUNT_GROUPS))
        {
            let mut popcount_bytes = [vdupq_n_u8(0); 2];
            let (group_batches, group_tail) = groups.as_chunks::<SUM_GROUPS>();
            let (table_batches, table_tail) = tables.as_chunks::<SUM_GROUPS>();
            for (groups, tables) in group_batches.iter().zip(table_batches) {
                let [low, high] = sum_batch(groups, tables, mask, &mut popcount_bytes);
                accumulate(&mut sums, low, high);
            }
            let [low, high] = sum_batch(group_tail, table_tail, mask, &mut popcount_bytes);
            accumulate(&mut sums, low, high);
            accumulate(&mut popcounts, popcount_bytes[0], popcount_bytes[1]);
        }
        let mut totals = PlaneTotals::default();
        store(sums, &mut totals.sums);
        store(popcounts, &mut totals.popcounts);
        totals
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2 {
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    use super::{
        portable, Plane, PlaneTotals, QueryLut, BLOCK_CODES, GROUP_BYTES, GROUP_LANES, NIBBLE_MASK,
        NIBBLE_POPCOUNT, POPCOUNT_GROUPS, SUM_GROUPS,
    };

    type Kernel = unsafe fn(&Plane, &QueryLut) -> PlaneTotals;

    pub fn scan(plane: &Plane, lut: &QueryLut) -> PlaneTotals {
        static KERNEL: OnceLock<Kernel> = OnceLock::new();
        let kernel = KERNEL.get_or_init(|| {
            if is_x86_feature_detected!("avx2") {
                scan_avx2
            } else {
                portable
            }
        });
        // SAFETY: The selected kernel is portable or AVX2 was detected on this CPU.
        unsafe { kernel(plane, lut) }
    }

    #[target_feature(enable = "avx2")]
    fn load(bytes: &[u8; 16]) -> __m128i {
        // SAFETY: The array contains 16 readable bytes and the load is unaligned.
        unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn store(first: __m256i, second: __m256i, output: &mut [u16; BLOCK_CODES]) {
        // Unpacking splits each shuffle lane. Pair its two halves before storing code order.
        let low = _mm256_permute2x128_si256::<0x20>(first, second);
        let high = _mm256_permute2x128_si256::<0x31>(first, second);
        let (groups, _) = output.as_chunks_mut::<GROUP_BYTES>();
        for (group, lanes) in groups.iter_mut().zip([low, high]) {
            // SAFETY: Each group holds 16 writable u16 lanes and the store is unaligned.
            unsafe { _mm256_storeu_si256(group.as_mut_ptr().cast(), lanes) };
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sum_batch(
        groups: &[[u8; GROUP_BYTES]],
        tables: &[[u8; GROUP_BYTES]],
        mask: __m128i,
        counts: __m256i,
        popcounts: &mut __m256i,
    ) -> __m256i {
        let mut sums = _mm256_setzero_si256();
        for (group, table) in groups.iter().zip(tables) {
            let packed = load(group);
            let table = _mm256_broadcastsi128_si256(load(table));
            let low = _mm_and_si128(packed, mask);
            let high = _mm_and_si128(_mm_srli_epi16::<{ GROUP_LANES as i32 }>(packed), mask);
            let indices = _mm256_set_m128i(high, low);
            sums = _mm256_add_epi8(sums, _mm256_shuffle_epi8(table, indices));
            *popcounts = _mm256_add_epi8(*popcounts, _mm256_shuffle_epi8(counts, indices));
        }
        sums
    }

    #[target_feature(enable = "avx2")]
    fn scan_avx2(plane: &Plane, lut: &QueryLut) -> PlaneTotals {
        let mask = _mm_set1_epi8(NIBBLE_MASK as i8);
        let counts = _mm256_broadcastsi128_si256(load(&NIBBLE_POPCOUNT));
        let zero = _mm256_setzero_si256();
        let mut sum_first = zero;
        let mut sum_second = zero;
        let mut pop_first = zero;
        let mut pop_second = zero;
        for (groups, tables) in plane
            .chunks(POPCOUNT_GROUPS)
            .zip(lut.chunks(POPCOUNT_GROUPS))
        {
            let mut popcount_bytes = zero;
            let (group_batches, group_tail) = groups.as_chunks::<SUM_GROUPS>();
            let (table_batches, table_tail) = tables.as_chunks::<SUM_GROUPS>();
            for (groups, tables) in group_batches.iter().zip(table_batches) {
                let sums = sum_batch(groups, tables, mask, counts, &mut popcount_bytes);
                sum_first = _mm256_add_epi16(sum_first, _mm256_unpacklo_epi8(sums, zero));
                sum_second = _mm256_add_epi16(sum_second, _mm256_unpackhi_epi8(sums, zero));
            }
            let sums = sum_batch(group_tail, table_tail, mask, counts, &mut popcount_bytes);
            sum_first = _mm256_add_epi16(sum_first, _mm256_unpacklo_epi8(sums, zero));
            sum_second = _mm256_add_epi16(sum_second, _mm256_unpackhi_epi8(sums, zero));
            pop_first = _mm256_add_epi16(pop_first, _mm256_unpacklo_epi8(popcount_bytes, zero));
            pop_second = _mm256_add_epi16(pop_second, _mm256_unpackhi_epi8(popcount_bytes, zero));
        }
        let mut totals = PlaneTotals::default();
        store(sum_first, sum_second, &mut totals.sums);
        store(pop_first, pop_second, &mut totals.popcounts);
        totals
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::ivf::chunk::{self, ChunkRow, DecodedChunk};
    use crate::rabitq::{RabitqEncoder, RabitqQuery, RotatedCentroid, Rotation};
    use crate::seeded::SeededStream;

    fn bits_of(bounds: DistanceBounds) -> [u32; 3] {
        [
            bounds.estimate.to_bits(),
            bounds.lower.to_bits(),
            bounds.upper.to_bits(),
        ]
    }

    fn untouched() -> DistanceBounds {
        DistanceBounds {
            estimate: -1.0,
            lower: -1.0,
            upper: -1.0,
        }
    }

    fn around(center: &[f32; VECTOR_DIM], random: &mut SeededStream) -> [f32; VECTOR_DIM] {
        std::array::from_fn(|i| center[i] + (random.next_unit() as f32 - 0.5))
    }

    proptest! {
        // One generated list per supported width in the case budget. Each list
        // exercises every width, including the exact grid search at maximum width.
        #![proptest_config(ProptestConfig::with_cases(u32::from(CodeBits::MAX)))]

        #[test]
        fn the_block_scorer_agrees_with_the_scalar_estimate(
            seed in any::<u64>(),
            live in 1..=BLOCK_CODES,
        ) {
            let mut random = SeededStream::new("rabitq fastscan scorer test", seed);
            let rotation = Rotation::from_seed(seed);
            let center = around(&[0.0; VECTOR_DIM], &mut random);
            let centroid = RotatedCentroid::new(&rotation, &center).unwrap();
            let query = RabitqQuery::new(&around(&center, &mut random), &rotation).unwrap();
            let exact_query = RabitqQuery::new(&center, &rotation).unwrap();
            let queries = [ListQuery::new(&query, &centroid).unwrap(),
                ListQuery::new(&exact_query, &centroid).unwrap()];
            let vectors: Vec<_> = std::iter::once(center)
                .chain((1..live).map(|_| around(&center, &mut random)))
                .collect();

            for width in 1..=CodeBits::MAX {
                let bits = CodeBits::new(width).unwrap();
                let encoder = RabitqEncoder::new(rotation.clone(), bits);
                let rows: Vec<_> = vectors.iter().enumerate().map(|(i, vector)| ChunkRow {
                    key: (i as u128).to_le_bytes(),
                    code: encoder.encode(vector, &centroid).unwrap(),
                }).collect();
                let chunk = DecodedChunk::from_plaintext(chunk::encode(bits, &rows).unwrap()).unwrap();
                let (block, _) = chunk.blocks().next().unwrap();
                let factors: Vec<_> = (0..live).map(|i| chunk.factors(i)).collect();

                for list in &queries {
                    let mut out = [untouched(); BLOCK_CODES];
                    list.score_block(block, &factors, &mut out).unwrap();
                    let mut from_columns = [untouched(); BLOCK_CODES];
                    list.score_block_from_columns(block, &chunk.block_factors(0), &mut from_columns).unwrap();
                    prop_assert_eq!(from_columns.map(bits_of), out.map(bits_of));
                    for (slot, (&factor, &actual)) in factors.iter().zip(&out).enumerate() {
                        let expected = list.score(&block.code(slot, factor).unwrap());
                        prop_assert_eq!(bits_of(actual), bits_of(expected), "width {} slot {}", width, slot);
                    }
                    for &padding in &out[live..] {
                        prop_assert_eq!(bits_of(padding), bits_of(untouched()));
                    }
                }
            }
        }
    }

    #[test]
    fn every_kernel_produces_the_portable_sums() {
        let mut random = SeededStream::new("rabitq fastscan kernel test", 0);
        let mut plane = [[0; GROUP_BYTES]; GROUPS];
        let mut lut = [[0; LUT_ENTRIES]; GROUPS];
        for _ in 0..BLOCK_CODES {
            random.fill(plane.as_flattened_mut());
            random.fill(lut.as_flattened_mut());
            for entry in lut.as_flattened_mut() {
                *entry %= (MAX_LUT_ENTRY + 1) as u8;
            }
            assert_eq!(scan(&plane, &lut), portable(&plane, &lut));
        }

        let plane = [[u8::MAX; GROUP_BYTES]; GROUPS];
        let lut = [[MAX_LUT_ENTRY as u8; LUT_ENTRIES]; GROUPS];
        let maximum = PlaneTotals {
            sums: [(GROUPS * MAX_LUT_ENTRY) as u16; BLOCK_CODES],
            popcounts: [VECTOR_DIM as u16; BLOCK_CODES],
        };
        assert_eq!(portable(&plane, &lut), maximum);
        assert_eq!(scan(&plane, &lut), maximum);
    }

    #[test]
    fn a_block_with_mismatched_factors_is_refused() {
        let bits = CodeBits::new(1).unwrap();
        let bytes = vec![0; bits.block_bytes()];
        let block = CodeBlock::new(bits, &bytes, 1).unwrap();
        let center = [0.0; VECTOR_DIM];
        let rotation = Rotation::from_seed(0);
        let query = RabitqQuery::new(&center, &rotation).unwrap();
        let centroid = RotatedCentroid::new(&rotation, &center).unwrap();
        let list = ListQuery::new(&query, &centroid).unwrap();
        let factor = CodeFactors::new(0.0, 1.0, 0.0, bits.implicit_code_norm().unwrap()).unwrap();
        let mut out = [untouched(); BLOCK_CODES];

        for factors in [&[][..], &[factor, factor]] {
            assert_eq!(
                list.score_block(block, factors, &mut out),
                Err(RabitqError::BlockFactors {
                    live: 1,
                    factors: factors.len()
                }),
            );
            assert_eq!(out, [untouched(); BLOCK_CODES]);
        }
    }
}
