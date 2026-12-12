//! Compact traversal vectors with full-precision shortlist rescoring.
//!
//! A code occupies 1028 vector-payload bytes, replacing 4096 full-precision
//! bytes. On 64-bit targets, the struct and boxed lanes occupy 1040 bytes
//! (25.390625% of a full vector), excluding allocator bookkeeping.
//! Codes choose which rows to read; readable full vectors determine
//! the final scores and order. Erased rows do not consume shortlist slots.

use brain_core::VECTOR_DIM;
use thiserror::Error;

pub mod pq;

/// Vector-payload bytes, excluding the allocation pointer and struct padding.
pub const CODE_BYTES: usize = VECTOR_DIM.saturating_add(core::mem::size_of::<f32>());

/// Refusals to quantize a source vector.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CodeError {
    #[error("vector lane {lane} is not finite")]
    NonFiniteLane { lane: usize },
}

/// One row's vector, quantized to one byte per lane.
#[derive(Debug, Clone)]
pub struct Code {
    lanes: Box<[i8; VECTOR_DIM]>,
    scale: f32,
}

impl Code {
    /// Quantize a finite, L2-normalised vector, or an all-zero vector.
    ///
    /// The scale is `max(abs(lane)) / 127`; decoding multiplies each code
    /// lane by that scale. The largest magnitude maps to 127. Zero vectors
    /// have zero lanes and zero scale without performing division by zero.
    /// Non-finite lanes are refused before quantization.
    pub fn encode(vector: &[f32; VECTOR_DIM]) -> Result<Self, CodeError> {
        if let Some(lane) = vector.iter().position(|value| !value.is_finite()) {
            return Err(CodeError::NonFiniteLane { lane });
        }
        let largest = vector
            .iter()
            .fold(0.0_f32, |largest, lane| largest.max(lane.abs()));
        let scale = largest / 127.0;
        let mut lanes = Box::new([0_i8; VECTOR_DIM]);
        if scale != 0.0 {
            for (code_lane, lane) in lanes.iter_mut().zip(vector) {
                *code_lane = (lane / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Ok(Self { lanes, scale })
    }

    /// Approximate the dot product against a finite, full-precision query.
    ///
    /// Representable source lanes contribute their full-precision values.
    #[must_use]
    pub fn dot(&self, query: &[f32; VECTOR_DIM]) -> f32 {
        self.lanes
            .iter()
            .zip(query)
            .map(|(&lane, &query_lane)| (f32::from(lane) * self.scale) * query_lane)
            .sum()
    }

    /// The full-precision vector approximated by this code.
    #[must_use]
    pub fn decode(&self) -> [f32; VECTOR_DIM] {
        core::array::from_fn(|lane| f32::from(self.lanes[lane]) * self.scale)
    }

    /// Full-precision value represented by one quantization step.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.scale
    }
}

/// Rank by code, then rerank the readable shortlist by full precision.
///
/// Inputs contain one code per row and finite, L2-normalised vectors (or
/// zero vectors). `exact` supplies the source vector for each readable row;
/// `None` means that row is unreadable, including an erased subject's row.
///
/// The shortlist admits up to `max(shortlist, k)` readable rows in descending
/// code-score order. Unreadable rows are skipped and replaced from subsequent
/// candidates, so they never leave holes when enough readable rows exist.
/// Only admitted rows contribute exact scores. The result contains exactly
/// `min(k, readable rows)` entries, ordered by descending exact dot product.
/// Both ranking stages break equal scores by ascending row ID. A zero `k`
/// returns no results and performs no lookups. A shortlist above `k` gives
/// full precision more candidates from which to select the final results.
#[must_use]
pub fn rank_then_rescore<F>(
    codes: &[(u64, Code)],
    query: &[f32; VECTOR_DIM],
    k: usize,
    shortlist: usize,
    exact: F,
) -> Vec<(u64, f32)>
where
    F: Fn(u64) -> Option<[f32; VECTOR_DIM]>,
{
    if k == 0 || codes.is_empty() {
        return Vec::new();
    }

    let mut ranked: Vec<_> = codes
        .iter()
        .map(|(row, code)| (*row, code.dot(query)))
        .collect();
    let code_order = |left: &(u64, f32), right: &(u64, f32)| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    };
    let allowance = shortlist.max(k).min(codes.len());
    let mut rescored = Vec::with_capacity(allowance);
    let mut remaining = ranked.as_mut_slice();
    let mut batch_rows = allowance;
    while !remaining.is_empty() && rescored.len() < allowance {
        let selected_rows = batch_rows.min(remaining.len());
        if selected_rows < remaining.len() {
            remaining.select_nth_unstable_by(selected_rows, code_order);
        }
        let (candidates, rest) = remaining.split_at_mut(selected_rows);
        candidates.sort_unstable_by(code_order);
        for &(row, _) in candidates.iter() {
            if let Some(vector) = exact(row) {
                let score = vector
                    .iter()
                    .zip(query)
                    .map(|(&lane, &query_lane)| lane * query_lane)
                    .sum::<f32>();
                rescored.push((row, score));
                if rescored.len() == allowance {
                    break;
                }
            }
        }
        remaining = rest;
        batch_rows = batch_rows.saturating_mul(2);
    }
    rescored.sort_unstable_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    rescored.truncate(k);
    rescored
}

#[cfg(test)]
mod test_vectors {
    use brain_core::VECTOR_DIM;

    pub struct Xorshift(u64);

    impl Xorshift {
        #[must_use]
        pub fn new(seed: u64) -> Self {
            Self(seed)
        }

        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        pub fn vector(&mut self) -> [f32; VECTOR_DIM] {
            let mut vector =
                core::array::from_fn(|_| (self.next() as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0);
            normalize(&mut vector);
            vector
        }
    }

    pub fn normalize(vector: &mut [f32; VECTOR_DIM]) {
        let norm = vector.iter().map(|lane| lane * lane).sum::<f32>().sqrt();
        assert!(norm > 0.0);
        for lane in vector {
            *lane /= norm;
        }
    }

    #[must_use]
    pub fn dot(vector: &[f32; VECTOR_DIM], query: &[f32; VECTOR_DIM]) -> f32 {
        vector
            .iter()
            .zip(query)
            .map(|(lane, query_lane)| lane * query_lane)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::test_vectors::{dot, normalize, Xorshift};
    use super::{rank_then_rescore, Code, CodeError, CODE_BYTES};
    use brain_core::VECTOR_DIM;

    fn with_query_score(score: f32) -> [f32; VECTOR_DIM] {
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = (1.0 - score * score).sqrt();
        vector[1] = score;
        vector
    }

    fn query_axis() -> [f32; VECTOR_DIM] {
        let mut query = [0.0; VECTOR_DIM];
        query[1] = 1.0;
        query
    }

    #[test]
    fn resident_code_uses_25_point_390625_percent_of_a_full_vector() {
        let vector_bytes = core::mem::size_of::<[f32; VECTOR_DIM]>();
        let resident_bytes =
            core::mem::size_of::<Code>().saturating_add(core::mem::size_of::<[i8; VECTOR_DIM]>());
        assert_eq!(vector_bytes, 4096);
        assert_eq!(CODE_BYTES, 1028);
        assert_eq!(resident_bytes, 1040);
        assert_eq!(resident_bytes as f64 / vector_bytes as f64, 0.25390625);
    }

    #[test]
    fn positive_infinity_is_refused_with_its_lane() {
        let mut vector = [0.0; VECTOR_DIM];
        vector[17] = f32::INFINITY;
        assert_eq!(
            Code::encode(&vector).unwrap_err(),
            CodeError::NonFiniteLane { lane: 17 }
        );
    }

    #[test]
    fn negative_infinity_is_refused_with_its_lane() {
        let mut vector = [0.0; VECTOR_DIM];
        vector[91] = f32::NEG_INFINITY;
        assert_eq!(
            Code::encode(&vector).unwrap_err(),
            CodeError::NonFiniteLane { lane: 91 }
        );
    }

    #[test]
    fn nan_is_refused_with_its_lane() {
        let mut vector = [0.0; VECTOR_DIM];
        vector[VECTOR_DIM.saturating_sub(1)] = f32::NAN;
        assert_eq!(
            Code::encode(&vector).unwrap_err(),
            CodeError::NonFiniteLane {
                lane: VECTOR_DIM.saturating_sub(1)
            }
        );
    }

    #[test]
    fn zero_vector_has_zero_scale_lanes_and_scores() {
        let zero = [0.0; VECTOR_DIM];
        let code = Code::encode(&zero).unwrap();
        assert_eq!(code.scale(), 0.0);
        assert!(code.lanes.iter().all(|&lane| lane == 0));
        assert_eq!(code.decode(), zero);
        assert_eq!(code.dot(&query_axis()), 0.0);
        assert!(code.decode().iter().all(|lane| lane.is_finite()));
    }

    #[test]
    fn representable_positive_and_negative_lanes_round_trip() {
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = 0.5;
        vector[1] = -0.5;
        vector[2] = 0.5;
        vector[3] = -0.5;
        let code = Code::encode(&vector).unwrap();
        assert_eq!(code.scale(), 0.5 / 127.0);
        assert_eq!(code.lanes[0], 127);
        assert_eq!(code.lanes[1], -127);
        assert_eq!(code.decode(), vector);
        assert_eq!(code.dot(&vector), 1.0);
        assert_eq!(code.clone().decode(), vector);
    }

    #[test]
    fn random_normalized_dot_products_have_small_error() {
        let mut random = Xorshift::new(0x91a4_73dc_2e05_b68f);
        let mut total_error = 0.0_f32;
        let mut max_error = 0.0_f32;
        for _ in 0..64 {
            let vector = random.vector();
            let query = random.vector();
            let error = (Code::encode(&vector).unwrap().dot(&query) - dot(&vector, &query)).abs();
            assert!(error.is_finite());
            total_error += error;
            max_error = max_error.max(error);
        }
        let mean_error = total_error / 64.0;
        assert!(mean_error < 0.02, "mean absolute error: {mean_error}");
        assert!(max_error < 0.05, "maximum absolute error: {max_error}");
    }

    #[test]
    fn planted_near_duplicate_survives_top_ten_code_ranking() {
        let mut random = Xorshift::new(0xd37b_4681_5ace_920f);
        let query = random.vector();
        let mut codes: Vec<_> = (0_u64..200)
            .map(|row| (row, Code::encode(&random.vector()).unwrap()))
            .collect();
        let noise = random.vector();
        let mut planted = core::array::from_fn(|lane| query[lane] + 0.01 * noise[lane]);
        normalize(&mut planted);
        assert!(dot(&planted, &query) > 0.99);
        codes.push((200, Code::encode(&planted).unwrap()));
        codes.sort_unstable_by(|left, right| right.1.dot(&query).total_cmp(&left.1.dot(&query)));
        assert!(codes.iter().take(10).any(|(row, _)| *row == 200));
    }

    #[test]
    fn exact_scores_reorder_candidates_with_equal_code_scores() {
        let query = query_axis();
        let sources = [
            (1, with_query_score(0.001)),
            (2, with_query_score(0.002)),
            (3, with_query_score(-0.001)),
        ];
        let codes: Vec<_> = sources
            .iter()
            .map(|(row, vector)| (*row, Code::encode(vector).unwrap()))
            .collect();
        assert_eq!(codes[0].1.dot(&query), codes[1].1.dot(&query));
        let results = rank_then_rescore(&codes, &query, 2, 3, |row| {
            sources
                .iter()
                .find(|(source, _)| *source == row)
                .map(|(_, vector)| *vector)
        });
        assert_eq!(results, vec![(2, 0.002), (1, 0.001)]);
        assert_eq!(results.len(), 2);
        for pair in results.windows(2) {
            assert!(pair[0].1 >= pair[1].1);
        }
        for (row, score) in results {
            let vector = &sources.iter().find(|(source, _)| *source == row).unwrap().1;
            assert_eq!(score, dot(vector, &query));
        }
    }

    #[test]
    fn five_candidate_shortlist_recovers_the_exact_winner_ranked_fifth_by_code() {
        let mut random = Xorshift::new(0x59a7_c123_d684_0bef);
        let mut query = [0.0; VECTOR_DIM];
        query[1] = 1.0;
        query[2] = 1.0;
        normalize(&mut query);

        let sources: Vec<_> = (0_u64..13)
            .map(|row| {
                let mut vector = random.vector();
                for lane in &mut vector {
                    *lane *= 0.01;
                }
                vector[0] = 1.0;
                if row == 4 {
                    vector[1] = 0.49 / 127.0;
                    vector[2] = 0.49 / 127.0;
                } else if row < 4 {
                    let offset = (random.next() % 100) as f32 / 100.0;
                    vector[1] = (0.55 + 0.20 * offset) / 127.0;
                    vector[2] = 0.0;
                } else {
                    vector[1] = -(row as f32) / 127.0;
                    vector[2] = 0.0;
                }
                normalize(&mut vector);
                (row, vector)
            })
            .collect();
        let codes: Vec<_> = sources
            .iter()
            .map(|(row, vector)| (*row, Code::encode(vector).unwrap()))
            .collect();
        let winner_code_score = codes[4].1.dot(&query);
        let winner_exact_score = dot(&sources[4].1, &query);
        assert_eq!(winner_code_score, 0.0);
        assert_eq!(
            codes
                .iter()
                .filter(|(_, code)| code.dot(&query) > winner_code_score)
                .count(),
            4
        );
        assert!(sources
            .iter()
            .filter(|(row, _)| *row != 4)
            .all(|(_, vector)| dot(vector, &query) < winner_exact_score));

        let exact = |row| {
            sources
                .iter()
                .find(|(source, _)| *source == row)
                .map(|(_, vector)| *vector)
        };
        let expanded = rank_then_rescore(&codes, &query, 1, 5, exact);
        assert_eq!(expanded, vec![(4, winner_exact_score)]);
        let narrow = rank_then_rescore(&codes, &query, 1, 1, exact);
        assert_eq!(narrow.len(), 1);
        assert_ne!(narrow[0].0, 4);
        assert!(narrow[0].1 < winner_exact_score);
    }

    #[test]
    fn only_shortlisted_vectors_are_read() {
        let query = query_axis();
        let sources = [
            (1, with_query_score(0.1)),
            (2, with_query_score(0.2)),
            (3, with_query_score(0.3)),
            (4, with_query_score(0.4)),
        ];
        let codes: Vec<_> = sources
            .iter()
            .map(|(row, vector)| (*row, Code::encode(vector).unwrap()))
            .collect();
        let results = rank_then_rescore(&codes, &query, 2, 3, |row| {
            assert_ne!(row, 1, "rows outside the shortlist must not be read");
            sources
                .iter()
                .find(|(source, _)| *source == row)
                .map(|(_, vector)| *vector)
        });
        assert_eq!(results, vec![(4, 0.4), (3, 0.3)]);
    }

    #[test]
    fn erased_rows_are_replaced_without_leaving_holes() {
        let query = query_axis();
        let sources = [
            (1, with_query_score(0.9)),
            (2, with_query_score(0.8)),
            (3, with_query_score(0.7)),
            (4, with_query_score(0.6)),
        ];
        let codes: Vec<_> = sources
            .iter()
            .map(|(row, vector)| (*row, Code::encode(vector).unwrap()))
            .collect();
        let results = rank_then_rescore(&codes, &query, 2, 2, |row| {
            assert_ne!(row, 4, "two readable rows fill the shortlist");
            if row == 1 {
                None
            } else {
                sources
                    .iter()
                    .find(|(source, _)| *source == row)
                    .map(|(_, vector)| *vector)
            }
        });
        assert_eq!(results.len(), 2);
        assert_eq!(results, vec![(2, 0.8), (3, 0.7)]);
        assert!(!results.iter().any(|(row, _)| *row == 1));
        let erased = rank_then_rescore(&codes, &query, 2, 3, |_| None);
        assert_eq!(erased, Vec::<(u64, f32)>::new());
    }

    #[test]
    fn erased_prefixes_are_replaced_across_multiple_candidate_batches() {
        let query = query_axis();
        let sources: Vec<_> = (0_u64..13)
            .map(|row| (row, with_query_score(row as f32 / 16.0)))
            .collect();
        let codes: Vec<_> = sources
            .iter()
            .map(|(row, vector)| (*row, Code::encode(vector).unwrap()))
            .collect();
        let results = rank_then_rescore(&codes, &query, 2, 2, |row| {
            sources
                .iter()
                .find(|(source, _)| *source == row && row < 2)
                .map(|(_, vector)| *vector)
        });
        assert_eq!(results, vec![(1, 0.0625), (0, 0.0)]);
    }

    #[test]
    fn empty_requests_and_exhausted_candidates_are_defined() {
        let query = query_axis();
        let codes = [(9, Code::encode(&query).unwrap())];
        let empty = rank_then_rescore(&codes, &query, 0, usize::MAX, |_| {
            panic!("zero results must not read full vectors")
        });
        assert_eq!(empty, Vec::<(u64, f32)>::new());
        let empty = rank_then_rescore(&[], &query, usize::MAX, usize::MAX, |_| {
            panic!("empty codes must not read full vectors")
        });
        assert_eq!(empty, Vec::<(u64, f32)>::new());
        let results = rank_then_rescore(&codes, &query, usize::MAX, 0, |row| {
            assert_eq!(row, 9);
            Some(query)
        });
        assert_eq!(results, vec![(9, 1.0)]);
    }

    #[test]
    fn ties_use_ascending_row_ids() {
        let query = query_axis();
        let codes: Vec<_> = [4, 2, 3, 1]
            .into_iter()
            .map(|row| (row, Code::encode(&query).unwrap()))
            .collect();
        let results = rank_then_rescore(&codes, &query, 2, 2, |row| {
            assert!(row == 1 || row == 2);
            Some(query)
        });
        assert_eq!(results, vec![(1, 1.0), (2, 1.0)]);
    }
}
