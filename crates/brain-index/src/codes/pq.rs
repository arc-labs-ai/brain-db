//! Immutable product-quantization codebooks for approximate traversal scores.

use brain_core::VECTOR_DIM;
use thiserror::Error;

/// Subvectors one vector is split into, with eight lanes per subvector.
pub const PQ_SUBVECTORS: usize = 128;
const _: () = assert!(
    VECTOR_DIM.is_multiple_of(PQ_SUBVECTORS),
    "vector dimensions must divide evenly into PQ subvectors"
);
pub const PQ_SUB_DIM: usize = VECTOR_DIM / PQ_SUBVECTORS;
/// Centroids per subvector; each selected centroid fits in one byte.
pub const PQ_CENTROIDS: usize = 256;
const _: () = assert!(
    PQ_CENTROIDS == (u8::MAX as usize).saturating_add(1),
    "PQ centroid selections must span exactly one byte"
);
pub const PQ_CODE_BYTES: usize = PQ_SUBVECTORS;

/// Refusals to train, encode, or score product-quantized vectors.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PqError {
    #[error("PQ training requires at least {needed} vectors, found {found}")]
    InsufficientSample { found: usize, needed: usize },
    #[error("PQ training sample row {row}, lane {lane} is not finite")]
    NonFiniteSample { row: usize, lane: usize },
    #[error("PQ source vector lane {lane} is not finite")]
    NonFiniteVector { lane: usize },
    #[error("PQ query lane {lane} is not finite")]
    NonFiniteQuery { lane: usize },
    #[error("PQ codebook mismatch: table expects {expected:?}, code has {found:?}")]
    CodebookMismatch { expected: [u8; 16], found: [u8; 16] },
}

/// A trained, immutable codebook, ordered by subvector then centroid.
///
/// Codes are meaningful only under the centroid fingerprint that produced
/// them. Rebuilding different centroids invalidates previously encoded rows.
#[derive(Debug)]
pub struct Codebook {
    centroids: Vec<[[f32; PQ_SUB_DIM]; PQ_CENTROIDS]>,
    fingerprint: [u8; 16],
}

impl Codebook {
    /// Train on finite vectors with `iterations` Lloyd assignment/update passes.
    ///
    /// Seeds use sample rows `centroid * (sample.len() / PQ_CENTROIDS)`.
    /// Ties select the lowest centroid index, and empty clusters retain their
    /// previous centroid. Zero passes return the fixed-stride seeds.
    /// Samples smaller than `PQ_CENTROIDS` and non-finite lanes are refused.
    pub fn train(sample: &[[f32; VECTOR_DIM]], iterations: u32) -> Result<Self, PqError> {
        if sample.len() < PQ_CENTROIDS {
            return Err(PqError::InsufficientSample {
                found: sample.len(),
                needed: PQ_CENTROIDS,
            });
        }
        for (row, vector) in sample.iter().enumerate() {
            if let Some(lane) = non_finite_lane(vector) {
                return Err(PqError::NonFiniteSample { row, lane });
            }
        }

        let stride = sample.len() / PQ_CENTROIDS;
        let mut centroids: Vec<[[f32; PQ_SUB_DIM]; PQ_CENTROIDS]> =
            Vec::with_capacity(PQ_SUBVECTORS);
        for subvector in 0..PQ_SUBVECTORS {
            let start = subvector.saturating_mul(PQ_SUB_DIM);
            centroids.push(core::array::from_fn(|centroid| {
                let vector = &sample[centroid.saturating_mul(stride)];
                core::array::from_fn(|lane| vector[start.saturating_add(lane)])
            }));
        }

        for (subvector, centers) in centroids.iter_mut().enumerate() {
            let start = subvector.saturating_mul(PQ_SUB_DIM);
            let end = start.saturating_add(PQ_SUB_DIM);
            let mut sums = [[0.0_f64; PQ_SUB_DIM]; PQ_CENTROIDS];
            let mut counts = [0_usize; PQ_CENTROIDS];
            for _ in 0..iterations {
                sums.fill([0.0; PQ_SUB_DIM]);
                counts.fill(0);
                for vector in sample {
                    let lanes = &vector[start..end];
                    let selected = usize::from(nearest_centroid(centers, lanes));
                    counts[selected] = counts[selected].saturating_add(1);
                    for (sum, &value) in sums[selected].iter_mut().zip(lanes) {
                        *sum += f64::from(value);
                    }
                }
                for ((center, sum), count) in centers.iter_mut().zip(&sums).zip(&counts) {
                    if *count != 0 {
                        for (value, total) in center.iter_mut().zip(sum) {
                            *value = (total / *count as f64) as f32;
                        }
                    }
                }
            }
        }

        let fingerprint = centroid_fingerprint(&centroids);
        Ok(Self {
            centroids,
            fingerprint,
        })
    }

    #[must_use]
    pub fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }

    /// Encode a finite vector by its nearest squared-Euclidean centroids.
    /// Equal distances select the lowest centroid index, including at zero.
    /// Non-finite lanes are refused before centroid selection.
    pub fn encode(&self, vector: &[f32; VECTOR_DIM]) -> Result<PqCode, PqError> {
        if let Some(lane) = non_finite_lane(vector) {
            return Err(PqError::NonFiniteVector { lane });
        }
        let mut lanes = [0; PQ_CODE_BYTES];
        for ((code, centers), values) in lanes
            .iter_mut()
            .zip(&self.centroids)
            .zip(vector.as_chunks::<PQ_SUB_DIM>().0)
        {
            *code = nearest_centroid(centers, values);
        }
        Ok(PqCode {
            lanes,
            book: self.fingerprint,
        })
    }

    /// Build asymmetric dot products for a finite, full-precision query.
    /// Only the stored vector is quantized; queries retain their precision.
    /// Non-finite lanes are refused before dot products are computed.
    pub fn distance_table(&self, query: &[f32; VECTOR_DIM]) -> Result<DistanceTable, PqError> {
        if let Some(lane) = non_finite_lane(query) {
            return Err(PqError::NonFiniteQuery { lane });
        }
        let mut dots = Vec::with_capacity(PQ_SUBVECTORS.saturating_mul(PQ_CENTROIDS));
        for (centers, values) in self.centroids.iter().zip(query.as_chunks::<PQ_SUB_DIM>().0) {
            for center in centers {
                dots.push(
                    center
                        .iter()
                        .zip(values)
                        .map(|(lane, query_lane)| lane * query_lane)
                        .sum(),
                );
            }
        }
        Ok(DistanceTable {
            dots,
            book: self.fingerprint,
        })
    }
}

/// A vector's centroid selections and the fingerprint that gives them meaning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PqCode {
    lanes: [u8; PQ_CODE_BYTES],
    book: [u8; 16],
}

/// Query-to-centroid dot products under exactly one immutable codebook.
#[derive(Debug)]
pub struct DistanceTable {
    dots: Vec<f32>,
    book: [u8; 16],
}

impl DistanceTable {
    /// Sum one lookup per subvector, refusing codes from different centroids.
    pub fn dot(&self, code: &PqCode) -> Result<f32, PqError> {
        if self.book != code.book {
            return Err(PqError::CodebookMismatch {
                expected: self.book,
                found: code.book,
            });
        }
        Ok(self
            .dots
            .as_chunks::<PQ_CENTROIDS>()
            .0
            .iter()
            .zip(&code.lanes)
            .map(|(dots, &centroid)| dots[usize::from(centroid)])
            .sum())
    }
}

/// Each subvector has exactly 256 candidates; distance ties keep the first.
#[must_use]
fn nearest_centroid(centroids: &[[f32; PQ_SUB_DIM]; PQ_CENTROIDS], lanes: &[f32]) -> u8 {
    let mut selected = 0;
    let mut nearest = f64::INFINITY;
    for (index, centroid) in centroids.iter().enumerate() {
        let distance = centroid
            .iter()
            .zip(lanes)
            .map(|(&center, &lane)| {
                let difference = f64::from(center) - f64::from(lane);
                difference * difference
            })
            .sum::<f64>();
        if distance < nearest {
            nearest = distance;
            selected = index as u8;
        }
    }
    selected
}

#[must_use]
fn centroid_fingerprint(centroids: &[[[f32; PQ_SUB_DIM]; PQ_CENTROIDS]]) -> [u8; 16] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"brain-index/pq/centroids");
    for dimension in [VECTOR_DIM, PQ_SUBVECTORS, PQ_SUB_DIM, PQ_CENTROIDS] {
        hash.update(&(dimension as u64).to_le_bytes());
    }
    for centroid in centroids.iter().flatten() {
        for lane in centroid {
            hash.update(&lane.to_le_bytes());
        }
    }
    let mut fingerprint = [0; 16];
    fingerprint.copy_from_slice(&hash.finalize().as_bytes()[..16]);
    fingerprint
}

#[must_use]
fn non_finite_lane(vector: &[f32; VECTOR_DIM]) -> Option<usize> {
    vector.iter().position(|lane| !lane.is_finite())
}

#[cfg(test)]
mod tests {
    use super::super::test_vectors::{dot, normalize, Xorshift};
    use super::*;

    #[test]
    fn resident_code_uses_3_point_515625_percent_of_a_full_vector() {
        let vector_bytes = core::mem::size_of::<[f32; VECTOR_DIM]>();
        let resident_bytes = core::mem::size_of::<PqCode>();
        assert_eq!(PQ_CODE_BYTES, 128);
        assert_eq!(resident_bytes, 144);
        assert_eq!(vector_bytes, 4096);
        assert_eq!(PQ_CODE_BYTES as f64 / vector_bytes as f64, 0.03125);
        assert_eq!(resident_bytes as f64 / vector_bytes as f64, 0.03515625);
    }

    #[test]
    fn training_is_deterministic_in_centroids_fingerprint_and_codes() {
        let mut random = Xorshift::new(0xb58f_47ac_1362_9de0);
        let sample: Vec<_> = (0..PQ_CENTROIDS.saturating_add(1))
            .map(|_| random.vector())
            .collect();
        let first = Codebook::train(&sample, 1).unwrap();
        let second = Codebook::train(&sample, 1).unwrap();
        assert_eq!(first.fingerprint(), second.fingerprint());
        assert_eq!(first.centroids, second.centroids);
        assert_eq!(first.centroids.len(), PQ_SUBVECTORS);
        let query = random.vector();
        assert_eq!(
            first.encode(&query).unwrap(),
            second.encode(&query).unwrap()
        );
    }

    #[test]
    fn undersized_and_empty_samples_are_refused_with_counts() {
        for found in [0, PQ_CENTROIDS.saturating_sub(1)] {
            let sample = vec![[0.0; VECTOR_DIM]; found];
            assert_eq!(
                Codebook::train(&sample, 1).unwrap_err(),
                PqError::InsufficientSample {
                    found,
                    needed: PQ_CENTROIDS
                }
            );
        }
    }

    #[test]
    fn non_finite_training_lanes_are_refused_before_seeding() {
        let mut sample = vec![[0.0; VECTOR_DIM]; PQ_CENTROIDS];
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            sample[17][91] = value;
            assert_eq!(
                Codebook::train(&sample, 0).unwrap_err(),
                PqError::NonFiniteSample { row: 17, lane: 91 }
            );
        }
    }

    #[test]
    fn non_finite_source_lanes_are_refused_before_centroid_selection() {
        let book = Codebook::train(&vec![[0.0; VECTOR_DIM]; PQ_CENTROIDS], 0).unwrap();
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut vector = [0.0; VECTOR_DIM];
            vector[91] = value;
            assert_eq!(
                book.encode(&vector).unwrap_err(),
                PqError::NonFiniteVector { lane: 91 }
            );
        }
    }

    #[test]
    fn non_finite_query_lanes_are_refused_before_table_construction() {
        let book = Codebook::train(&vec![[0.0; VECTOR_DIM]; PQ_CENTROIDS], 0).unwrap();
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut query = [0.0; VECTOR_DIM];
            query[137] = value;
            assert_eq!(
                book.distance_table(&query).unwrap_err(),
                PqError::NonFiniteQuery { lane: 137 }
            );
        }
    }

    #[test]
    fn nearest_centroid_preserves_the_last_index_and_selects_the_first_tie() {
        let mut centers = [[1.0; PQ_SUB_DIM]; PQ_CENTROIDS];
        centers[PQ_CENTROIDS.saturating_sub(1)] = [0.0; PQ_SUB_DIM];
        assert_eq!(nearest_centroid(&centers, &[0.0; PQ_SUB_DIM]), u8::MAX);
        centers[0] = [0.0; PQ_SUB_DIM];
        assert_eq!(nearest_centroid(&centers, &[0.0; PQ_SUB_DIM]), 0);
    }

    #[test]
    fn zero_passes_use_fixed_stride_and_lloyd_updates_keep_empty_clusters() {
        let sample: Vec<_> = (0..PQ_CENTROIDS.saturating_mul(2))
            .map(|row| [if row % 2 == 0 { 0.0 } else { 1.0 }; VECTOR_DIM])
            .collect();
        let seeded = Codebook::train(&sample, 0).unwrap();
        assert!(seeded
            .centroids
            .iter()
            .flatten()
            .all(|center| *center == [0.0; PQ_SUB_DIM]));
        let trained = Codebook::train(&sample, 2).unwrap();
        assert_ne!(seeded.fingerprint(), trained.fingerprint());
        for centers in &trained.centroids {
            assert_eq!(centers[0], [1.0; PQ_SUB_DIM]);
            assert!(centers[1..]
                .iter()
                .all(|center| *center == [0.0; PQ_SUB_DIM]));
        }
    }

    #[test]
    fn scoring_refuses_another_codebook_even_when_lane_codes_are_identical() {
        let first = Codebook::train(&vec![[0.0; VECTOR_DIM]; PQ_CENTROIDS], 0).unwrap();
        let second = Codebook::train(&vec![[1.0; VECTOR_DIM]; PQ_CENTROIDS], 0).unwrap();
        let query = [1.0; VECTOR_DIM];
        let first_code = first.encode(&query).unwrap();
        let second_code = second.encode(&query).unwrap();
        assert_eq!(first_code.lanes, second_code.lanes);
        assert_ne!(first.fingerprint(), second.fingerprint());
        let table = second.distance_table(&query).unwrap();
        assert_eq!(
            table.dot(&first_code),
            Err(PqError::CodebookMismatch {
                expected: second.fingerprint(),
                found: first.fingerprint(),
            })
        );
        assert_eq!(table.dot(&second_code).unwrap(), VECTOR_DIM as f32);
        assert_eq!(
            first
                .distance_table(&query)
                .unwrap()
                .dot(&first_code)
                .unwrap(),
            0.0
        );
    }

    #[test]
    fn random_normalized_vectors_preserve_shortlist_recall_and_mean_dot_accuracy() {
        let mut random = Xorshift::new(0x9a53_e271_4f86_bc0d);
        let sample: Vec<_> = (0..PQ_CENTROIDS).map(|_| random.vector()).collect();
        let book = Codebook::train(&sample, 1).unwrap();
        let query = random.vector();
        let table = book.distance_table(&query).unwrap();
        let mut ranked: Vec<_> = (0_usize..512)
            .map(|row| {
                let vector = random.vector();
                (row, table.dot(&book.encode(&vector).unwrap()).unwrap())
            })
            .collect();
        let noise = random.vector();
        let mut planted = core::array::from_fn(|lane| query[lane] + 0.01 * noise[lane]);
        normalize(&mut planted);
        assert!(dot(&planted, &query) > 0.99);
        ranked.push((512, table.dot(&book.encode(&planted).unwrap()).unwrap()));
        ranked.sort_unstable_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        assert!(
            ranked.iter().take(20).any(|(row, _)| *row == 512),
            "planted vector rank: {:?}",
            ranked.iter().position(|(row, _)| *row == 512)
        );

        let mut total_error = 0.0_f32;
        for _ in 0..64 {
            let vector = random.vector();
            let query = random.vector();
            let approximate = book
                .distance_table(&query)
                .unwrap()
                .dot(&book.encode(&vector).unwrap())
                .unwrap();
            total_error += (approximate - dot(&vector, &query)).abs();
        }
        let mean_error = total_error / 64.0;
        assert!(
            mean_error < 0.08,
            "measured mean absolute dot error over 64 pairs: {mean_error}"
        );
    }

    #[test]
    fn zero_vector_encoding_and_zero_query_have_defined_values() {
        let book = Codebook::train(&vec![[0.0; VECTOR_DIM]; PQ_CENTROIDS], 0).unwrap();
        let zero = [0.0; VECTOR_DIM];
        let code = book.encode(&zero).unwrap();
        assert_eq!(code.lanes, [0; PQ_CODE_BYTES]);
        assert_eq!(code.book, book.fingerprint());
        assert_eq!(book.distance_table(&zero).unwrap().dot(&code).unwrap(), 0.0);
        assert_eq!(
            book.distance_table(&[1.0; VECTOR_DIM])
                .unwrap()
                .dot(&code)
                .unwrap(),
            0.0
        );
    }
}
