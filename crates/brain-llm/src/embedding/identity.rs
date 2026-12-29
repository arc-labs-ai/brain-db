//! A deployment-wide embedding model has one slot width and one shared HNSW
//! per shard, so every endpoint writing into it must serve the same vectors.
//! Equal width does not establish that. What establishes it is the answer
//! itself, stored and compared by cosine. [`IDENTITY_PROBE_INPUTS`] and
//! [`IDENTITY_COSINE_FLOOR`] are frozen because changing either changes which
//! endpoints a bound deployment accepts. The identity a reference set carries
//! is a name for the stored set, not a comparison.

use std::fmt;
use std::fmt::Write as _;

/// Texts whose embeddings are the identity.
///
/// **Frozen.** ASCII, short, and three rather than one: the cost is one
/// request either way, since an embeddings request takes an array, and three
/// texts constrain three points of a model's output rather than one. Two
/// related models — a distillation, an adaptation, the same weights at
/// another precision — can agree at one point and must still read as two
/// spaces.
pub const IDENTITY_PROBE_INPUTS: [&str; 3] = [
    "brain capability probe",
    "The quick brown fox jumps over the lazy dog 0123456789.",
    "vector",
];

/// How close two rows must point for the sets they belong to be one vector
/// space.
///
/// Cosine has no boundary sensitivity: a row perturbed by `r` relative to its
/// own norm loses about `r^2 / 2` of cosine, smoothly, so the quantity that
/// decides stability is not the quantity that decides discrimination. That is
/// what a quantised hash could not do.
///
/// Measured on a mock endpoint over 3000 trials per cell against normalised
/// 384-lane rows, with Gaussian lane jitter at a magnitude relative to the
/// row norm:
///
/// ```text
///   relative jitter    worst 1 - cosine
///   1e-3                       6.17e-7
///   1e-2                       6.17e-5
///   1.4e-2                     1.21e-4
///   2e-2                       2.47e-4
///   3e-2                       5.55e-4
/// ```
///
/// and, over the same trials:
///
/// ```text
///   bf16 rounding of every lane                   1.87e-6
///   bf16 rounding through 12 layers               1.91e-6
///   a row rotated 10% toward another model   cosine <= 0.9943
///   an unrelated model's row                 cosine in [-0.16, 0.21]
/// ```
///
/// 0.9999 therefore accepts the bf16 case with 52x headroom and accepts
/// Gaussian jitter up to ~1.3e-2 relative, thirteen times the bf16
/// magnitude; it refuses a 3e-2 relative difference with 5.6x margin, a
/// related model rotated 10% away by 57x, and an unrelated model by 0.79 of
/// cosine. What could not be measured without a live endpoint is the real
/// spread of a batch-shape-dependent self-hosted kernel; 1.3e-2 relative is
/// the budget it has.
pub const IDENTITY_COSINE_FLOOR: f64 = 0.9999;

/// The NAME of a vector space: a tagged 16-byte digest, and what the model
/// fingerprint hashes. A deployment's space is named by
/// [`VectorSpaceIdentity::declared`]; a measured answer is named by
/// [`VectorSpaceReference::identity`] so a refusal can print it. Two
/// endpoints are compared by cosine, never by comparing these names: a name
/// identifies the set an arena bound, not an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorSpaceIdentity(String);

impl VectorSpaceIdentity {
    /// The identity as it is hashed into the model fingerprint.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The name a deployment gives its vector space before any endpoint has
    /// answered: `declared:` and thirty-two lowercase hexadecimal digits of a
    /// digest over the configured model and width.
    ///
    /// A name, not a measurement. The arena binds the fingerprint derived
    /// from it when a shard opens, which is before the startup probe has
    /// answered; what the endpoint actually serves is held to the recorded
    /// reference rows by cosine, never by this string.
    #[must_use]
    pub fn declared(model: &str, dimensions: u32) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"vector-space-declared:");
        hasher.update(&(model.len() as u64).to_le_bytes());
        hasher.update(model.as_bytes());
        hasher.update(&dimensions.to_le_bytes());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(32);
        for byte in &digest.as_bytes()[..16] {
            write!(&mut hex, "{byte:02x}").expect("writing to a String cannot fail");
        }
        Self(format!("declared:{hex}"))
    }

    /// The identity a deployment recorded when it bound its vector space.
    ///
    /// `None` unless `recorded` is the exact form [`Self::declared`]
    /// produces: `declared:` and thirty-two lowercase hexadecimal digits. An
    /// arena's sixteen bytes are derived from this string, so a record that
    /// is not one is refused rather than taken.
    #[must_use]
    pub fn recorded(recorded: &str) -> Option<Self> {
        let digits = recorded.strip_prefix("declared:")?;
        if digits.len() != 32
            || !digits
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        {
            return None;
        }
        Some(Self(recorded.to_owned()))
    }
}

impl fmt::Display for VectorSpaceIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Why a set of rows reduces to no identity.
///
/// None of these is transient: the same endpoint answers the same way on a
/// retry, and no variant carries a credential.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdentityError {
    /// The endpoint answered a different number of rows than it was given
    /// inputs, so no row can be attributed to a text.
    RowCount { expected: usize, got: usize },
    /// Two rows of one response have different widths.
    LaneCount {
        row: usize,
        expected: usize,
        got: usize,
    },
    /// A row carries no width at all.
    NoLanes,
    /// A row has no direction: a non-finite lane, or every lane zero.
    Undirected { row: usize },
}

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowCount { expected, got } => write!(
                f,
                "an embeddings response carried {got} rows for {expected} probe inputs"
            ),
            Self::LaneCount { row, expected, got } => write!(
                f,
                "row {row} of an embeddings response is {got} lanes wide where row 0 is {expected}"
            ),
            Self::NoLanes => f.write_str("an embeddings response carried a row of no lanes"),
            Self::Undirected { row } => write!(
                f,
                "row {row} of an embeddings response has no direction: a non-finite lane, \
                 or every lane zero"
            ),
        }
    }
}
impl std::error::Error for IdentityError {}

/// The rows an endpoint answered the probe with, L2-normalised: the vector
/// space itself rather than a digest of it.
///
/// A deployment stores the set its first boot measured and compares every
/// later answer against it by cosine, so an endpoint whose kernel, batch
/// shape or precision moves the low bits stays the same space.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorSpaceReference {
    lanes: usize,
    rows: Vec<Vec<f32>>,
}

impl VectorSpaceReference {
    /// Reduce one response to the space its rows live in.
    ///
    /// `rows` are the endpoint's answers to [`IDENTITY_PROBE_INPUTS`], in that
    /// order. Each row is L2-normalised, because that is the vector Brain
    /// stores: an endpoint serving a model's rows at another scale serves the
    /// same space.
    ///
    /// # Errors
    /// Every variant of [`IdentityError`].
    pub fn measure(rows: &[Vec<f32>]) -> Result<Self, IdentityError> {
        if rows.len() != IDENTITY_PROBE_INPUTS.len() {
            return Err(IdentityError::RowCount {
                expected: IDENTITY_PROBE_INPUTS.len(),
                got: rows.len(),
            });
        }
        let lanes = rows[0].len();
        if lanes == 0 {
            return Err(IdentityError::NoLanes);
        }
        for (i, row) in rows.iter().enumerate() {
            if row.len() != lanes {
                return Err(IdentityError::LaneCount {
                    row: i,
                    expected: lanes,
                    got: row.len(),
                });
            }
        }
        let mut normalised = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let norm = row
                .iter()
                .map(|&lane| (lane as f64) * (lane as f64))
                .sum::<f64>()
                .sqrt();
            if !norm.is_finite() || norm <= 0.0 {
                return Err(IdentityError::Undirected { row: i });
            }
            normalised.push(
                row.iter()
                    .map(|&lane| (lane as f64 / norm) as f32)
                    .collect(),
            );
        }
        Ok(Self {
            lanes,
            rows: normalised,
        })
    }

    /// Lanes every row in this set is wide.
    #[must_use]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// The normalised rows, in probe-input order.
    #[must_use]
    pub fn rows(&self) -> &[Vec<f32>] {
        &self.rows
    }

    /// The name this set is known by: what the model fingerprint hashes, and
    /// what a refusal prints.
    ///
    /// A digest of the stored bytes, so the name of a bound set never changes.
    /// It is not a comparison: two answers from one endpoint differ in their
    /// low bits and have different names, which is why the comparison is
    /// [`Self::compare`].
    #[must_use]
    pub fn identity(&self) -> VectorSpaceIdentity {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"vector-space-reference:");
        hasher.update(b"lanes:");
        hasher.update(&(self.lanes as u64).to_le_bytes());
        hasher.update(b"rows:");
        hasher.update(&(self.rows.len() as u64).to_le_bytes());
        for row in &self.rows {
            hasher.update(b"row:");
            for &lane in row {
                hasher.update(&lane.to_le_bytes());
            }
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(32);
        for byte in &digest.as_bytes()[..16] {
            write!(&mut hex, "{byte:02x}").expect("writing to a String cannot fail");
        }
        VectorSpaceIdentity(format!("measured:{hex}"))
    }

    /// How this set and `other` compare.
    ///
    /// Every row is compared with the row at its own index, because the arena
    /// slot, the HNSW and every distance read lane `i` against lane `i` of the
    /// answer to input `i`. The weakest row decides.
    #[must_use]
    pub fn compare(&self, other: &Self) -> SpaceAgreement {
        if self.lanes != other.lanes {
            return SpaceAgreement::Width {
                expected: self.lanes,
                got: other.lanes,
            };
        }
        let (row, min) = self
            .rows
            .iter()
            .enumerate()
            .map(|(i, r)| (i, row_cosine(r, &other.rows[i])))
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .expect("a measured reference has rows");
        if min >= IDENTITY_COSINE_FLOOR {
            SpaceAgreement::Same { worst_cosine: min }
        } else {
            SpaceAgreement::Different { row, cosine: min }
        }
    }
}

/// How two measured sets of rows compare.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpaceAgreement {
    /// Every row points within [`IDENTITY_COSINE_FLOOR`] of its counterpart,
    /// so the two sets are one space and their rows are interchangeable.
    /// Carries the weakest row's cosine.
    Same { worst_cosine: f64 },
    /// One row points somewhere else, so the two sets are two spaces and an
    /// arena bound by one refuses the other.
    Different { row: usize, cosine: f64 },
    /// The sets are not the same width, so no row has a counterpart.
    Width { expected: usize, got: usize },
}

impl fmt::Display for SpaceAgreement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
        Self::Same { worst_cosine } => write!(f, "every row agrees, weakest cosine {worst_cosine:.9}"),
        Self::Different { row, cosine } => write!(f, "row {row} points elsewhere: cosine {cosine:.9}, below the floor {IDENTITY_COSINE_FLOOR}"),
        Self::Width { expected, got } => write!(f, "{got} lanes where the bound space is {expected}"),
    }
    }
}

impl SpaceAgreement {
    /// Whether the two sets are one space.
    #[must_use]
    pub fn is_same(&self) -> bool {
        matches!(self, Self::Same { .. })
    }
}

/// Cosine of two rows.
///
/// Accumulated in f64. Over 384 lanes an f32 accumulation costs up to
/// 1.19e-7 of cosine on a row compared with itself, which is a fifth of the
/// 6.17e-7 the bf16 case itself spends; f64 costs 2.22e-16.
pub fn row_cosine(a: &[f32], b: &[f32]) -> f64 {
    let (dot, norm_a, norm_b) = a
        .iter()
        .zip(b)
        .fold((0.0, 0.0, 0.0), |(d, na, nb), (&a, &b)| {
            let a = a as f64;
            let b = b as f64;
            (d + a * b, na + a * a, nb + b * b)
        });
    dot / (norm_a.sqrt() * norm_b.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A deterministic unit-length row. Unit length because every magnitude in
    /// these tests is stated relative to the lane standard deviation of a
    /// normalised row, `1 / sqrt(lanes)`.
    fn row(mut seed: u64, lanes: usize) -> Vec<f32> {
        let raw: Vec<f32> = (0..lanes)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed as f64 / u64::MAX as f64 * 2.0 - 1.0) as f32
            })
            .collect();
        let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
        raw.iter().map(|v| v / norm).collect()
    }
    fn rows(seed: u64, lanes: usize) -> Vec<Vec<f32>> {
        (0..IDENTITY_PROBE_INPUTS.len())
            .map(|i| row(seed + i as u64, lanes))
            .collect()
    }
    fn jittered(rows: &[Vec<f32>], relative: f32, mut seed: u64) -> Vec<Vec<f32>> {
        rows.iter()
            .map(|row| {
                let magnitude = relative / (row.len() as f32).sqrt();
                row.iter()
                    .map(|&lane| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let offset = (seed as f64 / u64::MAX as f64 * 2.0 - 1.0) as f32 * magnitude;
                        lane + offset
                    })
                    .collect()
            })
            .collect()
    }
    /// Round every lane through bfloat16 and back: the precision a
    /// self-hosted kernel serves at.
    fn bf16(rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
        rows.iter()
            .map(|row| {
                row.iter()
                    .map(|&lane| {
                        let b = lane.to_bits();
                        let lsb = (b >> 16) & 1;
                        f32::from_bits(b.wrapping_add(0x7fff + lsb) & 0xffff_0000)
                    })
                    .collect()
            })
            .collect()
    }

    /// Two equal measured answers compare as one space and have one name.
    #[test]
    fn two_endpoints_returning_one_answer_are_one_space() {
        let a = VectorSpaceReference::measure(&rows(1, 384)).unwrap();
        let b = VectorSpaceReference::measure(&rows(1, 384)).unwrap();
        assert!(a.compare(&b).is_same());
        assert_eq!(a.identity(), b.identity());
    }
    /// Two different measured answers compare as two spaces and have two names.
    #[test]
    fn two_endpoints_returning_different_answers_are_two_spaces() {
        let a = VectorSpaceReference::measure(&rows(1, 384)).unwrap();
        let b = VectorSpaceReference::measure(&rows(2, 384)).unwrap();
        assert!(matches!(a.compare(&b), SpaceAgreement::Different { .. }));
        assert_ne!(a.identity(), b.identity());
    }
    /// A bfloat16 endpoint compares as the same space while carrying a different name.
    #[test]
    fn a_bf16_endpoint_is_the_same_space() {
        let base = rows(3, 384);
        let a = VectorSpaceReference::measure(&bf16(&base)).unwrap();
        let b = VectorSpaceReference::measure(&base).unwrap();
        match a.compare(&b) {
            SpaceAgreement::Same { worst_cosine } => {
                assert!(worst_cosine >= IDENTITY_COSINE_FLOOR);
                assert!(1.0 - worst_cosine < 1e-5);
            }
            x => panic!("{x:?}"),
        }
        assert_ne!(a.identity(), b.identity());
    }
    /// A one-part-in-a-thousand jitter compares as the same space.
    #[test]
    fn an_endpoint_jittering_one_part_in_a_thousand_is_the_same_space() {
        for s in 0..40_u64 {
            let base = rows(100 + s * 7, 384);
            let a = VectorSpaceReference::measure(&base).unwrap();
            for j in [10_u64, 11] {
                let b = VectorSpaceReference::measure(&jittered(&base, 1e-3, j + s)).unwrap();
                assert!(b.compare(&a).is_same(), "base {s}, jitter {j}");
            }
        }
    }
    /// A three-percent model-scale difference compares as another space.
    #[test]
    fn a_model_scale_difference_is_another_space() {
        let base = rows(4, 384);
        let a = VectorSpaceReference::measure(&base).unwrap();
        let b = VectorSpaceReference::measure(&jittered(&base, 3e-2, 20)).unwrap();
        assert!(matches!(b.compare(&a), SpaceAgreement::Different { .. }));
    }
    /// The frozen floor lies between the bfloat16 case and the three-percent case.
    #[test]
    fn the_floor_sits_between_the_two() {
        let base = rows(41, 384);
        let a = VectorSpaceReference::measure(&base).unwrap();
        let b = VectorSpaceReference::measure(&bf16(&base)).unwrap();
        let c = VectorSpaceReference::measure(&jittered(&base, 3e-2, 20)).unwrap();
        let low = match b.compare(&a) {
            SpaceAgreement::Same { worst_cosine } => 1.0 - worst_cosine,
            x => panic!("{x:?}"),
        };
        let high = match c.compare(&a) {
            SpaceAgreement::Different { cosine, .. } => 1.0 - cosine,
            x => panic!("{x:?}"),
        };
        assert!(1.0 - IDENTITY_COSINE_FLOOR > low);
        assert!(1.0 - IDENTITY_COSINE_FLOOR < high);
        assert_eq!(IDENTITY_COSINE_FLOOR, 0.9999);
    }
    /// Rescaling every answer preserves the measured space but changes its name.
    #[test]
    fn a_rescaled_answer_is_the_same_space() {
        let base = rows(5, 384);
        let scaled: Vec<Vec<f32>> = base
            .iter()
            .map(|r| r.iter().map(|v| v * 7.25).collect())
            .collect();
        let a = VectorSpaceReference::measure(&scaled).unwrap();
        let b = VectorSpaceReference::measure(&base).unwrap();
        assert!(a.compare(&b).is_same());
        assert_ne!(a.identity(), b.identity());
    }
    /// Swapping probe rows changes the measured space.
    #[test]
    fn the_order_of_the_rows_is_part_of_the_space() {
        let base = rows(6, 384);
        let mut x = base.clone();
        x.swap(0, 1);
        let a = VectorSpaceReference::measure(&x).unwrap();
        let b = VectorSpaceReference::measure(&base).unwrap();
        assert!(matches!(a.compare(&b), SpaceAgreement::Different { .. }));
    }
    /// Swapping lanes changes the measured space without changing row norm.
    #[test]
    fn the_order_of_the_lanes_is_part_of_the_space() {
        let base = rows(11, 384);
        let mut x = base.clone();
        x[1].swap(0, 1);
        let a = VectorSpaceReference::measure(&x).unwrap();
        let b = VectorSpaceReference::measure(&base).unwrap();
        assert!(matches!(a.compare(&b), SpaceAgreement::Different { .. }));
        assert_eq!(
            x[1].iter().map(|v| v * v).sum::<f32>(),
            base[1].iter().map(|v| v * v).sum::<f32>(),
            "a permutation must not change the row's norm, or the test proves nothing"
        );
    }
    /// A width difference produces a width agreement rather than a row comparison.
    #[test]
    fn a_width_difference_is_another_space() {
        let a = VectorSpaceReference::measure(&rows(7, 384)).unwrap();
        let b = VectorSpaceReference::measure(&rows(7, 768)).unwrap();
        assert_eq!(
            a.compare(&b),
            SpaceAgreement::Width {
                expected: 384,
                got: 768
            }
        );
    }
    /// Comparing a measured set with itself produces cosine one.
    #[test]
    fn a_row_compared_with_itself_is_cosine_one() {
        let a = VectorSpaceReference::measure(&rows(12, 384)).unwrap();
        match a.compare(&a) {
            SpaceAgreement::Same { worst_cosine } => assert!((1.0 - worst_cosine).abs() < 1e-12),
            x => panic!("{x:?}"),
        }
    }
    /// An unrelated model is refused and its disagreement renders as cosine.
    #[test]
    fn an_unrelated_model_is_refused_with_its_cosine_named() {
        let a = VectorSpaceReference::measure(&rows(13, 384)).unwrap();
        let b = VectorSpaceReference::measure(&rows(777, 384)).unwrap();
        let x = a.compare(&b);
        match x {
            SpaceAgreement::Different { cosine, .. } => assert!(cosine < 0.5),
            y => panic!("{y:?}"),
        }
        assert!(x.to_string().contains("cosine"));
    }
    /// A response with the wrong number of rows measures nothing.
    #[test]
    fn a_response_whose_rows_do_not_match_the_inputs_measures_nothing() {
        for n in [0usize, 1, 2, 4] {
            let response: Vec<Vec<f32>> = (0..n).map(|_| row(10, 384)).collect();
            assert_eq!(
                VectorSpaceReference::measure(&response),
                Err(IdentityError::RowCount {
                    expected: IDENTITY_PROBE_INPUTS.len(),
                    got: n
                })
            );
        }
    }
    /// Rows of unequal width measure nothing.
    #[test]
    fn rows_of_unequal_width_measure_nothing() {
        let mut base = rows(8, 384);
        base[1].truncate(383);
        assert_eq!(
            VectorSpaceReference::measure(&base),
            Err(IdentityError::LaneCount {
                row: 1,
                expected: 384,
                got: 383
            })
        );
    }
    /// A response whose first row has no lanes measures nothing.
    #[test]
    fn a_row_of_no_lanes_measures_nothing() {
        let x = vec![Vec::new(), Vec::new(), Vec::new()];
        assert_eq!(
            VectorSpaceReference::measure(&x),
            Err(IdentityError::NoLanes)
        );
    }
    /// A row without a finite direction measures nothing.
    #[test]
    fn a_row_with_no_direction_measures_nothing() {
        for bad in [
            vec![0.0; 384],
            {
                let mut r = row(9, 384);
                r[0] = f32::NAN;
                r
            },
            {
                let mut r = row(9, 384);
                r[0] = f32::INFINITY;
                r
            },
        ] {
            let mut x = rows(9, 384);
            x[1] = bad;
            assert_eq!(
                VectorSpaceReference::measure(&x),
                Err(IdentityError::Undirected { row: 1 })
            );
        }
    }
    /// The comparison resolves a deficit far below what a single-precision
    /// accumulation over 384 lanes can represent: a jitter of one part in a
    /// hundred thousand costs about 6e-11 of cosine, and the comparison
    /// reports a deficit in that range rather than the accumulation's own
    /// noise.
    #[test]
    fn the_comparison_resolves_a_deficit_below_single_precision_noise() {
        for seed in 0..40_u64 {
            let base = rows(200 + seed * 7, 384);
            let a = VectorSpaceReference::measure(&base).expect("a space");
            let b =
                VectorSpaceReference::measure(&jittered(&base, 1e-5, 31 + seed)).expect("a space");
            match a.compare(&b) {
                SpaceAgreement::Same { worst_cosine } => {
                    let deficit = 1.0 - worst_cosine;
                    assert!(
                        deficit > 0.0,
                        "seed {seed}: a jittered row cannot be closer than identical: {deficit:e}"
                    );
                    assert!(
                        deficit < 1e-9,
                        "seed {seed}: the deficit is the jitter, not the accumulation: {deficit:e}"
                    );
                }
                x => panic!("seed {seed}: {x:?}"),
            }
        }
    }

    /// A measured set stores unit-length rows, which is the vector Brain
    /// stores and the form the bound set is persisted in.
    #[test]
    fn a_measured_set_stores_unit_length_rows() {
        let scaled: Vec<Vec<f32>> = rows(14, 384)
            .iter()
            .map(|r| r.iter().map(|v| v * 1234.5).collect())
            .collect();
        let measured = VectorSpaceReference::measure(&scaled).expect("a space");
        assert_eq!(measured.lanes(), 384);
        assert_eq!(measured.rows().len(), IDENTITY_PROBE_INPUTS.len());
        for row in measured.rows() {
            let norm = row
                .iter()
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-6,
                "a stored row is unit length: {norm}"
            );
        }
    }

    /// An identity renders as a tagged lowercase hexadecimal digest.
    #[test]
    fn an_identity_renders_as_a_tagged_hex_digest() {
        let id = VectorSpaceReference::measure(&rows(10, 384))
            .unwrap()
            .identity();
        assert!(id.as_str().starts_with("measured:"));
        assert_eq!(id.as_str().len(), "measured:".len() + 32);
        assert!(id.as_str()["measured:".len()..]
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_eq!(id.to_string(), id.as_str());
    }

    /// A recorded identity reads back only in the form a declaration
    /// produces, so a hand-edited record cannot name a space.
    #[test]
    fn only_a_declared_name_reads_back_as_a_recorded_identity() {
        let declared = VectorSpaceIdentity::declared("text-embedding-3-small", 1024);
        assert_eq!(
            VectorSpaceIdentity::recorded(declared.as_str()).expect("a recorded identity"),
            declared
        );
        let measured = VectorSpaceReference::measure(&rows(15, 384))
            .expect("a space")
            .identity();
        for bad in [
            "",
            "declared:",
            "declared:0123456789abcdef",
            "declared:0123456789ABCDEF0123456789abcdef",
            "declared:0123456789abcdef0123456789abcdefg",
            measured.as_str(),
            "0123456789abcdef0123456789abcdef",
        ] {
            assert!(
                VectorSpaceIdentity::recorded(bad).is_none(),
                "{bad} is not a recorded identity"
            );
        }
    }

    /// The declared name depends on the model and the width and nothing
    /// else, so every boot of one configuration names the same space.
    #[test]
    fn a_declared_name_is_fixed_by_model_and_width() {
        let a = VectorSpaceIdentity::declared("text-embedding-3-small", 1024);
        assert_eq!(
            a,
            VectorSpaceIdentity::declared("text-embedding-3-small", 1024)
        );
        assert_ne!(
            a,
            VectorSpaceIdentity::declared("text-embedding-3-large", 1024)
        );
        assert_ne!(
            a,
            VectorSpaceIdentity::declared("text-embedding-3-small", 512)
        );
    }
}
