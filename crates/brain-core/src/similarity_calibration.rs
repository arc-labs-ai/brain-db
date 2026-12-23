//! A space's own measure of how similar two arbitrary items are.
//!
//! A similarity score (an embedding cosine, a trigram Jaccard) means nothing
//! on its own: one model puts unrelated texts at 0.2, another at 0.7. A score
//! is evidence only when it lies above the scores the same space reaches
//! between arbitrary pairs of its own items.
//!
//! A [`SimilarityCalibration`] holds a uniform sample of [`SAMPLE`] such
//! pair scores for one (space generation, embedding model, population). Its
//! bar is the sample's maximum: the distribution-free upper 95% confidence
//! bound of the arbitrary-pair distribution's 95th percentile, since
//! `P(max of n < q95) = 0.95^n` and [`SAMPLE`] is the least `n` with
//! `0.95^n <= 0.05`. An arbitrary pair clears the bar with probability
//! `1 / (SAMPLE + 1)`.
//!
//! - A score is [`SimilarityJudgement::Related`] only when it is strictly
//!   above the bar, so every decision compares scores and is unchanged by any
//!   strictly increasing rescale of them.
//! - Until [`SAMPLE`] pairs are measured the calibration is
//!   [`SimilarityJudgement::Uncalibrated`] and no score is related: a caller
//!   decides on exact or structural evidence alone.
//! - The sample is Vitter's reservoir (Algorithm R) driven by a caller's
//!   deterministic draw, so replaying the same observations rebuilds the same
//!   sample. It never holds more than [`SAMPLE`] scores.

/// Arbitrary-pair scores a calibration holds: the least `n` with
/// `LEVEL^n <= 1 - LEVEL` at the one-sided level `LEVEL = 0.95` of every
/// similarity decision (the recall relevance judge's prediction level), so
/// the maximum of `n` pairs bounds the `LEVEL` quantile from above with
/// confidence `LEVEL`: `ceil(ln 0.05 / ln 0.95)`.
pub const SAMPLE: usize = 59;

/// Encoded bytes of the largest calibration: count, sample length, scores.
pub const MAX_ENCODED_LEN: usize = 8 + 1 + 4 * SAMPLE;

/// The kind of pair a calibration measures. Scores of different score
/// functions or text kinds never share a sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SimilarityPopulation {
    /// The cosine between two memories' text vectors.
    MemoryText,
    /// The cosine between two entity-name vectors.
    EntityName,
    /// The trigram Jaccard between two entity names.
    NameTrigram,
    /// The cosine between two predicate-name vectors.
    Predicate,
}

impl SimilarityPopulation {
    pub fn to_byte(self) -> u8 {
        match self {
            Self::MemoryText => 0,
            Self::EntityName => 1,
            Self::NameTrigram => 2,
            Self::Predicate => 3,
        }
    }

    pub fn from_byte(byte: u8) -> Option<Self> {
        Some(match byte {
            0 => Self::MemoryText,
            1 => Self::EntityName,
            2 => Self::NameTrigram,
            3 => Self::Predicate,
            _ => return None,
        })
    }
}

/// What a calibration says about one score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimilarityJudgement {
    /// Above every sampled arbitrary pair.
    Related,
    /// At or below some sampled arbitrary pair.
    Unrelated,
    /// Fewer than [`SAMPLE`] pairs measured: the score decides nothing.
    Uncalibrated,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CalibrationDecodeError {
    #[error("similarity calibration encoding is invalid")]
    Encoding,
}

/// A uniform sample of one population's arbitrary-pair scores.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SimilarityCalibration {
    observed: u64,
    sample: Vec<f32>,
}

impl SimilarityCalibration {
    /// A calibration that has measured nothing.
    pub fn cold() -> Self {
        Self::default()
    }

    /// Adds one arbitrary-pair score. `draw` is a deterministic value the
    /// caller derives from the pair's identity, never from its score. A
    /// non-finite score is ignored.
    pub fn observe(&mut self, score: f32, draw: u64) {
        if !score.is_finite() {
            return;
        }
        if self.sample.len() < SAMPLE {
            self.sample.push(score);
        } else {
            let slot = draw % (self.observed + 1);
            if let Ok(slot) = usize::try_from(slot) {
                if let Some(held) = self.sample.get_mut(slot) {
                    *held = score;
                }
            }
        }
        self.observed += 1;
    }

    /// Arbitrary pairs observed in total.
    pub fn observed(&self) -> u64 {
        self.observed
    }

    /// Pairs still needed before any score decides.
    pub fn deficit(&self) -> usize {
        SAMPLE - self.sample.len()
    }

    /// The bar a related score must exceed; `None` while uncalibrated.
    pub fn bar(&self) -> Option<f32> {
        (self.sample.len() == SAMPLE).then(|| self.sample.iter().copied().fold(f32::MIN, f32::max))
    }

    pub fn judge(&self, score: f32) -> SimilarityJudgement {
        match self.bar() {
            None => SimilarityJudgement::Uncalibrated,
            Some(bar) if score > bar => SimilarityJudgement::Related,
            Some(_) => SimilarityJudgement::Unrelated,
        }
    }

    /// Whether `score` is evidence of relatedness; never while uncalibrated.
    pub fn related(&self, score: f32) -> bool {
        self.judge(score) == SimilarityJudgement::Related
    }

    /// Count, sample length and scores, big-endian.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 1 + 4 * self.sample.len());
        out.extend_from_slice(&self.observed.to_be_bytes());
        out.push(self.sample.len() as u8);
        for score in &self.sample {
            out.extend_from_slice(&score.to_bits().to_be_bytes());
        }
        out
    }

    /// Decodes [`Self::encode`]'s bytes; a sample whose length is not
    /// `min(observed, SAMPLE)`, or that holds a non-finite score, is refused.
    pub fn decode(bytes: &[u8]) -> Result<Self, CalibrationDecodeError> {
        let bad = CalibrationDecodeError::Encoding;
        let (observed, rest) = bytes.split_first_chunk::<8>().ok_or(bad.clone())?;
        let observed = u64::from_be_bytes(*observed);
        let (len, rest) = rest.split_first().ok_or(bad.clone())?;
        let len = usize::from(*len);
        let expected = usize::try_from(observed).map_or(SAMPLE, |o| o.min(SAMPLE));
        if len != expected || rest.len() != 4 * len {
            return Err(bad);
        }
        let mut sample = Vec::with_capacity(len);
        for chunk in rest.as_chunks::<4>().0 {
            let score = f32::from_bits(u32::from_be_bytes(*chunk));
            if !score.is_finite() {
                return Err(bad);
            }
            sample.push(score);
        }
        Ok(Self { observed, sample })
    }
}

/// A deterministic draw for the `index`-th pair a record samples for `a`
/// under `b`: the SplitMix64 finalizer over both ids and the index.
pub fn pair_draw(a: [u8; 16], b: [u8; 16], index: u32) -> u64 {
    let fold = |bytes: [u8; 16]| {
        let (high, low) = bytes.split_at(8);
        let high = u64::from_be_bytes(high.try_into().unwrap_or_default());
        let low = u64::from_be_bytes(low.try_into().unwrap_or_default());
        high ^ low.rotate_left(32)
    };
    let mut z = fold(a)
        .wrapping_add(fold(b).rotate_left(17))
        .wrapping_add(u64::from(index).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A 16-byte key drawn like [`pair_draw`], for choosing a stored row.
pub fn pair_key(a: [u8; 16], b: [u8; 16], index: u32) -> [u8; 16] {
    let high = pair_draw(a, b, index.wrapping_mul(2));
    let low = pair_draw(a, b, index.wrapping_mul(2).wrapping_add(1));
    let mut key = [0u8; 16];
    key[..8].copy_from_slice(&high.to_be_bytes());
    key[8..].copy_from_slice(&low.to_be_bytes());
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The one-sided level [`SAMPLE`] is derived at.
    const LEVEL: f64 = 0.95;

    fn filled(scores: &[f32]) -> SimilarityCalibration {
        let mut calibration = SimilarityCalibration::cold();
        for (index, score) in (0u32..).zip(scores) {
            calibration.observe(*score, pair_draw([1; 16], [2; 16], index));
        }
        calibration
    }

    #[test]
    fn sample_is_the_least_whose_maximum_bounds_the_level_quantile() {
        let least = (1u32..)
            .find(|n| LEVEL.powi(*n as i32) <= 1.0 - LEVEL)
            .expect("a finite sample bounds the quantile");
        assert_eq!(SAMPLE, least as usize);
        assert!(LEVEL.powi(SAMPLE as i32 - 1) > 1.0 - LEVEL);
    }

    proptest! {
        /// Swapping the embedding model for one whose scores are any strictly
        /// increasing map of these gives the same decision for every pair.
        #[test]
        fn decisions_are_invariant_to_a_monotone_rescale_of_scores(
            grid in prop::collection::vec(-1000i32..=1000, 0..300),
            probe_grid in prop::collection::vec(-1000i32..=1000, 1..40),
            scale in 0.01f32..4.0,
            shift in -3.0f32..3.0,
            cubic in any::<bool>(),
        ) {
            let rescale = |x: f32| {
                let x = f64::from(x);
                let y = if cubic { x * x * x + x } else { x };
                (y * f64::from(scale) + f64::from(shift)) as f32
            };
            let on_grid = |step: i32| step as f32 / 1000.0;
            let scores: Vec<f32> = grid.into_iter().map(on_grid).collect();
            let probes: Vec<f32> = probe_grid.into_iter().map(on_grid).collect();
            let base = filled(&scores);
            let rescaled = filled(&scores.iter().map(|s| rescale(*s)).collect::<Vec<_>>());
            for probe in probes {
                prop_assert_eq!(base.judge(probe), rescaled.judge(rescale(probe)));
            }
        }

        /// Before the sample is full no score, however high, is related.
        #[test]
        fn a_cold_calibration_never_relates_on_similarity_alone(
            scores in prop::collection::vec(-1.0f32..1.0, 0..SAMPLE),
            probe in prop::num::f32::ANY,
        ) {
            let calibration = filled(&scores);
            prop_assert_eq!(calibration.judge(probe), SimilarityJudgement::Uncalibrated);
            prop_assert!(!calibration.related(probe));
            prop_assert!(!calibration.related(f32::MAX));
        }

        /// Any number of observations leaves at most SAMPLE scores and at most
        /// MAX_ENCODED_LEN bytes, and the encoding round-trips.
        #[test]
        fn a_calibration_stays_bounded_and_round_trips(
            scores in prop::collection::vec(-1.0f32..1.0, 0..2_000),
        ) {
            let calibration = filled(&scores);
            prop_assert_eq!(calibration.sample.len(), scores.len().min(SAMPLE));
            prop_assert_eq!(calibration.observed(), scores.len() as u64);
            let bytes = calibration.encode();
            prop_assert!(bytes.len() <= MAX_ENCODED_LEN);
            prop_assert_eq!(SimilarityCalibration::decode(&bytes), Ok(calibration));
        }

        /// One observation touches at most one sample slot: the update is
        /// constant work whatever the space holds.
        #[test]
        fn one_observation_changes_at_most_one_held_score(
            scores in prop::collection::vec(-1.0f32..1.0, SAMPLE..400),
            next in -1.0f32..1.0,
            draw in any::<u64>(),
        ) {
            let before = filled(&scores);
            let mut after = before.clone();
            after.observe(next, draw);
            let changed = before.sample.iter().zip(&after.sample).filter(|(a, b)| a != b).count();
            prop_assert!(changed <= 1);
            prop_assert_eq!(after.sample.len(), SAMPLE);
        }
    }

    #[test]
    fn a_full_calibration_relates_only_scores_above_every_held_pair() {
        let scores: Vec<f32> = (0..SAMPLE).map(|i| i as f32 / SAMPLE as f32).collect();
        let calibration = filled(&scores);
        let bar = calibration.bar().expect("full");
        assert_eq!(calibration.judge(bar), SimilarityJudgement::Unrelated);
        assert_eq!(
            calibration.judge(f32::from_bits(bar.to_bits() + 1)),
            SimilarityJudgement::Related
        );
    }

    #[test]
    fn decoding_refuses_a_sample_that_disagrees_with_its_count() {
        let mut bytes = filled(&[0.1, 0.2]).encode();
        bytes[7] = 3;
        assert!(SimilarityCalibration::decode(&bytes).is_err());
        assert!(SimilarityCalibration::decode(&[]).is_err());
    }
}
