//! Whether a recall found anything that answers its cue.
//!
//! Rank fusion orders candidates and says nothing about whether any of them
//! answers: an unrelated cue still has a best candidate. Each hit therefore
//! carries evidence judged against the space's own statistics, and a passage
//! recall none of whose hits holds evidence answers no match.
//!
//! - **Memory evidence** compares the cue's cosine to the hit's memory with
//!   two populations the space measures from its own answered questions: the
//!   cosine of a question to the memory it was generated from, which it
//!   answers, and to the other memories, which it does not.
//! - **Question evidence** compares the cue's cosine to the hit's closest
//!   answered question with the cosine between two questions of one memory
//!   and, as the population that does not answer, the cosine between
//!   questions of different memories and between a memory's question and its
//!   contrast questions: questions on subjects the memory does not mention,
//!   proposed with its answered questions when it was derived. A space
//!   therefore measures both question populations from its first memory.
//! - **Statement evidence** compares the cue's cosine to the hit's closest
//!   stored statement with the cosine between an answered question and a
//!   statement of the memory it was generated from, which it answers, and,
//!   as the population that does not answer, the cosine between a memory's
//!   contrast question and that memory's statements and between a question
//!   and other memories' statements. Every pair is a question against a
//!   statement, as the cue against the hit's statement is. Every sampled
//!   question pairs with every statement of its memory, so a memory of two
//!   statements measures two answering pairs from one question, and a memory
//!   with no question of its own is judged on the pairs the space's other
//!   memories measured.
//! - **Term evidence** is the share of the cue's relevance weight the hit's
//!   text and matched question hold ([`WeightedCue::coverage`]). Each term's
//!   weight is its Robertson–Spärck Jones log-odds of relevance in this
//!   space, so the share is already measured on the space's own statistics;
//!   a hit holding half the cue's weight or more holds at least as much of
//!   the cue's evidence as it lacks. That is the definition of term evidence,
//!   the same equal split the cosine scales decide at.
//! - A hit the reverse index admitted holds a fact whose resolved subject and
//!   relation the cue names, and that is evidence on its own.
//!
//! Every population is measured from a sample chosen by stored ids
//! ([`super::ResidentHypeVectors::sample`]) and from memories in key order,
//! so every read of one stored state judges with the same populations.
//!
//! Cosines are compared at the statement-vector width, where answered
//! questions are stored. A cosine is evidence when it is at least as typical
//! of the population that answers as of the population that does not: the
//! share of answering pairs at or below it reaches the share of other pairs
//! at or above it, the point where both populations are misjudged equally
//! often. Each share is read from a Gaussian kernel estimate of its
//! population ([`CosineScale::confidence`]), so a cosine between two
//! populations that do not overlap is judged by how far it lies from each,
//! however few pairs each holds. A hit's confidence scales each kind of
//! evidence so that one half is that decision point and takes the largest; a structured hit has
//! confidence one. A recall is a match when a hit's confidence reaches one
//! half.
//!
//! A recall is no match only when the space measured at least one pair of
//! cosine populations and every hit is refuted: no measured cosine of the
//! hit, on any scale, could belong to the answering population. A cosine is refuted when it
//! lies below that population's one-sided 95% lower prediction bound
//! ([`CosineScale::refutes`]), the Student-t bound for one more pair drawn
//! from a normal population whose mean and spread are both estimated from the
//! pairs measured. The bound widens as the sample shrinks, so a space of one
//! memory and two answered questions refutes only a cosine far below its
//! answering pair, and a scale with fewer than three pairs refutes nothing.
//! A recall whose hits are neither matched nor refuted is unjudged and keeps
//! its hits: the evidence cannot separate them.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_protocol::ops::memory::{
    RecallRelevanceWire, RecallTraceCosineScale, RecallTraceHitEvidence, RecallTraceRelevance,
};

use super::cue_terms::WeightedCue;
use crate::executor::resident_space_vectors::SampledQuestion;
use crate::executor::{reduce, QuantizedVector, StatementVectorWidth};

/// Answered questions one recall samples to measure the space's populations.
pub const QUESTION_SAMPLE: usize = 128;
/// Question-to-other-memory cosines one recall measures, and likewise
/// question-to-other-memory-statement cosines.
const UNRELATED_PAIRS: usize = 4096;
/// Statements read for one memory.
pub const STATEMENTS_PER_MEMORY: usize = 16;
/// Statements the statement populations read across the sampled memories;
/// the memory that reaches it is read whole.
pub const STATEMENT_SAMPLE: usize = 256;

/// The confidence at which a hit is evidence that the recall answers.
const DECISION: f32 = 0.5;

/// Two populations of cosines: pairs where one side answers the other, and
/// pairs where it does not.
#[derive(Clone, Debug, PartialEq)]
pub struct CosineScale {
    answering: Pool,
    /// The other population's cosines negated, so the share at or above a
    /// cosine is read like the answering share at or below one.
    other: Pool,
    bandwidth: f64,
    /// The one-sided 95% lower prediction bound of the answering population;
    /// `None` when the pairs leave no degree of freedom to estimate a spread.
    lowest_answering: Option<f64>,
}

/// Kernel widths beyond which a pair's share is taken as whole or none.
const KERNEL_REACH: f64 = 5.0;
/// Cosines are pooled at this many steps per unit.
const POOL_STEPS: f64 = 256.0;
/// The narrowest kernel, far below the pooling step.
const MIN_BANDWIDTH: f64 = 1e-6;
/// The one-sided level of the answering population's lower prediction bound.
const PREDICTION_LEVEL: f64 = 0.95;
/// The standard normal quantile at [`PREDICTION_LEVEL`].
const PREDICTION_Z: f64 = 1.644_853_626_951_472_2;

impl CosineScale {
    /// `None` unless both populations hold a finite cosine.
    pub fn new(answering: Vec<f32>, other: Vec<f32>) -> Option<Self> {
        let answering = finite(answering.into_iter().map(f64::from));
        let other = finite(other.into_iter().map(|cosine| -f64::from(cosine)));
        if answering.is_empty() || other.is_empty() {
            return None;
        }
        let pairs = (answering.len() + other.len()) as f64;
        let squares = squares_about_mean(&answering) + squares_about_mean(&other);
        let spread = (squares / (pairs - 2.0).max(1.0)).sqrt();
        let bandwidth = (1.06 * spread * pairs.powf(-0.2)).max(MIN_BANDWIDTH);
        let freedom = answering.len() + other.len() - 2;
        let lowest_answering = (freedom > 0).then(|| {
            let held = answering.len() as f64;
            let mean = answering.iter().sum::<f64>() / held;
            mean - student_t_quantile(freedom)
                * spread.max(1.0 / POOL_STEPS)
                * (1.0 + 1.0 / held).sqrt()
        });
        Some(Self {
            answering: Pool::new(answering),
            other: Pool::new(other),
            bandwidth,
            lowest_answering,
        })
    }

    /// Whether `cosine` lies below where one more answering pair falls with
    /// probability [`PREDICTION_LEVEL`]: `m - t · s · sqrt(1 + 1/n)`, where
    /// `m` is the mean of the `n` answering pairs, `s` the spread of both
    /// populations about their own means (never narrower than the pooling
    /// step) and `t` the Student-t quantile at `n + k - 2` degrees of freedom
    /// for `k` other pairs. A scale of two pairs refutes nothing, and a
    /// non-finite cosine is never refuted.
    pub fn refutes(&self, cosine: f32) -> bool {
        self.lowest_answering
            .is_some_and(|bound| f64::from(cosine) < bound)
    }

    /// How typical `cosine` is of the answering pairs against the others,
    /// in `[0, 1]`: `a / (a + b)` where `a` is the share of answering pairs
    /// at or below it and `b` the share of other pairs at or above it.
    ///
    /// Each share is read from its population's Gaussian kernel estimate,
    /// one kernel per pair with the width of Silverman's rule of thumb,
    /// `1.06 · s · n^(-1/5)`, where `s` is the spread of the pairs about
    /// their own population's mean and `n` counts both populations. As the
    /// populations grow the shares approach their measured fractions; while
    /// they are small, a cosine between two populations that do not overlap
    /// is judged by how many kernel widths it lies from each, not by how many
    /// pairs each holds. Confidence never falls as the cosine rises.
    pub fn confidence(&self, cosine: f32) -> f32 {
        let cosine = f64::from(cosine);
        let answering = self.answering.ln_share_at_or_below(cosine, self.bandwidth);
        let other = self.other.ln_share_at_or_below(-cosine, self.bandwidth);
        (1.0 / (1.0 + (other - answering).exp())) as f32
    }

    /// Whether `cosine` is evidence that the pair answers: its confidence
    /// reaches one half.
    pub fn answers(&self, cosine: f32) -> bool {
        self.confidence(cosine) >= DECISION
    }

    /// The least cosine whose confidence reaches one half, to within
    /// `2^-24` of the cosine range.
    pub fn floor(&self) -> Option<f32> {
        if self.confidence(1.0) < DECISION {
            return None;
        }
        let (mut low, mut high) = (-1.0_f32, 1.0_f32);
        for _ in 0..25 {
            let middle = (low + high) / 2.0;
            if self.confidence(middle) >= DECISION {
                high = middle;
            } else {
                low = middle;
            }
        }
        Some(high)
    }

    pub fn answering(&self) -> usize {
        self.answering.pairs
    }

    pub fn other(&self) -> usize {
        self.other.pairs
    }
}

fn finite(values: impl Iterator<Item = f64>) -> Vec<f64> {
    values.filter(|value| value.is_finite()).collect()
}

fn squares_about_mean(values: &[f64]) -> f64 {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|value| (value - mean).powi(2)).sum()
}

/// One population pooled at [`POOL_STEPS`] steps per unit: its distinct
/// pooled cosines in ascending order, each with the number of pairs at or
/// below it.
#[derive(Clone, Debug, PartialEq)]
struct Pool {
    at: Vec<f64>,
    held: Vec<f64>,
    pairs: usize,
}

impl Pool {
    fn new(values: Vec<f64>) -> Self {
        let mut pooled: Vec<f64> = values
            .iter()
            .map(|value| (value * POOL_STEPS).round() / POOL_STEPS)
            .collect();
        pooled.sort_unstable_by(f64::total_cmp);
        let mut at: Vec<f64> = Vec::new();
        let mut held: Vec<f64> = Vec::new();
        for (count, value) in pooled.iter().enumerate() {
            let count = (count + 1) as f64;
            if at.last() == Some(value) {
                *held.last_mut().expect("held follows at") = count;
            } else {
                at.push(*value);
                held.push(count);
            }
        }
        Self {
            at,
            held,
            pairs: values.len(),
        }
    }

    fn held_before(&self, index: usize) -> f64 {
        index.checked_sub(1).map_or(0.0, |before| self.held[before])
    }

    /// The natural log of the share of pairs at or below `cosine` under
    /// Gaussian kernels of width `bandwidth`. Pairs more than
    /// [`KERNEL_REACH`] widths below count whole and those as far above
    /// count nothing, unless nothing else counts: then the nearest pairs
    /// above alone give the share.
    fn ln_share_at_or_below(&self, cosine: f64, bandwidth: f64) -> f64 {
        let reach = KERNEL_REACH * bandwidth;
        let start = self.at.partition_point(|&value| value < cosine - reach);
        let end = self.at.partition_point(|&value| value <= cosine + reach);
        let held = self.held_before(start)
            + (start..end)
                .map(|index| {
                    (self.held[index] - self.held_before(index))
                        * normal_cdf((cosine - self.at[index]) / bandwidth)
                })
                .sum::<f64>();
        let pairs = (self.pairs as f64).ln();
        if held > f64::MIN_POSITIVE {
            return held.ln() - pairs;
        }
        let nearest = end.min(self.at.len() - 1);
        (self.held[nearest] - self.held_before(nearest)).ln()
            + ln_normal_cdf((cosine - self.at[nearest]) / bandwidth)
            - pairs
    }
}

/// The Student-t quantile at [`PREDICTION_LEVEL`] for `freedom >= 1`
/// degrees of freedom: exact at one (`tan(π(p - 1/2))`) and two
/// (`(2p - 1) / sqrt(2p(1 - p))`), and the Cornish–Fisher expansion of
/// Abramowitz & Stegun 26.7.5 from three, within `1.1e-3` of the exact
/// quantile there and closer as the freedom grows.
fn student_t_quantile(freedom: usize) -> f64 {
    let level = PREDICTION_LEVEL;
    match freedom {
        1 => (std::f64::consts::PI * (level - 0.5)).tan(),
        2 => (2.0 * level - 1.0) / (2.0 * level * (1.0 - level)).sqrt(),
        _ => {
            let z = PREDICTION_Z;
            let n = freedom as f64;
            let g1 = (z.powi(3) + z) / 4.0;
            let g2 = (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / 96.0;
            let g3 = (3.0 * z.powi(7) + 19.0 * z.powi(5) + 17.0 * z.powi(3) - 15.0 * z) / 384.0;
            let g4 = (79.0 * z.powi(9) + 776.0 * z.powi(7) + 1482.0 * z.powi(5)
                - 1920.0 * z.powi(3)
                - 945.0 * z)
                / 92160.0;
            z + g1 / n + g2 / n.powi(2) + g3 / n.powi(3) + g4 / n.powi(4)
        }
    }
}

/// The standard normal distribution function.
fn normal_cdf(z: f64) -> f64 {
    let x = -z / std::f64::consts::SQRT_2;
    if x >= 0.0 {
        0.5 * ln_erfc(x).exp()
    } else {
        1.0 - 0.5 * ln_erfc(-x).exp()
    }
}

/// The natural log of the standard normal distribution function, finite far
/// into its lower tail.
fn ln_normal_cdf(z: f64) -> f64 {
    let x = -z / std::f64::consts::SQRT_2;
    if x >= 0.0 {
        ln_erfc(x) - std::f64::consts::LN_2
    } else {
        (1.0 - 0.5 * ln_erfc(-x).exp()).ln()
    }
}

/// `ln erfc(x)` for `x >= 0`, with fractional error below `1.2e-7` in
/// `erfc` (the Chebyshev fit of Press et al., Numerical Recipes §6.2),
/// computed without forming `erfc` so it stays finite for large `x`.
fn ln_erfc(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.5 * x);
    let series = -1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    t.ln() - x * x + series
}

/// A bounded sample of the space's answered questions at the
/// statement-vector width, each with the memory it was generated from and
/// its cosines to that memory's contrast questions.
#[derive(Default)]
pub struct QuestionSample {
    questions: Vec<SampledQuestion>,
    by_source: HashMap<MemoryId, Vec<usize>>,
}

impl QuestionSample {
    pub fn new(questions: Vec<SampledQuestion>) -> Self {
        let mut by_source: HashMap<MemoryId, Vec<usize>> = HashMap::new();
        for (at, question) in questions.iter().enumerate() {
            by_source.entry(question.source).or_default().push(at);
        }
        Self {
            questions,
            by_source,
        }
    }

    /// Cosines between two questions of one memory against cosines between
    /// questions of different memories and between a question and its
    /// memory's contrast questions.
    pub fn question_scale(&self) -> Option<CosineScale> {
        let mut same = Vec::new();
        let mut different = Vec::new();
        for (at, question) in self.questions.iter().enumerate() {
            different.extend_from_slice(question.contrast.as_slice());
            for other in &self.questions[at + 1..] {
                let cosine = dot(&question.vector, &other.vector);
                if question.source == other.source {
                    same.push(cosine);
                } else {
                    different.push(cosine);
                }
            }
        }
        CosineScale::new(same, different)
    }
}

/// What one recall's vector scan measures for its relevance judgement: the
/// cue's cosine to every memory it scans and the space's answered-question
/// populations, all at the statement-vector width.
pub struct RelevanceScan {
    sample: QuestionSample,
    width: StatementVectorWidth,
    cue: Vec<f32>,
    per_memory: usize,
    scanned: usize,
    answering: Vec<f32>,
    other: Vec<f32>,
    cosines: HashMap<MemoryId, f32>,
}

impl RelevanceScan {
    /// `None` when the cue has no finite nonzero prefix of `width`.
    pub fn new(
        sample: QuestionSample,
        cue: &[f32; VECTOR_DIM],
        width: StatementVectorWidth,
        memories: u64,
    ) -> Option<Self> {
        let cue = reduce(cue, width)?.into_values();
        let questions = sample.questions.len().max(1);
        let memories = usize::try_from(memories).unwrap_or(usize::MAX).max(1);
        Some(Self {
            sample,
            width,
            cue,
            per_memory: UNRELATED_PAIRS.div_ceil(memories).min(questions),
            scanned: 0,
            answering: Vec::new(),
            other: Vec::new(),
            cosines: HashMap::new(),
        })
    }

    /// Measures one scanned memory: the cue's cosine to it, the cosine of
    /// each sampled question generated from it, and the cosines of a
    /// rotating share of the other sampled questions.
    pub fn observe(&mut self, memory: MemoryId, vector: &[f32; VECTOR_DIM]) {
        let Some(reduced) = reduce(vector, self.width) else {
            return;
        };
        let reduced = reduced.values();
        self.cosines.insert(memory, dot(&self.cue, reduced));
        if let Some(own) = self.sample.by_source.get(&memory) {
            for &at in own {
                self.answering
                    .push(dot(&self.sample.questions[at].vector, reduced));
            }
        }
        let questions = self.sample.questions.len();
        if questions > 0 && self.other.len() < UNRELATED_PAIRS {
            let start = self.scanned.wrapping_mul(self.per_memory) % questions;
            for step in 0..self.per_memory {
                let question = &self.sample.questions[(start + step) % questions];
                if question.source != memory {
                    self.other.push(dot(&question.vector, reduced));
                }
            }
        }
        self.scanned += 1;
    }

    pub fn finish(self) -> SemanticRelevance {
        SemanticRelevance {
            question_scale: self.sample.question_scale(),
            memory_scale: CosineScale::new(self.answering, self.other),
            cosines: self.cosines,
            sample: self.sample,
            cue: self.cue,
            ..SemanticRelevance::default()
        }
    }
}

/// Reads one memory's stored vectors at the statement-vector width.
pub trait StatementVectorReads {
    type Error;

    /// At most `limit` of the statement vectors `memory` is the evidence for,
    /// in the same order on every read of one stored state; none when it
    /// holds none.
    fn statement_vectors(
        &self,
        memory: MemoryId,
        limit: usize,
    ) -> Result<Vec<QuantizedVector>, Self::Error>;

    /// The contrast questions proposed with `memory`'s answered questions;
    /// none when it has none.
    fn contrast_vectors(&self, memory: MemoryId) -> Vec<QuantizedVector>;
}

/// The scan's measurements, ready to judge hits.
#[derive(Default)]
pub struct SemanticRelevance {
    memory_scale: Option<CosineScale>,
    question_scale: Option<CosineScale>,
    statement_scale: Option<CosineScale>,
    cosines: HashMap<MemoryId, f32>,
    statement_cosines: HashMap<MemoryId, f32>,
    sample: QuestionSample,
    cue: Vec<f32>,
}

impl SemanticRelevance {
    pub fn memory_scale(&self) -> Option<&CosineScale> {
        self.memory_scale.as_ref()
    }

    pub fn question_scale(&self) -> Option<&CosineScale> {
        self.question_scale.as_ref()
    }

    pub fn statement_scale(&self) -> Option<&CosineScale> {
        self.statement_scale.as_ref()
    }

    /// Whether any population pair was measured.
    pub fn calibrated(&self) -> bool {
        self.memory_scale.is_some()
            || self.question_scale.is_some()
            || self.statement_scale.is_some()
    }

    /// Measures the statement scale from the sampled questions' memories and
    /// the cue's cosine to the closest statement of each of `hits`.
    ///
    /// The sampled memories are read in id order, [`STATEMENTS_PER_MEMORY`]
    /// statements each, until [`STATEMENT_SAMPLE`] statements are held. Each
    /// sampled question of a memory read pairs with every statement of that
    /// memory as an answering pair. Each read memory's contrast questions
    /// paired with its statements, and each sampled question paired with a
    /// rotating share of the other read memories' statements, at most
    /// [`UNRELATED_PAIRS`] in all, are the pairs that do not answer. A vector
    /// whose width differs from the cue's is never compared, and without a
    /// statement read the scale stays unmeasured. A measured scale is kept:
    /// a later call measures only its `hits`.
    pub fn measure_statements<R: StatementVectorReads>(
        &mut self,
        reads: &R,
        hits: impl IntoIterator<Item = MemoryId>,
    ) -> Result<(), R::Error> {
        if self.sample.questions.is_empty() {
            return Ok(());
        }
        let mut statements: BTreeMap<MemoryId, Vec<QuantizedVector>> = BTreeMap::new();
        if self.statement_scale.is_none() {
            self.calibrate_statements(reads, &mut statements)?;
        }
        for hit in hits {
            if self.statement_cosines.contains_key(&hit) {
                continue;
            }
            let read;
            let vectors = match statements.get(&hit) {
                Some(vectors) => vectors,
                None => {
                    read = reads.statement_vectors(hit, STATEMENTS_PER_MEMORY)?;
                    &read
                }
            };
            let closest = vectors
                .iter()
                .filter_map(|statement| dot_stored(&self.cue, statement))
                .reduce(f32::max);
            if let Some(closest) = closest {
                self.statement_cosines.insert(hit, closest);
            }
        }
        Ok(())
    }

    /// Measures the statement scale from the sampled questions' memories,
    /// holding the statements it read in `statements`.
    fn calibrate_statements<R: StatementVectorReads>(
        &mut self,
        reads: &R,
        statements: &mut BTreeMap<MemoryId, Vec<QuantizedVector>>,
    ) -> Result<(), R::Error> {
        let sources: BTreeSet<MemoryId> = self
            .sample
            .questions
            .iter()
            .map(|question| question.source)
            .collect();
        let mut held = 0;
        for source in sources {
            if held >= STATEMENT_SAMPLE {
                break;
            }
            let vectors = reads.statement_vectors(source, STATEMENTS_PER_MEMORY)?;
            held += vectors.len();
            statements.insert(source, vectors);
        }
        let read: Vec<(MemoryId, &QuantizedVector)> = statements
            .iter()
            .flat_map(|(memory, vectors)| vectors.iter().map(|vector| (*memory, vector)))
            .collect();
        let questions = self.sample.questions.len().max(1);
        let per_question = (UNRELATED_PAIRS / questions).clamp(1, read.len().max(1));
        let mut answering = Vec::new();
        let mut other = Vec::new();
        for (memory, own) in statements.iter() {
            for contrast in reads.contrast_vectors(*memory) {
                let contrast = dequantized(&contrast);
                other.extend(own.iter().filter_map(|s| dot_stored(&contrast, s)));
            }
        }
        for (at, question) in self.sample.questions.iter().enumerate() {
            if let Some(own) = statements.get(&question.source) {
                answering.extend(own.iter().filter_map(|s| dot_stored(&question.vector, s)));
            }
            if read.is_empty() {
                continue;
            }
            let start = at.wrapping_mul(per_question) % read.len();
            for step in 0..per_question {
                let (memory, statement) = read[(start + step) % read.len()];
                if memory != question.source {
                    other.extend(dot_stored(&question.vector, statement));
                }
            }
        }
        self.statement_scale = CosineScale::new(answering, other);
        Ok(())
    }
}

/// The evidence one hit holds that it answers the cue.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HitEvidence {
    /// The cue's cosine to the memory at the statement-vector width.
    pub cosine: Option<f32>,
    /// Confidence from `cosine` against the memory populations.
    pub memory: Option<f32>,
    /// The cue's cosine to the hit's closest answered question.
    pub question_cosine: Option<f32>,
    /// Confidence from `question_cosine` against the question populations.
    pub question: Option<f32>,
    /// The cue's cosine to the hit's closest stored statement.
    pub statement_cosine: Option<f32>,
    /// Confidence from `statement_cosine` against the statement populations.
    pub statement: Option<f32>,
    /// Share of the cue's relevance weight the hit holds.
    pub terms: Option<f32>,
    /// The reverse index admitted the hit.
    pub structured: bool,
    /// A measured cosine of the hit lies where its scale cannot rule out
    /// that the hit answers ([`CosineScale::refutes`]).
    pub uncertain: bool,
}

impl HitEvidence {
    /// Judges one hit. `question_cosine` is the cue's cosine to the hit's
    /// closest answered question when the question lane matched one; `text`
    /// is the hit's text and matched question.
    pub fn judge(
        semantic: &SemanticRelevance,
        cue: &WeightedCue,
        (memory, question_cosine, structured): (MemoryId, Option<f32>, bool),
        text: &[&str],
    ) -> Self {
        let cosine = semantic.cosines.get(&memory).copied();
        let statement_cosine = semantic.statement_cosines.get(&memory).copied();
        let held: HashSet<String> = text.iter().flat_map(|text| lexical_terms(text)).collect();
        let unrefuted = |cosine: Option<f32>, scale: Option<&CosineScale>| {
            cosine
                .zip(scale)
                .is_some_and(|(cosine, scale)| !scale.refutes(cosine))
        };
        Self {
            cosine,
            memory: cosine
                .zip(semantic.memory_scale.as_ref())
                .map(|(cosine, scale)| scale.confidence(cosine)),
            question_cosine,
            question: question_cosine
                .zip(semantic.question_scale.as_ref())
                .map(|(cosine, scale)| scale.confidence(cosine)),
            statement_cosine,
            statement: statement_cosine
                .zip(semantic.statement_scale.as_ref())
                .map(|(cosine, scale)| scale.confidence(cosine)),
            terms: cue.coverage(&held),
            structured,
            uncertain: unrefuted(cosine, semantic.memory_scale.as_ref())
                || unrefuted(question_cosine, semantic.question_scale.as_ref())
                || unrefuted(statement_cosine, semantic.statement_scale.as_ref()),
        }
    }

    /// The largest of the hit's evidence, in `[0, 1]`; one for a structured
    /// hit.
    pub fn confidence(&self) -> f32 {
        if self.structured {
            return 1.0;
        }
        [self.memory, self.question, self.statement, self.terms]
            .into_iter()
            .flatten()
            .fold(0.0, f32::max)
    }

    pub fn clears(&self) -> bool {
        self.confidence() >= DECISION
    }

    /// The hit holds no evidence that it answers and no measured cosine of
    /// it could belong to an answering pair.
    pub fn refuted(&self) -> bool {
        !self.clears() && !self.uncertain
    }
}

/// Whether a passage recall found anything that answers its cue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Relevance {
    /// Nothing was judged: the recall is not a passage recall, the space
    /// measured no cosine populations, or a hit is neither matched nor
    /// refuted.
    #[default]
    Unjudged,
    /// At least one hit holds evidence.
    Matched,
    /// Every hit is refuted against populations the space measured.
    NoMatch,
}

impl Relevance {
    pub fn of(evidence: &[HitEvidence], semantic: &SemanticRelevance) -> Self {
        if evidence.iter().any(HitEvidence::clears) {
            Self::Matched
        } else if semantic.calibrated() && evidence.iter().all(HitEvidence::refuted) {
            Self::NoMatch
        } else {
            Self::Unjudged
        }
    }
}

impl From<Relevance> for RecallRelevanceWire {
    fn from(relevance: Relevance) -> Self {
        match relevance {
            Relevance::Unjudged => Self::Unjudged,
            Relevance::Matched => Self::Matched,
            Relevance::NoMatch => Self::NoMatch,
        }
    }
}

/// The trace of one relevance judgement over `hits` in rank order.
pub fn trace<'e>(
    verdict: Relevance,
    semantic: &SemanticRelevance,
    hits: impl Iterator<Item = (MemoryId, &'e HitEvidence)>,
) -> RecallTraceRelevance {
    let scale = |scale: Option<&CosineScale>| {
        scale.map(|scale| RecallTraceCosineScale {
            answering: u32::try_from(scale.answering()).unwrap_or(u32::MAX),
            other: u32::try_from(scale.other()).unwrap_or(u32::MAX),
            floor: scale.floor(),
        })
    };
    RecallTraceRelevance {
        verdict: verdict.into(),
        memory_scale: scale(semantic.memory_scale()),
        question_scale: scale(semantic.question_scale()),
        statement_scale: scale(semantic.statement_scale()),
        hits: hits
            .map(|(memory, evidence)| RecallTraceHitEvidence {
                memory_id: memory.raw(),
                cosine: evidence.cosine,
                memory: evidence.memory,
                question_cosine: evidence.question_cosine,
                question: evidence.question,
                statement_cosine: evidence.statement_cosine,
                statement: evidence.statement,
                terms: evidence.terms,
                structured: evidence.structured,
                confidence: evidence.confidence(),
            })
            .collect(),
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn dequantized(vector: &QuantizedVector) -> Vec<f32> {
    vector
        .values()
        .iter()
        .map(|&value| f32::from(value) * vector.scale())
        .collect()
}

/// The cosine of a unit vector to a stored statement vector; `None` when
/// their widths differ.
fn dot_stored(vector: &[f32], stored: &QuantizedVector) -> Option<f32> {
    (vector.len() == stored.values().len()).then(|| {
        vector
            .iter()
            .zip(stored.values())
            .map(|(&a, &b)| a * f32::from(b))
            .sum::<f32>()
            * stored.scale()
    })
}

#[cfg(test)]
#[path = "resident_exact_recall_relevance_tests.rs"]
mod tests;
