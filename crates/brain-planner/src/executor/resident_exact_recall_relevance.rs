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
//!   and between questions of different memories.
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
//! often. A hit's confidence scales each kind of evidence so that one half is
//! that decision point and takes the largest; a structured hit has
//! confidence one. A recall is a match when a hit's confidence reaches one
//! half; it is no match when none does and the space measured at least one
//! pair of cosine populations; otherwise it is unjudged and keeps its hits.

use std::collections::{HashMap, HashSet};

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_protocol::ops::memory::{
    RecallRelevanceWire, RecallTraceCosineScale, RecallTraceHitEvidence, RecallTraceRelevance,
};

use super::cue_terms::WeightedCue;
use crate::executor::{reduce, StatementVectorWidth};

/// Answered questions one recall samples to measure the space's populations.
pub const QUESTION_SAMPLE: usize = 128;
/// Question-to-other-memory cosines one recall measures.
const UNRELATED_PAIRS: usize = 4096;

/// The confidence at which a hit is evidence that the recall answers.
const DECISION: f32 = 0.5;

/// Two populations of cosines: pairs where one side answers the other, and
/// pairs where it does not.
#[derive(Clone, Debug, PartialEq)]
pub struct CosineScale {
    answering: Vec<f32>,
    other: Vec<f32>,
}

impl CosineScale {
    /// `None` unless both populations hold a finite cosine.
    pub fn new(mut answering: Vec<f32>, mut other: Vec<f32>) -> Option<Self> {
        answering.retain(|cosine| cosine.is_finite());
        other.retain(|cosine| cosine.is_finite());
        if answering.is_empty() || other.is_empty() {
            return None;
        }
        answering.sort_unstable_by(f32::total_cmp);
        other.sort_unstable_by(f32::total_cmp);
        Some(Self { answering, other })
    }

    /// How typical `cosine` is of the answering pairs against the others,
    /// in `(0, 1)`: `a / (a + b)` where `a` is the share of answering pairs
    /// at or below it and `b` the share of other pairs at or above it, each
    /// counted with half a pair so that neither is ever zero.
    pub fn confidence(&self, cosine: f32) -> f32 {
        let below = self.answering.partition_point(|&value| value <= cosine);
        let above = self.other.len() - self.other.partition_point(|&value| value < cosine);
        let answering = (below as f32 + 0.5) / (self.answering.len() as f32 + 1.0);
        let other = (above as f32 + 0.5) / (self.other.len() as f32 + 1.0);
        answering / (answering + other)
    }

    /// The least measured cosine whose confidence reaches one half.
    pub fn floor(&self) -> Option<f32> {
        self.answering
            .iter()
            .chain(&self.other)
            .copied()
            .filter(|&cosine| self.confidence(cosine) >= DECISION)
            .min_by(f32::total_cmp)
    }

    pub fn answering(&self) -> usize {
        self.answering.len()
    }

    pub fn other(&self) -> usize {
        self.other.len()
    }
}

/// A bounded sample of the space's answered questions at the
/// statement-vector width, with the memory each was generated from.
pub struct QuestionSample {
    questions: Vec<(MemoryId, Vec<f32>)>,
    by_source: HashMap<MemoryId, Vec<usize>>,
}

impl QuestionSample {
    pub fn new(questions: Vec<(MemoryId, Vec<f32>)>) -> Self {
        let mut by_source: HashMap<MemoryId, Vec<usize>> = HashMap::new();
        for (at, (source, _)) in questions.iter().enumerate() {
            by_source.entry(*source).or_default().push(at);
        }
        Self {
            questions,
            by_source,
        }
    }

    /// Cosines between two questions of one memory against cosines between
    /// questions of different memories.
    pub fn question_scale(&self) -> Option<CosineScale> {
        let mut same = Vec::new();
        let mut different = Vec::new();
        for (at, (source, vector)) in self.questions.iter().enumerate() {
            for (other_source, other) in &self.questions[at + 1..] {
                let cosine = dot(vector, other);
                if source == other_source {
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
                    .push(dot(&self.sample.questions[at].1, reduced));
            }
        }
        let questions = self.sample.questions.len();
        if questions > 0 && self.other.len() < UNRELATED_PAIRS {
            let start = self.scanned.wrapping_mul(self.per_memory) % questions;
            for step in 0..self.per_memory {
                let (source, question) = &self.sample.questions[(start + step) % questions];
                if *source != memory {
                    self.other.push(dot(question, reduced));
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
        }
    }
}

/// The scan's measurements, ready to judge hits.
#[derive(Default)]
pub struct SemanticRelevance {
    memory_scale: Option<CosineScale>,
    question_scale: Option<CosineScale>,
    cosines: HashMap<MemoryId, f32>,
}

impl SemanticRelevance {
    pub fn memory_scale(&self) -> Option<&CosineScale> {
        self.memory_scale.as_ref()
    }

    pub fn question_scale(&self) -> Option<&CosineScale> {
        self.question_scale.as_ref()
    }

    /// Whether either population pair was measured.
    pub fn calibrated(&self) -> bool {
        self.memory_scale.is_some() || self.question_scale.is_some()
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
    /// Share of the cue's relevance weight the hit holds.
    pub terms: Option<f32>,
    /// The reverse index admitted the hit.
    pub structured: bool,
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
        let held: HashSet<String> = text.iter().flat_map(|text| lexical_terms(text)).collect();
        Self {
            cosine,
            memory: cosine
                .zip(semantic.memory_scale.as_ref())
                .map(|(cosine, scale)| scale.confidence(cosine)),
            question_cosine,
            question: question_cosine
                .zip(semantic.question_scale.as_ref())
                .map(|(cosine, scale)| scale.confidence(cosine)),
            terms: cue.coverage(&held),
            structured,
        }
    }

    /// The largest of the hit's evidence, in `[0, 1]`; one for a structured
    /// hit.
    pub fn confidence(&self) -> f32 {
        if self.structured {
            return 1.0;
        }
        [self.memory, self.question, self.terms]
            .into_iter()
            .flatten()
            .fold(0.0, f32::max)
    }

    pub fn clears(&self) -> bool {
        self.confidence() >= DECISION
    }
}

/// Whether a passage recall found anything that answers its cue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Relevance {
    /// Nothing was judged: the recall is not a passage recall, or no hit
    /// holds evidence and the space measured no cosine populations.
    #[default]
    Unjudged,
    /// At least one hit holds evidence.
    Matched,
    /// No hit holds evidence against populations the space measured.
    NoMatch,
}

impl Relevance {
    pub fn of(evidence: &[HitEvidence], semantic: &SemanticRelevance) -> Self {
        if evidence.iter().any(HitEvidence::clears) {
            Self::Matched
        } else if semantic.calibrated() {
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
        hits: hits
            .map(|(memory, evidence)| RecallTraceHitEvidence {
                memory_id: memory.raw(),
                cosine: evidence.cosine,
                memory: evidence.memory,
                question_cosine: evidence.question_cosine,
                question: evidence.question,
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

#[cfg(test)]
#[path = "resident_exact_recall_relevance_tests.rs"]
mod tests;
