//! Classifier model port and local GLiNER2.5 implementation.

#[path = "boundary.rs"]
mod boundary;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use super::config::ClassifierConfig;
use crate::framework::extractor::ExtractorError;

/// Deadline and shared cancellation signal for a classification batch.
#[derive(Debug, Clone)]
pub struct ClassifyBudget {
    deadline: Instant,
    cancel: Arc<AtomicBool>,
}

impl ClassifyBudget {
    /// Create a budget that expires at the deadline or when the cancel flag is set.
    pub fn new(deadline: Instant, cancel: Arc<AtomicBool>) -> Self {
        Self { deadline, cancel }
    }

    /// Return whether the deadline has elapsed or cancellation was requested.
    pub fn is_spent(&self) -> bool {
        self.cancel.load(Ordering::Relaxed) || Instant::now() >= self.deadline
    }
}

/// Completion of the work scheduled for a classification batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassifyCompletion {
    /// Every input's eligible text was fully classified.
    Complete,
    /// At least one input's eligible text was left unfinished.
    Partial,
}

/// Input-ordered spans, truncation count, and completion status for a batch.
#[derive(Debug)]
pub struct ClassifyOutcome {
    spans: Vec<Vec<ClassifiedSpan>>,
    truncated_inputs: usize,
    partial_finished: Option<Vec<bool>>,
}

impl ClassifyOutcome {
    /// Build an outcome from input-ordered spans and their completion flags.
    pub fn from_rows(
        rows: impl IntoIterator<Item = (Vec<ClassifiedSpan>, bool)>,
        truncated_inputs: usize,
    ) -> Self {
        let (spans, finished) = rows.into_iter().unzip();
        Self::new(spans, truncated_inputs, finished)
    }

    fn new(spans: Vec<Vec<ClassifiedSpan>>, truncated_inputs: usize, finished: Vec<bool>) -> Self {
        debug_assert_eq!(spans.len(), finished.len());
        let partial_finished = finished.iter().any(|&done| !done).then_some(finished);
        Self {
            spans,
            truncated_inputs,
            partial_finished,
        }
    }

    /// Borrow the spans grouped in input order, including spans from unfinished inputs.
    pub fn spans(&self) -> &[Vec<ClassifiedSpan>] {
        &self.spans
    }

    /// Consume the outcome and return the spans grouped in input order.
    pub fn into_spans(self) -> Vec<Vec<ClassifiedSpan>> {
        self.spans
    }

    /// Return how many inputs were shortened to the classifier's input limit.
    pub fn truncated_inputs(&self) -> usize {
        self.truncated_inputs
    }

    /// Return whether every input's eligible text was fully classified.
    pub fn completion(&self) -> ClassifyCompletion {
        if self.partial_finished.is_some() {
            ClassifyCompletion::Partial
        } else {
            ClassifyCompletion::Complete
        }
    }

    /// A finished input includes inference for every window of its classified prefix.
    pub fn is_finished(&self, index: usize) -> bool {
        index < self.spans.len()
            && self
                .partial_finished
                .as_ref()
                .is_none_or(|rows| rows[index])
    }
}

pub trait ClassifierModel: Send + Sync {
    /// Run NER with the given label set. Labels are the plain (de-prefixed)
    /// entity type names the active schema declared, e.g. `["Person",
    /// "Organization"]`. Returned spans carry the same plain label; the
    /// caller (`ClassifierExtractor::run`) remaps back to the schema qname.
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError>;

    /// Run NER over a batch of `(text, labels)` pairs amortising the
    /// model forward pass across rows with the same ordered label prompt.
    ///
    /// The default impl falls back to per-row [`Self::predict`] for any
    /// model that doesn't override; downstream callers can still call
    /// `predict_batch` unconditionally. Real impls (`GlinerClassifier`)
    /// override to run bounded batched forward passes.
    fn predict_batch(
        &self,
        inputs: &[(&str, &[&str])],
    ) -> Result<Vec<Vec<ClassifiedSpan>>, ExtractorError> {
        let mut out = Vec::with_capacity(inputs.len());
        for (text, labels) in inputs {
            out.push(self.predict(text, labels)?);
        }
        Ok(out)
    }

    /// Classify inputs until the budget is spent, checking between inputs
    /// and, for windowed models, between windows.
    ///
    /// Return spans in input order, mark unfinished inputs, and count inputs
    /// shortened by the classifier's input limit.
    fn predict_batch_within(
        &self,
        inputs: &[(&str, &[&str])],
        budget: &ClassifyBudget,
    ) -> Result<ClassifyOutcome, ExtractorError> {
        let mut spans = Vec::with_capacity(inputs.len());
        let mut finished = vec![false; inputs.len()];
        for ((text, labels), done) in inputs.iter().zip(&mut finished) {
            if budget.is_spent() {
                break;
            }
            spans.push(self.predict(text, labels)?);
            *done = true;
        }
        spans.resize_with(inputs.len(), Vec::new);
        Ok(ClassifyOutcome::new(spans, 0, finished))
    }

    /// Pinned model identifier — BLAKE3 fingerprint hex truncated to
    /// 16 bytes. Bumps when a consumed checkpoint artifact changes.
    fn version(&self) -> &str;
}

/// Output shape from a zero-shot classifier. `label` is verbatim from
/// the labels passed to [`ClassifierModel::predict`] — i.e. the plain
/// (de-prefixed) entity name. The extractor pipeline remaps it back to
/// the schema qname before downstream projection.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassifiedSpan {
    /// Plain entity-type label (e.g. `"Person"`).
    pub label: String,
    /// Span text sliced from the original input.
    pub text: String,
    /// Inclusive UTF-8 byte offset of the span start.
    pub char_start: usize,
    /// Exclusive UTF-8 byte offset of the span end.
    pub char_end: usize,
    /// Post-sigmoid confidence in `[0, 1]`.
    pub confidence: f32,
}

/// One process-shared GLiNER2.5 boundary classifier.
pub struct GlinerClassifier {
    model: boundary::BoundaryClassifier,
}

impl std::fmt::Debug for GlinerClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlinerClassifier")
            .field("fingerprint", &self.version())
            .finish()
    }
}

impl GlinerClassifier {
    /// Load the configured native boundary checkpoint before publishing the classifier.
    pub fn load(config: &ClassifierConfig) -> Result<Self, ExtractorError> {
        Ok(Self {
            model: boundary::BoundaryClassifier::load(config)?,
        })
    }
}

impl ClassifierModel for GlinerClassifier {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        Ok(self
            .model
            .predict_batch(&[(text, labels)])?
            .pop()
            .unwrap_or_default())
    }

    fn predict_batch(
        &self,
        inputs: &[(&str, &[&str])],
    ) -> Result<Vec<Vec<ClassifiedSpan>>, ExtractorError> {
        self.model.predict_batch(inputs)
    }

    fn predict_batch_within(
        &self,
        inputs: &[(&str, &[&str])],
        budget: &ClassifyBudget,
    ) -> Result<ClassifyOutcome, ExtractorError> {
        self.model.predict_batch_within(inputs, Some(budget))
    }

    fn version(&self) -> &str {
        self.model.version()
    }
}
