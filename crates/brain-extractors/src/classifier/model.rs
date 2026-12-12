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

/// Resumable state for one input row. Identity covers the exact source text,
/// inference identity, and ordered label set; callers must discard state when
/// any of those inputs changes.
#[derive(Debug, Clone)]
pub struct ClassifyProgress {
    identity: [u8; 32],
    next_label_group: usize,
    next_window: usize,
    spans: Vec<ClassifiedSpan>,
    truncated: bool,
}

impl ClassifyProgress {
    pub fn new(
        text: &str,
        labels: &[&str],
        model: &str,
        next_label_group: usize,
        next_window: usize,
        spans: Vec<ClassifiedSpan>,
        truncated: bool,
    ) -> Self {
        Self {
            identity: progress_identity(text, labels, model),
            next_label_group,
            next_window,
            spans,
            truncated,
        }
    }

    /// Whether this progress belongs to the exact classification input.
    pub fn matches(&self, text: &str, labels: &[&str], model: &str) -> bool {
        self.identity == progress_identity(text, labels, model)
    }

    /// Completed spans retained from earlier budget slices.
    pub fn spans(&self) -> &[ClassifiedSpan] {
        &self.spans
    }

    /// Whether this input was shortened to the classifier's byte limit.
    pub fn was_truncated(&self) -> bool {
        self.truncated
    }

    /// Next label prompt to process.
    pub fn next_label_group(&self) -> usize {
        self.next_label_group
    }

    /// Next window within `next_label_group`.
    pub fn next_window(&self) -> usize {
        self.next_window
    }
}

fn progress_identity(text: &str, labels: &[&str], model: &str) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"brain:classifier-progress\0");
    for part in [text.as_bytes(), model.as_bytes()] {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.update(&(labels.len() as u64).to_le_bytes());
    for label in labels {
        hasher.update(&(label.len() as u64).to_le_bytes());
        hasher.update(label.as_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Input-ordered spans, truncation count, and completion status for a batch.
#[derive(Debug)]
pub struct ClassifyOutcome {
    spans: Vec<Vec<ClassifiedSpan>>,
    truncated_inputs: usize,
    partial_finished: Option<Vec<bool>>,
    progress: Vec<Option<ClassifyProgress>>,
    failures: std::collections::BTreeMap<usize, ExtractorError>,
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
            progress: Vec::new(),
            failures: Default::default(),
        }
    }

    /// Build a row-aligned result carrying resumable state for unfinished rows.
    pub fn from_progress_rows(
        rows: impl IntoIterator<Item = (Vec<ClassifiedSpan>, Option<ClassifyProgress>)>,
        truncated_inputs: usize,
    ) -> Self {
        let (spans, progress): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        let partial_finished = progress
            .iter()
            .any(Option::is_some)
            .then(|| progress.iter().map(Option::is_none).collect());
        Self {
            spans,
            truncated_inputs,
            partial_finished,
            progress,
            failures: Default::default(),
        }
    }

    /// Build a row-aligned outcome with per-item refusals and unattempted rows.
    pub fn from_result_rows(
        rows: impl IntoIterator<Item = Option<Result<Vec<ClassifiedSpan>, ExtractorError>>>,
    ) -> Self {
        let mut failures = std::collections::BTreeMap::new();
        let mut outcome = Self::from_rows(
            rows.into_iter().enumerate().map(|(index, row)| match row {
                Some(Ok(spans)) => (spans, true),
                Some(Err(error)) => {
                    failures.insert(index, error);
                    (Vec::new(), false)
                }
                None => (Vec::new(), false),
            }),
            0,
        );
        outcome.failures = failures;
        outcome
    }

    pub fn failure(&self, index: usize) -> Option<&ExtractorError> {
        self.failures.get(&index)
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
            && if self.progress.is_empty() {
                self.partial_finished
                    .as_ref()
                    .is_none_or(|rows| rows[index])
            } else {
                self.progress[index].is_none()
            }
    }

    /// Resumable state for an unfinished row, if the model supports it.
    pub fn progress(&self, index: usize) -> Option<&ClassifyProgress> {
        self.progress.get(index).and_then(Option::as_ref)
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
    /// `predict_batch` unconditionally. Real impls (`LocalClassifier`)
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

    /// Resume row-aligned classifier work. Implementations that cannot
    /// preserve an exact label/window cursor accept only fresh rows.
    fn predict_batch_resumable_within(
        &self,
        inputs: &[(&str, &[&str])],
        progress: &[Option<ClassifyProgress>],
        budget: &ClassifyBudget,
    ) -> Result<ClassifyOutcome, ExtractorError> {
        if inputs.len() != progress.len() {
            return Err(ExtractorError::InferenceFailed {
                reason: "classifier progress row count does not match inputs".into(),
            });
        }
        if progress.iter().any(Option::is_some) {
            return Err(ExtractorError::InferenceFailed {
                reason: "classifier does not support resuming partial rows".into(),
            });
        }
        let outcome = self.predict_batch_within(inputs, budget)?;
        if inputs
            .iter()
            .enumerate()
            .any(|(index, _)| !outcome.is_finished(index) && !outcome.spans()[index].is_empty())
        {
            return Err(ExtractorError::InferenceFailed {
                reason: "classifier returned partial spans without a resumable cursor".into(),
            });
        }
        let rows = inputs
            .iter()
            .enumerate()
            .map(|(index, (text, labels))| {
                let spans = outcome.spans()[index].clone();
                let state = (!outcome.is_finished(index)).then(|| {
                    ClassifyProgress::new(text, labels, self.version(), 0, 0, spans.clone(), false)
                });
                (spans, state)
            })
            .collect::<Vec<_>>();
        Ok(ClassifyOutcome::from_progress_rows(
            rows,
            outcome.truncated_inputs(),
        ))
    }

    /// Use the model's preferred pass width when it owns batch admission.
    fn batch_width(&self) -> Option<std::num::NonZeroUsize> {
        None
    }

    /// Bind row identity and the acceptance floor for models that need them.
    fn for_batch(
        &self,
        _memory_ids: Vec<brain_core::MemoryId>,
        _threshold: f32,
    ) -> Option<Arc<dyn ClassifierModel>> {
        None
    }

    /// Identifier for the inference implementation and model.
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
pub struct LocalClassifier {
    model: boundary::BoundaryClassifier,
}

impl std::fmt::Debug for LocalClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalClassifier")
            .field("fingerprint", &self.version())
            .finish()
    }
}

impl LocalClassifier {
    /// Load the configured native boundary checkpoint before publishing the classifier.
    pub fn load(config: &ClassifierConfig) -> Result<Self, ExtractorError> {
        Ok(Self {
            model: boundary::BoundaryClassifier::load(config)?,
        })
    }
}

impl ClassifierModel for LocalClassifier {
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

    fn predict_batch_resumable_within(
        &self,
        inputs: &[(&str, &[&str])],
        progress: &[Option<ClassifyProgress>],
        budget: &ClassifyBudget,
    ) -> Result<ClassifyOutcome, ExtractorError> {
        self.model
            .predict_batch_resumable_within(inputs, progress, Some(budget))
    }

    fn version(&self) -> &str {
        self.model.version()
    }
}

#[cfg(test)]
mod progress_tests {
    use super::*;

    fn span() -> ClassifiedSpan {
        ClassifiedSpan {
            label: "Person".into(),
            text: "Alice".into(),
            char_start: 0,
            char_end: 5,
            confidence: 0.9,
        }
    }

    #[test]
    fn classifier_resume_contract_binds_identity_and_keeps_partial_output() {
        let labels = ["Person", "Place"];
        let retained = span();
        let progress = ClassifyProgress::new(
            "Alice visited Paris",
            &labels,
            "model-a",
            1,
            3,
            vec![retained.clone()],
            true,
        );

        assert!(progress.matches("Alice visited Paris", &labels, "model-a"));
        assert!(!progress.matches("Alice visited Rome", &labels, "model-a"));
        assert!(!progress.matches("Alice visited Paris", &labels, "model-b"));
        assert!(!progress.matches("Alice visited Paris", &["Place", "Person"], "model-a"));
        assert_eq!(progress.next_label_group(), 1);
        assert_eq!(progress.next_window(), 3);
        assert!(progress.was_truncated());
        assert_eq!(progress.spans(), std::slice::from_ref(&retained));

        let outcome =
            ClassifyOutcome::from_progress_rows([(vec![retained.clone()], Some(progress))], 1);
        assert_eq!(outcome.completion(), ClassifyCompletion::Partial);
        assert!(!outcome.is_finished(0));
        assert_eq!(outcome.spans(), &[vec![retained]]);
        assert_eq!(outcome.progress(0).unwrap().next_window(), 3);
    }
}
