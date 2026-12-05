//! Classifier model port and local GLiNER2.5 implementation.

#[path = "boundary.rs"]
mod boundary;

use super::config::ClassifierConfig;
use crate::framework::extractor::ExtractorError;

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

    fn version(&self) -> &str {
        self.model.version()
    }
}
