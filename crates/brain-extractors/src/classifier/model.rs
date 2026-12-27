//! Classifier model port and local GLiNER2.5 implementation.

#[path = "boundary.rs"]
mod boundary;

use std::collections::{btree_map::Entry, BTreeMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use brain_core::nodes::assertion_derivation::{
    DetectedMatch, DetectionLabelId, SchemaGenerationId, MAX_DETECTED_SPANS,
};
use brain_core::time::Span;
use brain_core::MemoryId;

use super::config::ClassifierConfig;
use crate::framework::assertion_stages::DetectInput;
use crate::framework::extractor::ExtractorError;

// The classifier worker admits at most one frame of request or response bytes.
pub const CLASSIFIER_FRAME_BYTES: usize = 2 * 1024 * 1024;
pub const CLASSIFIER_MAX_INPUT_BYTES: usize = 64 * 1024;

#[derive(Debug)]
pub struct GroupedClassifyLabel {
    pub id: DetectionLabelId,
    pub prompt: Box<str>,
}

/// One memory's utterance and ordered active-schema prompts.
#[derive(Debug)]
pub struct GroupedClassifyRequest {
    memory_id: MemoryId,
    schema_generation_id: SchemaGenerationId,
    text: String,
    groups: Vec<Vec<GroupedClassifyLabel>>,
    input_bytes: usize,
    max_group_windows: usize,
    max_findings: usize,
    deadline: Instant,
    progress: Option<GroupedClassifyProgress>,
}

impl GroupedClassifyRequest {
    pub fn new(
        input: &DetectInput<'_>,
        progress: Option<GroupedClassifyProgress>,
    ) -> Result<Self, ExtractorError> {
        if input.text.len() > CLASSIFIER_MAX_INPUT_BYTES {
            return Err(classifier_limit("classifier utterance bytes"));
        }
        let labels = input.labels().groups();
        let mut bytes = charge(size_of::<Self>(), input.text.len(), CLASSIFIER_FRAME_BYTES)?;
        for group in labels {
            bytes = charge(
                bytes,
                size_of::<Vec<GroupedClassifyLabel>>(),
                CLASSIFIER_FRAME_BYTES,
            )?;
            for label in &group.labels {
                bytes = charge(
                    bytes,
                    size_of::<GroupedClassifyLabel>(),
                    CLASSIFIER_FRAME_BYTES,
                )?;
                bytes = charge(bytes, label.prompt.len(), CLASSIFIER_FRAME_BYTES)?;
            }
        }
        if !input.text.trim().is_empty() && labels.len() > input.limits.max_group_windows {
            return Err(classifier_limit("classifier group windows"));
        }
        Ok(Self {
            memory_id: input.memory_id,
            schema_generation_id: input.schema.schema_generation_id(),
            text: input.text.to_owned(),
            groups: labels
                .iter()
                .map(|group| {
                    group
                        .labels
                        .iter()
                        .map(|label| GroupedClassifyLabel {
                            id: label.id,
                            prompt: label.prompt.clone(),
                        })
                        .collect()
                })
                .collect(),
            input_bytes: bytes,
            max_group_windows: input.limits.max_group_windows,
            max_findings: input.limits.max_findings.min(MAX_DETECTED_SPANS),
            deadline: input.deadline,
            progress,
        })
    }

    pub fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    pub fn schema_generation_id(&self) -> SchemaGenerationId {
        self.schema_generation_id
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn groups(&self) -> &[Vec<GroupedClassifyLabel>] {
        &self.groups
    }

    pub fn max_group_windows(&self) -> usize {
        self.max_group_windows
    }

    pub fn max_findings(&self) -> usize {
        self.max_findings
    }

    pub fn deadline(&self) -> Instant {
        self.deadline
    }

    pub fn reservation_bytes(&self) -> usize {
        let group_bytes = self.groups.len() * size_of::<Vec<DetectedMatch>>();
        let result_bytes = self.max_findings * size_of::<DetectedMatch>();
        // Each admitted request can retain one progress value and one response.
        self.input_bytes + 2 * (size_of::<GroupedClassifyProgress>() + group_bytes + result_bytes)
    }

    pub fn defer(&mut self) -> GroupedClassifyOutcome {
        GroupedClassifyOutcome::Deferred(self.progress.take())
    }

    pub fn validate_outcome(&self, outcome: &GroupedClassifyOutcome) -> Result<(), ExtractorError> {
        let GroupedClassifyOutcome::Complete(groups) = outcome else {
            return Ok(());
        };
        if groups.len() != self.groups.len() {
            return Err(invalid_group_output());
        }
        let mut remaining = self.max_findings;
        for (spans, labels) in groups.iter().zip(&self.groups) {
            remaining = remaining
                .checked_sub(spans.len())
                .ok_or_else(|| classifier_limit("classifier findings"))?;
            for span in spans {
                if !(0.0..=1.0).contains(&span.score)
                    || span.span.slice(&self.text).is_err()
                    || !labels.iter().any(|label| label.id == span.label)
                {
                    return Err(invalid_group_output());
                }
            }
        }
        Ok(())
    }

    fn identity(&self, model: &str) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new_derive_key("Brain grouped classifier progress");
        hasher.update(&self.memory_id.raw().to_be_bytes());
        hasher.update(self.schema_generation_id.as_bytes());
        hash_part(&mut hasher, self.text.as_bytes());
        hash_part(&mut hasher, model.as_bytes());
        hasher.update(&(self.max_group_windows as u64).to_le_bytes());
        hasher.update(&(self.max_findings as u64).to_le_bytes());
        for group in &self.groups {
            hasher.update(&(group.len() as u64).to_le_bytes());
            for label in group {
                hasher.update(&label.id.0.to_le_bytes());
                hash_part(&mut hasher, label.prompt.as_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }
}

/// Completed groups and the current window cursor for a single memory and snapshot.
#[derive(Debug)]
pub struct GroupedClassifyProgress {
    identity: [u8; 32],
    groups: Vec<Vec<DetectedMatch>>,
    pending: GroupWindowProgress,
    windows: usize,
}

#[derive(Debug, Default)]
struct GroupWindowProgress {
    prompt: usize,
    window: usize,
    spans: Vec<DetectedMatch>,
}

impl GroupedClassifyProgress {
    fn resume(request: &mut GroupedClassifyRequest, model: &str) -> Self {
        let identity = request.identity(model);
        request
            .progress
            .take()
            .filter(|state| state.identity == identity)
            .unwrap_or(Self {
                identity,
                groups: Vec::new(),
                pending: GroupWindowProgress::default(),
                windows: 0,
            })
    }

    fn finish(self, budget: &ClassifyBudget) -> GroupedClassifyOutcome {
        if budget.is_spent() {
            GroupedClassifyOutcome::Deferred(Some(self))
        } else {
            GroupedClassifyOutcome::Complete(self.groups)
        }
    }
}

#[derive(Debug)]
pub enum GroupedClassifyOutcome {
    /// One span vector per requested group, in group order.
    Complete(Vec<Vec<DetectedMatch>>),
    Deferred(Option<GroupedClassifyProgress>),
}

fn hash_part(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn classifier_limit(limit: &'static str) -> ExtractorError {
    ExtractorError::ResourceLimit { index: 0, limit }
}

fn invalid_group_output() -> ExtractorError {
    ExtractorError::OutputDecodeFailed {
        reason: "invalid classifier group result".into(),
    }
}

struct GroupFindings {
    spans: BTreeMap<(u32, u32, DetectionLabelId), DetectedMatch>,
    limit: usize,
}

impl GroupFindings {
    fn new(limit: usize) -> Self {
        Self {
            spans: BTreeMap::new(),
            limit,
        }
    }

    fn push(&mut self, finding: DetectedMatch) -> Result<(), ExtractorError> {
        let full = self.spans.len() >= self.limit;
        match self
            .spans
            .entry((finding.span.start(), finding.span.end(), finding.label))
        {
            Entry::Occupied(mut entry) => {
                if finding.score > entry.get().score {
                    entry.insert(finding);
                }
            }
            Entry::Vacant(entry) => {
                if full {
                    return Err(classifier_limit("classifier findings"));
                }
                entry.insert(finding);
            }
        }
        Ok(())
    }

    fn finish(self) -> Vec<DetectedMatch> {
        self.spans.into_values().collect()
    }

    fn push_span(
        &mut self,
        labels: &[GroupedClassifyLabel],
        prompt: &str,
        start: usize,
        end: usize,
        score: f32,
        text: &str,
    ) -> Result<(), ExtractorError> {
        let start = u32::try_from(start).map_err(|_| invalid_group_output())?;
        let end = u32::try_from(end).map_err(|_| invalid_group_output())?;
        let span = Span::new(start, end).map_err(|_| invalid_group_output())?;
        if !(0.0..=1.0).contains(&score) || span.slice(text).is_err() {
            return Err(invalid_group_output());
        }
        let mut matches = labels
            .iter()
            .filter(|label| label.prompt.as_ref() == prompt)
            .peekable();
        if matches.peek().is_none() {
            return Err(invalid_group_output());
        }
        for label in matches {
            self.push(DetectedMatch {
                label: label.id,
                span,
                score,
            })?;
        }
        Ok(())
    }
}

fn charge(used: usize, added: usize, max: usize) -> Result<usize, ExtractorError> {
    used.checked_add(added)
        .filter(|&total| total <= max)
        .ok_or_else(|| classifier_limit("classifier bytes"))
}

/// Deadline and shared cancellation signal for a classification batch.
#[derive(Debug, Clone)]
pub struct ClassifyBudget {
    deadline: Instant,
    cancel: Arc<AtomicBool>,
    abandoned: Option<Arc<AtomicBool>>,
}

impl ClassifyBudget {
    /// Create a budget that expires at the deadline or when the cancel flag is set.
    pub fn new(deadline: Instant, cancel: Arc<AtomicBool>) -> Self {
        Self {
            deadline,
            cancel,
            abandoned: None,
        }
    }

    pub fn with_abandonment(mut self, abandoned: Arc<AtomicBool>) -> Self {
        self.abandoned = Some(abandoned);
        self
    }

    pub fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Return whether the deadline has elapsed or cancellation was requested.
    pub fn is_spent(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
            || self
                .abandoned
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            || Instant::now() >= self.deadline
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
    /// Classify a memory's ordered prompt groups. Windowed models account for every
    /// prompt window. Scripted models consume one window per nonempty group.
    fn predict_grouped(
        &self,
        request: &mut GroupedClassifyRequest,
        budget: &ClassifyBudget,
    ) -> Result<GroupedClassifyOutcome, ExtractorError> {
        let mut state = GroupedClassifyProgress::resume(request, self.version());
        let mut remaining = request.max_findings - state.groups.iter().map(Vec::len).sum::<usize>();
        let empty = request.text.trim().is_empty();
        for labels in &request.groups[state.groups.len()..] {
            if budget.is_spent() {
                return Ok(GroupedClassifyOutcome::Deferred(Some(state)));
            }
            if empty {
                state.groups.push(Vec::new());
                continue;
            }
            if state.windows >= request.max_group_windows {
                return Err(classifier_limit("classifier group windows"));
            }
            state.windows += 1;
            let prompts: Vec<_> = labels.iter().map(|label| label.prompt.as_ref()).collect();
            let mut findings = GroupFindings::new(remaining);
            for span in self.predict(&request.text, &prompts)? {
                findings.push_span(
                    labels,
                    &span.label,
                    span.char_start,
                    span.char_end,
                    span.confidence,
                    &request.text,
                )?;
            }
            let findings = findings.finish();
            remaining -= findings.len();
            state.groups.push(findings);
        }
        Ok(state.finish(budget))
    }

    /// Classify several memories' grouped requests in one call: one result per
    /// request, in request order. A failure answers only the requests it
    /// reached. Models that classify one memory at a time answer each request
    /// with [`Self::predict_grouped`].
    fn predict_grouped_many(
        &self,
        requests: &mut [GroupedClassifyRequest],
        budget: &ClassifyBudget,
    ) -> Vec<Result<GroupedClassifyOutcome, ExtractorError>> {
        requests
            .iter_mut()
            .map(|request| self.predict_grouped(request, budget))
            .collect()
    }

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
    fn predict_grouped(
        &self,
        request: &mut GroupedClassifyRequest,
        budget: &ClassifyBudget,
    ) -> Result<GroupedClassifyOutcome, ExtractorError> {
        self.model.predict_grouped(request, budget)
    }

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
