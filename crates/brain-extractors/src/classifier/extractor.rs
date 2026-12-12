//! ClassifierExtractor — `Extractor` impl for the classifier tier.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::ExtractorId;
use brain_core::{ExtractorKind, Memory};
use brain_protocol::schema::ExtractorTarget;

use super::classifier_label;
use super::model::{
    ClassifiedSpan, ClassifierModel, ClassifyBudget, ClassifyOutcome, ClassifyProgress,
};
use super::offload::ClassifierOffload;
use crate::framework::extractor::{
    BatchRowOutcome, ExtractionContext, ExtractionFailureClass, ExtractionFuture, ExtractionResult,
    ExtractionStatus, Extractor, ExtractorError,
};
use crate::framework::item::{EntityMention, ExtractedItem};

/// Wires a [`ClassifierModel`] to the extraction pipeline. Carries the
/// active schema's entity-type qnames (`target_labels`) as the label
/// set to pass on every `predict()` call.
pub struct ClassifierExtractor {
    id: ExtractorId,
    name: String,
    target: ExtractorTarget,
    extractor_version: u32,
    confidence_threshold: f32,
    model: Option<Arc<dyn ClassifierModel>>,
    /// Label set passed to `ClassifierModel::predict` on every
    /// dispatch. Snapshotted at shard startup from the schema's
    /// entity-type registry. Empty → degraded (no labels = nothing
    /// to classify against).
    target_labels: Arc<Vec<String>>,
    /// Where the batched forward pass runs. `None` runs it on the calling
    /// thread, which is correct for a caller with no reactor to protect and
    /// ruinous for one that has: see [`ClassifierOffload`].
    offload: Option<Arc<dyn ClassifierOffload>>,
    /// Reason captured at construction time when the model couldn't
    /// load — surfaces in every degraded dispatch.
    degraded_reason: Option<String>,
}

/// Memories one forward pass carries.
///
/// The backbone has no amortisation left past the resolved width — a batched
/// pass over it costs about what one memory costs alone, and beyond it the
/// pass pads every row to the longest row's token count — so a wider
/// micro-batch is split into passes of this size rather than run as one.
/// Never zero: a pass over no memory classifies nothing.
#[must_use]
pub fn pass_width(bounds: &brain_core::bounds::MachineBounds) -> usize {
    bounds.classifier_batch.max(1)
}

impl ClassifierExtractor {
    /// Fully-wired extractor with a loaded model + non-empty label
    /// snapshot.
    pub fn new(
        id: ExtractorId,
        name: String,
        target: ExtractorTarget,
        extractor_version: u32,
        confidence_threshold: f32,
        model: Arc<dyn ClassifierModel>,
        target_labels: Arc<Vec<String>>,
    ) -> Self {
        Self {
            id,
            name,
            target,
            extractor_version,
            confidence_threshold,
            model: Some(model),
            target_labels,
            offload: None,
            degraded_reason: None,
        }
    }

    /// Degraded extractor — no model loaded. Every dispatch writes a
    /// `SkippedDisabled` audit row with the captured reason.
    pub fn degraded(
        id: ExtractorId,
        name: String,
        target: ExtractorTarget,
        extractor_version: u32,
        confidence_threshold: f32,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            id,
            name,
            target,
            extractor_version,
            confidence_threshold,
            model: None,
            target_labels: Arc::new(Vec::new()),
            offload: None,
            degraded_reason: Some(reason.into()),
        }
    }

    /// Attach the offloader the batched forward pass runs on.
    ///
    /// Separate from the constructors because which executor should carry the
    /// pass is a property of the deployment, not of the extractor definition:
    /// a shard supplies one to keep its reactor answering, a test or a
    /// benchmark supplies `None` and the pass runs inline.
    #[must_use]
    pub fn with_offload(mut self, offload: Option<Arc<dyn ClassifierOffload>>) -> Self {
        self.offload = offload;
        self
    }

    /// True iff a model is wired in.
    pub fn is_loaded(&self) -> bool {
        self.model.is_some()
    }

    /// Snapshot of the labels passed to every `predict()` call.
    pub fn target_labels(&self) -> &[String] {
        &self.target_labels
    }

    /// Build the (`simple_labels`, `qname_by_simple`) pair the classifier
    /// path uses to feed the model plain labels and then remap them back
    /// to qnames on the way out. Pulled out of `run` so the batched
    /// path can share it without copy-paste. `labels` is the effective
    /// label set for this dispatch — the per-cycle schema snapshot when the
    /// worker supplies one, else the set baked in at construction.
    fn resolve_labels(&self, labels: &[String]) -> (Vec<String>, HashMap<String, String>) {
        let mut seen = std::collections::HashSet::new();
        let mut collision = false;
        for q in labels.iter() {
            if !seen.insert(classifier_label(q.as_str())) {
                collision = true;
                break;
            }
        }
        if collision {
            tracing::warn!(
                target: "brain_extractors::classifier",
                "simple-label collision across namespaces; passing underscore-encoded qnames to the model — accuracy degraded"
            );
            let simples: Vec<String> = labels.iter().map(|q| q.replace(':', "_")).collect();
            let map: HashMap<String, String> = labels
                .iter()
                .zip(simples.iter())
                .map(|(q, s)| (s.clone(), q.clone()))
                .collect();
            (simples, map)
        } else {
            let simples: Vec<String> = labels
                .iter()
                .map(|q| classifier_label(q.as_str()))
                .collect();
            let map: HashMap<String, String> = labels
                .iter()
                .map(|q| (classifier_label(q.as_str()), q.clone()))
                .collect();
            (simples, map)
        }
    }

    /// The worker's schema snapshot takes precedence over the startup labels.
    fn effective_labels<'a>(&'a self, ctx: &'a ExtractionContext<'a>) -> &'a [String] {
        ctx.entity_type_labels.unwrap_or(&self.target_labels)
    }

    /// Project a vector of classifier spans for one memory into the
    /// extractor's `ExtractedItem` output, applying confidence
    /// threshold and the simple→qname remap. Shared between the
    /// single-input `run` and batched `run_batch` paths.
    fn project_spans(
        &self,
        spans: Vec<ClassifiedSpan>,
        qname_by_label: &HashMap<String, String>,
    ) -> Vec<ExtractedItem> {
        let mut items = Vec::new();
        for mut span in spans {
            if span.confidence < self.confidence_threshold {
                continue;
            }
            match qname_by_label.get(span.label.as_str()) {
                Some(qname) => span.label = qname.clone(),
                None => continue,
            }
            // Drop non-referential spans the model tags as entities:
            // pronouns ("I", "you", "they"), bare determiners, and
            // single-character noise. These resolve to junk entities and
            // pollute the entity graph (and its Mentions edges) without
            // naming a real referent.
            if is_non_referential_span(&span.text) {
                continue;
            }
            // Drop temporal spans ("Last Friday", "yesterday") the model
            // tags as entities: a date/relative-time phrase names no
            // referent, so it must not become a Person / entity node.
            if crate::resolver::is_temporal_expression_surface(&span.text) {
                continue;
            }
            // Drop a span that merely restates its own type. Labels are
            // handed to the model as natural language (`AgentPolicy` →
            // "Agent Policy"), so a sentence that names the type out loud —
            // "the agent policy CheckoutBot" — gets the type words tagged
            // alongside the instance. That produced an `AgentPolicy` entity
            // literally named "agent policy" and an `EvalRun` named
            // "EvalRun", sitting beside the real CheckoutBot and
            // EvalRun-42. They are invisible to endpoint validation,
            // because a node that echoes its type carries exactly the type
            // the relation expects, so `evaluated` happily pointed at the
            // generic "EvalRun" instead of the run in the text.
            if is_label_echo(&span.text, &span.label) {
                continue;
            }
            if let Some(item) = self.project(span) {
                match item {
                    // The model frequently tags conjoined names ("Alice and
                    // Carol") as a single Person span, collapsing multiple
                    // people into one entity and killing relations between
                    // them. Split those into one mention per name. The split
                    // is conservative (Person-only, ≥2 name-like parts), so
                    // the common single-name case passes through unchanged.
                    ExtractedItem::EntityMention(m) => {
                        for split in split_person_conjunction(m) {
                            items.push(ExtractedItem::EntityMention(split));
                        }
                    }
                    other => items.push(other),
                }
            }
        }
        items
    }

    fn project(&self, span: ClassifiedSpan) -> Option<ExtractedItem> {
        match &self.target {
            ExtractorTarget::Entity { .. } | ExtractorTarget::EntityOrStatement => {
                // `span.label` is already the fully-qualified qname — the
                // run() loop remaps the model's simple label back before
                // calling us.
                Some(ExtractedItem::EntityMention(EntityMention {
                    entity_type_qname: span.label,
                    text: span.text,
                    start: span.char_start,
                    end: span.char_end,
                    confidence: span.confidence,
                    extractor_id: self.id.raw(),
                    extractor_version: self.extractor_version,
                }))
            }
            // Statement / Relation classifier targets are not the
            // classifier tier's job — extractors targeting those kinds
            // emit nothing without failing.
            _ => None,
        }
    }

    async fn run_batch_core(
        &self,
        ctx: &ExtractionContext<'_>,
        mems: &[Memory],
        budget: Option<&ClassifyBudget>,
        progress: Option<&[Option<ClassifyProgress>]>,
    ) -> Vec<BatchRowOutcome> {
        let at = ctx.now_unix_nanos;
        if mems.is_empty() {
            return Vec::new();
        }

        // No model / no labels: every row gets the same skipped
        // result, no model work.
        let Some(model) = self.model.as_ref() else {
            let reason = self
                .degraded_reason
                .as_deref()
                .unwrap_or("classifier model not loaded");
            return mems
                .iter()
                .map(|_| ExtractionResult::skipped(ExtractionStatus::SkippedDisabled, reason, at))
                .map(BatchRowOutcome::Finished)
                .collect();
        };
        let labels = self.effective_labels(ctx);
        if labels.is_empty() {
            return mems
                .iter()
                .map(|_| {
                    ExtractionResult::skipped(
                        ExtractionStatus::SkippedDisabled,
                        "no entity-type labels declared by the active schema",
                        at,
                    )
                })
                .map(BatchRowOutcome::Finished)
                .collect();
        }

        let (label_owned, qname_by_label) = self.resolve_labels(labels);

        let pass_width = model.batch_width().map_or_else(
            || pass_width(brain_core::bounds::active()),
            std::num::NonZeroUsize::get,
        );

        let mut out = Vec::with_capacity(mems.len());
        for (pass_index, pass) in mems.chunks(pass_width).enumerate() {
            if budget.is_some_and(ClassifyBudget::is_spent) {
                out.resize_with(mems.len(), || BatchRowOutcome::Deferred);
                break;
            }
            let start = pass_index * pass_width;
            let pass_progress = progress
                .map(|rows| rows[start..start + pass.len()].to_vec())
                .unwrap_or_else(|| vec![None; pass.len()]);

            let texts: Vec<String> = pass
                .iter()
                .map(|m| m.text.as_deref().unwrap_or("").to_string())
                .collect();

            // The forward pass is uninterruptible CPU work — 3.82 s per
            // micro-batch, 97% of an extraction cycle — and this tier is
            // driven from a worker that shares its shard's reactor thread
            // with every request that shard serves. Run on that thread it
            // stalls all of them: against a 1.80 ms median, two writes in a
            // ten-second window took 3.93 s and 3.86 s, one per one-second
            // tick. An offloader moves the pass to a thread the reactor does
            // not wait on. With none attached — a test, a benchmark, an
            // offline tool, none of which has a reactor to protect — the pass
            // runs here, as the single-input path does.
            let bound_model = model.for_batch(
                pass.iter().map(|memory| memory.id).collect(),
                self.confidence_threshold,
            );
            let model = bound_model.as_ref().unwrap_or(model);
            let outcome = match &self.offload {
                Some(offload) => match budget {
                    Some(budget) => {
                        offload
                            .predict_batch_resumable_within(
                                Arc::clone(model),
                                texts,
                                label_owned.clone(),
                                pass_progress,
                                budget.clone(),
                            )
                            .await
                    }
                    None => offload
                        .predict_batch(Arc::clone(model), texts, label_owned.clone())
                        .await
                        .map(|spans| {
                            ClassifyOutcome::from_rows(spans.into_iter().map(|s| (s, true)), 0)
                        }),
                },
                None => {
                    let label_refs: Vec<&str> = label_owned.iter().map(String::as_str).collect();
                    let batch_inputs: Vec<(&str, &[&str])> = texts
                        .iter()
                        .map(|t| (t.as_str(), label_refs.as_slice()))
                        .collect();
                    match budget {
                        Some(budget) => model.predict_batch_resumable_within(
                            &batch_inputs,
                            &pass_progress,
                            budget,
                        ),
                        None => model.predict_batch(&batch_inputs).map(|spans| {
                            ClassifyOutcome::from_rows(spans.into_iter().map(|s| (s, true)), 0)
                        }),
                    }
                }
            };

            // A failed pass fails only the memories that were inside it.
            let outcome = match outcome {
                Ok(b) => b,
                Err(e) => {
                    let retryable = matches!(e, ExtractorError::ClassifierUnavailable { .. });
                    if retryable && budget.is_some() {
                        out.resize_with(mems.len(), || BatchRowOutcome::WorkerUnavailable);
                        break;
                    }
                    tracing::debug!(
                        target: "brain_extractors::classifier",
                        error = %e,
                        batch_size = pass.len(),
                        "classifier predict_batch failed"
                    );
                    let msg = e.to_string();
                    out.extend(pass.iter().map(|_| {
                        let failure = ExtractionResult::failure(msg.clone(), at, at);
                        BatchRowOutcome::Finished(if retryable {
                            failure.with_failure_class(ExtractionFailureClass::Transient)
                        } else {
                            failure
                        })
                    }));
                    continue;
                }
            };

            debug_assert_eq!(outcome.spans().len(), pass.len());
            for index in 0..pass.len() {
                if let Some(error) = outcome.failure(index) {
                    let row = if matches!(error, ExtractorError::ClassifierUnavailable { .. }) {
                        BatchRowOutcome::WorkerUnavailable
                    } else {
                        BatchRowOutcome::Finished(ExtractionResult::failure(
                            error.to_string(),
                            at,
                            at,
                        ))
                    };
                    out.push(row);
                    continue;
                }
                let spans = outcome.spans()[index].clone();
                if !outcome.is_finished(index) {
                    out.push(match outcome.progress(index) {
                        Some(progress) => BatchRowOutcome::DeferredWithProgress {
                            extractor_id: self.id,
                            progress: progress.clone(),
                        },
                        None => BatchRowOutcome::Deferred,
                    });
                    continue;
                }

                for s in &spans {
                    tracing::debug!(
                        target: "brain_extractors::classifier",
                        label = %s.label,
                        score = s.confidence,
                        threshold = self.confidence_threshold,
                        accepted = s.confidence >= self.confidence_threshold,
                        "classifier span"
                    );
                }
                let items = self.project_spans(spans, &qname_by_label);
                out.push(BatchRowOutcome::Finished(ExtractionResult::success(
                    items, at, at,
                )));
            }
        }
        out
    }
}

/// True for spans that name no real referent and must not become
/// entities: a span with no alphabetic character (pure punctuation/digits),
/// or a closed-class function word. The closed-class check is the shared
/// `brain_core::is_non_referential_surface` backstop (one source of truth with
/// the apply path). Conservative — exact whole-surface match — so real names
/// like "Ian" or "Al" pass.
fn is_non_referential_span(text: &str) -> bool {
    let t = text.trim();
    if !t.chars().any(|c| c.is_alphabetic()) {
        return true;
    }
    brain_core::is_non_referential_surface(t)
}

/// Split a Person mention whose text is a conjunction of names
/// ("Alice and Carol", "Alice, Bob, and Carol") into one mention per
/// name. Conservative on purpose:
///
/// - Person entities only — conjoined Org/Concept names ("Research and
///   Development") must stay whole, and the model tags those as non-Person,
///   so scoping to Person avoids the false splits.
/// - Only splits when ≥2 non-empty, alphabetic parts result; otherwise
///   the original mention is returned unchanged (the common single-name
///   path allocates nothing extra beyond the one-element Vec).
///
/// Each name keeps its own UTF-8 byte range within the source text.
fn split_person_conjunction(m: EntityMention) -> Vec<EntityMention> {
    // First-colon split (`namespace:name`), consistent with every other qname
    // parse site; `name` is colon-free so this equals the last segment.
    let type_name = m
        .entity_type_qname
        .split_once(':')
        .map_or(m.entity_type_qname.as_str(), |(_, n)| n);
    if type_name != "Person" {
        return vec![m];
    }
    let parts: Vec<&str> = m
        .text
        .split([',', '&'])
        .flat_map(|p| p.split(" and "))
        .map(str::trim)
        .filter(|p| !p.is_empty() && p.chars().any(char::is_alphabetic))
        .collect();
    if parts.len() < 2 {
        return vec![m];
    }
    let mention_address = m.text.as_ptr().addr();
    parts
        .into_iter()
        .map(|name| {
            // Each trimmed name is a slice of the original mention text.
            let start = m.start + (name.as_ptr().addr() - mention_address);
            EntityMention {
                entity_type_qname: m.entity_type_qname.clone(),
                text: name.to_string(),
                start,
                end: start + name.len(),
                confidence: m.confidence,
                extractor_id: m.extractor_id,
                extractor_version: m.extractor_version,
            }
        })
        .collect()
}

impl Extractor for ClassifierExtractor {
    fn id(&self) -> ExtractorId {
        self.id
    }

    fn kind(&self) -> ExtractorKind {
        ExtractorKind::Classifier
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn extractor_version(&self) -> u32 {
        self.extractor_version
    }

    fn is_wired(&self) -> bool {
        self.model.is_some()
    }

    fn run<'a>(&'a self, ctx: &'a ExtractionContext<'a>, mem: &'a Memory) -> ExtractionFuture<'a> {
        Box::pin(async move {
            let at = ctx.now_unix_nanos;
            let text = mem.text.as_deref().unwrap_or("");

            let Some(model) = self.model.as_ref() else {
                let reason = self
                    .degraded_reason
                    .as_deref()
                    .unwrap_or("classifier model not loaded");
                return ExtractionResult::skipped(ExtractionStatus::SkippedDisabled, reason, at);
            };

            let labels = self.effective_labels(ctx);
            if labels.is_empty() {
                return ExtractionResult::skipped(
                    ExtractionStatus::SkippedDisabled,
                    "no entity-type labels declared by the active schema",
                    at,
                );
            }

            let (label_owned, qname_by_label) = self.resolve_labels(labels);
            let label_refs: Vec<&str> = label_owned.iter().map(String::as_str).collect();
            let bound_model = model.for_batch(vec![mem.id], self.confidence_threshold);
            let model = bound_model.as_ref().unwrap_or(model);
            let predicted = match self.offload.as_ref().filter(|_| bound_model.is_some()) {
                Some(offload) => offload
                    .predict_batch(Arc::clone(model), vec![text.to_owned()], label_owned)
                    .await
                    .map(|mut batch| batch.pop().unwrap_or_default()),
                None => model.predict(text, &label_refs),
            };
            let spans = match predicted {
                Ok(s) => s,
                Err(e) => {
                    tracing::error!(
                        target: "brain_extractors::classifier",
                        error = %e,
                        "classifier predict failed"
                    );
                    let reason = e.to_string();
                    if matches!(e, ExtractorError::ClassifierUnavailable { .. }) {
                        return ExtractionResult::failure(reason, at, at)
                            .with_failure_class(ExtractionFailureClass::Transient);
                    }
                    return ExtractionResult::failure(reason, at, at);
                }
            };

            for s in &spans {
                tracing::debug!(
                    target: "brain_extractors::classifier",
                    label = %s.label,
                    score = s.confidence,
                    threshold = self.confidence_threshold,
                    accepted = s.confidence >= self.confidence_threshold,
                    "classifier span"
                );
            }

            let items = self.project_spans(spans, &qname_by_label);
            ExtractionResult::success(items, at, at)
        })
    }

    fn run_batch<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [Memory],
    ) -> Pin<Box<dyn Future<Output = Vec<ExtractionResult>> + Send + 'a>> {
        Box::pin(async move {
            self.run_batch_core(ctx, mems, None, None)
                .await
                .into_iter()
                .map(|row| match row {
                    BatchRowOutcome::Finished(result) => result,
                    // A batch without a budget cannot defer.
                    BatchRowOutcome::Deferred | BatchRowOutcome::WorkerUnavailable => {
                        ExtractionResult::failure(
                            "classifier budget spent before this memory was classified",
                            ctx.now_unix_nanos,
                            ctx.now_unix_nanos,
                        )
                    }
                    BatchRowOutcome::DeferredWithProgress { .. } => ExtractionResult::failure(
                        "classifier budget spent before this memory was classified",
                        ctx.now_unix_nanos,
                        ctx.now_unix_nanos,
                    ),
                })
                .collect()
        })
    }

    fn run_batch_within<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [Memory],
        budget: &'a ClassifyBudget,
    ) -> Pin<Box<dyn Future<Output = Vec<BatchRowOutcome>> + Send + 'a>> {
        Box::pin(self.run_batch_core(ctx, mems, Some(budget), None))
    }

    fn run_batch_with_progress<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [Memory],
        budget: &'a ClassifyBudget,
        progress: &'a [Option<ClassifyProgress>],
    ) -> Pin<Box<dyn Future<Output = Vec<BatchRowOutcome>> + Send + 'a>> {
        Box::pin(async move {
            if progress.len() != mems.len() {
                return mems
                    .iter()
                    .map(|_| {
                        BatchRowOutcome::Finished(ExtractionResult::failure(
                            "classifier progress row count does not match inputs",
                            ctx.now_unix_nanos,
                            ctx.now_unix_nanos,
                        ))
                    })
                    .collect();
            }
            self.run_batch_core(ctx, mems, Some(budget), Some(progress))
                .await
        })
    }
}

/// Whether `text` says nothing more than the type it was tagged as.
///
/// Compared on alphanumerics only, case-folded, so "agent policy",
/// "Agent Policy" and "AgentPolicy" all collapse onto the label
/// `mirror:AgentPolicy`. An instance that merely extends the type name
/// ("EvalRun-42") keeps its extra characters and survives.
pub fn is_label_echo(text: &str, label_qname: &str) -> bool {
    fn squash(s: &str) -> String {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    }
    let simple = super::simple_label(label_qname);
    let t = squash(text);
    !t.is_empty() && t == squash(simple)
}

#[cfg(test)]
mod projection_tests {
    use std::sync::Arc;

    use brain_core::ExtractorId;
    use brain_protocol::schema::ExtractorTarget;

    use super::ClassifierExtractor;
    use crate::classifier::model::{ClassifiedSpan, ClassifierModel};
    use crate::framework::extractor::ExtractorError;
    use crate::framework::item::ExtractedItem;

    struct UnusedModel;

    impl ClassifierModel for UnusedModel {
        fn predict(&self, _: &str, _: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            panic!("projection never runs the model");
        }

        fn version(&self) -> &str {
            "unused"
        }
    }

    #[test]
    fn project_emits_brain_qname_verbatim_from_span_label() {
        let ext = ClassifierExtractor::new(
            ExtractorId::from(1),
            "brain:classifier".into(),
            ExtractorTarget::Entity {
                entity_type: "brain:Person".into(),
            },
            1,
            0.5,
            Arc::new(UnusedModel),
            Arc::new(vec!["brain:Person".into(), "brain:Organization".into()]),
        );
        let span = ClassifiedSpan {
            label: "brain:Organization".into(),
            text: "Acme".into(),
            char_start: 0,
            char_end: 4,
            confidence: 0.9,
        };
        let item = ext.project(span).expect("entity span projects");
        match item {
            ExtractedItem::EntityMention(em) => {
                assert_eq!(em.entity_type_qname, "brain:Organization");
                assert_eq!(em.text, "Acme");
            }
            other => panic!("expected EntityMention, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod conjunction_tests {
    use super::{is_non_referential_span, split_person_conjunction};
    use crate::framework::item::EntityMention;

    fn mention(qname: &str, text: &str) -> EntityMention {
        EntityMention {
            entity_type_qname: qname.to_string(),
            text: text.to_string(),
            start: 0,
            end: text.len(),
            confidence: 0.9,
            extractor_id: 2,
            extractor_version: 1,
        }
    }

    fn texts(ms: Vec<EntityMention>) -> Vec<String> {
        ms.into_iter().map(|m| m.text).collect()
    }

    #[test]
    fn non_referential_spans_are_rejected() {
        // Pronouns / determiners / non-alpha noise → dropped.
        for junk in [
            "I", "you", "We", "they", "It", "the", "this", "Their", "someone", "  ", "123", "-",
        ] {
            assert!(
                is_non_referential_span(junk),
                "{junk:?} should be rejected as non-referential"
            );
        }
        // Real names — including short ones — pass.
        for name in ["Alice", "Ian", "Al", "Phoenix Project", "Caroline"] {
            assert!(
                !is_non_referential_span(name),
                "{name:?} should pass as a real referent"
            );
        }
    }

    #[test]
    fn splits_two_names() {
        let out = split_person_conjunction(mention("brain:Person", "Alice and Carol"));
        assert_eq!(texts(out), vec!["Alice", "Carol"]);
    }

    #[test]
    fn splits_oxford_list() {
        let out = split_person_conjunction(mention("brain:Person", "Alice, Bob, and Carol"));
        assert_eq!(texts(out), vec!["Alice", "Bob", "Carol"]);
    }

    #[test]
    fn keeps_single_multiword_name() {
        let out = split_person_conjunction(mention("brain:Person", "Priya Sharma"));
        assert_eq!(texts(out), vec!["Priya Sharma"]);
    }

    #[test]
    fn does_not_split_non_person() {
        // A conjoined Org/Concept name must stay whole — the split is
        // Person-scoped precisely to avoid wrecking these.
        let out = split_person_conjunction(mention("brain:Concept", "Research and Development"));
        assert_eq!(texts(out), vec!["Research and Development"]);
    }

    #[test]
    fn offsets_track_each_name() {
        let out = split_person_conjunction(mention("brain:Person", "Alice and Carol"));
        assert_eq!((out[0].start, out[0].end), (0, 5)); // "Alice"
        assert_eq!((out[1].start, out[1].end), (10, 15)); // "Carol"
    }

    #[test]
    fn offsets_track_each_occurrence_in_utf8_source() {
        let source = "🙂 Met Élodie, 林, and Élodie.";
        let mut input = mention("brain:Person", "Élodie, 林, and Élodie");
        input.start = "🙂 Met ".len();
        input.end += input.start;

        let out = split_person_conjunction(input);

        assert_eq!(out.len(), 3);
        for (split, range) in out.iter().zip([9..16, 18..21, 27..34]) {
            assert_eq!(split.start..split.end, range);
            assert_eq!(source.get(range), Some(split.text.as_str()));
        }
    }
}

#[cfg(test)]
mod budget_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use brain_core::{MemoryId, MemoryKind, Salience, SessionId, SpaceId};
    use futures_lite::future::block_on;

    use super::*;
    use crate::classifier::offload::{ClassifiedBatchFuture, ClassifiedOutcomeFuture};
    use crate::framework::extractor::ExtractorError;
    use crate::framework::registry::ExtractorRegistry;

    struct OffloadedModel;

    impl ClassifierModel for OffloadedModel {
        fn predict(&self, _: &str, _: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
            panic!("the batch must use the offload port");
        }

        fn version(&self) -> &str {
            "test"
        }
    }

    #[derive(Default)]
    struct TestOffload {
        calls: AtomicUsize,
    }

    fn spans(text: String) -> Vec<ClassifiedSpan> {
        vec![ClassifiedSpan {
            label: "Person".into(),
            char_start: 0,
            char_end: text.len(),
            text,
            confidence: 0.97,
        }]
    }

    impl ClassifierOffload for TestOffload {
        fn predict_batch(
            &self,
            _: Arc<dyn ClassifierModel>,
            texts: Vec<String>,
            _: Vec<String>,
        ) -> ClassifiedBatchFuture {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move { Ok(texts.into_iter().map(spans).collect()) })
        }

        fn predict_batch_within(
            &self,
            _: Arc<dyn ClassifierModel>,
            texts: Vec<String>,
            _: Vec<String>,
            _: ClassifyBudget,
        ) -> ClassifiedOutcomeFuture {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move {
                Ok(ClassifyOutcome::from_rows(
                    texts.into_iter().map(|text| {
                        let finished = text != "Carol";
                        (spans(text), finished)
                    }),
                    0,
                ))
            })
        }

        fn predict_batch_resumable_within(
            &self,
            model: Arc<dyn ClassifierModel>,
            texts: Vec<String>,
            labels: Vec<String>,
            progress: Vec<Option<ClassifyProgress>>,
            _budget: ClassifyBudget,
        ) -> ClassifiedOutcomeFuture {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move {
                if texts.len() != progress.len() {
                    return Err(ExtractorError::InferenceFailed {
                        reason: "test progress row count mismatch".into(),
                    });
                }
                let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
                let rows = texts
                    .iter()
                    .enumerate()
                    .map(|(index, text)| {
                        let prior = progress[index]
                            .as_ref()
                            .filter(|saved| saved.matches(text, &label_refs, model.version()));
                        if text == "Carol" && prior.is_none() {
                            let partial = spans(text.clone());
                            let cursor = ClassifyProgress::new(
                                text,
                                &label_refs,
                                model.version(),
                                0,
                                1,
                                partial.clone(),
                                false,
                            );
                            (partial, Some(cursor))
                        } else {
                            let complete = prior
                                .map(|saved| saved.spans().to_vec())
                                .filter(|saved| !saved.is_empty())
                                .unwrap_or_else(|| spans(text.clone()));
                            (complete, None)
                        }
                    })
                    .collect::<Vec<_>>();
                Ok(ClassifyOutcome::from_progress_rows(rows, 0))
            })
        }
    }

    fn extractor(offload: Arc<TestOffload>) -> ClassifierExtractor {
        ClassifierExtractor::new(
            ExtractorId::from(1),
            "brain:classifier".into(),
            ExtractorTarget::Entity {
                entity_type: "brain:Person".into(),
            },
            1,
            0.5,
            Arc::new(OffloadedModel),
            Arc::new(vec!["brain:Person".into()]),
        )
        .with_offload(Some(offload))
    }

    fn context(registry: &ExtractorRegistry) -> ExtractionContext<'_> {
        ExtractionContext {
            memory_namespaces: None,
            declared_entity_types: None,
            candidate_predicates: None,
            declared_kinds: None,
            entity_type_labels: None,
            llm_cache: None,
            schema_version: 1,
            now_unix_nanos: 0,
            registry,
            prior_tier_items: None,
            extractor_context: None,
        }
    }

    fn memories() -> [Memory; 3] {
        let space = SpaceId::new();
        ["Alice", "Bob", "Carol"].map(|name| Memory {
            id: MemoryId::pack(0, 1, 0),
            space,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            text: Some(name.into()),
            created_at_unix_ms: 0,
            last_accessed_at_unix_ms: 0,
            occurred_at_unix_nanos: None,
        })
    }

    fn budget(cancelled: bool) -> ClassifyBudget {
        ClassifyBudget::new(
            Instant::now() + Duration::from_secs(60),
            Arc::new(AtomicBool::new(cancelled)),
        )
    }

    fn assert_success(result: &ExtractionResult, text: &str) {
        assert_eq!(result.status, ExtractionStatus::Success);
        assert!(matches!(
            result.items.as_slice(),
            [ExtractedItem::EntityMention(mention)]
                if mention.entity_type_qname == "brain:Person" && mention.text == text
        ));
    }

    #[test]
    fn budget_spent_mid_batch_defers_unfinished_rows() {
        let ext = extractor(Arc::new(TestOffload::default()));
        let registry = ExtractorRegistry::new();
        let rows = block_on(ext.run_batch_within(&context(&registry), &memories(), &budget(false)));
        let [BatchRowOutcome::Finished(alice), BatchRowOutcome::Finished(bob), BatchRowOutcome::DeferredWithProgress { .. }] =
            rows.as_slice()
        else {
            panic!("expected two finished rows followed by one resumable row");
        };
        assert_success(alice, "Alice");
        assert_success(bob, "Bob");
    }

    #[test]
    fn deferred_progress_resumes_to_the_uninterrupted_classifier_result() {
        let ext = extractor(Arc::new(TestOffload::default()));
        let registry = ExtractorRegistry::new();
        let context = context(&registry);
        let input = memories()[2].clone();
        let first = block_on(ext.run_batch_with_progress(
            &context,
            std::slice::from_ref(&input),
            &budget(false),
            &[None],
        ));
        let [BatchRowOutcome::DeferredWithProgress { progress, .. }] = first.as_slice() else {
            panic!("expected resumable progress for Carol");
        };
        assert_eq!(progress.next_window(), 1);

        let second = block_on(ext.run_batch_with_progress(
            &context,
            std::slice::from_ref(&input),
            &budget(false),
            &[Some(progress.clone())],
        ));
        let [BatchRowOutcome::Finished(result)] = second.as_slice() else {
            panic!("expected completed classifier result");
        };
        assert_success(result, "Carol");
    }

    #[test]
    fn no_budget_batch_is_unchanged() {
        let ext = extractor(Arc::new(TestOffload::default()));
        let registry = ExtractorRegistry::new();
        let rows = block_on(ext.run_batch(&context(&registry), &memories()));
        assert_eq!(rows.len(), 3);
        for (row, name) in rows.iter().zip(["Alice", "Bob", "Carol"]) {
            assert_success(row, name);
        }
    }

    #[test]
    fn spent_budget_defers_without_calling_model() {
        let offload = Arc::new(TestOffload::default());
        let ext = extractor(offload.clone());
        let registry = ExtractorRegistry::new();
        let memories = memories();
        let ctx = context(&registry);
        let budget = budget(true);
        for batch in [&memories[..1], &memories[..]] {
            let rows = block_on(ext.run_batch_within(&ctx, batch, &budget));
            assert_eq!(rows.len(), batch.len());
            assert!(rows
                .iter()
                .all(|row| matches!(row, BatchRowOutcome::Deferred)));
            assert_eq!(offload.calls.load(Ordering::Relaxed), 0);
        }
    }
}
