//! ClassifierExtractor — `Extractor` impl for the GLiNER classifier tier.

use std::collections::HashMap;
use std::sync::Arc;

use brain_core::ExtractorId;
use brain_core::{ExtractorKind, Memory};
use brain_protocol::schema::ExtractorTarget;

use super::gliner_label;
use super::model::{ClassifiedSpan, ClassifierModel};
use super::offload::ClassifierOffload;
use crate::framework::extractor::{
    ExtractionContext, ExtractionFuture, ExtractionResult, ExtractionStatus, Extractor,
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
pub(super) fn pass_width(bounds: &brain_core::bounds::MachineBounds) -> usize {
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
    /// path uses to feed GLiNER plain labels and then remap them back
    /// to qnames on the way out. Pulled out of `run` so the batched
    /// path can share it without copy-paste. `labels` is the effective
    /// label set for this dispatch — the per-cycle schema snapshot when the
    /// worker supplies one, else the set baked in at construction.
    fn resolve_labels(&self, labels: &[String]) -> (Vec<String>, HashMap<String, String>) {
        let mut seen = std::collections::HashSet::new();
        let mut collision = false;
        for q in labels.iter() {
            if !seen.insert(gliner_label(q.as_str())) {
                collision = true;
                break;
            }
        }
        if collision {
            tracing::warn!(
                target: "brain_extractors::classifier",
                "simple-label collision across namespaces; passing underscore-encoded qnames to GLiNER — accuracy degraded"
            );
            let simples: Vec<String> = labels.iter().map(|q| q.replace(':', "_")).collect();
            let map: HashMap<String, String> = labels
                .iter()
                .zip(simples.iter())
                .map(|(q, s)| (s.clone(), q.clone()))
                .collect();
            (simples, map)
        } else {
            let simples: Vec<String> = labels.iter().map(|q| gliner_label(q.as_str())).collect();
            let map: HashMap<String, String> = labels
                .iter()
                .map(|q| (gliner_label(q.as_str()), q.clone()))
                .collect();
            (simples, map)
        }
    }

    /// The effective label set for a dispatch: the worker's per-cycle schema
    /// snapshot (so a runtime `SCHEMA_UPLOAD`'s new entity types take effect on
    /// the next batch) when present, else the labels baked in at construction.
    ///
    /// Narrowed to the model's [`ClassifierModel::max_labels`] when the set
    /// carries more. The model refuses an over-long label set outright, which
    /// loses the classifier tier for every memory in the batch, so this tier
    /// asks for no more than the model accepts and degrades instead of
    /// failing. The labels kept are the leading `max_labels` of the set in its
    /// own order — entity-type id order, so the earliest-declared types — and
    /// two dispatches over one schema therefore classify against the same
    /// labels.
    ///
    /// Stopgap. The principled fix is to chunk the set into groups of at most
    /// `max_labels` and union the spans each group returns: GLiNER's training
    /// default `max_types` is 25, so one call carrying past ~25-30 labels is
    /// outside the model's training distribution, and raising the cap trades a
    /// loud failure for silent quality loss.
    fn effective_labels<'a>(&'a self, ctx: &'a ExtractionContext<'a>) -> &'a [String] {
        let labels = ctx.entity_type_labels.unwrap_or(&self.target_labels);
        let Some(model) = self.model.as_ref() else {
            return labels;
        };
        let max_labels = model.max_labels();
        if labels.len() <= max_labels {
            return labels;
        }
        tracing::warn!(
            target: "brain_extractors::classifier",
            labels = labels.len(),
            max_labels,
            dropped = labels.len() - max_labels,
            "entity-type label set exceeds the classifier's per-call label cap; classifying against the leading max_labels labels only"
        );
        &labels[..max_labels]
    }

    /// Project a vector of GLiNER spans for one memory into the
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
            // handed to GLiNER as natural language (`AgentPolicy` →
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
                    // GLiNER frequently tags conjoined names ("Alice and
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

    pub(super) fn project(&self, span: ClassifiedSpan) -> Option<ExtractedItem> {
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
///   Development") must stay whole, and GLiNER tags those as non-Person,
///   so scoping to Person avoids the false splits.
/// - Only splits when ≥2 non-empty, alphabetic parts result; otherwise
///   the original mention is returned unchanged (the common single-name
///   path allocates nothing extra beyond the one-element Vec).
///
/// Char offsets are best-effort: each part is located in the original
/// span text and offset from the span start; a miss falls back to the
/// whole span range.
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
    parts
        .into_iter()
        .map(|name| {
            let (start, end) = match m.text.find(name) {
                Some(byte_off) => {
                    let start = m.start + m.text[..byte_off].chars().count();
                    (start, start + name.chars().count())
                }
                None => (m.start, m.end),
            };
            EntityMention {
                entity_type_qname: m.entity_type_qname.clone(),
                text: name.to_string(),
                start,
                end,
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
            let spans = match model.predict(text, &label_refs) {
                Ok(s) => s,
                Err(e) => {
                    tracing::error!(
                        target: "brain_extractors::classifier",
                        error = %e,
                        "gliner predict failed"
                    );
                    return ExtractionResult::failure(e.to_string(), at, at);
                }
            };

            for s in &spans {
                tracing::debug!(
                    target: "brain_extractors::classifier",
                    label = %s.label,
                    text = %s.text,
                    score = s.confidence,
                    threshold = self.confidence_threshold,
                    accepted = s.confidence >= self.confidence_threshold,
                    "gliner span"
                );
            }

            let items = self.project_spans(spans, &qname_by_label);
            ExtractionResult::success(items, at, at)
        })
    }

    fn run_batch<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [brain_core::Memory],
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Vec<ExtractionResult>> + Send + 'a>>
    {
        Box::pin(async move {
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
                    .map(|_| {
                        ExtractionResult::skipped(ExtractionStatus::SkippedDisabled, reason, at)
                    })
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
                    .collect();
            }

            let (label_owned, qname_by_label) = self.resolve_labels(labels);

            let pass_width = pass_width(brain_core::bounds::active());

            let mut out = Vec::with_capacity(mems.len());
            for pass in mems.chunks(pass_width) {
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
                let outcome = match &self.offload {
                    Some(offload) => {
                        offload
                            .predict_batch(Arc::clone(model), texts, label_owned.clone())
                            .await
                    }
                    None => {
                        let label_refs: Vec<&str> =
                            label_owned.iter().map(String::as_str).collect();
                        let batch_inputs: Vec<(&str, &[&str])> = texts
                            .iter()
                            .map(|t| (t.as_str(), label_refs.as_slice()))
                            .collect();
                        model.predict_batch(&batch_inputs)
                    }
                };

                // A failed pass fails only the memories that were inside it.
                let batched = match outcome {
                    Ok(b) => b,
                    Err(e) => {
                        tracing::error!(
                            target: "brain_extractors::classifier",
                            error = %e,
                            batch_size = pass.len(),
                            "gliner predict_batch failed"
                        );
                        let msg = e.to_string();
                        out.extend(
                            pass.iter()
                                .map(|_| ExtractionResult::failure(msg.clone(), at, at)),
                        );
                        continue;
                    }
                };

                debug_assert_eq!(batched.len(), pass.len());
                for spans in batched {
                    for s in &spans {
                        tracing::debug!(
                            target: "brain_extractors::classifier",
                            label = %s.label,
                            text = %s.text,
                            score = s.confidence,
                            threshold = self.confidence_threshold,
                            accepted = s.confidence >= self.confidence_threshold,
                            "gliner span"
                        );
                    }
                    let items = self.project_spans(spans, &qname_by_label);
                    out.push(ExtractionResult::success(items, at, at));
                }
            }
            out
        })
    }
}

/// Whether `text` says nothing more than the type it was tagged as.
///
/// Compared on alphanumerics only, case-folded, so "agent policy",
/// "Agent Policy" and "AgentPolicy" all collapse onto the label
/// `mirror:AgentPolicy`. An instance that merely extends the type name
/// ("EvalRun-42") keeps its extra characters and survives.
pub(crate) fn is_label_echo(text: &str, label_qname: &str) -> bool {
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
mod conjunction_tests {
    use super::{is_non_referential_span, split_person_conjunction};
    use crate::framework::item::EntityMention;

    fn mention(qname: &str, text: &str) -> EntityMention {
        EntityMention {
            entity_type_qname: qname.to_string(),
            text: text.to_string(),
            start: 0,
            end: text.chars().count(),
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
}
