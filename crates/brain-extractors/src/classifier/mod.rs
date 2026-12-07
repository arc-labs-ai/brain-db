//! Classifier extractor — Tier 2.
//!
//! GLiNER2.5-backed zero-shot NER. The tier emits entity mentions using
//! the active schema's entity types as the label set.
//!
//! ## Submodules
//!
//! - [`config`] — classifier settings and XDG model discovery.
//! - [`model`] — `ClassifierModel` trait + `GlinerClassifier`
//!   (forward pass) + `ClassifiedSpan` output type.
//! - [`extractor`] — `ClassifierExtractor`, the `Extractor` impl that
//!   loads a model from config and runs NER on memory text.
//!
//! ## Degraded state
//!
//! Two conditions register the [`ClassifierExtractor`] in a **degraded
//! state**: no model (`ClassifierConfig::has_path()` returns false, or the load
//! failed) and a model with an empty entity-type snapshot, which leaves
//! nothing to classify against. Every `run()` dispatch then returns
//! `ExtractionResult::skipped(SkippedDisabled, reason)` carrying which of
//! the two it was. "Not configured" isn't a failure: no inference was
//! attempted, so nothing was dropped.

pub mod config;
pub mod extractor;
pub mod model;
pub mod offload;

#[cfg(test)]
mod tests;

pub use config::{default_xdg_model_dir, ClassifierConfig};
pub use extractor::ClassifierExtractor;
pub use model::{ClassifiedSpan, ClassifierModel, GlinerClassifier};
pub use offload::{ClassifiedBatch, ClassifiedBatchFuture, ClassifierOffload};

// Shared constants used by config, extractor, and tests.

/// GLiNER2.5 bundle installed under the model directory.
pub const NER_MODEL_DIR_NAME: &str = "gliner2.5-multi-v1";

/// Files required for native GLiNER2.5 model loading.
pub const NER_MODEL_REQUIRED_FILES: &[&str] = &[
    WEIGHTS_FILE,
    "tokenizer.json",
    "config.json",
    "encoder_config/config.json",
];

const WEIGHTS_FILE: &str = "model.safetensors";
const DEFAULT_MAX_SEQ_LEN: usize = 384;
/// Default post-sigmoid acceptance threshold for the GLiNER2.5 classifier.
pub const DEFAULT_GLINER_THRESHOLD: f32 = 0.75;

/// Strip the first namespace prefix from a schema qname. `"brain:Person"`
/// becomes `"Person"`; an input without a `':'` is returned unchanged.
/// Only splits on the first colon so `"a:b:c"` becomes `"b:c"`.
pub(super) fn simple_label(qname: &str) -> &str {
    qname.split_once(':').map(|(_, rest)| rest).unwrap_or(qname)
}

/// The label text GLiNER sees for a type qname: the simple name with its
/// camel-case words split (`brain:CloneEnv` → `Clone Env`). A zero-shot
/// tagger matches labels as natural language; `CloneEnv` / `EvalRun` are
/// near-meaningless tokens to it, so custom schema types were never tagged.
/// Single-word names (`Person`, `Organization`) come through unchanged, so
/// the built-in labels — and their behaviour — are untouched.
pub(super) fn gliner_label(qname: &str) -> String {
    let simple = simple_label(qname);
    let mut out = String::with_capacity(simple.len() + 4);
    let mut prev: Option<char> = None;
    for c in simple.chars() {
        if c.is_uppercase() && prev.is_some_and(|p| p.is_lowercase() || p.is_ascii_digit()) {
            out.push(' ');
        }
        out.push(if c == '_' { ' ' } else { c });
        prev = Some(c);
    }
    out
}
