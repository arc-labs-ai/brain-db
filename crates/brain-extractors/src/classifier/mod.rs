//! Detects typed source spans using the active schema's classifier prompt groups.

pub mod config;
mod extractor;
pub mod model;
pub mod offload;

#[cfg(test)]
mod tests;

pub use config::{default_xdg_model_dir, ClassifierConfig, ClassifierDetectionConfig};
pub use extractor::ClassifierExtractor;
pub use model::{ClassifiedSpan, ClassifierModel, LocalClassifier};
pub use offload::{ClassifiedBatch, ClassifiedBatchFuture, ClassifierOffload};

/// Default model bundle installed under the model directory.
pub const NER_MODEL_DIR_NAME: &str = "gliner2.5-multi-v1";

/// Files required for local model loading.
pub const NER_MODEL_REQUIRED_FILES: &[&str] = &[
    WEIGHTS_FILE,
    "tokenizer.json",
    "config.json",
    "encoder_config/config.json",
];

const WEIGHTS_FILE: &str = "model.safetensors";
use brain_core::extraction_worker::WINDOW_TOKENS as DEFAULT_MAX_SEQ_LEN;
/// Default post-sigmoid acceptance threshold for the classifier.
pub const DEFAULT_CLASSIFIER_THRESHOLD: f32 = 0.75;
