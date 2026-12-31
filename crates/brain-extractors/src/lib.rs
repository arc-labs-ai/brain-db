//! # brain-extractors
//!
//! Canonical assertion extraction detects typed findings using the active schema
//! and composes structured candidates from those findings and source context.
//! Configured regex extractors and triggers belong to the explicit extractor API.
//!
//! ## Module map
//!
//! - [`framework`] — the `Extractor` trait, registry, output items
//!   (`EntityMention` / `StatementMention` / `RelationMention`).
//! - the pattern tier — regex extraction for explicitly configured extractors.
//! - [`classifier`] — active-schema span detection.
//! - [`llm`] — structured assertion composition.
//! - [`resolver`] — entity-resolution gauntlet (exact, alias, cross-type
//!   exact, trigram fuzzy, token / nickname coref, embedding HNSW,
//!   disambiguation, create) used by the extractor worker.
//! - [`materialize`] — bridge from schema definitions to in-memory
//!   `Extractor` instances; produces the registry the worker dispatches
//!   through.
//! - [`idempotency`] — the input hash for the LLM extractor response cache.
//! - [`enricher_hook`] — `EnricherPlugin` dispatch seam (lives here to
//!   avoid a circular dep with `brain-plugins`). No production call site:
//!   nothing in the worker or server tier invokes it.
//! - [`supersede_source`] — adapter that exposes the statement HNSW as
//!   a nearest-neighbour source for the supersession judge. No production
//!   call site.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

pub mod classifier;
pub mod enricher_hook;
pub mod framework;
pub mod idempotency;
pub mod llm;
pub mod materialize;
mod pattern;
pub mod resolver;
pub mod supersede_source;

pub use classifier::{
    default_xdg_model_dir, ClassifiedBatch, ClassifiedBatchFuture, ClassifiedSpan,
    ClassifierConfig, ClassifierExtractor, ClassifierModel, ClassifierOffload, LocalClassifier,
    NER_MODEL_DIR_NAME, NER_MODEL_REQUIRED_FILES,
};
pub use enricher_hook::{run_pipeline_enrichers, EnricherHook, EnricherHookOutcome};
pub use framework::{
    evaluate_trigger_on_encode, EntityMention, ExtractedItem, ExtractionContext,
    ExtractionFailureClass, ExtractionFuture, ExtractionResult, ExtractionStatus, Extractor,
    ExtractorContext, ExtractorError, ExtractorRegistry, LlmCacheContext, NeighborMemory,
    RelationMention, StatementMention, TriggerDecision, SYSTEM_NAMESPACE,
};
pub use llm::{LlmExtractor, LlmExtractorInner, ResponseSchema};
pub use materialize::{
    build_registry_from_definitions, materialize_classifier_extractor, materialize_llm_extractor,
    materialize_pattern_extractor, MaterializeDeps,
};
pub use pattern::{CompiledRegex, PatternExtractor};
pub use resolver::{
    resolve_or_create, DisambiguationOutcome, EntityDisambiguator, LlmCandidateView, MatchVerdict,
    Resolution, ResolutionTier, ResolverError, StagedEntityVectors,
    DEFAULT_DISAMBIGUATOR_MIN_CONFIDENCE,
};
pub use supersede_source::StatementHnswSource;
