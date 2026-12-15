//! Materializes write-time stage adapters and explicitly configured extractors.

use std::sync::Arc;
use std::time::Duration;

use brain_core::ExtractorKind;
use brain_llm::LlmCredentialResolver;
use brain_metadata::tables::extractor::ExtractorDefinition;
use brain_metadata::LlmCacheDb;
use brain_protocol::schema::ast::{CacheConfig, DurationAst, DurationUnit, TriggerExpr};
use brain_protocol::schema::{ExtractorDef, ExtractorField};
use parking_lot::Mutex;
use serde_json::Value;

use crate::classifier::{
    ClassifierDetectionConfig, ClassifierExtractor, ClassifierModel, ClassifierOffload,
};
use crate::framework::extractor::ExtractorError;
use crate::framework::registry::ExtractorRegistry;
use crate::llm::{LlmComposer, LlmExtractor};
use crate::pattern::extractor::PatternExtractor;

const DEFAULT_LLM_CACHE_TTL_SECS: u64 = 7 * 24 * 60 * 60;
const DEFAULT_LLM_CONFIDENCE_THRESHOLD: f32 = 0.7;

/// Shared dependencies for materialized extractors.
#[derive(Clone, Default)]
pub struct MaterializeDeps {
    pub classifier_model: Option<Arc<dyn ClassifierModel>>,
    pub classifier_offload: Option<Arc<dyn ClassifierOffload>>,
    /// Resolves the LLM credential for a namespace.
    ///
    /// A resolver rather than a process-wide client, because the serving
    /// credential depends on whose memory is being extracted. A deployment
    /// that wants one fixed client passes a `RouterResolver` wrapping a
    /// `ModelRouter`.
    pub credential_resolver: Option<Arc<dyn LlmCredentialResolver>>,
    pub llm_cache: Option<Arc<Mutex<LlmCacheDb>>>,
    /// Optional output-token ceiling for one LLM extraction call
    /// (`[extractors.llm] max_tokens`). Compose uses the model's own cap
    /// when omitted. Declared extractor definitions use their tier default.
    pub llm_max_tokens: Option<u32>,
}

impl MaterializeDeps {
    /// Composition resolves credentials for the memory's owning namespace.
    pub fn composer<'a>(&'a self, namespace: &'a str) -> Option<LlmComposer<'a>> {
        Some(LlmComposer::new(
            self.credential_resolver.as_deref()?,
            namespace,
            self.llm_max_tokens,
        ))
    }
}

/// Materialise a pattern extractor from a persisted row. Decodes
/// the JSON-encoded AST blob and constructs the runtime instance.
pub fn materialize_pattern_extractor(
    def: &ExtractorDefinition,
) -> Result<PatternExtractor, ExtractorError> {
    if def.kind() != Some(ExtractorKind::Pattern) {
        return Err(ExtractorError::OutputDecodeFailed {
            reason: format!("definition kind byte {} is not Pattern", def.kind),
        });
    }
    let ast = decode_definition_blob(&def.definition_blob)?;
    let patterns = extract_patterns(&ast);
    let confidence = extract_confidence(&ast).unwrap_or(0.7);
    PatternExtractor::try_new(def.id(), def.qname(), ast.target, &patterns, confidence)
}

/// The detector accepts labels from the pinned schema on each attempt.
pub fn materialize_classifier_extractor(
    deps: &MaterializeDeps,
    config: ClassifierDetectionConfig,
) -> Option<ClassifierExtractor> {
    Some(ClassifierExtractor::new(
        Arc::clone(deps.classifier_model.as_ref()?),
        Arc::clone(deps.classifier_offload.as_ref()?),
        config,
    ))
}

/// Materialise an LLM extractor from a persisted row.
///
/// `Err` is reserved for true decode failures (bad JSON blob,
/// kind mismatch). Every operator-visible misconfiguration —
/// missing required field, unknown model, or schema compile failure —
/// returns a wired [`LlmExtractor::degraded`] whose dispatches emit a
/// `SkippedDisabled` audit row with the captured reason. The
/// registry stays populated; ENCODE stays non-blocking, and a
/// missing API key does not look like a runtime failure.
pub fn materialize_llm_extractor(
    def: &ExtractorDefinition,
    deps: &MaterializeDeps,
) -> Result<LlmExtractor, ExtractorError> {
    let ext = materialize_llm_extractor_core(def, deps)?;
    // Thread the declared ENCODE-path trigger onto the built extractor so
    // the worker's LLM tier can honor `on encode where <cond>` (and stay
    // inert for `on demand` / `periodic` / `on schema_change`). The core
    // already validated the blob; re-decoding here just to read the
    // trigger is a once-at-startup cost. Absent trigger → the constructor
    // default (`OnEncode`, run on every encode) stands.
    let trigger = decode_definition_blob(&def.definition_blob)
        .ok()
        .and_then(|ast| extract_trigger(&ast))
        .unwrap_or(TriggerExpr::OnEncode);
    Ok(ext.with_trigger(trigger))
}

fn materialize_llm_extractor_core(
    def: &ExtractorDefinition,
    deps: &MaterializeDeps,
) -> Result<LlmExtractor, ExtractorError> {
    if def.kind() != Some(ExtractorKind::Llm) {
        return Err(ExtractorError::OutputDecodeFailed {
            reason: format!("definition kind byte {} is not Llm", def.kind),
        });
    }
    let ast = decode_definition_blob(&def.definition_blob)?;
    let id = def.id();
    let name = def.qname();
    let target = ast.target.clone();
    let threshold = extract_confidence_threshold(&ast).unwrap_or(DEFAULT_LLM_CONFIDENCE_THRESHOLD);

    // Required fields.
    let Some(model) = extract_model(&ast) else {
        return Ok(LlmExtractor::degraded(
            id,
            name,
            target,
            threshold,
            "llm extractor missing required 'model' field",
        ));
    };
    let Some(prompt) = extract_prompt(&ast) else {
        return Ok(LlmExtractor::degraded(
            id,
            name,
            target,
            threshold,
            "llm extractor missing required 'prompt' field",
        ));
    };

    warn_unenforced_cost_budget(&ast, &name);

    // Credential resolution is deferred to dispatch — the serving credential
    // depends on the namespace of the memory being extracted, which is not
    // known here. What IS checked at startup is that a resolver exists at all
    // and, when it can answer locally, that it holds a credential — so an
    // operator who configured no key reads it off the startup log rather than
    // off a failed write.
    //
    // A resolver that cannot read its store answers `None` here, so the
    // extractor is wired anyway and a missing credential surfaces per
    // dispatch rather than silencing the tier for every namespace.
    let Some(resolver) = deps.credential_resolver.as_ref() else {
        return Ok(LlmExtractor::degraded(
            id,
            name,
            target,
            threshold,
            "no llm credential resolver configured",
        ));
    };
    // Credential availability is deliberately NOT checked here. Which
    // credential serves a memory depends on the namespace that owns it, and
    // that is only known at dispatch, so `extract` resolves per memory and
    // reports a per-memory reason when a tenant has no key. Deciding it here
    // could only ask about the reserved system namespace, which never holds a
    // tenant credential — every extractor would materialise degraded and stay
    // that way for the life of the shard, however many tenants registered a
    // key afterwards. What remains below is static misconfiguration only:
    // facts about the definition that no runtime credential can change.

    // Schema compile.
    let response_schema = match LlmExtractor::compile_schema(extract_response_schema(&ast).as_ref())
    {
        Ok(s) => s,
        Err(e) => {
            return Ok(LlmExtractor::degraded(
                id,
                name,
                target,
                threshold,
                format!("response_schema invalid: {e}"),
            ));
        }
    };

    // Cache wiring: only attach the operator-provided cache when
    // the schema says caching is enabled (default).
    let cache = match extract_cache_config(&ast) {
        CacheConfig::Disabled => None,
        CacheConfig::Enabled => deps.llm_cache.clone(),
    };
    let cache_ttl =
        extract_cache_ttl(&ast).unwrap_or_else(|| Duration::from_secs(DEFAULT_LLM_CACHE_TTL_SECS));

    let examples = extract_examples(&ast);
    let extractor = LlmExtractor::build(
        id,
        name,
        target,
        resolver.clone(),
        model.to_string(),
        cache,
        prompt.to_string(),
        examples,
        response_schema,
        threshold,
        cache_ttl,
        deps.llm_max_tokens,
    );
    Ok(extractor)
}

/// Registers explicit extractors. Classifier detection runs through the staged port.
#[must_use]
pub fn build_registry_from_definitions(
    defs: &[ExtractorDefinition],
    deps: &MaterializeDeps,
) -> (
    ExtractorRegistry,
    Vec<(brain_core::ExtractorId, ExtractorError)>,
) {
    let mut registry = ExtractorRegistry::new();
    let mut errors: Vec<(brain_core::ExtractorId, ExtractorError)> = Vec::new();

    for def in defs {
        let id = def.id();
        match def.kind() {
            Some(ExtractorKind::Pattern) => match materialize_pattern_extractor(def) {
                Ok(p) => registry.register(Arc::new(p)),
                Err(e) => errors.push((id, e)),
            },
            Some(ExtractorKind::Classifier) => {}
            Some(ExtractorKind::Llm) => match materialize_llm_extractor(def, deps) {
                Ok(l) => registry.register(Arc::new(l)),
                Err(e) => errors.push((id, e)),
            },
            None => errors.push((
                id,
                ExtractorError::OutputDecodeFailed {
                    reason: format!("unknown extractor kind byte {}", def.kind),
                },
            )),
        }
    }

    (registry, errors)
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn decode_definition_blob(blob: &[u8]) -> Result<ExtractorDef, ExtractorError> {
    serde_json::from_slice::<ExtractorDef>(blob).map_err(|e| ExtractorError::OutputDecodeFailed {
        reason: format!("definition_blob JSON decode failed: {e}"),
    })
}

fn extract_patterns(ast: &ExtractorDef) -> Vec<String> {
    for f in &ast.fields {
        if let ExtractorField::Patterns(p) = f {
            return p.clone();
        }
    }
    Vec::new()
}

fn extract_confidence(ast: &ExtractorDef) -> Option<f32> {
    for f in &ast.fields {
        if let ExtractorField::Confidence(c) = f {
            return Some(*c);
        }
    }
    None
}

fn extract_confidence_threshold(ast: &ExtractorDef) -> Option<f32> {
    for f in &ast.fields {
        if let ExtractorField::ConfidenceThreshold(c) = f {
            return Some(*c);
        }
    }
    None
}

fn extract_model(ast: &ExtractorDef) -> Option<&str> {
    for f in &ast.fields {
        if let ExtractorField::Model(m) = f {
            return Some(m.as_str());
        }
    }
    None
}

fn extract_prompt(ast: &ExtractorDef) -> Option<&str> {
    for f in &ast.fields {
        if let ExtractorField::Prompt(p) = f {
            return Some(p.as_str());
        }
    }
    None
}

fn extract_examples(ast: &ExtractorDef) -> Option<Value> {
    for f in &ast.fields {
        if let ExtractorField::Examples(v) = f {
            return Some(v.clone());
        }
    }
    None
}

fn extract_response_schema(ast: &ExtractorDef) -> Option<Value> {
    for f in &ast.fields {
        if let ExtractorField::Schema(v) = f {
            return Some(v.clone());
        }
    }
    None
}

fn extract_trigger(ast: &ExtractorDef) -> Option<TriggerExpr> {
    for f in &ast.fields {
        if let ExtractorField::Trigger(t) = f {
            return Some(t.clone());
        }
    }
    None
}

fn extract_cache_config(ast: &ExtractorDef) -> CacheConfig {
    for f in &ast.fields {
        if let ExtractorField::Cache(c) = f {
            return *c;
        }
    }
    CacheConfig::Enabled
}

fn extract_cache_ttl(ast: &ExtractorDef) -> Option<Duration> {
    for f in &ast.fields {
        if let ExtractorField::CacheTtl(d) = f {
            return Some(duration_ast_to_duration(*d));
        }
    }
    None
}

/// Log a declared `cost_budget` as unenforced.
///
/// The grammar accepts the field and the materializer reads it, but nothing
/// acts on it: a BYOK tenant's provider key is tracked, never rationed, so no
/// declared figure can refuse a call. An operator who wrote one is told here
/// rather than left believing a ceiling is in force.
fn warn_unenforced_cost_budget(ast: &ExtractorDef, name: &str) {
    if ast
        .fields
        .iter()
        .any(|f| matches!(f, ExtractorField::CostBudget(_)))
    {
        tracing::warn!(
            target: "brain_extractors::materialize",
            extractor = name,
            "extractor declares cost_budget; the field is not enforced — spend is recorded, not capped",
        );
    }
}

fn duration_ast_to_duration(d: DurationAst) -> Duration {
    let secs = match d.unit {
        DurationUnit::Seconds => d.amount,
        DurationUnit::Minutes => d.amount.saturating_mul(60),
        DurationUnit::Hours => d.amount.saturating_mul(3_600),
        DurationUnit::Days => d.amount.saturating_mul(86_400),
    };
    Duration::from_secs(secs)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::extractor::Extractor;
    use brain_protocol::schema::{
        ExtractorDef as AstExtractorDef, ExtractorField, ExtractorKindAst, ExtractorTarget,
    };

    fn pattern_def_blob() -> Vec<u8> {
        let ast = AstExtractorDef {
            name: "person_mentions".into(),
            kind: ExtractorKindAst::Pattern,
            target: ExtractorTarget::Entity {
                entity_type: "fixture:Person".into(),
            },
            fields: vec![
                ExtractorField::Patterns(vec![r"\b([A-Z][a-z]+)\b".into()]),
                ExtractorField::Confidence(0.75),
            ],
        };
        serde_json::to_vec(&ast).unwrap()
    }

    fn classifier_def_blob() -> Vec<u8> {
        let ast = AstExtractorDef {
            name: "basic_ner".into(),
            kind: ExtractorKindAst::Classifier,
            target: ExtractorTarget::Entity {
                entity_type: "fixture:Person".into(),
            },
            fields: vec![
                ExtractorField::Model("brain-basic-ner".into()),
                ExtractorField::ConfidenceThreshold(0.6),
            ],
        };
        serde_json::to_vec(&ast).unwrap()
    }

    fn llm_def_blob() -> Vec<u8> {
        let ast = AstExtractorDef {
            name: "preferences".into(),
            kind: ExtractorKindAst::Llm,
            target: ExtractorTarget::Statement {
                kind: brain_protocol::schema::StatementKindAst::Preference,
            },
            fields: vec![
                ExtractorField::Model("claude-haiku".into()),
                ExtractorField::Prompt("extract".into()),
            ],
        };
        serde_json::to_vec(&ast).unwrap()
    }

    fn row(id: u32, kind: ExtractorKind, blob: Vec<u8>) -> ExtractorDefinition {
        ExtractorDefinition::new(
            brain_core::ExtractorId::from(id),
            "brain".into(),
            "test".into(),
            kind,
            1,
            blob,
            0,
        )
    }

    #[test]
    fn materialize_pattern_decodes_definition_blob() {
        let r = row(1, ExtractorKind::Pattern, pattern_def_blob());
        let p = materialize_pattern_extractor(&r).expect("materialize");
        assert_eq!(p.id().raw(), 1);
        assert_eq!(p.patterns().len(), 1);
        assert!((p.confidence() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn materialize_pattern_fails_on_invalid_blob() {
        let r = row(1, ExtractorKind::Pattern, b"not-json".to_vec());
        let err = materialize_pattern_extractor(&r).unwrap_err();
        assert!(matches!(
            err,
            ExtractorError::OutputDecodeFailed { ref reason }
                if reason.contains("JSON decode")
        ));
    }

    #[test]
    fn materialize_pattern_fails_on_empty_patterns() {
        let ast = AstExtractorDef {
            name: "noop".into(),
            kind: ExtractorKindAst::Pattern,
            target: ExtractorTarget::Entity {
                entity_type: "fixture:Person".into(),
            },
            fields: vec![ExtractorField::Confidence(0.7)],
        };
        let blob = serde_json::to_vec(&ast).unwrap();
        let r = row(1, ExtractorKind::Pattern, blob);
        let err = materialize_pattern_extractor(&r).unwrap_err();
        assert!(matches!(err, ExtractorError::EmptyPatterns));
    }

    #[test]
    fn materialize_pattern_rejects_classifier_kind() {
        let r = row(1, ExtractorKind::Classifier, pattern_def_blob());
        let err = materialize_pattern_extractor(&r).unwrap_err();
        assert!(matches!(
            err,
            ExtractorError::OutputDecodeFailed { ref reason }
                if reason.contains("not Pattern")
        ));
    }

    #[test]
    fn materialize_classifier_requires_a_model_and_offloader() {
        assert!(materialize_classifier_extractor(
            &MaterializeDeps::default(),
            ClassifierDetectionConfig::default(),
        )
        .is_none());
    }

    #[test]
    fn configured_pattern_extractor_emits_a_matched_name() {
        use crate::framework::extractor::ExtractionContext;
        use crate::framework::item::ExtractedItem;
        use brain_core::{MemoryId, MemoryKind, Salience, SessionId, SpaceId};

        let definition = row(1, ExtractorKind::Pattern, pattern_def_blob());
        let ext =
            materialize_pattern_extractor(&definition).expect("materialize configured pattern");

        let mem = brain_core::Memory {
            source_context: None,
            id: MemoryId::pack(0, 1, 0),
            space: SpaceId::new(),
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            text: Some("P. Sharma joined the platform team as a senior engineer".into()),
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            last_accessed_at_unix_ms: 0,
        };
        let reg = ExtractorRegistry::new();
        let ctx = ExtractionContext {
            memory_namespaces: None,
            declared_entity_types: None,
            candidate_predicates: None,
            declared_kinds: None,
            entity_type_labels: None,
            llm_cache: None,
            schema_version: 1,
            now_unix_nanos: 0,
            registry: &reg,
            prior_tier_items: None,
            extractor_context: None,
        };
        let result = futures_lite::future::block_on(ext.run(&ctx, &mem));
        let entity_mentions: Vec<_> = result
            .items
            .iter()
            .filter_map(|i| match i {
                ExtractedItem::EntityMention(em) => Some(em),
                _ => None,
            })
            .collect();
        assert!(
            !entity_mentions.is_empty(),
            "configured pattern must emit an entity for a matching name; got {:?}",
            result.items,
        );
        assert!(
            entity_mentions.iter().any(|em| em.text == "Sharma"),
            "expected 'Sharma' among emitted mentions; got {:?}",
            entity_mentions
                .iter()
                .map(|em| &em.text)
                .collect::<Vec<_>>(),
        );
    }

    #[test]
    fn build_registry_collects_errors_per_row() {
        let defs = vec![
            row(1, ExtractorKind::Pattern, pattern_def_blob()),
            row(2, ExtractorKind::Pattern, b"bad".to_vec()),
            row(3, ExtractorKind::Classifier, classifier_def_blob()),
        ];
        let (reg, errs) = build_registry_from_definitions(&defs, &MaterializeDeps::default());
        assert_eq!(reg.len(), 1, "the explicit pattern is registered");
        assert!(reg.lookup(brain_core::ExtractorId::from(3)).is_none());
        assert_eq!(errs.len(), 1, "bad row produces error");
        assert_eq!(errs[0].0.raw(), 2);
    }

    #[test]
    fn build_registry_handles_llm_kind_as_degraded() {
        let defs = vec![row(1, ExtractorKind::Llm, llm_def_blob())];
        let (reg, errs) = build_registry_from_definitions(&defs, &MaterializeDeps::default());
        assert_eq!(reg.len(), 1);
        assert!(errs.is_empty());
        // It registers and iter_enabled returns it.
        assert_eq!(reg.iter_enabled().count(), 1);
    }

    // ----- 21.4 LLM materialization -----------------------------------------

    use brain_llm::client::LlmFuture;
    use brain_llm::{LlmClient, LlmError, LlmRequest};
    use brain_protocol::schema::ast::{
        CacheConfig as AstCacheConfig, CostExpr, CostUnit, DurationAst, DurationUnit,
        StatementKindAst,
    };

    struct FakeClient {
        model: String,
    }

    impl LlmClient for FakeClient {
        fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
            Box::pin(async {
                Err(LlmError::ProviderError {
                    status: 500,
                    message: "fake".into(),
                })
            })
        }

        fn model(&self) -> &str {
            &self.model
        }

        fn model_id_hash(&self) -> u64 {
            brain_llm::client::model_id_hash(&self.model)
        }
    }

    /// Router-backed resolver with only the Anthropic slot filled.
    ///
    /// Deliberately a `RouterResolver` rather than a `FixedResolver`: these
    /// tests assert that an undeclarable model degrades the extractor, and a
    /// FixedResolver serves every model, which would make them vacuous.
    fn anthropic_resolver() -> Arc<dyn LlmCredentialResolver> {
        let client: Arc<dyn LlmClient> = Arc::new(FakeClient {
            model: "claude-haiku-4-5".into(),
        });
        let router = Arc::new(brain_llm::ModelRouter::new().with_anthropic(client));
        Arc::new(brain_llm::RouterResolver::new(router, "claude-haiku-4-5"))
    }

    /// A resolver for a deployment where the operator configured no key at
    /// all: a RouterResolver over an empty router.
    fn keyless_resolver() -> Arc<dyn LlmCredentialResolver> {
        Arc::new(brain_llm::RouterResolver::new(
            Arc::new(brain_llm::ModelRouter::new()),
            "claude-haiku-4-5",
        ))
    }

    fn llm_ast(name: &str, fields: Vec<ExtractorField>) -> Vec<u8> {
        let ast = AstExtractorDef {
            name: name.into(),
            kind: ExtractorKindAst::Llm,
            target: ExtractorTarget::Statement {
                kind: StatementKindAst::Preference,
            },
            fields,
        };
        serde_json::to_vec(&ast).unwrap()
    }

    #[test]
    fn materialize_llm_decodes_full_definition() {
        let schema = serde_json::json!({"type":"array","items":{"type":"string"}});
        let blob = llm_ast(
            "preferences",
            vec![
                ExtractorField::Model("claude-haiku-4-5".into()),
                ExtractorField::Prompt("extract preferences".into()),
                ExtractorField::Schema(schema),
                ExtractorField::ConfidenceThreshold(0.8),
                ExtractorField::CostBudget(CostExpr {
                    amount: 0.01,
                    unit: CostUnit::PerRequest,
                }),
                ExtractorField::Cache(AstCacheConfig::Disabled),
            ],
        );
        let r = row(7, ExtractorKind::Llm, blob);
        let deps = MaterializeDeps {
            llm_max_tokens: None,
            classifier_model: None,
            credential_resolver: Some(anthropic_resolver()),
            llm_cache: None,
            ..MaterializeDeps::default()
        };
        let l = materialize_llm_extractor(&r, &deps).expect("materialize");
        assert!(l.is_wired(), "fully configured row should be wired");
        assert_eq!(l.name(), "brain:test");
    }

    #[test]
    fn materialize_llm_without_a_key_stays_wired_and_reports_per_memory() {
        let blob = llm_ast(
            "p",
            vec![
                ExtractorField::Model("claude-haiku-4-5".into()),
                ExtractorField::Prompt("x".into()),
            ],
        );
        let r = row(1, ExtractorKind::Llm, blob);
        // Under BYOK no key at startup is the ordinary state, not a
        // misconfiguration: each tenant registers its own at run time, and
        // the reserved system namespace never holds one. Materialising
        // degraded here would disable the tier for the life of the shard
        // however many tenants registered a key afterwards, so the extractor
        // stays wired and the missing credential is reported per memory.
        let deps = MaterializeDeps {
            credential_resolver: Some(keyless_resolver()),
            ..MaterializeDeps::default()
        };
        let l = materialize_llm_extractor(&r, &deps).unwrap();
        assert!(
            l.is_wired(),
            "a keyless shard must still wire the tier; the key arrives later"
        );
        let reg = ExtractorRegistry::new();
        let mem = brain_core::Memory {
            source_context: None,
            id: brain_core::MemoryId::pack(0, 1, 0),
            space: brain_core::SpaceId::new(),
            session_id: brain_core::SessionId(0),
            kind: brain_core::MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            text: Some("hi".into()),
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            last_accessed_at_unix_ms: 0,
        };
        let ctx = crate::framework::extractor::ExtractionContext {
            memory_namespaces: None,
            declared_entity_types: None,
            candidate_predicates: None,
            declared_kinds: None,
            entity_type_labels: None,
            llm_cache: None,
            schema_version: 1,
            now_unix_nanos: 0,
            registry: &reg,
            prior_tier_items: None,
            extractor_context: None,
        };
        // Dispatch is where the credential is known, so that is where the
        // absence is reported — carrying a reason naming the namespace that
        // needs a key.
        let r2 = futures_lite::future::block_on(l.run(&ctx, &mem));
        assert_eq!(r2.status, crate::ExtractionStatus::SkippedDisabled);
        assert!(
            r2.status_reason.contains("no llm clients configured"),
            "unexpected reason: {}",
            r2.status_reason
        );
    }

    #[test]
    fn materialize_llm_without_a_resolver_is_degraded() {
        // Distinct from "no key": no resolver at all is a wiring bug, not an
        // operator misconfiguration, so it gets its own message.
        let blob = llm_ast(
            "p",
            vec![
                ExtractorField::Model("claude-haiku-4-5".into()),
                ExtractorField::Prompt("x".into()),
            ],
        );
        let r = row(1, ExtractorKind::Llm, blob);
        let l = materialize_llm_extractor(&r, &MaterializeDeps::default()).unwrap();
        assert!(!l.is_wired());
    }

    #[test]
    fn materialize_llm_unknown_model_stays_wired() {
        let blob = llm_ast(
            "p",
            vec![
                ExtractorField::Model("llama-3".into()),
                ExtractorField::Prompt("x".into()),
            ],
        );
        let r = row(1, ExtractorKind::Llm, blob);
        let deps = MaterializeDeps {
            llm_max_tokens: None,
            classifier_model: None,
            credential_resolver: Some(anthropic_resolver()),
            llm_cache: None,
            ..MaterializeDeps::default()
        };
        // The declared `model:` is a preference, not a guarantee: a
        // store-backed resolver serves whatever model the namespace's own
        // credential declares, so whether this model can be served is not
        // knowable until dispatch.
        let l = materialize_llm_extractor(&r, &deps).unwrap();
        assert!(l.is_wired());
    }

    #[test]
    fn materialize_llm_unconfigured_provider_stays_wired() {
        // Router knows the prefix but the OpenAI client slot is empty.
        let blob = llm_ast(
            "p",
            vec![
                ExtractorField::Model("gpt-4o-mini".into()),
                ExtractorField::Prompt("x".into()),
            ],
        );
        let r = row(1, ExtractorKind::Llm, blob);
        let deps = MaterializeDeps {
            llm_max_tokens: None,
            classifier_model: None,
            credential_resolver: Some(anthropic_resolver()),
            llm_cache: None,
            ..MaterializeDeps::default()
        };
        // Same reasoning as the unknown-model case: which provider actually
        // serves this namespace is a run-time fact.
        let l = materialize_llm_extractor(&r, &deps).unwrap();
        assert!(l.is_wired());
    }

    #[test]
    fn materialize_llm_missing_prompt_is_degraded() {
        let blob = llm_ast("p", vec![ExtractorField::Model("claude-haiku-4-5".into())]);
        let r = row(1, ExtractorKind::Llm, blob);
        let deps = MaterializeDeps {
            llm_max_tokens: None,
            classifier_model: None,
            credential_resolver: Some(anthropic_resolver()),
            llm_cache: None,
            ..MaterializeDeps::default()
        };
        let l = materialize_llm_extractor(&r, &deps).unwrap();
        assert!(!l.is_wired());
    }

    #[test]
    fn materialize_llm_missing_model_is_degraded() {
        let blob = llm_ast("p", vec![ExtractorField::Prompt("x".into())]);
        let r = row(1, ExtractorKind::Llm, blob);
        let deps = MaterializeDeps {
            llm_max_tokens: None,
            classifier_model: None,
            credential_resolver: Some(anthropic_resolver()),
            llm_cache: None,
            ..MaterializeDeps::default()
        };
        let l = materialize_llm_extractor(&r, &deps).unwrap();
        assert!(!l.is_wired());
    }

    #[test]
    fn materialize_llm_bad_schema_is_degraded() {
        let bad_schema = serde_json::json!({"type": "not-a-type"});
        let blob = llm_ast(
            "p",
            vec![
                ExtractorField::Model("claude-haiku-4-5".into()),
                ExtractorField::Prompt("x".into()),
                ExtractorField::Schema(bad_schema),
            ],
        );
        let r = row(1, ExtractorKind::Llm, blob);
        let deps = MaterializeDeps {
            llm_max_tokens: None,
            classifier_model: None,
            credential_resolver: Some(anthropic_resolver()),
            llm_cache: None,
            ..MaterializeDeps::default()
        };
        let l = materialize_llm_extractor(&r, &deps).unwrap();
        assert!(!l.is_wired());
    }

    #[test]
    fn materialize_llm_cost_budget_is_ignored() {
        let blob = llm_ast(
            "p",
            vec![
                ExtractorField::Model("claude-haiku-4-5".into()),
                ExtractorField::Prompt("x".into()),
                ExtractorField::CostBudget(CostExpr {
                    amount: 0.01,
                    unit: CostUnit::PerMemory,
                }),
            ],
        );
        let r = row(1, ExtractorKind::Llm, blob);
        let deps = MaterializeDeps {
            llm_max_tokens: None,
            classifier_model: None,
            credential_resolver: Some(anthropic_resolver()),
            llm_cache: None,
            ..MaterializeDeps::default()
        };
        let l = materialize_llm_extractor(&r, &deps).unwrap();
        assert!(l.is_wired());
    }

    #[test]
    fn duration_ast_unit_conversions() {
        assert_eq!(
            duration_ast_to_duration(DurationAst {
                amount: 2,
                unit: DurationUnit::Days,
            }),
            Duration::from_secs(172_800),
        );
        assert_eq!(
            duration_ast_to_duration(DurationAst {
                amount: 5,
                unit: DurationUnit::Minutes,
            }),
            Duration::from_secs(300),
        );
    }

    #[test]
    fn build_registry_routes_llm_to_real_materializer() {
        let pat = row(1, ExtractorKind::Pattern, pattern_def_blob());
        let llm = row(
            2,
            ExtractorKind::Llm,
            llm_ast(
                "preferences",
                vec![
                    ExtractorField::Model("claude-haiku-4-5".into()),
                    ExtractorField::Prompt("extract".into()),
                ],
            ),
        );
        let deps = MaterializeDeps {
            llm_max_tokens: None,
            classifier_model: None,
            credential_resolver: Some(anthropic_resolver()),
            llm_cache: None,
            ..MaterializeDeps::default()
        };
        let (reg, errs) = build_registry_from_definitions(&[pat, llm], &deps);
        assert!(errs.is_empty());
        assert_eq!(reg.iter_enabled().count(), 2);
        // The LLM row must be a real (wired) LlmExtractor — check via
        // kind() so we don't depend on `Any`-downcasting.
        let by_id = reg
            .lookup(brain_core::ExtractorId::from(2))
            .expect("llm registered");
        assert_eq!(by_id.kind(), brain_core::ExtractorKind::Llm);
    }

    #[test]
    fn build_registry_llm_without_router_registers_degraded() {
        let llm = row(
            1,
            ExtractorKind::Llm,
            llm_ast(
                "preferences",
                vec![
                    ExtractorField::Model("claude-haiku-4-5".into()),
                    ExtractorField::Prompt("extract".into()),
                ],
            ),
        );
        let (reg, errs) = build_registry_from_definitions(&[llm], &MaterializeDeps::default());
        assert!(errs.is_empty());
        assert_eq!(reg.iter_enabled().count(), 1);
        // Still registered as kind=Llm — degradation is internal state.
        let by_id = reg
            .lookup(brain_core::ExtractorId::from(1))
            .expect("registered");
        assert_eq!(by_id.kind(), brain_core::ExtractorKind::Llm);
    }
}
