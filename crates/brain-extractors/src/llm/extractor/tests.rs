//! Tests covering the LLM extractor surface (cache, schema validation,
//! retry, projection, degraded mode).

// ---------------------------------------------------------------------------

#![cfg(test)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionSchema, ComposeLimits, SchemaGenerationId, SchemaViewLimits,
};
use brain_core::nodes::{CreatedAt, IngestedAt, SourceContext, SourceContextParts};
use brain_core::time::{TimePoint, TimePrecision};
use brain_core::{
    ExtractorId, Memory, MemoryId, MemoryKind, Salience, SessionId, SpaceId, Statement,
    StatementObject, StatementValue, SubjectRef,
};
use brain_llm::client::LlmFuture;
use brain_llm::{LlmClient, LlmError, LlmRequest, LlmResponse, Provider};
use brain_metadata::statement::{JudgeError, JudgeVerdict};
use brain_metadata::LlmCacheDb;
use brain_protocol::schema::ExtractorTarget;
use parking_lot::Mutex;
use serde_json::Value;

use super::{
    collect_prior_entities, find_unfilled_placeholder, parse_verdict, relative_time_hint,
    render_full_prompt, render_prompt, render_prompt_with_context, truncate_chars, LlmExtractor,
    LlmExtractorInner, LLM_INPUT_TOKEN_BUDGET,
};
use crate::framework::assertion_stages::{
    estimate_tokens, ComposeInput, ComposeStageLimits, DetectInput, DetectLimits, MemoryOrigin,
};
use crate::framework::extractor::{
    ExtractionContext, ExtractionStatus, Extractor, ExtractorContext, NeighborMemory,
};
use crate::framework::item::{EntityMention, ExtractedItem, StatementMention};
use crate::framework::registry::ExtractorRegistry;
use brain_protocol::schema::ast::StatementKindAst;

// ------------------------------------------------------------------- mock

struct MockClient {
    model: String,
    responses: parking_lot::Mutex<Vec<Result<LlmResponse, LlmError>>>,
    calls: Arc<AtomicUsize>,
}

impl MockClient {
    fn new(model: &str, responses: Vec<Result<LlmResponse, LlmError>>) -> Self {
        Self {
            model: model.into(),
            responses: parking_lot::Mutex::new(responses),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl LlmClient for MockClient {
    fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let next = self.responses.lock().drain(..1).next();
        Box::pin(async move {
            next.unwrap_or_else(|| {
                Err(LlmError::ProviderError {
                    status: 500,
                    message: "mock: no more responses queued".into(),
                })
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

fn ok_response(json: &str, tokens: u64) -> LlmResponse {
    LlmResponse {
        truncated: false,
        content: json.into(),
        tokens_in: tokens / 2,
        tokens_out: tokens / 2,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        cost_micro_usd: tokens * 2,
        model_version: "mock-model".into(),
    }
}

fn entity_target() -> ExtractorTarget {
    ExtractorTarget::Entity {
        entity_type: "fixture:Person".into(),
    }
}

fn memory(text: &str) -> Memory {
    Memory {
        id: MemoryId::pack(0, 1, 0),
        space: SpaceId::new(),
        session_id: SessionId(0),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some(text.into()),
        ingested_at: IngestedAt::from_commit_clock(0),
        last_accessed_at_unix_ms: 0,
        source_context: None,
    }
}

fn ctx<'a>(reg: &'a ExtractorRegistry) -> ExtractionContext<'a> {
    ExtractionContext {
        memory_namespaces: None,
        declared_entity_types: None,
        candidate_predicates: None,
        declared_kinds: None,
        entity_type_labels: None,
        llm_cache: None,
        schema_version: 1,
        now_unix_nanos: 100,
        registry: reg,
        prior_tier_items: None,
        extractor_context: None,
    }
}

fn build_ext(
    client: Arc<dyn LlmClient>,
    cache: Option<Arc<Mutex<LlmCacheDb>>>,
    schema: Option<Value>,
) -> LlmExtractor {
    let schema_compiled = LlmExtractor::compile_schema(schema.as_ref()).unwrap();
    LlmExtractor::new(
        ExtractorId::from(99),
        "acme:llm_test".into(),
        entity_target(),
        0.5,
        Duration::from_secs(60),
        LlmExtractorInner {
            resolver: Arc::new(brain_llm::FixedResolver::new(client)),
            model: "claude-haiku-4-5".into(),
            cache,
            prompt: "Extract people".into(),
            examples: None,
            response_schema: schema_compiled,
            max_tokens: 1024,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
        },
    )
}

// ----------------------------------------------- per-namespace credentials

/// Resolver that serves a different client per namespace, and refuses one.
///
/// Models the BYOK case the batch-level design got wrong: the system-default
/// extractor is effective for every namespace that has not declared its own,
/// so one sub-batch legitimately spans several tenants.
struct PerNamespaceResolver {
    clients: HashMap<String, Arc<dyn LlmClient>>,
}

impl brain_llm::LlmCredentialResolver for PerNamespaceResolver {
    fn client_for<'a>(
        &'a self,
        namespace: &'a str,
        _preferred_model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        let found = self.clients.get(namespace).cloned();
        let ns = namespace.to_string();
        Box::pin(async move {
            match found {
                Some(client) => {
                    brain_llm::CredentialOutcome::Ready(brain_llm::ResolvedCredential {
                        client,
                        scope: brain_llm::CredentialScope::from_identifier(&ns),
                    })
                }
                None => brain_llm::CredentialOutcome::Missing,
            }
        })
    }

    fn can_serve(&self, namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
        Some(self.clients.contains_key(namespace))
    }
}

/// Flat-array response shape — one of the three `project_value` accepts.
/// An `{"entities": [...]}` wrapper is NOT one of them and projects to zero
/// items, which looks exactly like "wrong credential" in this test.
fn entity_json(name: &str) -> String {
    format!(r#"[{{"name":"{name}","confidence":0.9}}]"#)
}

/// Two memories, two namespaces, one extractor — each must be extracted with
/// its OWN tenant's credential.
///
/// This is the regression guard for a batch-level `ctx.namespace`: that design
/// compiled, passed every other test, and silently billed every memory in a
/// mixed batch to whichever tenant happened to be first.
#[test]
fn each_memory_resolves_its_own_namespaces_credential() {
    let acme: Arc<dyn LlmClient> = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response(&entity_json("Acme Person"), 10))],
    ));
    let globex: Arc<dyn LlmClient> = Arc::new(MockClient::new(
        "gpt-4o-mini",
        vec![Ok(ok_response(&entity_json("Globex Person"), 10))],
    ));

    let mut clients: HashMap<String, Arc<dyn LlmClient>> = HashMap::new();
    clients.insert("acme".into(), acme);
    clients.insert("globex".into(), globex);
    let resolver = Arc::new(PerNamespaceResolver { clients });

    let ext = LlmExtractor::new(
        ExtractorId::from(99),
        "brain:system_default".into(),
        entity_target(),
        0.5,
        Duration::from_secs(60),
        LlmExtractorInner {
            resolver,
            model: "claude-haiku-4-5".into(),
            cache: None,
            prompt: "Extract people".into(),
            examples: None,
            response_schema: None,
            max_tokens: 1024,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
        },
    );

    // Distinct slots: `memory()` pins one MemoryId, and two memories sharing
    // an id would collapse into a single namespace-map entry.
    let mut mem_a = memory("Acme Person works at Acme.");
    mem_a.id = MemoryId::pack(0, 1, 0);
    let mut mem_g = memory("Globex Person works at Globex.");
    mem_g.id = MemoryId::pack(0, 2, 0);
    assert_ne!(mem_a.id, mem_g.id);
    let mut ns: HashMap<MemoryId, String> = HashMap::new();
    ns.insert(mem_a.id, "acme".into());
    ns.insert(mem_g.id, "globex".into());

    let reg = ExtractorRegistry::new();
    let mut c = ctx(&reg);
    c.memory_namespaces = Some(&ns);

    let ra = futures_lite::future::block_on(ext.run(&c, &mem_a));
    let rg = futures_lite::future::block_on(ext.run(&c, &mem_g));

    // Each memory reached its own tenant's client — proven by the distinct
    // response each mock was primed with.
    assert_eq!(
        ra.status,
        ExtractionStatus::Success,
        "{:?}",
        ra.status_reason
    );
    assert_eq!(
        rg.status,
        ExtractionStatus::Success,
        "{:?}",
        rg.status_reason
    );
    assert!(
        ra.items
            .iter()
            .any(|i| matches!(i, ExtractedItem::EntityMention(e) if e.text == "Acme Person")),
        "acme memory got the wrong tenant's completion: {:?}",
        ra.items
    );
    assert!(
        rg.items
            .iter()
            .any(|i| matches!(i, ExtractedItem::EntityMention(e) if e.text == "Globex Person")),
        "globex memory got the wrong tenant's completion: {:?}",
        rg.items
    );
}

/// A namespace with no credential is skipped as disabled, not failed — and
/// crucially does not fall back to some other tenant's key.
#[test]
fn memory_in_a_namespace_without_a_credential_is_skipped() {
    let acme: Arc<dyn LlmClient> = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response(&entity_json("Acme Person"), 10))],
    ));
    let mut clients: HashMap<String, Arc<dyn LlmClient>> = HashMap::new();
    clients.insert("acme".into(), acme);
    let resolver = Arc::new(PerNamespaceResolver { clients });

    let ext = LlmExtractor::new(
        ExtractorId::from(99),
        "brain:system_default".into(),
        entity_target(),
        0.5,
        Duration::from_secs(60),
        LlmExtractorInner {
            resolver,
            model: "claude-haiku-4-5".into(),
            cache: None,
            prompt: "Extract people".into(),
            examples: None,
            response_schema: None,
            max_tokens: 1024,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
        },
    );

    let mem = memory("unfunded tenant memory");
    let mut ns: HashMap<MemoryId, String> = HashMap::new();
    ns.insert(mem.id, "no-key-tenant".into());

    let reg = ExtractorRegistry::new();
    let mut c = ctx(&reg);
    c.memory_namespaces = Some(&ns);

    let r = futures_lite::future::block_on(ext.run(&c, &mem));
    assert_eq!(r.status, ExtractionStatus::SkippedDisabled);
    assert!(
        r.items.is_empty(),
        "no items may come from another tenant's key"
    );
}

// ------------------------------------------------------------------- tests

#[test]
fn degraded_dispatch_writes_skipped_disabled() {
    let reg = ExtractorRegistry::new();
    let ext = LlmExtractor::degraded(
        ExtractorId::from(1),
        "acme:degraded".into(),
        entity_target(),
        0.5,
        "no client configured for model unknown-x",
    );
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("anything")));
    // An unconfigured LLM tier is *not* a failure — it never
    // tried. Reporting `Failure` here cascades into the pipeline
    // classifier and produces a misleading "partially applied"
    // audit on otherwise-clean runs.
    assert_eq!(r.status, ExtractionStatus::SkippedDisabled);
    assert!(r.status_reason.contains("no client configured"));
    assert!(r.items.is_empty());
}

#[test]
fn success_no_schema_parses_json_array() {
    let client = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response("[\"Alice\",\"Bob\"]", 50))],
    ));
    let ext = build_ext(client, None, None);
    let reg = ExtractorRegistry::new();
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("Alice met Bob")));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(r.items.len(), 2);
    match &r.items[0] {
        ExtractedItem::EntityMention(m) => {
            assert_eq!(m.text, "Alice");
            assert_eq!(m.entity_type_qname, "fixture:Person");
        }
        other => panic!("expected entity, got {other:?}"),
    }
}

#[test]
fn no_schema_malformed_json_fails_instead_of_minting_fragment_entity() {
    // A truncated / unbalanced JSON body must not fall through to the
    // plain-text projection, where it would become ONE entity named with
    // the raw fragment. It is a permanent failure carrying no items.
    let client = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response("[{\"name\":\"Mirror\"},{", 50))],
    ));
    let ext = build_ext(client, None, None);
    let reg = ExtractorRegistry::new();
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("Mirror")));
    assert_eq!(r.status, ExtractionStatus::Failure);
    assert!(
        r.status_reason.contains("malformed JSON"),
        "{}",
        r.status_reason
    );
    assert!(r.items.is_empty(), "no fragment entity: {:?}", r.items);
}

#[test]
fn no_schema_fenced_json_is_unwrapped() {
    let client = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response("```json\n[\"Alice\",\"Bob\"]\n```", 50))],
    ));
    let ext = build_ext(client, None, None);
    let reg = ExtractorRegistry::new();
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("Alice met Bob")));
    assert_eq!(r.status, ExtractionStatus::Success);
    let names: Vec<&str> = r
        .items
        .iter()
        .filter_map(|i| match i {
            ExtractedItem::EntityMention(m) => Some(m.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(names, vec!["Alice", "Bob"]);
}

#[test]
fn confidence_below_threshold_filtered() {
    let body = "[{\"name\":\"Alice\",\"confidence\":0.9}, \
               {\"name\":\"X\",\"confidence\":0.1}]";
    let client = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response(body, 50))],
    ));
    let ext = build_ext(client, None, None);
    let reg = ExtractorRegistry::new();
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("Alice")));
    assert_eq!(r.status, ExtractionStatus::Success);
    // Only the high-confidence one survives the 0.5 threshold.
    assert_eq!(r.items.len(), 1);
}

#[test]
fn rate_limit_error_surfaces_retry_after() {
    let client = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Err(LlmError::RateLimit {
            retry_after_ms: 1500,
        })],
    ));
    let ext = build_ext(client, None, None);
    let reg = ExtractorRegistry::new();
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("hi")));
    assert_eq!(r.status, ExtractionStatus::Failure);
    assert!(r.status_reason.contains("1500"));
}

// ------------------------------------------------------------------
// Prior-tier prompt injection.
// ------------------------------------------------------------------

fn em_fixture(text: &str, kind: &str, confidence: f32) -> EntityMention {
    EntityMention {
        entity_type_qname: kind.into(),
        text: text.into(),
        start: 0,
        end: text.len(),
        confidence,
        extractor_id: 1,
    }
}

fn sm_fixture() -> StatementMention {
    StatementMention {
        kind: 1,
        subject_text: Some("X".into()),
        subject_is_memory: false,
        predicate_qname: "brain:fact".into(),
        object_text: Some("Y".into()),
        confidence: 0.9,
        extractor_id: 1,
        is_stateful: false,
        object_is_entity: false,
        event_at_unix_nanos: None,
        subject_is_self: false,
        retract: false,
    }
}

fn ext_with_prompt(prompt: &str) -> LlmExtractor {
    let client = Arc::new(MockClient::new("claude-haiku-4-5", vec![]));
    LlmExtractor::new(
        ExtractorId::from(42),
        "acme:prompt_test".into(),
        entity_target(),
        0.0,
        Duration::from_secs(60),
        LlmExtractorInner {
            resolver: Arc::new(brain_llm::FixedResolver::new(client)),
            model: "claude-haiku-4-5".into(),
            cache: None,
            prompt: prompt.into(),
            examples: None,
            response_schema: None,
            max_tokens: 1024,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
        },
    )
}

#[test]
fn build_request_injects_prior_entities_into_prompt() {
    let prompt = "DO YOUR JOB.\n{PRIOR_ENTITIES}\nText: {TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let priors = vec![
        em_fixture("Alice Wong", "fixture:Person", 0.96),
        em_fixture("Acme Corp", "fixture:Organization", 0.94),
        em_fixture("Bengaluru", "fixture:Place", 0.91),
    ];
    let prior_refs: Vec<&EntityMention> = priors.iter().collect();
    let (req, _) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        brain_core::MemoryId::pack(0, 1, 0),
        "Alice Wong works at Acme Corp from Bengaluru.",
        None,
        &prior_refs,
        None,
        None,
        None,
        None,
        None,
        0,
    );
    let body = &req.messages[0].content;
    assert!(
        body.contains("Previously extracted entities for this text:"),
        "prompt missing prior-entities heading: {body}",
    );
    for em in &priors {
        assert!(
            body.contains(&em.text),
            "prompt missing entity surface {}: {body}",
            em.text,
        );
        assert!(
            body.contains(&em.entity_type_qname),
            "prompt missing entity type {}: {body}",
            em.entity_type_qname,
        );
    }
    assert!(
        body.contains("verbatim"),
        "prompt missing reuse-anchor instruction: {body}",
    );
    assert!(
        body.contains("Alice Wong works at Acme Corp from Bengaluru."),
        "prompt missing memory text: {body}",
    );
}

#[test]
fn build_request_substitutes_anchor_date_placeholder() {
    let prompt = "Recorded on {ANCHOR_DATE}. Text: {TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let (req, _) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        brain_core::MemoryId::pack(0, 1, 0),
        "Ran a race last Saturday.",
        None,
        &[],
        None,
        None,
        None,
        None,
        Some("2023-05-25"),
        0,
    );
    let body = &req.messages[0].content;
    assert!(
        body.contains("Recorded on 2023-05-25."),
        "anchor date must be substituted into the prompt: {body}",
    );
    assert!(
        !body.contains("{ANCHOR_DATE}"),
        "placeholder must be consumed: {body}",
    );
}

#[test]
fn build_request_anchor_date_empty_when_absent() {
    let prompt = "Recorded on {ANCHOR_DATE}. Text: {TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let (req, _) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        brain_core::MemoryId::pack(0, 1, 0),
        "No date here.",
        None,
        &[],
        None,
        None,
        None,
        None,
        None,
        0,
    );
    let body = &req.messages[0].content;
    assert!(
        body.contains("Recorded on . Text:"),
        "absent anchor renders empty (rule no-ops): {body}",
    );
}

#[test]
fn compose_response_schema_requires_quotes_and_fact_provenance() {
    let schema = super::composition::response_schema();
    assert_openai_strict_compatible(schema);
    let assertion = &schema["$defs"]["assertion"]["properties"];
    assert_eq!(assertion["quote"]["type"], "string");
    assert_eq!(
        assertion["time"]["required"],
        serde_json::json!([
            "value",
            "precision",
            "anchor",
            "quote",
            "rule",
            "approximate"
        ])
    );
    assert_eq!(
        assertion["source"]["required"],
        serde_json::json!(["who", "relayed_by"])
    );
    assert_eq!(
        assertion["property"]["anyOf"][0]["required"],
        serde_json::json!(["name", "values", "known"])
    );
    assert_eq!(
        assertion["property"]["anyOf"][1]["type"],
        serde_json::json!("null")
    );
    assert_eq!(
        schema["required"],
        serde_json::json!(["assertions", "questions", "contrast_questions", "names"])
    );
    assert_eq!(
        schema["properties"]["contrast_questions"]["items"]["type"],
        "string"
    );
    assert_eq!(
        schema["$defs"]["name"]["required"],
        serde_json::json!(["name", "kind"])
    );
    assert!(schema["$defs"]["role"]["anyOf"]
        .as_array()
        .unwrap()
        .iter()
        .any(|role| role["required"]
            == serde_json::json!([
                "role",
                "quote",
                "name",
                "kind",
                "description",
                "ref",
                "known",
                "identity",
                "members",
                "holder",
                "class",
                "same_as"
            ])));
    for variant in &schema["$defs"]["role"]["anyOf"].as_array().unwrap()[..3] {
        for field in ["known", "identity", "members"] {
            assert!(
                variant["required"]
                    .as_array()
                    .unwrap()
                    .contains(&serde_json::json!(field)),
                "every role carrying a referent states {field} or null: {variant}"
            );
        }
        assert_eq!(
            variant["properties"]["identity"]["enum"],
            serde_json::json!(["known", "members", "particular", "generic"])
        );
        assert_eq!(
            variant["properties"]["members"]["anyOf"][0]["items"]["type"],
            "string"
        );
    }
    assert_eq!(
        schema["$defs"]["holder"]["required"],
        serde_json::json!(["quote", "ref", "name", "description", "known"])
    );
    assert_eq!(assertion["holding"]["type"], "boolean");
    let rules: Vec<u32> = super::INSTRUCTION
        .lines()
        .filter_map(|line| line.split_once(". "))
        .filter_map(|(number, _)| number.parse::<u32>().ok())
        .collect();
    assert_eq!(
        rules,
        (1..=22).collect::<Vec<_>>(),
        "rules are numbered in order"
    );
    for input in ["created_at_basis", "name_kinds", "XXXX"] {
        assert!(super::INSTRUCTION.contains(input), "{input}");
    }
    for clause in [
        "give that possessor as the role's holder",
        "Give no holder when the words mark no possessor",
        "Give each role whose words denote a referent its class",
        "Set holding to true only when the fact itself states",
        "without determiners and without its possessor",
    ] {
        assert!(super::INSTRUCTION.contains(clause), "{clause}");
    }
}

/// The compose rule numbered `number`.
fn compose_rule(number: u32) -> &'static str {
    let prefix = format!("{number}. ");
    super::INSTRUCTION
        .lines()
        .find(|line| line.starts_with(&prefix))
        .unwrap_or_else(|| panic!("rule {number}"))
}

/// Every field name and enum label the value `schema` accepts.
fn schema_labels(schema: &Value, labels: &mut Vec<String>) {
    match schema {
        Value::Object(fields) => {
            for (key, value) in fields {
                match (key.as_str(), value) {
                    ("properties", Value::Object(properties)) => {
                        labels.extend(properties.keys().cloned())
                    }
                    ("enum", Value::Array(allowed)) => {
                        labels.extend(allowed.iter().filter_map(Value::as_str).map(str::to_owned))
                    }
                    _ => {}
                }
                if key != "enum" {
                    schema_labels(value, labels);
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|item| schema_labels(item, labels)),
        _ => {}
    }
}

#[test]
fn compose_prompt_explains_every_label_the_compose_schema_accepts() {
    let mut labels = Vec::new();
    schema_labels(super::composition::response_schema(), &mut labels);
    labels.sort();
    labels.dedup();
    assert!(labels.iter().any(|label| label == "flag"));
    assert!(labels.iter().any(|label| label == "asked"));
    let is_label_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let missing: Vec<_> = labels
        .iter()
        .filter(|label| {
            !super::INSTRUCTION
                .split(|c: char| !is_label_char(c))
                .any(|word| word == label.as_str())
        })
        .collect();
    assert!(
        missing.is_empty(),
        "labels the compose schema accepts but the prompt never names: {missing:?}"
    );
}

#[test]
fn compose_rule_keeps_the_earlier_value_of_a_change_as_its_origin_and_denials_denied() {
    let rule = compose_rule(20);
    for clause in [
        "A change over time does not rule out the earlier value",
        "give it as the origin of the change",
        "“The ferry fare rose from €4 to €5” → origin €4, destination €5, and €4 is never negative",
        "“Give 5 ml instead of 10 ml” → 5 ml positive, 10 ml negative",
        "“The ferry leaves from pier 4, not pier 2” → pier 4 positive, pier 2 negative",
    ] {
        assert!(rule.contains(clause), "{clause}");
    }
}

#[test]
fn compose_rules_place_a_property_value_as_the_object_and_a_rules_named_party_as_its_value() {
    let property = compose_rule(18);
    for clause in [
        "The object of a fact that sets property is the property's value and nothing else",
        "quote it as the object, never only as a circumstance or a qualifier",
        "never make the object what the property is about",
        "A later value of the same property",
        "is its own fact of the same shape: the same holder as subject, the same property name, the new value as object",
    ] {
        assert!(property.contains(clause), "{clause}");
    }
    assert!(compose_rule(16).contains("is the fact's object, quoted as written (rule 18)"));
    let duty = compose_rule(22);
    for clause in [
        "sets a property value of what it governs",
        "the party named is the object",
        "The named party is never the subject of the duty's verb",
        "→ subject Corvid, object CFO, the same property",
    ] {
        assert!(duty.contains(clause), "{clause}");
    }
    let schema = super::composition::response_schema();
    let described = schema["$defs"]["assertion"]["properties"]["property"]["description"]
        .as_str()
        .unwrap();
    for clause in [
        "The object is the value itself",
        "never only as a circumstance",
        "the party a rule names for a duty",
        "Never the thing the property is about",
    ] {
        assert!(described.contains(clause), "{clause}");
    }
}

#[test]
fn compose_rules_resolve_pronouns_in_every_role_and_read_ability_as_actual() {
    let predication = compose_rule(10);
    for clause in [
        "A pronoun or other pro-form in any role, not only a possessive, is never a value",
        "give the role ref pro_form and the name of the referent it refers to",
        "a pro_form role with no name, no description and no known is unplaced: its fact is kept with the role held open under its own words, never as a name",
    ] {
        assert!(predication.contains(clause), "{clause}");
    }
    let modality = compose_rule(11);
    for clause in [
        "An ability or capacity the subject has now",
        "use actual",
        "“The robot could fail” → possible",
        "is considering or is unsure of is possible, never actual",
        "counterfactual for what is stated as not having happened",
        "asked for what the source only asks about and does not state",
        "a fact the source states stays actual even when quoted inside a question",
    ] {
        assert!(modality.contains(clause), "{clause}");
    }
}

#[test]
fn compose_reference_time_is_the_said_at_else_the_ingestion_time() {
    let created_at = CreatedAt::new(
        TimePoint::Instant(1_684_540_800_000_000_000),
        TimePrecision::Nanos,
        None,
    )
    .unwrap();
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    let dated = Memory {
        ingested_at: IngestedAt::from_commit_clock(1_700_000_000_000_000_123),
        source_context: Some(
            SourceContext::new(
                SourceContextParts {
                    created_at: Some(created_at.clone()),
                    creator: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                "x",
            )
            .unwrap(),
        ),
        ..memory("x")
    };
    let recorded_only = Memory {
        ingested_at: IngestedAt::from_commit_clock(1_684_540_800_000_000_000),
        ..memory("x")
    };

    for (memory, expected, reference, basis) in [
        (
            dated,
            Some(&created_at),
            "2023-05-20T00:00:00+00:00",
            "said_at",
        ),
        (
            recorded_only,
            None,
            "2023-05-20T00:00:00+00:00",
            "ingested_at",
        ),
        (
            memory("x"),
            None,
            "1970-01-01T00:00:00+00:00",
            "ingested_at",
        ),
    ] {
        let text = memory.text.as_deref().unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        let findings = DetectInput {
            memory_id: memory.id,
            text,
            schema: &schema,
            deadline,
            limits: DetectLimits {
                max_group_windows: 1,
                max_findings: 1,
            },
        }
        .complete(Vec::new())
        .unwrap();
        let input = ComposeInput::new(
            text,
            MemoryOrigin {
                source: memory.source_context.as_ref(),
                ingested_at: memory.ingested_at,
                known: brain_core::nodes::KnownProperties::none(),
                relations: brain_core::nodes::KnownRelations::none(),
                entities: brain_core::nodes::KnownEntities::none(),
                preceding: brain_core::nodes::PrecedingTurns::none(),
            },
            &findings,
            &schema,
            deadline,
            ComposeStageLimits {
                max_document_bytes: 1024,
                candidates: ComposeLimits {
                    max_candidates: 4,
                    max_roles: 4,
                },
            },
        )
        .unwrap();
        assert_eq!(input.text(), "x");
        assert_eq!(input.source().and_then(SourceContext::created_at), expected);
        assert_eq!(input.source().is_some(), expected.is_some());
        let memory: Value = serde_json::from_str(&super::compose_memory(&input).unwrap()).unwrap();
        assert_eq!(memory["text"], "x");
        assert_eq!(memory["created_at"], reference);
        assert_eq!(memory["created_at_basis"], basis);
        assert_eq!(memory["sentences"], serde_json::json!([[1, 0, 1]]));
    }
}

#[test]
fn build_request_with_empty_prior_entities_omits_section() {
    let prompt = "DO YOUR JOB.\n{PRIOR_ENTITIES}\nText: {TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let priors: Vec<&EntityMention> = Vec::new();
    let (req, _) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        brain_core::MemoryId::pack(0, 2, 0),
        "Plain text.",
        None,
        &priors,
        None,
        None,
        None,
        None,
        None,
        0,
    );
    let body = &req.messages[0].content;
    assert!(
        !body.contains("Previously extracted entities for this text:"),
        "no priors => no heading; got: {body}",
    );
    assert!(body.contains("Plain text."));
}

#[test]
fn build_request_filters_non_entity_items_from_prior() {
    let prompt = "{PRIOR_ENTITIES}\n{TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    // Two entities + one statement; only the entities should land in
    // the prompt section because the LLM tier owns predicate
    // extraction and should not see lower-tier predicate guesses.
    let em1 = em_fixture("Alice", "fixture:Person", 0.8);
    let em2 = em_fixture("Acme", "fixture:Organization", 0.7);
    let priors: Vec<&EntityMention> = vec![&em1, &em2];
    let (req, _) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        brain_core::MemoryId::pack(0, 3, 0),
        "Alice met Acme.",
        None,
        &priors,
        None,
        None,
        None,
        None,
        None,
        0,
    );
    let body = &req.messages[0].content;
    assert!(body.contains("\"Alice\""));
    assert!(body.contains("\"Acme\""));
    // A StatementMention's `brain:fact` predicate should not have
    // been forwarded — it isn't in the prior_refs slice at all.
    assert!(
        !body.contains("brain:fact"),
        "statements must not appear in the prior-entities section: {body}",
    );

    // Independently verify the filter at the data layer: a
    // collect_prior_entities call with a HashMap containing a
    // StatementMention must drop it.
    let mut map = HashMap::new();
    let mid = brain_core::MemoryId::pack(0, 9, 0);
    map.insert(
        mid,
        vec![
            ExtractedItem::EntityMention(em1.clone()),
            ExtractedItem::EntityMention(em2.clone()),
            ExtractedItem::StatementMention(sm_fixture()),
        ],
    );
    let reg = ExtractorRegistry::new();
    let ctx = ExtractionContext {
        memory_namespaces: None,
        declared_entity_types: None,
        candidate_predicates: None,
        declared_kinds: None,
        entity_type_labels: None,
        llm_cache: None,
        schema_version: 1,
        now_unix_nanos: 1,
        registry: &reg,
        prior_tier_items: Some(&map),
        extractor_context: None,
    };
    let collected = collect_prior_entities(&ctx, mid);
    assert_eq!(collected.len(), 2, "statement must be filtered out");
}

#[test]
fn build_request_splits_into_cached_blocks() {
    // Operator declared examples ⇒ schema block is populated.
    // Both blocks must be flagged for prompt caching so Anthropic
    // amortises their input-token cost across calls.
    let examples = serde_json::json!({
        "entity_types": [
            "fixture:Person",
            "fixture:Organization",
            "fixture:Place",
            "fixture:Event",
            "fixture:Product",
            "brain:Topic",
        ],
        "predicates": ["brain:fact", "brain:prefers", "brain:knows"],
    });
    let client = Arc::new(MockClient::new("claude-haiku-4-5", vec![]));
    let ext = LlmExtractor::new(
        ExtractorId::from(7),
        "acme:llm_split".into(),
        entity_target(),
        0.0,
        Duration::from_secs(60),
        LlmExtractorInner {
            resolver: Arc::new(brain_llm::FixedResolver::new(client)),
            model: "claude-haiku-4-5".into(),
            cache: None,
            prompt: "Extract things.\n{TEXT}".into(),
            examples: Some(examples),
            response_schema: None,
            max_tokens: 1024,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
        },
    );
    let inner = ext.inner.as_ref().unwrap().clone();
    let (req, _) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        brain_core::MemoryId::pack(0, 1, 0),
        "Alice met Bob.",
        None,
        &[],
        None,
        None,
        None,
        None,
        None,
        0,
    );
    assert_eq!(
        req.system_blocks.len(),
        2,
        "schema declared => role + schema blocks",
    );
    assert!(
        req.system_blocks.iter().all(|b| b.cache),
        "both blocks must be cache-tagged",
    );
    assert!(
        req.system_blocks[0].text.contains("Brain"),
        "first block is the role block",
    );
    assert!(
        req.system_blocks[1].text.contains("fixture:Person"),
        "second block carries the schema/examples payload",
    );
    // Per-call body (memory text) is in the user message, NOT in
    // a system block — keeping it out of the cached prefix is what
    // makes the cache hit ratio meaningful.
    assert_eq!(req.messages.len(), 1);
    assert!(req.messages[0].content.contains("Alice met Bob."));
    // The dynamic body must not leak into either cached block.
    for b in &req.system_blocks {
        assert!(
            !b.text.contains("Alice met Bob."),
            "per-call text must not appear in cached system block: {}",
            b.text,
        );
    }
}

#[test]
fn build_request_without_examples_emits_role_block_only() {
    // No schema declared ⇒ just the constant role block, still
    // cached so the LLM's "you are a Brain extractor" preamble
    // amortises across calls even in degraded schema mode.
    let client = Arc::new(MockClient::new("claude-haiku-4-5", vec![]));
    let ext = LlmExtractor::new(
        ExtractorId::from(8),
        "acme:llm_noschema".into(),
        entity_target(),
        0.0,
        Duration::from_secs(60),
        LlmExtractorInner {
            resolver: Arc::new(brain_llm::FixedResolver::new(client)),
            model: "claude-haiku-4-5".into(),
            cache: None,
            prompt: "Extract.\n{TEXT}".into(),
            examples: None,
            response_schema: None,
            max_tokens: 1024,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
        },
    );
    let inner = ext.inner.as_ref().unwrap().clone();
    let (req, _) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        brain_core::MemoryId::pack(0, 1, 0),
        "Hello.",
        None,
        &[],
        None,
        None,
        None,
        None,
        None,
        0,
    );
    assert_eq!(req.system_blocks.len(), 1);
    assert!(req.system_blocks[0].cache);
}

#[test]
fn render_prompt_falls_back_to_appending_text_when_no_text_placeholder() {
    let prompt = "EXTRACT NOW.";
    let memory_id = brain_core::MemoryId::pack(0, 5, 0);
    let out = render_prompt(prompt, "the body", &[], memory_id);
    assert!(out.starts_with("EXTRACT NOW."));
    assert!(
        out.contains("Input text:\n```\nthe body\n```"),
        "prompts without {{TEXT}} must still see the memory text: {out}",
    );
}

#[test]
fn find_unfilled_placeholder_flags_reserved_idents() {
    assert_eq!(
        find_unfilled_placeholder("nothing here"),
        None,
        "plain text => no placeholder",
    );
    assert_eq!(
        find_unfilled_placeholder("{FOO}"),
        Some("FOO".into()),
        "uppercase ident => flagged",
    );
    assert_eq!(
        find_unfilled_placeholder("{lower}"),
        None,
        "lowercase ident => not flagged (likely json example)",
    );
}

// ----- Judge -----

#[test]
fn parse_verdict_accepts_three_words() {
    assert_eq!(
        parse_verdict("SUPERSEDES").unwrap(),
        JudgeVerdict::Supersedes
    );
    assert_eq!(
        parse_verdict("supersedes.").unwrap(),
        JudgeVerdict::Supersedes
    );
    assert_eq!(
        parse_verdict(" Contradicts! ").unwrap(),
        JudgeVerdict::Contradicts
    );
    assert_eq!(parse_verdict("coexists").unwrap(), JudgeVerdict::Coexists);
}

#[test]
fn parse_verdict_rejects_unknown() {
    let err = parse_verdict("maybe").unwrap_err();
    matches!(err, JudgeError::Parse(_))
        .then_some(())
        .expect("expected Parse error");
}

fn extractor_with_mock(mock: Arc<MockClient>) -> LlmExtractor {
    LlmExtractor::build(
        ExtractorId::from(1),
        "judge-test".into(),
        ExtractorTarget::Statement {
            kind: StatementKindAst::Fact,
        },
        Arc::new(brain_llm::FixedResolver::new(mock)),
        "claude-haiku-4-5".into(),
        None,
        "ignored prompt".into(),
        None,
        None,
        0.0,
        Duration::from_secs(60),
        None,
    )
}

fn entity_id() -> brain_core::EntityId {
    brain_core::EntityId::new()
}

fn fact_pair(subj: brain_core::EntityId, pred: brain_core::PredicateId) -> (Statement, Statement) {
    let old = Statement::new_root(
        brain_core::StatementId::new(),
        brain_core::StatementKind::Fact,
        SubjectRef::Entity(subj),
        pred,
        StatementObject::Value(StatementValue::Text("old".into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        0.9,
        brain_core::EvidenceRef::default(),
        ExtractorId::from(0),
        1_700_000_000_000_000_000,
        1,
    );
    let new = Statement::new_root(
        brain_core::StatementId::new(),
        brain_core::StatementKind::Fact,
        SubjectRef::Entity(subj),
        pred,
        StatementObject::Value(StatementValue::Text("new".into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        0.9,
        brain_core::EvidenceRef::default(),
        ExtractorId::from(0),
        1_700_000_000_000_000_001,
        1,
    );
    (old, new)
}

fn open_md(tmp: &tempfile::TempDir) -> brain_metadata::MetadataDb {
    let db = brain_metadata::MetadataDb::open(tmp.path().join("md.redb")).unwrap();
    // Touch the tables the judge's renderer reads so a read txn
    // on a fresh DB doesn't error with "Table does not exist".
    let wtxn = db.write_txn().unwrap();
    let _ = wtxn
        .open_table(brain_metadata::tables::entity::ENTITIES_TABLE)
        .unwrap();
    let _ = wtxn
        .open_table(brain_metadata::tables::predicate::PREDICATES_TABLE)
        .unwrap();
    wtxn.commit().unwrap();
    db
}

#[test]
fn judge_supersedes_returns_supersede_verdict() {
    let mock = Arc::new(MockClient::new(
        "claude-haiku-test",
        vec![Ok(ok_response("SUPERSEDES", 50))],
    ));
    let calls = mock.calls.clone();
    let ext = extractor_with_mock(mock);

    let tmp = tempfile::tempdir().unwrap();
    let md = open_md(&tmp);
    let rtxn = md.read_txn().unwrap();

    let (old, new) = fact_pair(entity_id(), brain_core::PredicateId::from(1));
    let verdict = futures_lite::future::block_on(ext.judge_supersedes_call(
        "acme",
        &new,
        &old,
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
    ))
    .unwrap();
    assert_eq!(verdict, JudgeVerdict::Supersedes);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn typed_statement_uses_declared_kind_unless_the_item_names_a_built_in() {
    use brain_core::StatementKind;

    let extractor = LlmExtractor::degraded(
        ExtractorId::from(2),
        "test:event".into(),
        ExtractorTarget::Statement {
            kind: StatementKindAst::Event,
        },
        0.0,
        "no API key",
    );

    for (name, expected) in [
        (None, StatementKind::Event),
        (Some("habit"), StatementKind::Event),
        (Some("preference"), StatementKind::Preference),
    ] {
        let mut item = serde_json::json!({
            "predicate": "test:attends",
            "subject": "Ada",
            "object": "a workshop",
        });
        if let Some(name) = name {
            item["kind"] = Value::from(name);
        }
        let Some(ExtractedItem::StatementMention(mention)) = extractor.project_one(&item) else {
            panic!("expected a statement mention for kind {name:?}");
        };
        assert_eq!(mention.kind, expected.as_u8() + 1, "kind {name:?}");
    }
}

#[test]
fn judge_supersedes_degraded_extractor_errors() {
    let ext = LlmExtractor::degraded(
        ExtractorId::from(2),
        "judge-degraded".into(),
        ExtractorTarget::Statement {
            kind: StatementKindAst::Fact,
        },
        0.0,
        "no API key",
    );
    let tmp = tempfile::tempdir().unwrap();
    let md = open_md(&tmp);
    let rtxn = md.read_txn().unwrap();
    let (old, new) = fact_pair(entity_id(), brain_core::PredicateId::from(1));
    let err = futures_lite::future::block_on(ext.judge_supersedes_call(
        "acme",
        &new,
        &old,
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
    ))
    .unwrap_err();
    matches!(err, JudgeError::Transport(_))
        .then_some(())
        .expect("expected Transport error from degraded extractor");
}

#[test]
fn judge_supersedes_unparseable_response_errors() {
    let mock = Arc::new(MockClient::new(
        "claude-haiku-test",
        vec![Ok(ok_response("I'm not sure", 50))],
    ));
    let ext = extractor_with_mock(mock);
    let tmp = tempfile::tempdir().unwrap();
    let md = open_md(&tmp);
    let rtxn = md.read_txn().unwrap();
    let (old, new) = fact_pair(entity_id(), brain_core::PredicateId::from(1));
    let err = futures_lite::future::block_on(ext.judge_supersedes_call(
        "acme",
        &new,
        &old,
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
    ))
    .unwrap_err();
    matches!(err, JudgeError::Parse(_))
        .then_some(())
        .expect("expected Parse error");
}

// ------------------------------------------------------------------
// Bounded inferential context in the prompt.
// ------------------------------------------------------------------

fn neighbor(text: &str, score: f32, created_at_unix_nanos: u64) -> NeighborMemory {
    NeighborMemory {
        memory_id: brain_core::MemoryId::pack(0, 999, 0),
        text: text.into(),
        similarity_score: score,
        created_at_unix_nanos,
    }
}

#[test]
fn extract_with_context_includes_neighbors_in_prompt() {
    let prompt = "Extract from: {TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let mid = brain_core::MemoryId::pack(0, 1, 0);
    let now = 10 * 86_400 * 1_000_000_000u64; // 10 days after epoch
    let day_ns = 86_400 * 1_000_000_000u64;
    let ec = ExtractorContext {
        neighbors: vec![
            neighbor(
                "Alice and Bob discussed the new payment service architecture.",
                0.84,
                now - 3 * 3_600 * 1_000_000_000u64, // 3h ago
            ),
            neighbor(
                "Alice mentioned a 3pm meeting with the platform team.",
                0.78,
                now - 12 * 3_600 * 1_000_000_000u64, // 12h ago
            ),
            neighbor(
                "Bob shipped the auth-rewrite branch yesterday.",
                0.71,
                now - day_ns,
            ),
        ],
        summary: None,
    };
    let (req, stats) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        mid,
        "Alice approved the design.",
        None,
        &[],
        Some(&ec),
        None,
        None,
        None,
        None,
        now,
    );
    let body = &req.messages[0].content;
    assert!(
        body.contains("## Recent context"),
        "prompt missing recent-context heading: {body}",
    );
    assert!(body.contains("Alice and Bob discussed the new payment service architecture."));
    assert!(body.contains("Alice mentioned a 3pm meeting"));
    assert!(body.contains("Bob shipped the auth-rewrite branch"));
    assert!(body.contains("similarity=0.84"));
    assert!(body.contains("similarity=0.78"));
    assert!(body.contains("T-3h"));
    assert!(body.contains("T-12h"));
    assert!(body.contains("T-1d"));
    let context_pos = body.find("## Recent context").unwrap();
    let memory_pos = body.find("Alice approved the design.").unwrap();
    assert!(
        context_pos < memory_pos,
        "recent-context section must precede the memory text: {body}",
    );
    assert_eq!(stats.neighbors_included, 3);
    assert!(!stats.summary_included, "no summary in this fixture");
}

#[test]
fn extract_with_context_drops_summary_when_over_budget() {
    let prompt = "{TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let mid = brain_core::MemoryId::pack(0, 1, 0);
    // Memory text sized so that adding the summary tips us over
    // the 4k-token cap but dropping it brings us back. The
    // enforcer drops summary first (per spec) — neighbors fit
    // even after the summary is gone.
    let memory_text = "m".repeat(15_400); // ~3850 tokens
    let ec = ExtractorContext {
        neighbors: vec![neighbor("a recent prior", 0.9, 1_000)],
        // 600-char summary (truncated to 500 in the render).
        summary: Some("Summary that pushes us over the cap. ".repeat(20)),
    };
    let (_req, stats) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        mid,
        &memory_text,
        None,
        &[],
        Some(&ec),
        None,
        None,
        None,
        None,
        0,
    );
    assert!(
        !stats.summary_included,
        "summary must be dropped when over budget (got {} tokens)",
        stats.approx_input_tokens,
    );
    assert!(
        stats.neighbors_included >= 1,
        "neighbor must survive after summary drops (got {} neighbors)",
        stats.neighbors_included,
    );
    assert!(
        stats.approx_input_tokens <= LLM_INPUT_TOKEN_BUDGET,
        "post-trim prompt must fit in 4k tokens: {} tokens",
        stats.approx_input_tokens,
    );
}

#[test]
fn extract_with_context_drops_lowest_similarity_neighbors_when_over_budget() {
    let prompt = "{TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let mid = brain_core::MemoryId::pack(0, 1, 0);
    // ~2750 tokens of memory + 30 neighbors each at the 200-char
    // render cap → ~9k chars of neighbor section → ~2250 tokens.
    // Total ~5000 tokens — well past the 4k budget. Trimming
    // peels neighbors from the tail (lowest similarity) until
    // the prompt fits.
    let memory_text = "m".repeat(11_000);
    let long_body = "x".repeat(220); // exceeds 200-char cap → truncates
    let neighbors: Vec<NeighborMemory> = (0..30)
        .map(|i| {
            neighbor(
                &format!("neighbor-{i:02}-{long_body}"),
                1.0 - (i as f32) * 0.02,
                1_000_000_000 * (i as u64 + 1),
            )
        })
        .collect();
    let ec = ExtractorContext {
        neighbors,
        summary: None,
    };
    let (req, stats) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        mid,
        &memory_text,
        None,
        &[],
        Some(&ec),
        None,
        None,
        None,
        None,
        0,
    );
    let body = &req.messages[0].content;
    assert!(
        stats.neighbors_included < 30,
        "some must have been dropped (kept {})",
        stats.neighbors_included,
    );
    assert!(
        stats.neighbors_included > 0,
        "highest-similarity prefix must survive",
    );
    assert!(
        body.contains("neighbor-00-"),
        "the highest-similarity neighbor must survive trimming",
    );
    assert!(
        stats.approx_input_tokens <= LLM_INPUT_TOKEN_BUDGET,
        "post-trim prompt must fit in 4k tokens: {} tokens",
        stats.approx_input_tokens,
    );
    assert!(body.contains("## Recent context"));
}

#[test]
fn drops_cjk_summary_when_over_prompt_budget() {
    let memory_id = brain_core::MemoryId::pack(0, 1, 0);
    let memory_text = "m".repeat(14_800);
    let context = ExtractorContext {
        neighbors: Vec::new(),
        summary: Some("記".repeat(400)),
    };

    let (body, stats) =
        render_prompt_with_context("{TEXT}", &memory_text, &[], Some(&context), 0, memory_id);

    assert!(!stats.summary_included, "CJK summary must be dropped");
    assert!(!body.contains("## Rolling summary"));
    assert!(body.contains(&memory_text));
    assert!(stats.approx_input_tokens <= LLM_INPUT_TOKEN_BUDGET);
}

#[test]
fn drops_cjk_neighbors_when_over_prompt_budget() {
    let memory_id = MemoryId::pack(0, 1, 0);
    let memory_text = "m".repeat(11_000);
    let neighbor_text = "記".repeat(150);
    let context = ExtractorContext {
        neighbors: (0..12)
            .map(|i| neighbor(&neighbor_text, 1.0 - i as f32 * 0.02, 0))
            .collect(),
        summary: None,
    };
    let all_neighbors: Vec<_> = context.neighbors.iter().collect();
    let full_body = render_full_prompt(
        "{TEXT}",
        &memory_text,
        &[],
        &all_neighbors,
        None,
        0,
        memory_id,
    );
    assert!(full_body.chars().count().div_ceil(4) as u64 <= LLM_INPUT_TOKEN_BUDGET);
    assert!(estimate_tokens(&full_body) as u64 > LLM_INPUT_TOKEN_BUDGET);

    let (_, stats) =
        render_prompt_with_context("{TEXT}", &memory_text, &[], Some(&context), 0, memory_id);

    assert!(stats.neighbors_included < context.neighbors.len());
    assert!(stats.neighbors_included > 0);
    assert!(stats.approx_input_tokens <= LLM_INPUT_TOKEN_BUDGET);
}

#[test]
fn extract_with_context_includes_summary_when_under_budget() {
    let prompt = "{TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let mid = brain_core::MemoryId::pack(0, 1, 0);
    let ec = ExtractorContext {
        neighbors: vec![neighbor("a recent prior", 0.9, 1_000)],
        summary: Some("Last week Alice shipped the auth rewrite.".into()),
    };
    let (req, stats) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        mid,
        "today",
        None,
        &[],
        Some(&ec),
        None,
        None,
        None,
        None,
        1_000_000_000,
    );
    let body = &req.messages[0].content;
    assert!(body.contains("## Rolling summary"));
    assert!(body.contains("Last week Alice shipped"));
    assert!(stats.summary_included);
}

#[test]
fn extract_with_context_skips_sections_when_context_is_empty() {
    let prompt = "{TEXT}";
    let ext = ext_with_prompt(prompt);
    let inner = ext.inner.as_ref().unwrap().clone();
    let mid = brain_core::MemoryId::pack(0, 1, 0);
    let ec = ExtractorContext::empty();
    let (req, stats) = ext.build_request(
        &inner,
        "claude-haiku-4-5",
        mid,
        "first memory ever",
        None,
        &[],
        Some(&ec),
        None,
        None,
        None,
        None,
        0,
    );
    let body = &req.messages[0].content;
    assert!(
        !body.contains("## Recent context"),
        "empty context must not render any section: {body}",
    );
    assert!(!body.contains("## Rolling summary"));
    assert_eq!(stats.neighbors_included, 0);
    assert!(!stats.summary_included);
}

#[test]
fn relative_time_hint_renders_days_hours_minutes_seconds() {
    let now = 100 * 86_400 * 1_000_000_000u64;
    assert_eq!(
        relative_time_hint(now, now - 5 * 86_400 * 1_000_000_000),
        "T-5d"
    );
    assert_eq!(
        relative_time_hint(now, now - 3 * 3_600 * 1_000_000_000),
        "T-3h"
    );
    assert_eq!(
        relative_time_hint(now, now - 7 * 60 * 1_000_000_000),
        "T-7m"
    );
    assert_eq!(relative_time_hint(now, now - 45 * 1_000_000_000), "T-45s");
    assert_eq!(relative_time_hint(now, now), "T-0s");
    assert_eq!(relative_time_hint(0, 1), "T+0");
}

#[test]
fn truncate_chars_caps_long_strings_utf8_safe() {
    assert_eq!(truncate_chars("hello", 10), "hello");
    let long = "héllo🌍".repeat(50); // 6 chars × 50 = 300 chars
    let out = truncate_chars(&long, 10);
    assert_eq!(out.chars().count(), 11); // 10 + ellipsis
    assert!(out.ends_with('…'));
}

// ------------------------------------------------------------------
// An operator-declared envelope schema: statements with roles,
// questions and hypothetical questions, validated per candidate.
// ------------------------------------------------------------------

/// A declared LLM extractor's response schema in the envelope shape
/// `ResponseSchema` validates per candidate: a statement missing a
/// required field is dropped on its own, and an envelope violation fails
/// the whole reply.
fn declared_envelope_schema() -> Value {
    let nullable_text = serde_json::json!({"type": ["string", "null"]});
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "required": [
            "version", "entities", "records", "statements",
            "relations", "questions", "hyde_questions"
        ],
        "properties": {
            "version": {"type": "integer", "enum": [1]},
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["name", "type", "confidence"],
                    "properties": {
                        "name": {"type": "string"},
                        "type": {"type": "string"},
                        "confidence": {"type": "number"}
                    }
                }
            },
            "records": {"type": "array", "maxItems": 8, "items": {"type": "object"}},
            "statements": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": [
                        "subject", "predicate", "object", "object_is_entity", "kind",
                        "confidence", "event_at", "subject_is_self", "retract",
                        "is_stateful", "roles"
                    ],
                    "properties": {
                        "subject": {"type": "string"},
                        "predicate": {"type": "string"},
                        "object": {"type": "string"},
                        "object_is_entity": {"type": "boolean"},
                        "kind": {"type": "string"},
                        "confidence": {"type": "number"},
                        "event_at": nullable_text,
                        "subject_is_self": {"type": "boolean"},
                        "retract": {"type": "boolean"},
                        "is_stateful": {"type": "boolean"},
                        "roles": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": [
                                "actor", "predicate", "object", "place",
                                "time", "time_precision", "reporter"
                            ],
                            "properties": {
                                "actor": nullable_text,
                                "predicate": nullable_text,
                                "object": nullable_text,
                                "place": nullable_text,
                                "time": nullable_text,
                                "time_precision": nullable_text,
                                "reporter": nullable_text
                            }
                        }
                    }
                }
            },
            "relations": {"type": "array", "items": {"type": "object"}},
            "questions": {"type": "array", "items": {"type": "object"}},
            "hyde_questions": {"type": "array", "maxItems": 8, "items": {"type": "string"}}
        }
    })
}

fn build_ext_with_target(
    client: Arc<dyn LlmClient>,
    schema: Value,
    target: ExtractorTarget,
) -> LlmExtractor {
    let schema_compiled = LlmExtractor::compile_schema(Some(&schema)).unwrap();
    LlmExtractor::new(
        ExtractorId::from(3),
        "brain:llm_predicate".into(),
        target,
        0.0,
        Duration::from_secs(60),
        LlmExtractorInner {
            resolver: Arc::new(brain_llm::FixedResolver::new(client)),
            model: "claude-haiku-4-5".into(),
            cache: None,
            prompt: "ignored in mock".into(),
            examples: None,
            response_schema: Some(schema_compiled.unwrap()),
            max_tokens: 1024,
            temperature: 0.0,
            timeout: Duration::from_secs(30),
        },
    )
}

/// Recursively assert every `"type": "object"` node with a `properties`
/// map satisfies OpenAI's Structured Outputs "strict" mode: every
/// object must set `additionalProperties: false` and its `required`
/// array must list every key that appears in `properties` (strict mode
/// treats all properties as mandatory — optionality is expressed via a
/// nullable type, not omission from `required`). A schema that violates
/// this is rejected by the OpenAI API itself with a 400 before the
/// model ever runs, which defeats the validate → retry → drop pipeline
/// entirely (the call never completes at all). This guards the exact
/// regression hit live: `compile_schema` and `jsonschema` accept a
/// schema missing `additionalProperties: false`, but OpenAI does not.
fn assert_openai_strict_compatible(node: &Value) {
    if let Value::Object(map) = node {
        if map.get("type").and_then(Value::as_str) == Some("object") {
            if let Some(Value::Object(props)) = map.get("properties") {
                assert_eq!(
                    map.get("additionalProperties").and_then(Value::as_bool),
                    Some(false),
                    "object node must set additionalProperties: false for OpenAI strict mode: {node}"
                );
                let required: std::collections::HashSet<&str> = map
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                for key in props.keys() {
                    assert!(
                        required.contains(key.as_str()),
                        "property {key:?} must be listed in `required` for OpenAI strict mode: {node}"
                    );
                }
            }
        }
        for v in map.values() {
            assert_openai_strict_compatible(v);
        }
    } else if let Value::Array(arr) = node {
        for v in arr {
            assert_openai_strict_compatible(v);
        }
    }
}

fn predicate_response(include_object: bool) -> String {
    let mut statement = serde_json::json!({
        "subject": "Priya", "predicate": "brain:manages",
        "object": "the billing platform team",
        "object_is_entity": false, "kind": "Relation", "confidence": 0.9,
        "event_at": null, "subject_is_self": false, "retract": false, "is_stateful": false,
        "roles": {
            "actor": "Priya", "predicate": "manages", "object": "the billing platform team",
            "place": null, "time": null, "time_precision": null, "reporter": null
        }
    });
    if !include_object {
        assert!(statement
            .as_object_mut()
            .unwrap()
            .remove("object")
            .is_some());
    }
    serde_json::json!({
        "version": 1, "entities": [{"name": "Priya", "type": "fixture:Person", "confidence": 0.9}],
        "records": [], "statements": [statement], "relations": [], "questions": [], "hyde_questions": []
    })
    .to_string()
}

fn run_predicate_fixture(
    schema: Value,
    responses: Vec<Result<LlmResponse, LlmError>>,
) -> (crate::ExtractionResult, usize) {
    let client = Arc::new(MockClient::new("gpt-4o-mini", responses));
    let calls = client.calls.clone();
    let ext = build_ext_with_target(client, schema, ExtractorTarget::EntityOrStatement);
    let registry = ExtractorRegistry::new();
    let result = futures_lite::future::block_on(ext.run(
        &ctx(&registry),
        &memory("Priya manages the billing platform team at Stripe."),
    ));
    (result, calls.load(Ordering::SeqCst))
}

fn retryable_predicate_fixture() -> (Value, String, String) {
    let schema = serde_json::json!({
        "type": "object",
        "required": ["statements"],
        "properties": {
            "statements": {
                "type": "array",
                "items": {"type": "object", "required": ["object"]}
            }
        }
    });
    (schema, predicate_response(false), predicate_response(true))
}

/// Run the declared envelope over one reply and keep every candidate's
/// disposition, admitted or refused.
fn run_tracked_fixture(reply: &str) -> (crate::framework::extractor::TrackedProviderResult, usize) {
    let client = Arc::new(MockClient::new(
        "gpt-4o-mini",
        vec![Ok(ok_response(reply, 100))],
    ));
    let calls = client.calls.clone();
    let ext = build_ext_with_target(
        client,
        declared_envelope_schema(),
        ExtractorTarget::EntityOrStatement,
    );
    let registry = ExtractorRegistry::new();
    let (result, candidates, overflow) = futures_lite::future::block_on(ext.run_tracked(
        &ctx(&registry),
        &memory("Priya manages the billing platform team at Stripe."),
    ));
    ((result, candidates, overflow), calls.load(Ordering::SeqCst))
}

/// Hypothetical questions are trimmed, blanks are not candidates, the
/// first eight are kept and the rest counted as overflow; a malformed
/// section is refused on its own and never fails the reply.
#[test]
fn memories_hyde_extraction_payload() {
    let expected: Vec<_> = (1..=8)
        .map(|n| ExtractedItem::HypotheticalQuestion {
            text: format!("What is question {n}?"),
            extractor_id: 3,
        })
        .collect();
    let hypothetical = |items: &[ExtractedItem]| -> Vec<ExtractedItem> {
        items
            .iter()
            .filter(|item| matches!(item, ExtractedItem::HypotheticalQuestion { .. }))
            .cloned()
            .collect()
    };
    let mut response: Value = serde_json::from_str(&predicate_response(true)).unwrap();
    let mut questions: Vec<_> = (1..=8)
        .map(|n| format!("  What is question {n}?  "))
        .collect();
    questions.insert(0, String::new());
    questions.insert(5, " \t ".into());

    for overflow in [false, true] {
        if overflow {
            questions.push("Which question exceeds the cap?".into());
        }
        response["hyde_questions"] = serde_json::json!(questions);
        let (result, calls) = run_predicate_fixture(
            declared_envelope_schema(),
            vec![Ok(ok_response(&response.to_string(), 100))],
        );
        assert_eq!(calls, 1);
        assert_eq!(result.status, ExtractionStatus::Success);
        assert_eq!(hypothetical(&result.items), expected);
        let ((_, _, counted), _) = run_tracked_fixture(&response.to_string());
        let want = if overflow {
            crate::framework::extractor::ExtractionOverflow::Counted(1)
        } else {
            crate::framework::extractor::ExtractionOverflow::None
        };
        assert_eq!(counted, want, "questions beyond the cap are counted");
    }

    response["hyde_questions"] = serde_json::json!("not an array");
    let ((result, candidates, _), calls) = run_tracked_fixture(&response.to_string());
    assert_eq!(calls, 1);
    assert_eq!(result.status, ExtractionStatus::Success);
    assert!(candidates.iter().any(|(_, candidate)| matches!(
        candidate,
        Err(brain_metadata::CandidateRefusal::InvalidShape)
    )));
    let admitted: Vec<_> = candidates
        .into_iter()
        .filter_map(|(_, candidate)| candidate.ok())
        .collect();
    assert!(hypothetical(&admitted).is_empty());
    assert!(admitted
        .iter()
        .any(|item| matches!(item, ExtractedItem::RoleClaim(_))));

    assert!(response
        .as_object_mut()
        .unwrap()
        .remove("hyde_questions")
        .is_some());
    let (result, calls) = run_predicate_fixture(
        declared_envelope_schema(),
        vec![Ok(ok_response(&response.to_string(), 100))],
    );
    assert_eq!(calls, 1);
    assert_eq!(result.status, ExtractionStatus::Success);
    assert!(hypothetical(&result.items).is_empty());
}

/// Under a declared envelope each candidate is admitted or refused on its
/// own: a statement whose object the source does not contain is refused
/// alone, the rest of the reply stands, and the model is not asked again.
#[test]
fn a_refused_statement_is_dropped_alone_without_a_retry() {
    let (valid, calls) = run_predicate_fixture(
        declared_envelope_schema(),
        vec![Ok(ok_response(&predicate_response(true), 100))],
    );
    assert_eq!(calls, 1);
    assert_eq!(valid.status, ExtractionStatus::Success);
    assert!(valid
        .items
        .iter()
        .any(|item| matches!(item, ExtractedItem::RoleClaim(_))));

    let mut unsourced: Value = serde_json::from_str(&predicate_response(true)).unwrap();
    unsourced["statements"][0]["roles"]["object"] = serde_json::json!("the payroll team");
    let ((refused, candidates, _), calls) = run_tracked_fixture(&unsourced.to_string());
    assert_eq!(calls, 1);
    assert_eq!(refused.status, ExtractionStatus::Success);
    assert_eq!(refused.cost_micro_usd, 200);
    assert_eq!(candidates.len(), 2, "{candidates:?}");
    assert!(matches!(
        &candidates[0].1,
        Ok(ExtractedItem::EntityMention(mention)) if mention.text == "Priya"
    ));
    assert!(candidates[1].1.is_err(), "{candidates:?}");
}

/// A reply with no extraction section is not an envelope at all: it fails
/// once, permanently, without a second call.
#[test]
fn a_reply_without_sections_fails_without_a_retry() {
    let ((result, candidates, _), calls) = run_tracked_fixture(r#"{"version": 1}"#);
    assert_eq!(calls, 1);
    assert_eq!(result.status, ExtractionStatus::Failure);
    assert!(
        result.status_reason.contains("invalid extraction envelope"),
        "{}",
        result.status_reason
    );
    assert!(candidates.is_empty());
    assert_eq!(result.cost_micro_usd, 200);
}

#[test]
fn missing_object_fails_validation_then_retry_recovers() {
    let (schema, bad, good) = retryable_predicate_fixture();
    let (result, calls) = run_predicate_fixture(
        schema,
        vec![Ok(ok_response(&bad, 100)), Ok(ok_response(&good, 100))],
    );
    assert_eq!(calls, 2);
    assert_eq!(result.status, ExtractionStatus::Success);
    assert_eq!(result.items.len(), 2);
    match &result.items[1] {
        ExtractedItem::RoleClaim(claim) => {
            assert_eq!(
                claim.0.object_text.as_deref(),
                Some("the billing platform team")
            );
        }
        other => panic!("expected role claim, got {other:?}"),
    }
    assert!(matches!(
        &result.items[0],
        ExtractedItem::EntityMention(mention)
            if mention.text == "Priya" && mention.entity_type_qname == "fixture:Person"
    ));
}

#[test]
fn missing_object_twice_drops_cleanly_never_fabricates() {
    let (schema, bad, _) = retryable_predicate_fixture();
    let (result, calls) = run_predicate_fixture(
        schema,
        vec![Ok(ok_response(&bad, 100)), Ok(ok_response(&bad, 100))],
    );
    assert_eq!(calls, 2);
    assert_eq!(result.status, ExtractionStatus::Failure);
    assert!(
        result
            .status_reason
            .contains("schema validation failed twice"),
        "{}",
        result.status_reason
    );
    assert!(result.items.is_empty());
}

#[test]
fn schema_validation_failed_twice_reports_full_cost() {
    let (schema, bad, _) = retryable_predicate_fixture();
    let (result, _) = run_predicate_fixture(
        schema,
        vec![Ok(ok_response(&bad, 100)), Ok(ok_response(&bad, 100))],
    );
    assert_eq!(result.status, ExtractionStatus::Failure);
    assert_eq!(result.cost_micro_usd, 400);
}

#[test]
fn retry_transport_error_reports_first_call_cost() {
    let (schema, bad, _) = retryable_predicate_fixture();
    let (result, _) = run_predicate_fixture(
        schema,
        vec![
            Ok(ok_response(&bad, 100)),
            Err(LlmError::ProviderError {
                status: 503,
                message: "upstream down".into(),
            }),
        ],
    );
    assert_eq!(result.status, ExtractionStatus::Failure);
    assert_eq!(result.cost_micro_usd, 200);
}

// ----- E2: missing confidence is conservative; retracts need explicit conf. --

#[test]
fn missing_confidence_uses_conservative_default_not_max() {
    // No "confidence" field on the emitted statement. It must NOT default to
    // 1.0; it gets the conservative 0.5 default, which sits below the 0.7
    // retract floor so an unstated confidence can never drive a tombstone.
    let body = r#"{"statements":[{"subject":"Alice","predicate":"brain:likes","object":"tea"}]}"#;
    let client = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response(body, 50))],
    ));
    // build_ext sets confidence_threshold = 0.5, so the 0.5 default is retained.
    let ext = build_ext(client, None, None);
    let reg = ExtractorRegistry::new();
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("Alice likes tea")));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(r.items.len(), 1);
    match &r.items[0] {
        ExtractedItem::StatementMention(m) => {
            assert!(
                m.confidence < 1.0,
                "missing confidence must not default to max"
            );
            assert!(
                (m.confidence - 0.5).abs() < f32::EPSILON,
                "conservative default should be 0.5, got {}",
                m.confidence
            );
            assert!(m.confidence < 0.7, "must sit below the retract floor");
        }
        other => panic!("expected statement mention, got {other:?}"),
    }
}

#[test]
fn retract_without_confidence_is_dropped_never_tombstones() {
    // A retraction with NO stated confidence must be dropped entirely — never
    // fall back to a default that fires a destructive tombstone, and never
    // become a spurious positive assertion.
    let body = r#"{"statements":[{"subject":"Bob","predicate":"brain:works_at","object":"Google","retract":true}]}"#;
    let client = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response(body, 50))],
    ));
    let ext = build_ext(client, None, None);
    let reg = ExtractorRegistry::new();
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("Bob no longer at Google")));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert!(
        r.items.is_empty(),
        "a retract with no explicit confidence must be dropped, never emit a mention"
    );
}

#[test]
fn retract_with_explicit_high_confidence_survives() {
    // An explicit, high confidence on a retraction still produces the retract
    // mention so a real negation can retire a stored fact.
    let body = r#"{"statements":[{"subject":"Bob","predicate":"brain:works_at","object":"Google","retract":true,"confidence":0.9}]}"#;
    let client = Arc::new(MockClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response(body, 50))],
    ));
    let ext = build_ext(client, None, None);
    let reg = ExtractorRegistry::new();
    let r = futures_lite::future::block_on(ext.run(&ctx(&reg), &memory("Bob no longer at Google")));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(r.items.len(), 1);
    match &r.items[0] {
        ExtractedItem::StatementMention(m) => {
            assert!(m.retract, "retract flag must survive");
            assert!((m.confidence - 0.9).abs() < f32::EPSILON);
        }
        other => panic!("expected statement mention, got {other:?}"),
    }
}

/// The `entities` section IS the LLM tier's entity extraction.
///
/// It replaced per-statement `subject_type` / `object_type`, where an entity
/// existed only if some triple mentioned it and two triples could give one
/// thing two types.
#[test]
fn named_entities_become_entity_mentions() {
    use crate::framework::{EntityMention, ExtractedItem};
    let one = |v: serde_json::Value| -> Option<(String, String)> {
        super::project_named_entity(&v, 3).map(|i| match i {
            ExtractedItem::EntityMention(EntityMention {
                text,
                entity_type_qname,
                ..
            }) => (text, entity_type_qname),
            other => panic!("unexpected {other:?}"),
        })
    };
    assert_eq!(
        one(
            serde_json::json!({"name": "linear-sandbox", "type": "brain:CloneEnv", "confidence": 0.9})
        ),
        Some(("linear-sandbox".to_string(), "brain:CloneEnv".to_string())),
    );
    // A bare type name is qualified; the tenant namespace is applied later.
    assert_eq!(
        one(serde_json::json!({"name": "Linear", "type": "TargetApp", "confidence": 0.9})),
        Some(("Linear".to_string(), "brain:TargetApp".to_string())),
    );
    // Surrounding whitespace is not part of either field.
    assert_eq!(
        one(serde_json::json!({"name": "  Ada  ", "type": " fixture:Person ", "confidence": 0.9})),
        Some(("Ada".to_string(), "fixture:Person".to_string())),
    );
}

#[test]
fn named_entities_without_a_usable_name_or_type_are_dropped() {
    for bad in [
        serde_json::json!({"type": "fixture:Person", "confidence": 0.9}),
        serde_json::json!({"name": "", "type": "fixture:Person", "confidence": 0.9}),
        serde_json::json!({"name": "   ", "type": "fixture:Person", "confidence": 0.9}),
        serde_json::json!({"name": "Ada", "confidence": 0.9}),
        serde_json::json!({"name": "Ada", "type": "", "confidence": 0.9}),
    ] {
        assert!(
            super::project_named_entity(&bad, 3).is_none(),
            "{bad} must yield no entity"
        );
    }
}

/// A stringified JSON literal in the type field is an ABSENT type.
///
/// The field is a string, so a model with nothing to put in it writes the
/// literal as one. `acme:null` reached a live registry this way and was
/// applied to two entities.
///
/// Scoped to the three JSON literals, matched case-sensitively, because this
/// is a wire-format rule and not a judgement about words.
#[test]
fn stringified_json_literals_are_not_types() {
    for literal in ["null", "true", "false"] {
        let v = serde_json::json!({"name": "Ann", "type": literal, "confidence": 0.9});
        assert!(
            super::project_named_entity(&v, 3).is_none(),
            "{literal:?} as a type must yield no entity"
        );
    }
}

/// The rule above is about the literals, not about vocabulary: a real kind
/// that merely resembles one still works.
#[test]
fn words_resembling_json_literals_are_still_types() {
    use crate::framework::{EntityMention, ExtractedItem};
    for (name, ty, want) in [
        ("NGC 4594", "Object", "brain:Object"),
        ("the empty set", "Nullity", "brain:Nullity"),
        ("Helvetica", "Type", "brain:Type"),
    ] {
        let v = serde_json::json!({"name": name, "type": ty, "confidence": 0.9});
        match super::project_named_entity(&v, 3) {
            Some(ExtractedItem::EntityMention(EntityMention {
                entity_type_qname, ..
            })) => assert_eq!(
                entity_type_qname, want,
                "a denylist of English words would have refused `{ty}`"
            ),
            other => panic!("{ty} should type an entity, got {other:?}"),
        }
    }
}

#[test]
fn compose_outcomes_separate_a_provider_refusing_service_from_a_declined_reply() {
    use super::compose_provider_failure;
    use brain_core::nodes::assertion_derivation::ComposeFailure;

    let mut billed = ok_response("", 8192);
    billed.truncated = true;
    assert_eq!(
        compose_provider_failure(LlmError::BudgetExhausted {
            output_tokens: 4096,
            thinking_tokens: 4096,
            billed: Box::new(billed.clone()),
        }),
        ComposeFailure::LimitExceeded
    );
    assert_eq!(
        compose_provider_failure(LlmError::EmptyContent {
            reason: "finish_reason=length".into(),
            billed: billed.clone(),
        }),
        ComposeFailure::LimitExceeded
    );
    assert_eq!(
        compose_provider_failure(LlmError::QuotaExhausted),
        ComposeFailure::ProviderRefused
    );
    // A refused key can never succeed; a server error may on another attempt.
    assert_eq!(
        compose_provider_failure(LlmError::Auth { provider: "openai" }),
        ComposeFailure::ProviderRefused
    );
    assert_eq!(
        compose_provider_failure(LlmError::ProviderError {
            status: 503,
            message: "unavailable".into(),
        }),
        ComposeFailure::Unavailable
    );
    assert_eq!(
        compose_provider_failure(LlmError::Refused {
            category: None,
            billed: Box::new(billed.clone()),
        }),
        ComposeFailure::Declined
    );
    assert_eq!(
        compose_provider_failure(LlmError::SchemaTooLarge {
            schema: "assertions".into()
        }),
        ComposeFailure::ProviderRefused
    );
    billed.truncated = false;
    assert_eq!(
        compose_provider_failure(LlmError::EmptyContent {
            reason: "empty completion".into(),
            billed: billed.clone(),
        }),
        ComposeFailure::Declined
    );
    assert_eq!(
        compose_provider_failure(LlmError::ValidationFailed {
            path: "/assertions".into(),
            reason: "schema violation",
            billed: Box::new(billed),
        }),
        ComposeFailure::InvalidOutput
    );
    assert_eq!(
        compose_provider_failure(LlmError::OutputDecodeFailed {
            reason: "not json".into(),
        }),
        ComposeFailure::InvalidOutput
    );
}

struct ComposeTestResolver(Arc<dyn LlmClient>);

impl brain_llm::LlmCredentialResolver for ComposeTestResolver {
    fn client_for<'a>(
        &'a self,
        _namespace: &'a str,
        _model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        Box::pin(async { brain_llm::CredentialOutcome::Missing })
    }

    fn client_for_extraction<'a>(
        &'a self,
        _namespace: &'a str,
        _model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        Box::pin(async {
            brain_llm::CredentialOutcome::Ready(brain_llm::ResolvedCredential {
                client: self.0.clone(),
                scope: brain_llm::CredentialScope::HOUSE,
            })
        })
    }

    fn can_serve(&self, _: &str, _: Option<&str>) -> Option<bool> {
        Some(true)
    }
}

#[test]
fn compose_retains_the_provider_retry_hint_for_deferred_windows() {
    use brain_core::nodes::assertion_derivation::ComposeFailure;

    use super::LlmComposer;
    use crate::framework::assertion_stages::ComposePort;

    let resolver = ComposeTestResolver(Arc::new(MockClient::new(
        "gpt-4o-mini",
        vec![
            Err(LlmError::RateLimit {
                retry_after_ms: 1200,
            }),
            Err(LlmError::RateLimit {
                retry_after_ms: 400,
            }),
        ],
    )));
    let composer = LlmComposer::new(&resolver, "test", None);
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    let text = "I walked to the beach.";
    let deadline = Instant::now() + Duration::from_secs(5);
    let findings = DetectInput {
        memory_id: memory(text).id,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 1,
        },
    }
    .complete(Vec::new())
    .unwrap();
    let input = ComposeInput::new(
        text,
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
        &findings,
        &schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 1024,
            candidates: ComposeLimits {
                max_candidates: 4,
                max_roles: 4,
            },
        },
    )
    .unwrap();

    assert_eq!(composer.retry_after_ms(), None);
    for _ in 0..2 {
        assert!(matches!(
            futures_lite::future::block_on(composer.compose(input)),
            Err(ComposeFailure::Deferred)
        ));
        assert_eq!(composer.retry_after_ms(), Some(1200));
    }
}

async fn compose_provider_request(
    provider: Provider,
    model: &str,
    settings: brain_llm::providers::pool::ExtractionProviderSettings,
    max_tokens: Option<u32>,
    exchanges: &[(&'static str, &'static str)],
) -> Value {
    use brain_core::nodes::assertion_derivation::ComposeFailure;
    use brain_llm::providers::pool::CompletionPurpose;
    use brain_llm::{ClientPool, CredentialScope};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

    use super::LlmComposer;
    use crate::framework::assertion_stages::ComposePort;

    brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
    let exchanges = exchanges.to_vec();
    let server = tokio::spawn(async move {
        let mut posted = None;
        for (route, reply) in exchanges {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut request_line = String::new();
            socket.read_line(&mut request_line).await.unwrap();
            assert_eq!(request_line.trim_end(), format!("{route} HTTP/1.1"));
            let mut body_len = 0;
            loop {
                let mut line = String::new();
                let count = socket.read_line(&mut line).await.unwrap();
                if count == 0 || line == "\r\n" {
                    break;
                }
                if let Some(length) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    body_len = length.trim().parse().unwrap();
                }
            }
            if body_len > 0 {
                let mut body = vec![0; body_len];
                socket.read_exact(&mut body).await.unwrap();
                posted = Some(serde_json::from_slice::<Value>(&body).unwrap());
            }
            let (mime, reply) = if route == "POST /v1/messages" {
                let payload: Value = serde_json::from_str(reply).unwrap();
                let events = [
                    serde_json::json!({"type": "message_start", "message": payload}),
                    serde_json::json!({"type": "message_stop"}),
                ];
                (
                    "text/event-stream",
                    events
                        .into_iter()
                        .map(|event| format!("data: {event}\n\n"))
                        .collect::<String>(),
                )
            } else {
                ("application/json", reply.to_owned())
            };
            let response = format!("HTTP/1.1 200 OK\r\ncontent-type: {mime}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}", reply.len());
            socket
                .get_mut()
                .write_all(response.as_bytes())
                .await
                .unwrap();
        }
        posted.expect("compose posts a request")
    });

    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    let text = "I walked to the beach.";
    let deadline = Instant::now() + Duration::from_secs(5);
    let findings = DetectInput {
        memory_id: memory(text).id,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 1,
        },
    }
    .complete(Vec::new())
    .unwrap();
    let input = ComposeInput::new(
        text,
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
        &findings,
        &schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 1024,
            candidates: ComposeLimits {
                max_candidates: 4,
                max_roles: 4,
            },
        },
    )
    .unwrap();
    let pool = ClientPool::new(1, 1, 1, 1 << 20, Duration::from_secs(60))
        .with_extraction_settings(settings);
    let client = pool
        .completion_client_for(
            provider,
            &endpoint,
            model,
            "fake-key",
            CredentialScope::HOUSE,
            CompletionPurpose::Extraction,
        )
        .unwrap();
    let resolver = ComposeTestResolver(client);
    let composer = LlmComposer::new(&resolver, "test", max_tokens);
    assert!(matches!(
        composer.compose(input).await,
        Err(ComposeFailure::LimitExceeded)
    ));
    server.await.unwrap()
}

#[tokio::test]
async fn compose_anthropic_uses_the_model_cap_and_high_effort_and_receipts_exhaustion() {
    let body = compose_provider_request(
        Provider::Anthropic,
        "claude-sonnet-5-5",
        Default::default(),
        None,
        &[
            ("GET /v1/models/claude-sonnet-5-5", r#"{"max_tokens":8000}"#),
            ("POST /v1/messages", ANTHROPIC_COMPOSE_EXHAUSTED),
        ],
    )
    .await;
    assert_eq!(body["max_tokens"], 8000);
    assert_eq!(body["output_config"]["effort"], "high");
    assert_eq!(body["output_config"]["format"]["type"], "json_schema");
    assert_eq!(
        body["output_config"]["format"]["schema"]["additionalProperties"],
        false
    );
    assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
    let user = &body["messages"][0]["content"];
    let memory: Value = serde_json::from_str(user[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(memory["text"], "I walked to the beach.");
    assert_eq!(body["stream"], true);
    assert_eq!(user[0]["cache_control"]["type"], "ephemeral");
    assert!(user[1].get("cache_control").is_none());
}

const ANTHROPIC_COMPOSE_EXHAUSTED: &str = r#"{"model":"claude-sonnet-5-5","content":[],"stop_reason":"max_tokens","usage":{"input_tokens":50,"output_tokens":8000,"output_tokens_details":{"thinking_tokens":8000}}}"#;

#[tokio::test]
async fn compose_anthropic_sends_the_operator_ceiling_and_model_effort_without_a_lookup() {
    use brain_llm::providers::{anthropic::AnthropicEffort, pool::ExtractionProviderSettings};

    let body = compose_provider_request(
        Provider::Anthropic,
        "claude-sonnet-5-5",
        ExtractionProviderSettings::new(
            [("claude-sonnet-5-5".into(), AnthropicEffort::Medium)].into(),
            Default::default(),
        ),
        Some(9000),
        &[("POST /v1/messages", ANTHROPIC_COMPOSE_EXHAUSTED)],
    )
    .await;
    assert_eq!(body["max_tokens"], 9000);
    assert_eq!(body["output_config"]["effort"], "medium");
}

#[tokio::test]
async fn compose_openai_defers_to_the_model_limit_and_sends_configured_effort_and_ceiling() {
    use brain_llm::providers::{openai::OpenAiReasoningEffort, pool::ExtractionProviderSettings};

    let reply = r#"{"model":"gpt-6.2-sol","choices":[{"message":{"content":""},"finish_reason":"length"}],"usage":{"prompt_tokens":50,"completion_tokens":9000}}"#;
    let exchanges = &[("POST /v1/chat/completions", reply)];
    let default = compose_provider_request(
        Provider::OpenAi,
        "gpt-6.2-sol",
        Default::default(),
        None,
        exchanges,
    )
    .await;
    assert!(default.get("max_completion_tokens").is_none());
    assert_eq!(default["reasoning_effort"], "low");
    let overridden = compose_provider_request(
        Provider::OpenAi,
        "gpt-6.2-sol",
        ExtractionProviderSettings::new(
            Default::default(),
            [("gpt-6.2-sol".into(), OpenAiReasoningEffort::Medium)].into(),
        ),
        Some(9000),
        exchanges,
    )
    .await;
    assert_eq!(overridden["max_completion_tokens"], 9000);
    assert_eq!(overridden["reasoning_effort"], "medium");
}

#[test]
fn the_compose_task_offers_the_known_properties_of_the_memorys_referents_in_each_domain() {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    // Chat schedule, contract price and clinical reading.
    let cases = [
        (
            "Our team standup is at 9:30.",
            "team standup",
            "start time",
            "T10:00",
        ),
        (
            "Acme Corp cut the price.",
            "Acme Corp",
            "annual price",
            "$48,000 per year",
        ),
        (
            "Patient BP now 130/85.",
            "Patient",
            "blood pressure",
            "150/95",
        ),
    ];
    for (text, holder, property, value) in cases {
        let deadline = Instant::now() + Duration::from_secs(5);
        let findings = DetectInput {
            memory_id: memory(text).id,
            text,
            schema: &schema,
            deadline,
            limits: DetectLimits {
                max_group_windows: 1,
                max_findings: 1,
            },
        }
        .complete(Vec::new())
        .unwrap();
        let known =
            brain_core::nodes::KnownProperties::new([brain_core::nodes::KnownProperty::new(
                holder,
                property,
                Some(value),
            )
            .unwrap()]);
        let task = |known| {
            let input = ComposeInput::new(
                text,
                MemoryOrigin {
                    source: None,
                    ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
                    known,
                    relations: brain_core::nodes::KnownRelations::none(),
                    entities: brain_core::nodes::KnownEntities::none(),
                    preceding: brain_core::nodes::PrecedingTurns::none(),
                },
                &findings,
                &schema,
                deadline,
                ComposeStageLimits {
                    max_document_bytes: 1024,
                    candidates: ComposeLimits {
                        max_candidates: 4,
                        max_roles: 4,
                    },
                },
            )
            .unwrap();
            serde_json::from_str::<Value>(&super::compose_message(&input).unwrap()).unwrap()
        };
        assert_eq!(
            task(&known)["known_properties"],
            serde_json::json!([{"id": "p1", "holder": holder, "property": property, "value": value}]),
            "{text}"
        );
        assert!(
            task(brain_core::nodes::KnownProperties::none())
                .get("known_properties")
                .is_none(),
            "{text}: nothing offered when the space records nothing"
        );
    }
}

#[test]
fn an_entity_valued_cell_is_offered_by_its_recorded_name_and_kind_and_a_restated_cell_is_marked() {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    let text = "Priya has moved from Berlin to Amsterdam; she no longer lives in Berlin.";
    let deadline = Instant::now() + Duration::from_secs(5);
    let findings = DetectInput {
        memory_id: memory(text).id,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 1,
        },
    }
    .complete(Vec::new())
    .unwrap();
    let cell = |property: &str, value: &str, kind: &str| {
        brain_core::nodes::KnownProperty::new("Priya", property, None)
            .unwrap()
            .with_holder_name("Priya Raman")
            .with_entity_value(value, brain_core::nodes::EntityKind::new(kind))
    };
    let offered = brain_core::nodes::KnownProperties::new([
        cell("employer", "Halcyon Robotics", "organization"),
        cell("place of residence", "Berlin", "place"),
    ]);
    let task = |known| {
        let input = ComposeInput::new(
            text,
            MemoryOrigin {
                source: None,
                ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
                known,
                relations: brain_core::nodes::KnownRelations::none(),
                entities: brain_core::nodes::KnownEntities::none(),
                preceding: brain_core::nodes::PrecedingTurns::none(),
            },
            &findings,
            &schema,
            deadline,
            ComposeStageLimits {
                max_document_bytes: 1024,
                candidates: ComposeLimits {
                    max_candidates: 4,
                    max_roles: 4,
                },
            },
        )
        .unwrap();
        serde_json::from_str::<Value>(&super::compose_message(&input).unwrap()).unwrap()
    };
    let first = task(&offered);
    assert_eq!(
        first["known_properties"],
        serde_json::json!([
            {"id": "p1", "holder": "Priya", "property": "employer", "value": "Halcyon Robotics", "value_kind": "organization"},
            {"id": "p2", "holder": "Priya", "property": "place of residence", "value": "Berlin", "value_kind": "place"},
        ])
    );
    assert!(!first["instruction"].as_str().unwrap().contains("restated"));
    let restated = offered
        .clone()
        .restating(|cell| cell.property().name() == "place of residence");
    let second = task(&restated);
    assert_eq!(
        second["known_properties"][1]["restated"],
        serde_json::json!(true)
    );
    assert!(second["known_properties"][0].get("restated").is_none());
    assert!(second["instruction"]
        .as_str()
        .unwrap()
        .contains("A known property marked restated"));
}

#[test]
fn a_compose_audit_excerpt_is_bounded_at_a_character_boundary() {
    let short = "{\"assertions\": []}";
    assert_eq!(super::audit_excerpt(short), short);
    let long = "é".repeat(super::AUDIT_EXCERPT_BYTES);
    let cut = super::audit_excerpt(&long);
    assert!(cut.len() <= super::AUDIT_EXCERPT_BYTES);
    assert!(long.starts_with(cut) && !cut.is_empty());
}

#[test]
fn the_compose_task_offers_the_sessions_earlier_turns_oldest_first_and_none_without_them() {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    let text = "I've kept them for 3 years.";
    let deadline = Instant::now() + Duration::from_secs(5);
    let findings = DetectInput {
        memory_id: memory(text).id,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 1,
        },
    }
    .complete(Vec::new())
    .unwrap();
    let turns = brain_core::nodes::PrecedingTurns::new([
        brain_core::nodes::PrecedingTurn::new(Some("Velk"), "Here is a sketch of my ferrets!")
            .unwrap(),
        brain_core::nodes::PrecedingTurn::new(None, "They look so happy.").unwrap(),
    ]);
    let task = |preceding| {
        let input = ComposeInput::new(
            text,
            MemoryOrigin {
                source: None,
                ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
                known: brain_core::nodes::KnownProperties::none(),
                relations: brain_core::nodes::KnownRelations::none(),
                entities: brain_core::nodes::KnownEntities::none(),
                preceding,
            },
            &findings,
            &schema,
            deadline,
            ComposeStageLimits {
                max_document_bytes: 1024,
                candidates: ComposeLimits {
                    max_candidates: 4,
                    max_roles: 4,
                },
            },
        )
        .unwrap();
        let memory: Value = serde_json::from_str(&super::compose_memory(&input).unwrap()).unwrap();
        // The earlier turns are context: the memory's own text is unchanged.
        assert_eq!(memory["text"], text);
        serde_json::from_str::<Value>(&super::compose_message(&input).unwrap()).unwrap()
    };
    assert_eq!(
        task(&turns)["preceding_turns"],
        serde_json::json!([
            {"speaker": "Velk", "text": "Here is a sketch of my ferrets!"},
            {"speaker": null, "text": "They look so happy."}
        ])
    );
    assert!(task(brain_core::nodes::PrecedingTurns::none())
        .get("preceding_turns")
        .is_none());
}

#[test]
fn the_compose_schema_and_prompt_state_the_meaning_of_pro_forms_modality_and_kinds() {
    let schema = crate::framework::item::composition::response_schema();
    let labelled: Vec<_> = schema["$defs"]["role"]["anyOf"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|variant| variant["properties"].get("ref").is_some())
        .collect();
    assert_eq!(labelled.len(), 3, "every referent role shape carries ref");
    for variant in labelled {
        let labels: Vec<_> = variant["properties"]["ref"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(labels.contains(&"pro_form"), "{labels:?}");
        let meaning = variant["properties"]["ref"]["description"]
            .as_str()
            .unwrap();
        assert!(meaning.contains("pro_form:"), "{meaning}");
    }
    let assertion = &schema["$defs"]["assertion"]["properties"];
    let modality = assertion["modality"]["description"].as_str().unwrap();
    for value in assertion["modality"]["enum"].as_array().unwrap() {
        let value = value.as_str().unwrap();
        assert!(
            modality.contains(&format!("{value}:")),
            "{value} has no meaning"
        );
    }
    let kind = schema["$defs"]["role"]["anyOf"][0]["properties"]["kind"]["description"]
        .as_str()
        .unwrap();
    assert!(kind.contains("give it no name"), "{kind}");
    assert!(super::INSTRUCTION.contains("preceding_turns"));
    assert!(super::INSTRUCTION.contains("pro_form"));
}

#[test]
fn a_memorys_windows_compose_at_once_within_its_tenants_share_and_the_keys_waiter_room() {
    use brain_llm::providers::limiter::WAITERS_PER_SLOT;

    use super::LlmComposer;
    use crate::framework::assertion_stages::ComposePort;

    // The rule at every share a machine can resolve to: a one-call tenant,
    // shares inside the key's waiter room, and shares past it.
    let room = 1 + WAITERS_PER_SLOT;
    for (share, windows) in [
        (0, 1),
        (1, 1),
        (2, 2),
        (room - 1, room - 1),
        (room, room),
        (room + 1, room),
        (4 * room, room),
    ] {
        assert_eq!(
            super::window_parallelism_within(share).get(),
            windows,
            "a tenant holding {share} calls composes {windows} windows at once"
        );
    }

    // The composer applies the rule to its namespace's current share, which
    // the machine's core count sizes.
    let resolver = ComposeTestResolver(Arc::new(MockClient::new("gpt-4o-mini", vec![])));
    let namespace = "window-parallelism";
    let composer = LlmComposer::new(&resolver, namespace, None);
    let share = brain_llm::providers::pool::namespace_slots(namespace).capacity();
    assert_eq!(
        composer.window_parallelism(),
        super::window_parallelism_within(share)
    );
}

#[test]
fn the_compose_task_offers_the_known_relations_of_the_memorys_referents_in_each_domain() {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    // Chat allergy, clinical medication and ticket dependency.
    let cases = [
        (
            "I'm allergic to cockroaches as well.",
            "allergy trigger",
            "substance or animal that causes an allergic reaction",
        ),
        (
            "She is on lisinopril too.",
            "take",
            "use a medication regularly",
        ),
        (
            "The outage held up the release.",
            "block",
            "prevent from proceeding",
        ),
    ];
    for (text, base_form, definition) in cases {
        let deadline = Instant::now() + Duration::from_secs(5);
        let findings = DetectInput {
            memory_id: memory(text).id,
            text,
            schema: &schema,
            deadline,
            limits: DetectLimits {
                max_group_windows: 1,
                max_findings: 1,
            },
        }
        .complete(Vec::new())
        .unwrap();
        let relations =
            brain_core::nodes::KnownRelations::new([brain_core::nodes::KnownRelation::new(
                base_form, definition,
            )
            .unwrap()]);
        let task = |relations| {
            let input = ComposeInput::new(
                text,
                MemoryOrigin {
                    source: None,
                    ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
                    known: brain_core::nodes::KnownProperties::none(),
                    relations,
                    entities: brain_core::nodes::KnownEntities::none(),
                    preceding: brain_core::nodes::PrecedingTurns::none(),
                },
                &findings,
                &schema,
                deadline,
                ComposeStageLimits {
                    max_document_bytes: 1024,
                    candidates: ComposeLimits {
                        max_candidates: 4,
                        max_roles: 4,
                    },
                },
            )
            .unwrap();
            serde_json::from_str::<Value>(&super::compose_message(&input).unwrap()).unwrap()
        };
        let offered = task(&relations);
        assert_eq!(
            offered["known_relations"],
            serde_json::json!([{"id": "r1", "base_form": base_form, "definition": definition}]),
            "{text}"
        );
        assert!(
            offered["instruction"]
                .as_str()
                .unwrap()
                .contains("predicate.known"),
            "{text}: the composer is told how to cite one"
        );
        let unoffered = task(brain_core::nodes::KnownRelations::none());
        assert!(
            unoffered.get("known_relations").is_none(),
            "{text}: nothing offered when the space records nothing"
        );
        assert!(!unoffered["instruction"]
            .as_str()
            .unwrap()
            .contains("known_relations"));
    }
}

#[test]
fn the_compose_task_offers_the_known_entities_and_asks_again_for_unresolved_references_in_each_domain(
) {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    // Clinical nickname and ops abbreviation, each with a pro-form left
    // unresolved by an earlier composition.
    let cases = [
        (
            "Jo started physiotherapy. She feels stronger.",
            ("Joanna Reyes", "person", &["Jo"][..]),
            ("She feels stronger", "subject", "She"),
        ),
        (
            "The NOC failed over the cluster. It recovered.",
            ("Network Operations Center", "organization", &[][..]),
            ("It recovered", "subject", "It"),
        ),
    ];
    for (text, (name, kind, also_called), (quote, role, words)) in cases {
        let deadline = Instant::now() + Duration::from_secs(5);
        let findings = DetectInput {
            memory_id: memory(text).id,
            text,
            schema: &schema,
            deadline,
            limits: DetectLimits {
                max_group_windows: 1,
                max_findings: 1,
            },
        }
        .complete(Vec::new())
        .unwrap();
        let entities =
            brain_core::nodes::KnownEntities::new(vec![brain_core::nodes::KnownEntity::new(
                name,
                kind,
                also_called
                    .iter()
                    .map(|alias| Box::<str>::from(*alias))
                    .collect(),
            )]);
        let start = text.find(quote).unwrap();
        let unresolved = [
            crate::framework::assertion_stages::UnresolvedReference::new(
                brain_core::time::Span::new(start as u32, (start + quote.len()) as u32).unwrap(),
                role,
                words,
            ),
        ];
        let task =
            |entities: &brain_core::nodes::KnownEntities,
             unresolved: &[crate::framework::assertion_stages::UnresolvedReference]| {
                let input = ComposeInput::new(
                    text,
                    MemoryOrigin {
                        source: None,
                        ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
                        known: brain_core::nodes::KnownProperties::none(),
                        relations: brain_core::nodes::KnownRelations::none(),
                        entities,
                        preceding: brain_core::nodes::PrecedingTurns::none(),
                    },
                    &findings,
                    &schema,
                    deadline,
                    ComposeStageLimits {
                        max_document_bytes: 1024,
                        candidates: ComposeLimits {
                            max_candidates: 4,
                            max_roles: 4,
                        },
                    },
                )
                .unwrap()
                .with_unresolved_references(unresolved);
                serde_json::from_str::<Value>(&super::compose_message(&input).unwrap()).unwrap()
            };
        let offered = task(&entities, &unresolved);
        assert_eq!(
            offered["known_entities"],
            serde_json::json!([{"id": "e1", "name": name, "kind": kind, "also_called": also_called}]),
            "{text}"
        );
        let instruction = offered["instruction"].as_str().unwrap();
        assert!(instruction.contains("known_entities"), "{text}");
        assert!(instruction.contains("unresolved_references"), "{text}");
        let asked = &offered["unresolved_references"][0];
        assert_eq!(asked["quote"], quote, "{text}");
        assert_eq!(asked["role"], role, "{text}");
        assert_eq!(asked["words"], words, "{text}");
        let reason = asked["reason"].as_str().unwrap();
        assert!(
            reason.contains(&format!("\u{201c}{words}\u{201d}"))
                && reason.contains("preceding_turns"),
            "{text}: the reason names the role's words and where the name comes from: {reason}"
        );

        let unoffered = task(brain_core::nodes::KnownEntities::none(), &[]);
        assert!(unoffered.get("known_entities").is_none(), "{text}");
        assert!(unoffered.get("unresolved_references").is_none(), "{text}");
        let instruction = unoffered["instruction"].as_str().unwrap();
        assert!(!instruction.contains("known_entities"), "{text}");
        assert!(!instruction.contains("unresolved_references"), "{text}");
    }
}
