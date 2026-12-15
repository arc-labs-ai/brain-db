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
    render_prompt, truncate_chars, LlmExtractor, LlmExtractorInner, LLM_INPUT_TOKEN_BUDGET,
};
use crate::framework::assertion_stages::{
    ComposeInput, ComposeStageLimits, DetectInput, DetectLimits,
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
fn compose_message_includes_citable_finding_surfaces() {
    use brain_core::nodes::assertion_derivation::{
        AssertionPredicateDef, AssertionRole, AssertionRoleBinding, DetectedMatch, DetectionLabel,
        DetectionLabelGroup, DetectionLabelId, LabelGroupKind, RoleMultiplicity, RoleValueKind,
        ScalarKind,
    };
    use brain_core::nodes::{AssertionKind, StructuralSlot};
    use brain_core::time::Span;

    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([DetectionLabelGroup {
            key: "time".into(),
            kind: LabelGroupKind::TimeExpression,
            labels: Box::new([DetectionLabel {
                id: DetectionLabelId(0),
                key: "date".into(),
                prompt: "temporal reference".into(),
                entity_type: None,
            }]),
        }]),
        Box::new([AssertionPredicateDef {
            id: brain_core::PredicateId::from(7_u32),
            key: "fixture:dispatched".into(),
            description: Some("An item was dispatched.".into()),
            aliases: Box::new(["sent out".into()]),
            roles: Box::new([
                AssertionRole {
                    name: "item".into(),
                    multiplicity: RoleMultiplicity::Required,
                    value_kinds: Box::new([RoleValueKind::Entity(brain_core::EntityTypeId::from(
                        2_u32,
                    ))]),
                    binding: Some(AssertionRoleBinding {
                        slot: StructuralSlot::Object,
                        quantity_of: None,
                    }),
                },
                AssertionRole {
                    name: "destination".into(),
                    multiplicity: RoleMultiplicity::Optional,
                    value_kinds: Box::new([RoleValueKind::Scalar(ScalarKind::Text)]),
                    binding: Some(AssertionRoleBinding {
                        slot: StructuralSlot::Destination,
                        quantity_of: None,
                    }),
                },
            ]),
            kinds: Box::new([AssertionKind::Event]),
            relation: None,
        }]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    let render = |text: &str, span: Span| {
        let deadline = Instant::now() + Duration::from_secs(60);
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
        .complete(vec![DetectedMatch {
            label: DetectionLabelId(0),
            span,
            score: 0.875,
        }])
        .unwrap();
        let input = ComposeInput::new(
            text,
            None,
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
        super::compose_message(&input)
    };
    let prompt: Value =
        serde_json::from_str(&render("Élan moved yesterday.", Span::new(12, 21).unwrap()).unwrap())
            .unwrap();
    assert_eq!(
        prompt["findings"],
        serde_json::json!([{
            "span_id": 0, "label": 0, "start": 12, "end": 21, "score": 0.875,
            "text": "yesterday"
        }])
    );
    assert_eq!(
        prompt["predicates"],
        serde_json::json!([{
            "id": 7, "key": "fixture:dispatched", "definition": "An item was dispatched.",
            "aliases": ["sent out"], "kinds": ["event"], "relation": null,
            "roles": [
                {"ordinal": 0, "name": "item", "slot": "object", "quantity_of": null,
                    "required": true, "value_kinds": [{"entity_type": 2}]},
                {"ordinal": 1, "name": "destination", "slot": "destination", "quantity_of": null,
                    "required": false, "value_kinds": [{"scalar": "Text"}]}
            ]
        }])
    );
    let oversized = "x".repeat((LLM_INPUT_TOKEN_BUDGET * 4 + 1) as usize);
    let span = Span::new(0, oversized.len().try_into().unwrap()).unwrap();
    assert_eq!(
        render(&oversized, span),
        Err(brain_core::nodes::assertion_derivation::ComposeFailure::LimitExceeded)
    );
}

#[test]
fn compose_lean_rebuilds_every_slot_and_optional_part_and_receipts_bad_references() {
    use brain_core::nodes::assertion_derivation::{
        AssertionPredicateDef, AssertionRole, CandidateOutcome, CandidateRef, CandidateRole,
        ComposeReason, DetectedMatch, DetectionLabel, DetectionLabelGroup, DetectionLabelId,
        LabelGroupKind, RoleMultiplicity, RoleValueKind, ScalarKind,
    };
    use brain_core::nodes::{AssertionKind, PredicateResolution, Question, StructuralSlot};
    use brain_core::time::Span;
    use serde_json::json;

    use crate::framework::item::composition;
    use crate::llm::ResponseSchema;

    let text = "Élan expédie 5 boîtes par coursier. Arrivée vendredi. Info dépôt.";
    let span = |surface: &str| {
        let start = text.find(surface).unwrap() as u32;
        Span::new(start, start + surface.len() as u32).unwrap()
    };
    let entity_type = brain_core::EntityTypeId::from(2_u32);
    let predicate_id = brain_core::PredicateId::from(7_u32);
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([DetectionLabelGroup {
            key: "entity".into(),
            kind: LabelGroupKind::Entity,
            labels: Box::new([DetectionLabel {
                id: DetectionLabelId(0),
                key: "fixture:dispatch_topic".into(),
                prompt: "Identifiable logistics participant or facility".into(),
                entity_type: Some(entity_type),
            }]),
        }]),
        Box::new([AssertionPredicateDef {
            id: predicate_id,
            key: "fixture:dispatch".into(),
            description: Some("Send items to another place".into()),
            aliases: Box::new(["expédier".into()]),
            roles: Box::new([AssertionRole {
                name: "carrier".into(),
                multiplicity: RoleMultiplicity::Optional,
                value_kinds: Box::new([RoleValueKind::Scalar(ScalarKind::Text)]),
                binding: None,
            }]),
            kinds: Box::new([AssertionKind::Event]),
            relation: None,
        }]),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    let findings = DetectInput {
        memory_id: memory(text).id,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 2,
        },
    }
    .complete(
        ["Élan", "dépôt"]
            .map(|surface| DetectedMatch {
                label: DetectionLabelId(0),
                span: span(surface),
                score: 0.9,
            })
            .into(),
    )
    .unwrap();
    let limits = ComposeStageLimits {
        max_document_bytes: 8192,
        candidates: ComposeLimits {
            max_candidates: 3,
            max_roles: 16,
        },
    };
    let input = || ComposeInput::new(text, None, &findings, &schema, deadline, limits).unwrap();
    let contract = composition::response_schema(limits.candidates);
    assert_openai_strict_compatible(&contract);
    let response_schema = ResponseSchema::compile(contract).unwrap();
    let document = json!({
        "predicates": [
            {"key": 1, "base_form": "expédier", "definition": "envoyer des objets", "declared_id": 7},
            {"key": 2, "base_form": "arriver", "definition": "atteindre une destination"}
        ],
        "assertions": [
            {
                "fact": {"spans": [span("Élan expédie 5 boîtes par coursier.")]}, "kind": "event",
                "predicate_key": 1,
                "slots": [
                    {"slot": "subject", "value": {"entity": {"span": span("Élan"), "proposed_type": null}}},
                    {"slot": "object", "value": {"literal": span("boîtes")}},
                    {"slot": "recipient", "value": {"entity": "audience"}},
                    {"slot": "participant", "value": {"entity": "creator"}},
                    {"slot": "origin", "value": {"literal": {"text": "warehouse", "citation": "inferred"}}},
                    {"slot": "destination", "value": {"literal": span("dépôt")}},
                    {"slot": "content", "question": {"which": "time"}, "value": {"assertion": {
                        "id": 2, "citation": span("Arrivée vendredi.")
                    }}},
                    {"slot": "qualifiers", "label": "carrier", "value": {"literal": span("coursier")}},
                    {"slot": "location", "value": {"literal": span("dépôt")}},
                    {"slot": "reason", "purpose": true, "value": {"assertion": {"id": 2, "citation": "inferred"}}},
                    {"slot": "manner", "value": {"literal": span("par coursier")}},
                    {"slot": "condition", "value": {"literal": {"text": "if approved", "citation": "inferred"}}},
                    {"slot": "quantity", "value": {"quantity": {
                        "magnitude": {"span": span("5")},
                        "unit": {"surface": span("boîtes"), "code": null}, "property": "nombre de boîtes",
                        "of": {"role": "object"}, "approximate": true, "subset_of": {"assertion": 2, "ordinal": 0},
                        "inferred": false, "derived": true, "value_span": null, "of_span": span("boîtes"),
                        "citation": span("5 boîtes")
                    }}}
                ],
                "polarity": "positive", "modality": "actual", "recurrence": "single",
                "parts": [
                    {"predicate_span": span("expédie")},
                    {"attribution": {"agent": {"literal": span("coursier")}, "basis": "observed", "span": span("coursier")}},
                    {"attribution": {"agent": "creator", "basis": "reported", "span": null}},
                    {"link": {"kind": "supports", "target": 2}}
                ]
            },
            {
                "fact": {"spans": [span("Arrivée"), span("vendredi.")]}, "kind": "event",
                "predicate_key": 2,
                "slots": [{"slot": "time", "value": {"time": {
                    "span": span("vendredi"), "value": null, "precision": "day",
                    "zone": "floating", "approximate": false,
                    "parts": [{"anchor": {"target": "created_at", "relation": "after", "offset": {"exact": "P1D"}}}]
                }}}],
                "polarity": "positive", "modality": "scheduled", "recurrence": "single",
                "parts": [{"predicate_span": span("Arrivée")}, "nested"]
            },
            {
                "fact": {"spans": [span("Info dépôt.")]}, "kind": "state", "predicate_key": null,
                "slots": [
                    {"slot": "about", "value": {"entity": {"span_id": 1, "proposed_type": null}}},
                    {"slot": "content", "question": null, "value": {"literal": span("Info dépôt.")}}
                ],
                "polarity": "positive", "modality": "actual", "recurrence": "single", "parts": []
            }
        ]
    });
    assert_eq!(
        response_schema.validate(&document.to_string()).unwrap(),
        document
    );
    let output = composition::decode(input(), &document.to_string()).unwrap();
    let parts = |index: usize| match &output.value().as_slice()[index].outcome {
        CandidateOutcome::Decoded(candidate) => candidate.parts(),
        CandidateOutcome::Rejected(reason) => panic!("proposal {index} refused: {reason}"),
    };
    let declared = parts(0);
    assert_eq!(declared.id, 1);
    assert_eq!(
        declared.text.as_ref(),
        "Élan expédie 5 boîtes par coursier."
    );
    let predicate = &declared.predicate.as_ref().unwrap().sense;
    assert_eq!(
        predicate.resolution(),
        PredicateResolution::Declared(predicate_id)
    );
    assert_eq!(predicate.text(), Some("expédie"));
    assert_eq!(declared.schema_generation, schema.schema_generation_id());
    assert_eq!(
        declared
            .roles
            .iter()
            .map(CandidateRole::slot)
            .collect::<Vec<_>>(),
        [
            StructuralSlot::Subject,
            StructuralSlot::Object,
            StructuralSlot::Recipient,
            StructuralSlot::Participant,
            StructuralSlot::Origin,
            StructuralSlot::Destination,
            StructuralSlot::Content,
            StructuralSlot::Qualifiers,
        ]
    );
    assert_eq!(
        declared
            .circumstances
            .iter()
            .map(CandidateRole::slot)
            .collect::<Vec<_>>(),
        [
            StructuralSlot::Location,
            StructuralSlot::Reason,
            StructuralSlot::Manner,
            StructuralSlot::Condition,
            StructuralSlot::Quantity,
        ]
    );
    assert!(
        matches!(&declared.roles[7], CandidateRole::Qualifier { label, .. } if label.as_ref() == "carrier")
    );
    assert!(matches!(
        &declared.roles[6],
        CandidateRole::Content {
            question: Some(Question::Which(StructuralSlot::Time)),
            ..
        }
    ));
    assert_eq!(declared.links[0].target, CandidateRef::Local(2));
    assert_eq!(declared.attribution.len(), 2);
    assert_eq!(parts(1).text.as_ref(), "Arrivée vendredi.");
    assert_eq!(
        parts(1).predicate.as_ref().unwrap().sense.resolution(),
        PredicateResolution::Open
    );
    assert!(parts(1).nested);
    assert!(parts(2).predicate.is_none());

    for (invalid_span, reason) in [
        (
            json!({"start": 1, "end": 4}),
            ComposeReason::MalformedCitation,
        ),
        (
            json!({"start": 4, "end": 1}),
            ComposeReason::MalformedCitation,
        ),
        (
            json!({"start": 4, "end": 400}),
            ComposeReason::MalformedCitation,
        ),
    ] {
        let mut invalid = document.clone();
        invalid["assertions"][0]["fact"]["spans"][0] = invalid_span;
        invalid["assertions"][1]["predicate_key"] = json!(404);
        let output = composition::decode(input(), &invalid.to_string()).unwrap();
        let rows = output.value().as_slice();
        assert!(matches!(rows[0].outcome, CandidateOutcome::Rejected(actual) if actual == reason));
        assert!(matches!(
            rows[1].outcome,
            CandidateOutcome::Rejected(ComposeReason::InvalidReference)
        ));
        assert!(
            matches!(&rows[2].outcome, CandidateOutcome::Decoded(candidate) if candidate.id() == 3)
        );
    }

    let mut reused = document.clone();
    reused["assertions"][1]["predicate_key"] = json!(1);
    let output = composition::decode(input(), &reused.to_string()).unwrap();
    assert!(output.value().as_slice()[..2].iter().all(|row| matches!(
        &row.outcome,
        CandidateOutcome::Decoded(candidate)
            if candidate.parts().predicate.as_ref().unwrap().sense.base_form() == "expédier"
    )));
    reused["predicates"][1] = reused["predicates"][0].clone();
    reused["predicates"][1]["key"] = json!(2);
    let output = composition::decode(input(), &reused.to_string()).unwrap();
    assert!(output.value().as_slice()[..2].iter().all(|row| matches!(
        row.outcome,
        CandidateOutcome::Rejected(ComposeReason::DuplicateIdentity)
    )));

    let mut excess = document.clone();
    excess["assertions"]
        .as_array_mut()
        .unwrap()
        .push(document["assertions"][0].clone());
    assert!(response_schema.validate(&excess.to_string()).is_err());
}

#[test]
fn compose_schema_and_instruction_stay_within_the_lean_budget() {
    let schema = super::composition::response_schema(ComposeLimits {
        max_candidates: 12,
        max_roles: 32,
    });
    assert_openai_strict_compatible(&schema);
    let compact = schema.to_string();
    assert!(!compact.contains("\"oneOf\""));
    assert!(!compact.contains("\"allOf\""));
    let schema_bytes = compact.len();
    let instruction_bytes = super::INSTRUCTION.len();
    eprintln!("lean schema: {schema_bytes} bytes, instruction: {instruction_bytes} bytes");
    assert!(schema_bytes < 15_840);
    assert!(instruction_bytes < 3_200);
}

#[test]
fn compose_input_preserves_created_at_and_omission() {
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

    for (memory, expected) in [
        (dated, Some(&created_at)),
        (recorded_only, None),
        (memory("x"), None),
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
            memory.source_context.as_ref(),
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
// The shipped `brain:llm_predicate` extractor's declared response
// schema requires a statement object before projection.
// ------------------------------------------------------------------

/// Pull the real `schema:` JSON off the system-schema's `llm_predicate`
/// extractor definition, exactly as `materialize_llm_extractor` does —
/// so this test exercises the actual shipped declaration, not a
/// hand-rolled stand-in that could drift from it.
fn system_llm_predicate_schema() -> Value {
    let schema = brain_protocol::schema::parse_schema(brain_metadata::SYSTEM_SCHEMA_SOURCE)
        .expect("system schema source parses");
    for item in &schema.items {
        if let brain_protocol::schema::SchemaItem::Extractor(ext) = item {
            if ext.name == "llm_predicate" {
                for f in &ext.fields {
                    if let brain_protocol::schema::ExtractorField::Schema(v) = f {
                        return v.clone();
                    }
                }
                panic!("llm_predicate extractor has no `schema:` field declared");
            }
        }
    }
    panic!("llm_predicate extractor not found in system schema");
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

#[test]
fn system_schema_llm_predicate_schema_is_openai_strict_mode_compatible() {
    // `OpenAIClient` sends the declared schema straight through as
    // `response_format = {"type": "json_schema", "json_schema": {"strict":
    // true, "schema": ...}}` (see `providers/openai.rs`). A schema that
    // isn't strict-mode-shaped fails the OpenAI request itself, which is
    // a distinct, earlier failure mode than a schema-validation miss on
    // our side — catch it here so it can't ship silently again.
    let schema = system_llm_predicate_schema();
    assert_openai_strict_compatible(&schema);
}

#[test]
fn system_schema_llm_predicate_declares_a_response_schema() {
    // The core regression this whole test module guards: the shipped
    // default extractor must declare a schema at all, or
    // `compile_schema(None)` disables validation entirely and the
    // retry/drop safety net never engages.
    let schema = system_llm_predicate_schema();
    assert!(
        LlmExtractor::compile_schema(Some(&schema))
            .unwrap()
            .is_some(),
        "declared schema must compile",
    );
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
        "records": [], "statements": [statement], "relations": [], "questions": []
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

#[test]
fn system_schema_missing_object_fails_without_retry() {
    let schema = system_llm_predicate_schema();
    let (valid, calls) = run_predicate_fixture(
        schema.clone(),
        vec![Ok(ok_response(&predicate_response(true), 100))],
    );
    assert_eq!(calls, 1);
    assert_eq!(valid.status, ExtractionStatus::Success);
    assert!(valid
        .items
        .iter()
        .any(|item| matches!(item, ExtractedItem::RoleClaim(_))));

    let (invalid_candidate, calls) = run_predicate_fixture(
        schema.clone(),
        vec![Ok(ok_response(&predicate_response(false), 100))],
    );
    assert_eq!(calls, 1);
    assert_eq!(invalid_candidate.status, ExtractionStatus::Success);
    assert!(matches!(
        invalid_candidate.items.as_slice(),
        [ExtractedItem::EntityMention(mention)] if mention.text == "Priya"
    ));
    assert_eq!(invalid_candidate.cost_micro_usd, 200);

    let mut invalid_envelope: Value =
        serde_json::from_str(&predicate_response(true)).expect("fixture payload");
    invalid_envelope["version"] = serde_json::json!(2);
    let (invalid, calls) = run_predicate_fixture(
        schema,
        vec![Ok(ok_response(&invalid_envelope.to_string(), 100))],
    );
    assert_eq!(calls, 1);
    assert_eq!(invalid.status, ExtractionStatus::Failure);
    assert!(invalid.items.is_empty());
    assert!(
        invalid.status_reason.contains("/properties/version/enum"),
        "{}",
        invalid.status_reason
    );
    assert_eq!(invalid.cost_micro_usd, 200);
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
fn compose_provider_outcomes_take_precedence_over_invalid_output() {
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
        ComposeFailure::Provider
    );
    assert_eq!(
        compose_provider_failure(LlmError::Refused {
            category: None,
            billed: Box::new(billed.clone()),
        }),
        ComposeFailure::Provider
    );
    assert_eq!(
        compose_provider_failure(LlmError::SchemaTooLarge {
            schema: "assertions".into()
        }),
        ComposeFailure::Provider
    );
    billed.truncated = false;
    assert_eq!(
        compose_provider_failure(LlmError::EmptyContent {
            reason: "empty completion".into(),
            billed: billed.clone(),
        }),
        ComposeFailure::InvalidOutput
    );
    assert_eq!(
        compose_provider_failure(LlmError::ValidationFailed {
            path: "/assertions".into(),
            reason: "schema violation",
            billed: Box::new(billed),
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
            let response = format!("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}", reply.len());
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
        None,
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
    assert!(user[0]["text"]
        .as_str()
        .unwrap()
        .ends_with("I walked to the beach."));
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
    assert_eq!(default["reasoning_effort"], "high");
    let overridden = compose_provider_request(
        Provider::OpenAi,
        "gpt-6.2-sol",
        ExtractionProviderSettings::new(
            Default::default(),
            [("gpt-6.2-sol".into(), OpenAiReasoningEffort::Low)].into(),
        ),
        Some(9000),
        exchanges,
    )
    .await;
    assert_eq!(overridden["max_completion_tokens"], 9000);
    assert_eq!(overridden["reasoning_effort"], "low");
}
