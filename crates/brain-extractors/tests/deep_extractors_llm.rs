//! Deep tests of the extractor tiers' projection into mentions, with scripted
//! providers and no network.
//!
//! What this file proves:
//! - `statement_kinds`: every tier writes `StatementMention.kind` on the wire
//!   convention (`brain_core::StatementKind` byte plus one) the apply pass
//!   decodes, and the LLM tier closes the open kind set onto the six built-ins.
//! - `llm_projection`: an item's confidence outside the threshold..=1 range,
//!   non-finite or mistyped never passes, and how blank entity surfaces leave
//!   the projection.
//! - `llm_cache`: an unreadable cached response does not pin a memory to a
//!   failure.
//! - `tier_unavailable`: a credential that cannot be determined fails only
//!   its own memory, as a transient failure, and never reaches a provider.
//! - `llm_validation`: per-item validation drops only the invalid items of a
//!   section and leaves the rest of the reply standing.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_core::{
    ExtractorId, Memory, MemoryId, MemoryKind, Salience, SessionId, SpaceId, StatementKind,
};
use brain_extractors::framework::extractor::{
    ExtractionContext, ExtractionFailureClass, ExtractionStatus, Extractor,
};
use brain_extractors::{
    ExtractedItem, ExtractionResult, ExtractorRegistry, LlmCacheContext, LlmExtractor,
    PatternExtractor, ResponseSchema, StatementMention,
};
use brain_llm::client::{model_id_hash, LlmFuture};
use brain_llm::{LlmClient, LlmError, LlmRequest, LlmResponse};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::{LlmCacheDb, LlmCacheKeying, RowScope};
use brain_protocol::schema::{ExtractorTarget, StatementKindAst};
use parking_lot::Mutex;
use serde_json::{json, Value};

const MODEL: &str = "claude-haiku-4-5";
const EXT_ID_RAW: u32 = 7777;

struct ScriptedClient {
    queue: Mutex<VecDeque<Result<LlmResponse, LlmError>>>,
    calls: Arc<AtomicUsize>,
}

impl ScriptedClient {
    fn new(replies: &[&str]) -> Arc<Self> {
        Arc::new(Self {
            queue: Mutex::new(replies.iter().map(|body| Ok(ok_response(body))).collect()),
            calls: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl LlmClient for ScriptedClient {
    fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let next = self.queue.lock().pop_front();
        Box::pin(async move {
            next.unwrap_or_else(|| {
                Err(LlmError::ProviderError {
                    status: 500,
                    message: "scripted client exhausted".into(),
                })
            })
        })
    }

    fn model(&self) -> &str {
        MODEL
    }

    fn model_id_hash(&self) -> u64 {
        model_id_hash(MODEL)
    }
}

fn ok_response(content: &str) -> LlmResponse {
    LlmResponse {
        truncated: false,
        content: content.into(),
        tokens_in: 10,
        tokens_out: 10,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        cost_micro_usd: 40,
        model_version: "scripted-mock".into(),
    }
}

fn memory_with_id(id: u64, text: &str) -> Memory {
    Memory {
        id: MemoryId::pack(0, id, 0),
        space: SpaceId::derive_from_string("acme", "deep-extractors"),
        session_id: SessionId(0),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some(text.into()),
        ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
        last_accessed_at_unix_ms: 0,
        source_context: None,
    }
}

fn memory(text: &str) -> Memory {
    memory_with_id(1, text)
}

fn ctx(registry: &ExtractorRegistry) -> ExtractionContext<'_> {
    ExtractionContext {
        memory_namespaces: None,
        declared_entity_types: None,
        candidate_predicates: None,
        declared_kinds: None,
        entity_type_labels: None,
        llm_cache: None,
        schema_version: 1,
        now_unix_nanos: 100,
        registry,
        prior_tier_items: None,
        extractor_context: None,
    }
}

fn entity_target() -> ExtractorTarget {
    ExtractorTarget::Entity {
        entity_type: "fixture:Person".into(),
    }
}

fn extractor(
    client: Arc<ScriptedClient>,
    target: ExtractorTarget,
    cache: Option<Arc<Mutex<LlmCacheDb>>>,
    threshold: f32,
) -> LlmExtractor {
    let client: Arc<dyn LlmClient> = client;
    LlmExtractor::build(
        ExtractorId::from(EXT_ID_RAW),
        "acme:deep_extractors".into(),
        target,
        Arc::new(brain_llm::FixedResolver::new(client)),
        MODEL.into(),
        cache,
        "Extract".into(),
        None,
        None,
        threshold,
        Duration::from_secs(60),
        None,
    )
}

fn run(extractor: &dyn Extractor, ctx: &ExtractionContext<'_>, mem: &Memory) -> ExtractionResult {
    futures_lite::future::block_on(extractor.run(ctx, mem))
}

/// Runs `reply` through a fresh extractor for `target` over `text`.
fn project(target: ExtractorTarget, reply: &Value, text: &str, threshold: f32) -> ExtractionResult {
    let client = ScriptedClient::new(&[&reply.to_string()]);
    let extractor = extractor(client, target, None, threshold);
    let registry = ExtractorRegistry::new();
    run(&extractor, &ctx(&registry), &memory(text))
}

fn statements(result: &ExtractionResult) -> Vec<&StatementMention> {
    result
        .items
        .iter()
        .filter_map(|item| match item {
            ExtractedItem::StatementMention(mention) => Some(mention),
            _ => None,
        })
        .collect()
}

/// `(text, start, end, confidence)` of each projected entity mention.
fn entities(result: &ExtractionResult) -> Vec<(String, usize, usize, f32)> {
    result
        .items
        .iter()
        .filter_map(|item| match item {
            ExtractedItem::EntityMention(m) => Some((m.text.clone(), m.start, m.end, m.confidence)),
            _ => None,
        })
        .collect()
}

/// The wire byte the apply pass decodes back to `kind`.
fn wire(kind: StatementKind) -> u8 {
    kind.as_u8() + 1
}

const KINDS: [(StatementKindAst, StatementKind); 7] = [
    (StatementKindAst::Fact, StatementKind::Fact),
    (StatementKindAst::Preference, StatementKind::Preference),
    (StatementKindAst::Event, StatementKind::Event),
    (StatementKindAst::Attribute, StatementKind::Attribute),
    (StatementKindAst::Relation, StatementKind::Relation),
    (StatementKindAst::Directive, StatementKind::Directive),
    (StatementKindAst::Any, StatementKind::Fact),
];

mod statement_kinds {
    use super::*;

    fn statement(kind: Option<&str>, object: &str) -> Value {
        let mut row = json!({
            "subject": "Ana", "predicate": "likes", "object": object, "confidence": 0.9,
        });
        if let Some(kind) = kind {
            row["kind"] = json!(kind);
        }
        row
    }

    #[test]
    fn a_pattern_statement_carries_the_wire_kind_byte_for_every_kind() {
        let registry = ExtractorRegistry::new();
        for (ast, kind) in KINDS {
            let extractor = PatternExtractor::try_new(
                ExtractorId::from(7),
                "test:kinds".into(),
                ExtractorTarget::Statement { kind: ast },
                &[r"\bAlice\b".into()],
                0.7,
            )
            .unwrap();
            let result = run(&extractor, &ctx(&registry), &memory("Alice spoke"));
            let mentions = statements(&result);
            assert_eq!(mentions.len(), 1, "{ast:?}");
            assert_eq!(
                mentions[0].kind,
                wire(kind),
                "{ast:?} decodes back to {kind:?}"
            );
        }
    }

    #[test]
    fn an_llm_statement_target_carries_the_wire_kind_byte_for_every_kind() {
        let reply = json!([statement(None, "tea")]);
        for (ast, kind) in KINDS {
            let result = project(
                ExtractorTarget::Statement { kind: ast },
                &reply,
                "Ana likes tea",
                0.5,
            );
            let mentions = statements(&result);
            assert_eq!(mentions.len(), 1, "{ast:?}: {result:?}");
            assert_eq!(mentions[0].kind, wire(kind), "{ast:?}");
        }
    }

    #[test]
    fn an_llm_kind_name_maps_onto_the_six_built_ins_and_anything_else_is_a_fact() {
        let cases = [
            (Some(" Preference "), "tea", StatementKind::Preference),
            (Some("EVENT"), "coffee", StatementKind::Event),
            (Some("attribute"), "milk", StatementKind::Attribute),
            (Some("Relation"), "juice", StatementKind::Relation),
            (Some("directive"), "water", StatementKind::Directive),
            (Some("fact"), "soda", StatementKind::Fact),
            // A schema-declared or unknown kind is not resolved at this tier.
            (Some("habit"), "cake", StatementKind::Fact),
            // Only ASCII is case-folded: a dotted capital I is not "i".
            (Some("DİRECTIVE"), "bread", StatementKind::Fact),
            (Some(""), "rice", StatementKind::Fact),
            (None, "soup", StatementKind::Fact),
        ];
        let reply = json!({
            "statements": cases
                .iter()
                .map(|(kind, object, _)| statement(*kind, object))
                .collect::<Vec<_>>(),
        });
        let result = project(entity_target(), &reply, "Ana likes many things", 0.5);
        let by_object: HashMap<_, _> = statements(&result)
            .into_iter()
            .map(|m| (m.object_text.clone().unwrap(), m.kind))
            .collect();
        assert_eq!(by_object.len(), cases.len(), "{result:?}");
        for (name, object, kind) in cases {
            assert_eq!(by_object[object], wire(kind), "kind name {name:?}");
        }
    }

    #[test]
    fn an_entity_or_statement_target_keeps_the_kind_the_model_emitted() {
        let reply = json!([statement(Some("preference"), "tea")]);
        let result = project(
            ExtractorTarget::EntityOrStatement,
            &reply,
            "Ana likes tea",
            0.5,
        );
        let mentions = statements(&result);
        assert_eq!(mentions.len(), 1, "{result:?}");
        assert_eq!(mentions[0].kind, wire(StatementKind::Preference));
    }
}

mod llm_projection {
    use super::*;

    const TEXT: &str = "Alice Bob Carol Dan Eve Finn Gus Hal Ivy";

    fn reply() -> Value {
        json!([
            {"name": "Alice", "confidence": 1.5},
            {"name": "Bob", "confidence": -0.2},
            // 1e39 is past f32::MAX, so it reads as infinity.
            {"name": "Carol", "confidence": 1e39},
            {"name": "Dan", "confidence": "0.9"},
            {"name": "Eve", "confidence": null},
            {"name": "Finn"},
            {"name": "Gus", "confidence": 0.9},
            {"name": "Hal", "confidence": 1.0},
            {"name": "Ivy", "confidence": 0.7},
        ])
    }

    #[test]
    fn a_confidence_outside_threshold_to_one_never_passes_the_threshold() {
        let result = project(entity_target(), &reply(), TEXT, 0.7);
        let names: Vec<_> = entities(&result).into_iter().map(|e| e.0).collect();
        assert_eq!(names, ["Gus", "Hal", "Ivy"], "{result:?}");
    }

    #[test]
    fn a_mistyped_or_missing_confidence_is_the_low_default_and_out_of_range_values_stay_refused() {
        let result = project(entity_target(), &reply(), TEXT, 0.0);
        let projected: HashMap<_, _> = entities(&result)
            .into_iter()
            .map(|(name, _, _, confidence)| (name, confidence))
            .collect();
        for refused in ["Alice", "Bob", "Carol"] {
            assert!(!projected.contains_key(refused), "{refused}: {projected:?}");
        }
        for defaulted in ["Dan", "Eve", "Finn"] {
            assert_eq!(projected.get(defaulted), Some(&0.5), "{defaulted}");
        }
        assert_eq!(projected.get("Gus"), Some(&0.9));
    }

    #[test]
    fn a_blank_entity_surface_leaves_the_projection_as_an_empty_mention_for_the_apply_pass() {
        // The resolver refuses an empty surface; the projection hands it on.
        let reply = json!(["", "   ", {"name": ""}, {"text": "Alice"}, "Alice"]);
        let result = project(entity_target(), &reply, "Alice waved", 0.0);
        let mut projected = entities(&result);
        projected.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            projected,
            [
                (String::new(), 0, 0, 0.5),
                (String::new(), 0, 0, 0.5),
                ("Alice".into(), 0, 5, 0.5),
                ("Alice".into(), 0, 5, 0.5),
            ],
            "a surface absent from the memory (three spaces) is refused: {result:?}"
        );
    }
}

mod llm_cache {
    use super::*;
    use brain_metadata::{llm_cache_put, LlmCacheRequest};

    fn open_cache(dir: &std::path::Path) -> Arc<Mutex<LlmCacheDb>> {
        Arc::new(Mutex::new(
            LlmCacheDb::open(dir.join("llm_cache.redb")).unwrap(),
        ))
    }

    fn cache_scope(mem: &Memory) -> &'static LlmCacheContext<'static> {
        let keying = LlmCacheKeying::of_row_parts(
            RowScope::from_bytes(0, mem.space.into()),
            mem.id,
            Some(FIXTURE_SUBJECT),
        )
        .unwrap();
        let keying: &'static HashMap<MemoryId, LlmCacheKeying> =
            Box::leak(Box::new(HashMap::from([(mem.id, keying)])));
        let keys: &'static brain_metadata::EveryScopeEntityKeys = Box::leak(Box::new(
            brain_metadata::EveryScopeEntityKeys::new(Arc::new(fixture_entity_keys())),
        ));
        Box::leak(Box::new(LlmCacheContext { keying, keys }))
    }

    /// Stores `blob` under the exact entry `extractor` reads for `mem`.
    fn plant(
        cache: &Arc<Mutex<LlmCacheDb>>,
        extractor: &LlmExtractor,
        ctx: &ExtractionContext<'_>,
        scope: &LlmCacheContext<'_>,
        mem: &Memory,
        blob: &[u8],
    ) {
        let content = extractor.cache_input_hash(ctx, mem);
        let request = LlmCacheRequest {
            extractor_id: EXT_ID_RAW,
            model_id: model_id_hash(MODEL),
            content: &content,
        };
        let mut db = cache.lock();
        let wtxn = db.write_txn().unwrap();
        let keying = &scope.keying[&mem.id];
        let keys = brain_metadata::EntityKeySource::space_keys(scope.keys, keying.scope()).unwrap();
        llm_cache_put(
            &wtxn,
            Some(&*keys),
            keying,
            &request,
            blob,
            1,
            1,
            Duration::from_secs(3600),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn a_well_formed_planted_entry_is_served_without_a_provider_call() {
        let dir = tempfile::tempdir().unwrap();
        let cache = open_cache(dir.path());
        let client = ScriptedClient::new(&[]);
        let extractor = extractor(client.clone(), entity_target(), Some(cache.clone()), 0.0);
        let registry = ExtractorRegistry::new();
        let mem = memory("Alice met Bob");
        let scope = cache_scope(&mem);
        let ctx = ExtractionContext {
            llm_cache: Some(scope),
            ..ctx(&registry)
        };
        plant(&cache, &extractor, &ctx, scope, &mem, br#"["Bob"]"#);
        let result = run(&extractor, &ctx, &mem);
        assert_eq!(result.status, ExtractionStatus::Success);
        assert_eq!(entities(&result)[0].0, "Bob");
        assert_eq!(client.calls(), 0);
    }

    #[test]
    fn an_unreadable_cached_response_falls_through_to_the_provider() {
        for blob in [&[0xff, 0xfe, 0x00][..], br#"["Ali"#] {
            let dir = tempfile::tempdir().unwrap();
            let cache = open_cache(dir.path());
            let client = ScriptedClient::new(&[r#"["Alice"]"#]);
            let extractor = extractor(client.clone(), entity_target(), Some(cache.clone()), 0.0);
            let registry = ExtractorRegistry::new();
            let mem = memory("Alice met Bob");
            let scope = cache_scope(&mem);
            let ctx = ExtractionContext {
                llm_cache: Some(scope),
                ..ctx(&registry)
            };
            plant(&cache, &extractor, &ctx, scope, &mem, blob);
            let result = run(&extractor, &ctx, &mem);
            assert_eq!(result.status, ExtractionStatus::Success, "{result:?}");
            assert_eq!(entities(&result)[0].0, "Alice");
            assert_eq!(client.calls(), 1);
        }
    }
}

mod tier_unavailable {
    use super::*;
    use brain_llm::{
        CredentialFuture, CredentialOutcome, CredentialScope, LlmCredentialResolver,
        ResolvedCredential,
    };

    /// Serves `ready` for namespace "acme" and cannot determine a credential
    /// for any other.
    struct HalfUnavailable {
        ready: Arc<dyn LlmClient>,
    }

    impl LlmCredentialResolver for HalfUnavailable {
        fn client_for<'a>(
            &'a self,
            namespace: &'a str,
            _preferred_model: Option<&'a str>,
        ) -> CredentialFuture<'a> {
            let outcome = if namespace == "acme" {
                CredentialOutcome::Ready(ResolvedCredential {
                    client: Arc::clone(&self.ready),
                    scope: CredentialScope::from_identifier(namespace),
                })
            } else {
                CredentialOutcome::Unavailable
            };
            Box::pin(async move { outcome })
        }

        fn can_serve(&self, _namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
            None
        }
    }

    #[test]
    fn an_undeterminable_credential_fails_only_its_memory_as_transient() {
        let client = ScriptedClient::new(&[r#"["Alice"]"#]);
        let ready: Arc<dyn LlmClient> = client.clone();
        let extractor = LlmExtractor::build(
            ExtractorId::from(EXT_ID_RAW),
            "brain:system_default".into(),
            entity_target(),
            Arc::new(HalfUnavailable { ready }),
            MODEL.into(),
            None,
            "Extract".into(),
            None,
            None,
            0.0,
            Duration::from_secs(60),
            None,
        );
        let down = memory_with_id(1, "Alice in the down tenant");
        let up = memory_with_id(2, "Alice in acme");
        let namespaces = HashMap::from([
            (down.id, "down-tenant".to_string()),
            (up.id, "acme".to_string()),
        ]);
        let registry = ExtractorRegistry::new();
        let ctx = ExtractionContext {
            memory_namespaces: Some(&namespaces),
            ..ctx(&registry)
        };

        let failed = run(&extractor, &ctx, &down);
        assert_eq!(failed.status, ExtractionStatus::Failure, "{failed:?}");
        assert_eq!(failed.failure_class, ExtractionFailureClass::Transient);
        assert!(failed.items.is_empty());
        assert_eq!(
            client.calls(),
            0,
            "no provider is reached without a credential"
        );

        let served = run(&extractor, &ctx, &up);
        assert_eq!(served.status, ExtractionStatus::Success, "{served:?}");
        assert_eq!(entities(&served)[0].0, "Alice");
        assert_eq!(client.calls(), 1);
    }
}

mod llm_validation {
    use super::*;

    fn schema() -> ResponseSchema {
        ResponseSchema::compile(json!({
            "type": "object",
            "required": ["statements"],
            "properties": {
                "statements": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["subject", "predicate", "object", "confidence", "roles"],
                        "properties": {
                            "subject": {"type": "string"},
                            "predicate": {"type": "string"},
                            "object": {"type": "string"},
                            "confidence": {"type": "number"},
                            "roles": {"type": "array"},
                        },
                    },
                },
                "questions": {"type": "array", "items": {"type": "object"}},
            },
        }))
        .unwrap()
    }

    fn valid() -> Value {
        json!({"subject": "Ana", "predicate": "likes", "object": "tea", "confidence": 0.9, "roles": []})
    }

    #[test]
    fn an_invalid_item_is_dropped_while_its_valid_siblings_and_unknown_sections_stand() {
        let mut mistyped = valid();
        mistyped["confidence"] = json!("high");
        let mut extra = valid();
        extra["mood"] = json!("happy");
        let mut missing = valid();
        missing.as_object_mut().unwrap().remove("roles");
        let reply = json!({
            "statements": [valid(), mistyped, extra, missing],
            "questions": [],
            "mystery": {"anything": 1},
        });
        let validated = schema().validate(&reply.to_string()).unwrap();
        assert_eq!(validated["statements"], json!([valid()]));
        assert_eq!(validated["mystery"], json!({"anything": 1}));
        assert_eq!(validated["questions"], json!([]));
    }

    #[test]
    fn a_section_of_the_wrong_type_fails_the_whole_reply() {
        let reply = json!({"statements": {"0": valid()}, "questions": []});
        assert!(schema().validate(&reply.to_string()).is_err());
        let missing = json!({"questions": []});
        assert!(schema().validate(&missing.to_string()).is_err());
    }

    #[test]
    fn a_reply_whose_every_item_is_invalid_validates_to_an_empty_section() {
        let reply = json!({"statements": [{"subject": 1}, "text", null], "questions": []});
        let validated = schema().validate(&reply.to_string()).unwrap();
        assert_eq!(validated["statements"], json!([]));
    }
}
