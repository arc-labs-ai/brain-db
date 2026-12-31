//! Live LLM provider integration. Runs the LLM extractor tier
//! against the real Anthropic Messages API.
//!
//! ## Invocation
//!
//! ```text
//! BRAIN_LIVE_LLM_API_KEY=sk-ant-... \
//!     cargo test -p brain-extractors --features live-llm \
//!         --test llm_live -- --nocapture
//! ```
//!
//! The tests are gated twice over:
//!   - At compile time by `--features live-llm` (this file is opted
//!     out of `cargo test` by `required-features` in `Cargo.toml`).
//!   - At runtime by `BRAIN_LIVE_LLM_API_KEY` (the single shared
//!     credential): when the env var is absent the body prints a
//!     `skip:` notice and returns. CI without the secret therefore
//!     turns into a no-op pass.
//!
//! Two scenarios live here:
//!
//! - `live_anthropic_extracts_entities_and_relation` — single end-to-
//!   end pipeline call: a known sentence ("Priya Patel works at Acme
//!   Corp") is fed to the LLM extractor. The assertions confirm
//!   `EntityMention("Priya Patel")`, `EntityMention("Acme Corp")` and
//!   a `works-at` statement (subject=Priya, object=Acme).
//!
//! - `live_anthropic_cache_short_circuits_second_call` — runs the
//!   pipeline twice against the same input. Inspects the sealed
//!   `LLM_RESPONSES_SEALED_TABLE` directly to confirm the row was
//!   written on the first call and that the second call returned the
//!   same projection without re-contacting the API (no new row,
//!   identical `created_at_unix_nanos`).
//!
//! These tests intentionally avoid scripting any mock client — the
//! whole point is to exercise transport, auth, prompt construction,
//! schema validation, and projection against a real provider.

#![cfg(feature = "live-llm")]

use std::sync::Arc;
use std::time::Duration;

use brain_core::{ExtractorId, Memory, MemoryId, MemoryKind, Salience, SessionId, SpaceId};
use brain_extractors::LlmCacheContext;
use brain_extractors::{
    ExtractedItem, ExtractionContext, ExtractionStatus, Extractor, ExtractorRegistry, LlmExtractor,
};
use brain_llm::client::LlmClient;
use brain_llm::Provider;
use brain_llm::{CredentialScope, FixedResolver};
use brain_metadata::llm_cache::scoped::LLM_RESPONSES_SEALED_TABLE;
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::{LlmCacheDb, LlmCacheKeying, RowScope};
use brain_protocol::schema::ExtractorTarget;
use parking_lot::Mutex;
use redb::ReadableTable;
use std::collections::HashMap;

const MODEL: &str = "claude-haiku-4-5";
const EXT_ID_RAW: u32 = 99_001;
const INPUT_TEXT: &str = "Priya Patel works at Acme Corp";

// JSON-schema we constrain the model to. EntityOrStatement projection
// (see `LlmExtractor::project_one`) inspects `predicate` to discriminate
// entities from statements, so each array item is either:
//   { "name": "<entity surface>",        "confidence": 0.0..1.0 }
// or
//   { "subject": "...", "predicate": "brain:works-at",
//     "object": "...",  "confidence": 0.0..1.0 }
fn response_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "name":       { "type": "string" },
                "subject":    { "type": "string" },
                "predicate":  { "type": "string" },
                "object":     { "type": "string" },
                "confidence": { "type": "number" }
            },
            "additionalProperties": true
        }
    })
}

const PROMPT: &str = "\
You are extracting structured knowledge for the Brain substrate. \
Given the input text, return a JSON array. For every distinct named \
entity, emit an object with a `name` field (the verbatim surface form). \
For every relationship between two named entities, emit an object with \
`subject`, `predicate`, `object` (use the predicate qname \
`brain:works-at` when the subject is employed by the object). Always \
include a `confidence` between 0 and 1. Return ONLY the JSON array, no \
prose.";

fn memory(text: &str) -> Memory {
    Memory {
        id: MemoryId::pack(0, 1, 0),
        space: SpaceId::new(),
        session_id: SessionId(0),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some(text.into()),
        ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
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
        now_unix_nanos: 1,
        registry: reg,
        prior_tier_items: None,
        extractor_context: None,
    }
}

/// What a memory needs to reach the sealed cache, as the extractor worker
/// supplies it: the keying its row implies and a key source holding its
/// subject's data key. Leaked so the context outlives the test body.
fn cache_scope(mem: &Memory) -> &'static LlmCacheContext<'static> {
    let keying = LlmCacheKeying::of_row_parts(
        RowScope::from_bytes(0, mem.space.into()),
        mem.id,
        Some(FIXTURE_SUBJECT),
    )
    .expect("a memory naming a subject keys a cache entry");
    let keying: &'static HashMap<MemoryId, LlmCacheKeying> =
        Box::leak(Box::new(HashMap::from([(mem.id, keying)])));
    let keys: &'static brain_metadata::EveryScopeEntityKeys = Box::leak(Box::new(
        brain_metadata::EveryScopeEntityKeys::new(Arc::new(fixture_entity_keys())),
    ));
    Box::leak(Box::new(LlmCacheContext { keying, keys }))
}

fn ctx_cached<'a>(
    reg: &'a ExtractorRegistry,
    llm: &'a LlmCacheContext<'a>,
) -> ExtractionContext<'a> {
    ExtractionContext {
        llm_cache: Some(llm),
        ..ctx(reg)
    }
}

/// `created_at` of the one sealed row in the cache.
fn only_sealed_row_created_at(cache: &Arc<Mutex<LlmCacheDb>>) -> u64 {
    let db = cache.lock();
    let rtxn = db.read_txn().expect("read txn");
    let table = rtxn
        .open_table(LLM_RESPONSES_SEALED_TABLE)
        .expect("open cache table");
    let rows: Vec<_> = table
        .iter()
        .expect("scan")
        .map(|entry| entry.expect("row").1.value().created_at_unix_nanos)
        .collect();
    assert_eq!(rows.len(), 1, "exactly one cached row");
    rows[0]
}

fn build_extractor(
    client: Arc<dyn LlmClient>,
    cache: Option<Arc<Mutex<LlmCacheDb>>>,
) -> LlmExtractor {
    let schema = response_schema();
    let compiled = LlmExtractor::compile_schema(Some(&schema)).expect("response schema compiles");
    LlmExtractor::build(
        ExtractorId::from(EXT_ID_RAW),
        "brain:live_anthropic_test".into(),
        ExtractorTarget::EntityOrStatement,
        // BYOK made the extractor resolve a credential per namespace instead
        // of holding one client. `FixedResolver` is the single-client adapter
        // for exactly this case: it serves the hand-built live client to every
        // namespace under `CredentialScope::HOUSE`, which is the scope the
        // cache-key assertion below expects.
        Arc::new(FixedResolver::new(client)),
        MODEL.to_string(),
        cache,
        PROMPT.into(),
        None,
        compiled,
        // Accept anything the model emits; the prompt + schema do
        // the gating. The live model occasionally returns 0.95-ish
        // confidences and we don't want noise about thresholds.
        0.0,
        Duration::from_secs(7 * 24 * 60 * 60),
        // Default ceiling (DEFAULT_LLM_MAX_TOKENS). The live model needs room
        // for a full JSON object; too low truncates the response and the
        // extractor reports a permanent failure rather than a parse error.
        None,
    )
}

/// Skip helper. Returns `Some(api_key)` when the env var is set, else
/// prints a skip notice and returns `None`. Tests must early-return
/// on `None` — there's no graceful "ignore" status in libtest 1.x.
fn api_key_or_skip(label: &str) -> Option<String> {
    match std::env::var("BRAIN_LIVE_LLM_API_KEY") {
        Ok(k) if !k.is_empty() => Some(k),
        _ => {
            println!("skip[{label}]: BRAIN_LIVE_LLM_API_KEY not set");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Test 1 — single end-to-end extraction.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_anthropic_extracts_entities_and_relation() {
    let Some(key) = api_key_or_skip("entities_and_relation") else {
        return;
    };
    let client = brain_llm::providers::pool::client_for(
        Provider::Anthropic,
        "https://api.anthropic.com/v1",
        MODEL,
        &key,
        CredentialScope::from_identifier("live-llm"),
    )
    .expect("non-empty key");
    let ext = build_extractor(client, None);
    let reg = ExtractorRegistry::new();
    let mem = memory(INPUT_TEXT);

    let result = ext.run(&ctx(&reg), &mem).await;
    assert_eq!(
        result.status,
        ExtractionStatus::Success,
        "extractor returned non-success: status={:?} reason={}",
        result.status,
        result.status_reason
    );

    // Group projected items by kind for inspection.
    let mut entities: Vec<String> = Vec::new();
    let mut statements: Vec<(String, String, String)> = Vec::new();
    for item in &result.items {
        match item {
            ExtractedItem::EntityMention(em) => entities.push(em.text.clone()),
            ExtractedItem::StatementMention(sm) => statements.push((
                sm.subject_text.clone().unwrap_or_default(),
                sm.predicate_qname.clone(),
                sm.object_text.clone().unwrap_or_default(),
            )),
            ExtractedItem::RoleClaim(claim) => statements.push((
                claim.0.subject_text.clone().unwrap_or_default(),
                claim.0.predicate_qname.clone(),
                claim.0.object_text.clone().unwrap_or_default(),
            )),
            ExtractedItem::AnsweredQuestion { .. } | ExtractedItem::HypotheticalQuestion { .. } => {
            }
            ExtractedItem::RelationMention(rm) => statements.push((
                rm.subject_text.clone(),
                rm.relation_type_qname.clone(),
                rm.object_text.clone(),
            )),
        }
    }

    println!("entities  = {entities:?}");
    println!("statements = {statements:?}");

    assert!(
        entities.iter().any(|e| e.contains("Priya")),
        "expected an entity mention containing `Priya`, got {entities:?}",
    );
    assert!(
        entities.iter().any(|e| e.contains("Acme")),
        "expected an entity mention containing `Acme`, got {entities:?}",
    );
    assert!(
        statements.iter().any(|(s, p, o)| {
            s.contains("Priya") && o.contains("Acme") && p.to_ascii_lowercase().contains("works")
        }),
        "expected a works-at statement Priya -> Acme, got {statements:?}",
    );
}

// ---------------------------------------------------------------------------
// Test 2 — cache short-circuit.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_anthropic_cache_short_circuits_second_call() {
    let Some(key) = api_key_or_skip("cache_short_circuits") else {
        return;
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = Arc::new(Mutex::new(
        LlmCacheDb::open(tmp.path().join("llm_cache.redb")).expect("open llm cache"),
    ));

    let client = brain_llm::providers::pool::client_for(
        Provider::Anthropic,
        "https://api.anthropic.com/v1",
        MODEL,
        &key,
        CredentialScope::from_identifier("live-llm"),
    )
    .expect("non-empty key");
    let ext = build_extractor(client, Some(cache.clone()));
    let reg = ExtractorRegistry::new();
    let mem = memory(INPUT_TEXT);
    let scope = cache_scope(&mem);

    // ---- Call 1 — populates the cache. -----------------------------
    let r1 = ext.run(&ctx_cached(&reg, scope), &mem).await;
    assert_eq!(
        r1.status,
        ExtractionStatus::Success,
        "first call failed: {} ({:?})",
        r1.status_reason,
        r1.status
    );

    // The cache row must now be present. Capture its `created_at` so we can
    // verify it doesn't move on the second call.
    let first_created_at = only_sealed_row_created_at(&cache);
    assert_ne!(
        first_created_at, 0,
        "cache row must carry a non-zero created_at"
    );

    // ---- Call 2 — must short-circuit on the cache. -----------------
    let r2 = ext.run(&ctx_cached(&reg, scope), &mem).await;
    assert_eq!(r2.status, ExtractionStatus::Success);
    assert_eq!(
        r2.items, r1.items,
        "cached projection should be byte-identical to the first call",
    );

    // Same row, same created_at — cache_put isn't re-invoked when the
    // first read hits.
    let second_created_at = only_sealed_row_created_at(&cache);
    assert_eq!(
        first_created_at, second_created_at,
        "second call must not re-write the cache row",
    );
}
