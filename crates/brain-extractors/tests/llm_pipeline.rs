//! End-to-end LLM extractor pipeline integration.
//!
//! Exercises a fully-wired [`LlmExtractor`] backed by a scripted
//! mock client and a real on-disk [`LlmCacheDb`]. Covers the
//! cross-call behaviours the in-module unit tests can only show one
//! call at a time:
//!
//! - Cache populate → cache replay → re-arm after invalidation.
//! - Retry-once sequencing (no third call after second failure).
//! - Confidence-threshold filtering on projection.
//! - Cache rows survive `LlmExtractor` re-construction.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts, Zone};
use brain_core::time::{TimePoint, TimePrecision, ZoneOffset};
use brain_core::{ExtractorId, Memory, MemoryId, MemoryKind, Salience, SessionId, SpaceId};
use brain_extractors::LlmCacheContext;
use brain_extractors::{
    framework::extractor::{ExtractionContext, ExtractionStatus, Extractor},
    ExtractedItem, ExtractionResult, ExtractorRegistry, LlmExtractor,
};
use brain_llm::client::{model_id_hash, LlmFuture};
use brain_llm::{LlmClient, LlmError, LlmMessage, LlmRequest, LlmResponse, LlmRole};
use brain_metadata::llm_cache::scoped::LLM_RESPONSES_SEALED_TABLE;
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::LlmCacheDb;
use brain_metadata::{LlmCacheKeying, RowScope};
use brain_protocol::schema::ExtractorTarget;
use parking_lot::Mutex;
use redb::ReadableTable;
use serde_json::Value;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Scripted mock client.
// ---------------------------------------------------------------------------

struct ScriptedClient {
    model: String,
    queue: Mutex<VecDeque<Result<LlmResponse, LlmError>>>,
    calls: Arc<AtomicUsize>,
}

impl ScriptedClient {
    fn new(model: &str, responses: Vec<Result<LlmResponse, LlmError>>) -> Self {
        Self {
            model: model.into(),
            queue: Mutex::new(responses.into()),
            calls: Arc::new(AtomicUsize::new(0)),
        }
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
        &self.model
    }

    fn model_id_hash(&self) -> u64 {
        model_id_hash(&self.model)
    }
}

fn ok_response(content: &str, tokens: u64) -> LlmResponse {
    LlmResponse {
        truncated: false,
        content: content.into(),
        tokens_in: tokens / 2,
        tokens_out: tokens / 2,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        cost_micro_usd: tokens * 2,
        model_version: "scripted-mock".into(),
    }
}

// ---------------------------------------------------------------------------
// Fixtures.
// ---------------------------------------------------------------------------

const EXT_ID_RAW: u32 = 7777;

fn target() -> ExtractorTarget {
    ExtractorTarget::Entity {
        entity_type: "fixture:Person".into(),
    }
}

// A fixed tenant so that identical text maps to one cache key across
// calls (the cache key now folds in `space`). Tests that exercise
// cross-tenant isolation pass their own distinct spaces via
// `memory_in`.
fn fixed_space() -> SpaceId {
    SpaceId::derive_from_string("acme", "pipeline-tests")
}

fn memory(text: &str) -> Memory {
    memory_in(text, fixed_space(), None)
}

fn memory_in(text: &str, space: SpaceId, created_at: Option<TimePoint>) -> Memory {
    Memory {
        id: MemoryId::pack(0, 1, 0),
        space,
        session_id: SessionId(0),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some(text.into()),
        ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
        last_accessed_at_unix_ms: 0,
        source_context: created_at.map(|time| {
            SourceContext::new(
                SourceContextParts {
                    created_at: Some(
                        CreatedAt::new(
                            time,
                            TimePrecision::Nanos,
                            Some(Zone::Offset(ZoneOffset::UTC)),
                        )
                        .unwrap(),
                    ),
                    creator: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                text,
            )
            .expect("fixture source context")
        }),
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

/// What a memory needs to reach the sealed cache: the keying its row implies
/// and a key source holding its subject's data key.
///
/// Leaked so a test can hold the context for its whole run; a test process is
/// short-lived and the allocation is a few hundred bytes.
fn cache_scope(mem: &Memory) -> &'static LlmCacheContext<'static> {
    cache_scope_with(mem, fixture_entity_keys())
}

/// [`cache_scope`] over a given key source, so a test can hand the extractor
/// the keys an erasure leaves behind.
fn cache_scope_with(
    mem: &Memory,
    keys: brain_metadata::tables::entity_mention::InMemoryEntityKeys,
) -> &'static LlmCacheContext<'static> {
    let keying = LlmCacheKeying::of_row_parts(
        RowScope::from_bytes(0, mem.space.into()),
        mem.id,
        Some(FIXTURE_SUBJECT),
    )
    .expect("a memory naming a subject keys a cache entry");
    let keying: &'static HashMap<MemoryId, LlmCacheKeying> =
        Box::leak(Box::new(HashMap::from([(mem.id, keying)])));
    let keys: &'static brain_metadata::EveryScopeEntityKeys = Box::leak(Box::new(
        brain_metadata::EveryScopeEntityKeys::new(Arc::new(keys)),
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

/// Every sealed row in the cache, as `(key, row)`.
fn sealed_rows(cache: &Arc<Mutex<LlmCacheDb>>) -> Vec<brain_metadata::SealedLlmResponse> {
    let db = cache.lock();
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(LLM_RESPONSES_SEALED_TABLE).unwrap();
    t.iter()
        .unwrap()
        .map(|entry| entry.unwrap().1.value())
        .collect()
}

fn build_extractor(
    client: Arc<dyn LlmClient>,
    cache: Option<Arc<Mutex<LlmCacheDb>>>,
    schema: Option<Value>,
    threshold: f32,
) -> LlmExtractor {
    let schema_compiled = LlmExtractor::compile_schema(schema.as_ref()).unwrap();
    LlmExtractor::build(
        ExtractorId::from(EXT_ID_RAW),
        "acme:llm_pipeline_test".into(),
        target(),
        Arc::new(brain_llm::FixedResolver::new(client)),
        "claude-haiku-4-5".into(),
        cache,
        "Extract people".into(),
        None,
        schema_compiled,
        threshold,
        Duration::from_secs(60),
        None,
    )
}

fn block_on<F: std::future::Future<Output = ExtractionResult>>(f: F) -> ExtractionResult {
    futures_lite::future::block_on(f)
}

fn open_cache_in(dir: &std::path::Path) -> Arc<Mutex<LlmCacheDb>> {
    Arc::new(Mutex::new(
        LlmCacheDb::open(dir.join("llm_cache.redb")).unwrap(),
    ))
}

// ---------------------------------------------------------------------------
// Scenarios.
// ---------------------------------------------------------------------------

#[test]
fn cache_populates_then_replays() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());

    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response("[\"Alice\"]", 50))],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor(client.clone(), Some(cache.clone()), None, 0.0);
    let reg = ExtractorRegistry::new();
    let mem = memory("Alice met Bob");
    let scope = cache_scope(&mem);

    // Call 1 — real LLM call, writes through to cache.
    let r1 = block_on(ext.run(&ctx_cached(&reg, scope), &mem));
    assert_eq!(r1.status, ExtractionStatus::Success);
    assert_eq!(r1.items.len(), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Calls 2 + 3 — same memory hash, cache short-circuits.
    let r2 = block_on(ext.run(&ctx_cached(&reg, scope), &mem));
    let r3 = block_on(ext.run(&ctx_cached(&reg, scope), &mem));
    assert_eq!(r2.status, ExtractionStatus::Success);
    assert_eq!(r3.status, ExtractionStatus::Success);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "cache hits should not invoke the client"
    );

    // Projected items are identical on every replay.
    assert_eq!(r2.items, r1.items);
    assert_eq!(r3.items, r1.items);
}

#[test]
fn cache_row_invalidation_re_arms_call() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());

    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![
            Ok(ok_response("[\"Alice\"]", 50)),
            Ok(ok_response("[\"Bob\"]", 50)),
        ],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor(client, Some(cache.clone()), None, 0.0);
    let reg = ExtractorRegistry::new();
    let mem = memory("Alice met Bob");
    let scope = cache_scope(&mem);

    let _ = block_on(ext.run(&ctx_cached(&reg, scope), &mem));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Evict the entry the way a FORGET of this memory would: by row id.
    {
        let mut db = cache.lock();
        let wtxn = db.write_txn().unwrap();
        let removed =
            brain_metadata::llm_cache_drop_row(&wtxn, 0, mem.space.into(), FIXTURE_SUBJECT, mem.id)
                .unwrap();
        assert_eq!(removed, 1, "exactly the entry the run wrote");
        wtxn.commit().unwrap();
    }

    // Next run misses → second scripted response is consumed.
    let r2 = block_on(ext.run(&ctx_cached(&reg, scope), &mem));
    assert_eq!(r2.status, ExtractionStatus::Success);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    match &r2.items[0] {
        ExtractedItem::EntityMention(m) => assert_eq!(m.text, "Bob"),
        other => panic!("expected entity, got {other:?}"),
    }
}

#[test]
fn schema_validation_retry_completes_in_two_calls() {
    let schema = serde_json::json!({
        "type": "array",
        "items": {
            "type": "object",
            "required": ["name"],
            "properties": {"name": {"type": "string"}},
        },
    });
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![
            Ok(ok_response("[\"bare string\"]", 50)),
            Ok(ok_response("[{\"name\":\"Alice\"}]", 50)),
        ],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor(client, None, Some(schema), 0.0);
    let reg = ExtractorRegistry::new();

    let r = block_on(ext.run(&ctx(&reg), &memory("Alice")));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(r.items.len(), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 2, "retried exactly once");
}

#[test]
fn retry_cached_token_count_sums_both_calls() {
    // WK6: when a schema-retry occurs, the cached row's `token_count`
    // must reflect tokens from *both* the first call and the retry, not
    // just the first — the value feeds per-extractor cost reporting.
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());

    let schema = serde_json::json!({
        "type": "array",
        "items": {
            "type": "object",
            "required": ["name"],
            "properties": {"name": {"type": "string"}},
        },
    });
    // First response fails schema validation (bare string), second passes.
    // ok_response splits `tokens` evenly across in/out.
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![
            Ok(ok_response("[\"bare string\"]", 50)),
            Ok(ok_response("[{\"name\":\"Alice\"}]", 80)),
        ],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor(client, Some(cache.clone()), Some(schema), 0.0);
    let reg = ExtractorRegistry::new();
    let mem = memory("Alice");
    let scope = cache_scope(&mem);

    let r = block_on(ext.run(&ctx_cached(&reg, scope), &mem));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(calls.load(Ordering::SeqCst), 2, "retried exactly once");

    // Inspect the cached row's token_count: 50 (first) + 80 (retry) = 130.
    let rows = sealed_rows(&cache);
    assert_eq!(rows.len(), 1, "one entry for the one memory");
    assert_eq!(
        rows[0].token_count, 130,
        "cached token_count must include both the first call and the retry"
    );
}

#[test]
fn schema_validation_failure_twice_costs_two_calls() {
    let schema = serde_json::json!({
        "type": "array",
        "items": {"type": "object", "required": ["name"]},
    });
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![
            Ok(ok_response("[\"oops\"]", 50)),
            Ok(ok_response("[\"oops again\"]", 50)),
            // A third response is present but should never be drained.
            Ok(ok_response("[{\"name\":\"unused\"}]", 50)),
        ],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor(client, None, Some(schema), 0.0);
    let reg = ExtractorRegistry::new();

    let r = block_on(ext.run(&ctx(&reg), &memory("nothing")));
    assert_eq!(r.status, ExtractionStatus::Failure);
    assert!(r.status_reason.contains("schema validation failed twice"));
    assert_eq!(calls.load(Ordering::SeqCst), 2, "no third call");
}

#[test]
fn projection_strips_below_threshold_items() {
    let body = "[{\"name\":\"Alice\",\"confidence\":0.95}, \
               {\"name\":\"NoiseToken\",\"confidence\":0.05}]";
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response(body, 50))],
    ));
    let ext = build_extractor(client, None, None, 0.5);
    let reg = ExtractorRegistry::new();
    let r = block_on(ext.run(&ctx(&reg), &memory("Alice met NoiseToken")));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(r.items.len(), 1);
    match &r.items[0] {
        ExtractedItem::EntityMention(m) => assert_eq!(m.text, "Alice"),
        other => panic!("expected entity, got {other:?}"),
    }
}

#[test]
fn response_blob_in_cache_persists_across_extractor_rebuilds() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());

    let mem = memory("Alice");
    let scope = cache_scope(&mem);

    // Round 1: extractor A populates the cache.
    let client_a = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response("[\"Alice\"]", 50))],
    ));
    let calls_a = client_a.calls.clone();
    {
        let ext_a = build_extractor(client_a.clone(), Some(cache.clone()), None, 0.0);
        let reg = ExtractorRegistry::new();
        let _ = block_on(ext_a.run(&ctx_cached(&reg, scope), &mem));
    }
    assert_eq!(calls_a.load(Ordering::SeqCst), 1);

    // Round 2: extractor B (same id and model) — must
    // hit the cache row written by A.
    let client_b = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![], // would error if called.
    ));
    let calls_b = client_b.calls.clone();
    let ext_b = build_extractor(client_b, Some(cache.clone()), None, 0.0);
    let reg = ExtractorRegistry::new();
    let r = block_on(ext_b.run(&ctx_cached(&reg, scope), &mem));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(r.items.len(), 1);
    assert_eq!(
        calls_b.load(Ordering::SeqCst),
        0,
        "extractor B should reuse A's cache row"
    );
}

/// The point of the sealed cache: a provider response quotes the memory it was
/// derived from, and nothing in the cache file may carry that text in the
/// clear. Read with no key and no redb, as anyone holding the file could.
#[test]
fn a_cached_response_is_not_plaintext_in_the_cache_file() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());
    let needle = "Zephyrcrest";
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![Ok(ok_response(&format!("[{{\"name\":\"{needle}\"}}]"), 50))],
    ));
    let ext = build_extractor(client, Some(cache.clone()), None, 0.0);
    let reg = ExtractorRegistry::new();
    let mem = memory(&format!("{needle} lives in Lisbon"));
    let scope = cache_scope(&mem);

    let r = block_on(ext.run(&ctx_cached(&reg, scope), &mem));
    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(sealed_rows(&cache).len(), 1, "the response was cached");

    let raw = std::fs::read(dir.path().join("llm_cache.redb")).unwrap();
    assert!(
        !raw.windows(needle.len()).any(|w| w == needle.as_bytes()),
        "the cached provider response must not be readable from the file",
    );
}

/// Erasing the subject destroys the key that addresses the entry as well as
/// the key that opens it. The next run cannot find it, so it asks the model.
#[test]
fn an_erased_subjects_cached_entry_is_not_served() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![
            Ok(ok_response("[\"Alice\"]", 50)),
            Ok(ok_response("[\"Bob\"]", 50)),
        ],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor(client, Some(cache.clone()), None, 0.0);
    let reg = ExtractorRegistry::new();
    let mem = memory("Alice met Bob");

    let live = cache_scope(&mem);
    let _ = block_on(ext.run(&ctx_cached(&reg, live), &mem));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let mut erased_keys = fixture_entity_keys();
    assert!(erased_keys.destroy_subject(FIXTURE_SUBJECT));
    let erased = cache_scope_with(&mem, erased_keys);
    let r = block_on(ext.run(&ctx_cached(&reg, erased), &mem));

    assert_eq!(r.status, ExtractionStatus::Success);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "with the subject's key gone the entry has no address, so the model is asked again",
    );
}

/// A memory whose row names no subject is not cached: an entry no subject's
/// erasure could reach is one the engine declines to create.
#[test]
fn a_memory_with_no_cache_keying_is_never_cached() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![
            Ok(ok_response("[\"Alice\"]", 50)),
            Ok(ok_response("[\"Alice\"]", 50)),
        ],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor(client, Some(cache.clone()), None, 0.0);
    let reg = ExtractorRegistry::new();
    let mem = memory("Alice met Bob");

    let keying: HashMap<MemoryId, LlmCacheKeying> = HashMap::new();
    let keys = brain_metadata::EveryScopeEntityKeys::new(Arc::new(fixture_entity_keys()));
    let scope = LlmCacheContext {
        keying: &keying,
        keys: &keys,
    };
    let _ = block_on(ext.run(&ctx_cached(&reg, &scope), &mem));
    let _ = block_on(ext.run(&ctx_cached(&reg, &scope), &mem));

    assert_eq!(calls.load(Ordering::SeqCst), 2, "asked twice, never cached");
    assert!(sealed_rows(&cache).is_empty(), "nothing was written");
}

// ---------------------------------------------------------------------------
// Cache-key correctness: the key must fold in everything that changes
// the model's output, plus the owning tenant. A wrong-context or
// cross-tenant HIT must be impossible.
// ---------------------------------------------------------------------------

fn ctx_full<'a>(
    reg: &'a ExtractorRegistry,
    schema_version: u32,
    declared_entity_types: Option<&'a str>,
) -> ExtractionContext<'a> {
    ExtractionContext {
        declared_entity_types,
        schema_version,
        now_unix_nanos: 100,
        ..ctx(reg)
    }
}

fn build_extractor_prompt(
    client: Arc<dyn LlmClient>,
    cache: Option<Arc<Mutex<LlmCacheDb>>>,
    prompt: &str,
) -> LlmExtractor {
    LlmExtractor::build(
        ExtractorId::from(EXT_ID_RAW),
        "acme:llm_pipeline_test".into(),
        target(),
        Arc::new(brain_llm::FixedResolver::new(client)),
        "claude-haiku-4-5".into(),
        cache,
        prompt.into(),
        None,
        None,
        0.0,
        Duration::from_secs(60),
        None,
    )
}

const ANCHOR_2020: TimePoint = TimePoint::Instant(1_600_000_000_000_000_000);
const ANCHOR_2023: TimePoint = TimePoint::Instant(1_700_000_000_000_000_000);

#[test]
fn cache_key_is_stable_for_identical_context() {
    let client = Arc::new(ScriptedClient::new("claude-haiku-4-5", vec![]));
    let ext = build_extractor(client, None, None, 0.0);
    let reg = ExtractorRegistry::new();
    let mem = memory("Alice met Bob");
    let k1 = ext.cache_input_hash(&ctx(&reg), &mem);
    let k2 = ext.cache_input_hash(&ctx(&reg), &mem);
    assert_eq!(k1, k2, "identical text + context + tenant must share a key");
}

#[test]
fn cache_key_folds_anchor_date() {
    // Identical utterances with different source creation dates have distinct cache keys.
    let client = Arc::new(ScriptedClient::new("claude-haiku-4-5", vec![]));
    let ext = build_extractor_prompt(client, None, "Extract. Anchor: {ANCHOR_DATE}\n{TEXT}");
    let reg = ExtractorRegistry::new();
    let space = fixed_space();
    let m2020 = memory_in("Let's meet next Friday", space, Some(ANCHOR_2020));
    let m2023 = memory_in("Let's meet next Friday", space, Some(ANCHOR_2023));
    assert_ne!(
        ext.cache_input_hash(&ctx(&reg), &m2020),
        ext.cache_input_hash(&ctx(&reg), &m2023),
        "different anchor dates must not share a cache entry",
    );
}

#[test]
fn cache_key_folds_schema_version() {
    // A SCHEMA_UPLOAD bumps the active schema version; the same text
    // must then re-extract rather than serve the pre-upload response.
    let client = Arc::new(ScriptedClient::new("claude-haiku-4-5", vec![]));
    let ext = build_extractor(client, None, None, 0.0);
    let reg = ExtractorRegistry::new();
    let mem = memory("Alice met Bob");
    assert_ne!(
        ext.cache_input_hash(&ctx_full(&reg, 1, None), &mem),
        ext.cache_input_hash(&ctx_full(&reg, 2, None), &mem),
        "different schema versions must not share a cache entry",
    );
}

#[test]
fn cache_key_folds_declared_entity_types() {
    // A schema change that adds a declared type reaches the prompt via
    // {DECLARED_ENTITY_TYPES}; the key must change so the new type gets
    // a fresh extraction.
    let client = Arc::new(ScriptedClient::new("claude-haiku-4-5", vec![]));
    let ext = build_extractor_prompt(
        client,
        None,
        "Extract. Types:\n{DECLARED_ENTITY_TYPES}\n{TEXT}",
    );
    let reg = ExtractorRegistry::new();
    let mem = memory("Alice met Bob");
    assert_ne!(
        ext.cache_input_hash(&ctx_full(&reg, 1, Some("- fixture:Person")), &mem),
        ext.cache_input_hash(
            &ctx_full(&reg, 1, Some("- fixture:Person\n- brain:Org")),
            &mem
        ),
        "different declared entity types must not share a cache entry",
    );
}

#[test]
fn cache_key_folds_tenant() {
    // Byte-identical text in two tenants must never share an entry.
    let client = Arc::new(ScriptedClient::new("claude-haiku-4-5", vec![]));
    let ext = build_extractor(client, None, None, 0.0);
    let reg = ExtractorRegistry::new();
    let mem_a = memory_in(
        "shared text",
        SpaceId::derive_from_string("tenant_a", "s"),
        None,
    );
    let mem_b = memory_in(
        "shared text",
        SpaceId::derive_from_string("tenant_b", "s"),
        None,
    );
    assert_ne!(
        ext.cache_input_hash(&ctx(&reg), &mem_a),
        ext.cache_input_hash(&ctx(&reg), &mem_b),
        "two tenants must not share a cache entry for identical text",
    );
}

#[test]
fn cache_miss_across_tenants_re_invokes_client() {
    // End-to-end: tenant A populates, tenant B's identical text must
    // miss and drive a fresh call rather than reading A's row.
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![
            Ok(ok_response("[\"A\"]", 50)),
            Ok(ok_response("[\"B\"]", 50)),
        ],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor(client, Some(cache), None, 0.0);
    let reg = ExtractorRegistry::new();

    let mem_a = memory_in(
        "shared text",
        SpaceId::derive_from_string("tenant_a", "s"),
        None,
    );
    let mem_b = memory_in(
        "shared text",
        SpaceId::derive_from_string("tenant_b", "s"),
        None,
    );

    // Both memories carry one id; each tenant's own row names its own space.
    let (scope_a, scope_b) = (cache_scope(&mem_a), cache_scope(&mem_b));
    let _ = block_on(ext.run(&ctx_cached(&reg, scope_a), &mem_a));
    let _ = block_on(ext.run(&ctx_cached(&reg, scope_b), &mem_b));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "tenant B must not read tenant A's cached extraction",
    );
}

#[test]
fn cache_miss_across_anchor_dates_re_invokes_client() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open_cache_in(dir.path());
    let client = Arc::new(ScriptedClient::new(
        "claude-haiku-4-5",
        vec![
            Ok(ok_response("[\"first\"]", 50)),
            Ok(ok_response("[\"second\"]", 50)),
        ],
    ));
    let calls = client.calls.clone();
    let ext = build_extractor_prompt(
        client,
        Some(cache),
        "Extract. Anchor: {ANCHOR_DATE}\n{TEXT}",
    );
    let reg = ExtractorRegistry::new();
    let space = fixed_space();
    let m2020 = memory_in("Let's meet next Friday", space, Some(ANCHOR_2020));
    let m2023 = memory_in("Let's meet next Friday", space, Some(ANCHOR_2023));

    let scope = cache_scope(&m2020);
    let _ = block_on(ext.run(&ctx_cached(&reg, scope), &m2020));
    let _ = block_on(ext.run(&ctx_cached(&reg, scope), &m2023));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "a different anchor date must re-extract, not serve the stale date",
    );
}

// Quiet unused-import warnings without spreading `#[allow]` across
// the file.
#[allow(dead_code)]
fn _ensure_imports(m: LlmMessage, role: LlmRole) -> (LlmMessage, LlmRole) {
    (m, role)
}
