//! `LlmExtractor` — Tier 3 of the extractor pipeline.
//!
//! Resolves a [`brain_llm::LlmClient`] (Anthropic / OpenAI) per namespace
//! through a [`brain_llm::LlmCredentialResolver`] and presents it behind the
//! [`Extractor`] trait. Adds a per-shard response cache, JSON-schema
//! validation with one retry on schema failure, and output projection to
//! `EntityMention` / `StatementMention` / `RelationMention` per the
//! extractor's [`ExtractorTarget`].
//!
//! ## Degraded mode
//!
//! Mirrors [`crate::classifier::ClassifierExtractor`]: when no
//! `LlmClient` is configured (env keys unset, unknown model prefix,
//! etc.) the materializer constructs a degraded extractor that
//! returns `SkippedDisabled(reason)` on every dispatch. The captured
//! reason still surfaces in the audit row so operators can see why
//! no LLM ran.

use std::sync::Arc;
use std::time::Duration;

use brain_core::{ExtractorId, Memory};
use brain_core::{ExtractorKind, Statement, StatementObject, StatementValue, SubjectRef};
use brain_llm::types::SystemBlock;
use brain_llm::{
    CredentialOutcome, LlmCredentialResolver, LlmError, LlmMessage, LlmRequest, LlmRole,
    ModelPricing,
};
use brain_metadata::entity::ops::entity_get;
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::{JudgeError, JudgeVerdict};
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::{LlmCacheDb, LlmCacheRequest};
use brain_protocol::schema::ast::{StatementKindAst, TriggerExpr};
use brain_protocol::schema::ExtractorTarget;
use parking_lot::Mutex;
use redb::ReadTransaction;
use serde_json::Value;

use super::cache::{cache_get, cache_put};
use super::validation::{parse_freeform, FreeformError, ResponseSchema};
use crate::framework::extractor::{
    ExtractionContext, ExtractionFailureClass, ExtractionFuture, ExtractionResult,
    ExtractionStatus, Extractor, ExtractorContext, NeighborMemory,
};
use crate::framework::item::{EntityMention, ExtractedItem, RelationMention, StatementMention};
use crate::framework::trigger::{evaluate_trigger_on_encode, TriggerDecision};
use crate::idempotency::hash_prompt_context;

const DEFAULT_CACHE_TTL_SECS: u64 = 7 * 24 * 60 * 60; // 7 days.

/// Hard cap on per-call input tokens for the LLM extractor. Above this
/// the prompt builder trims sections — first the rolling summary, then
/// the lowest-similarity neighbors — until the request fits. The cap
/// is conservative on purpose: Haiku-class models stay sub-second
/// under ~4k input tokens; pushing past that trades latency for
/// signal that the bounded-context worker already filtered for.
pub const LLM_INPUT_TOKEN_BUDGET: u64 = 4_000;

/// Per-neighbor character cap in the rendered prompt section. The
/// fetch helper truncates at the storage layer (200 chars); this is
/// the same number for self-documentation and a defensive cap in
/// case the helper's cap changes.
const NEIGHBOR_TEXT_CHAR_CAP_IN_PROMPT: usize = 200;

/// Hard cap on the rolling summary's chars in the prompt. The summary
/// section truncates to this; separately, the per-call token budget drops
/// the whole section before it peels off any neighbour.
///
/// Never binds in production: the ENCODE-path context fetch always hands
/// the extractor `summary: None`, so no summary section is rendered.
const SUMMARY_CHAR_CAP: usize = 500;

/// LLM-tier extractor. Constructed by the materializer
/// (`materialize_llm_extractor`) from an `ExtractorDefinition` row.
pub struct LlmExtractor {
    id: ExtractorId,
    name: String,
    target: ExtractorTarget,
    confidence_threshold: f32,
    cache_ttl: Duration,
    inner: Option<Arc<LlmExtractorInner>>,
    degraded_reason: Option<String>,
    /// When this extractor fires on the ENCODE path. Threaded from the
    /// `ExtractorDef`'s `trigger` field by the materializer; defaults to
    /// [`TriggerExpr::OnEncode`] (run on every encode) when the
    /// declaration omits a trigger. The worker's LLM tier consults this
    /// per memory via [`Extractor::encode_trigger_decision`].
    trigger: TriggerExpr,
}

/// Fully-wired inner state. Held behind `Option` so degraded
/// extractors can carry just `degraded_reason`.
pub struct LlmExtractorInner {
    /// Resolves which credential serves a given namespace.
    ///
    /// A resolver rather than a client, because the credential depends on
    /// whose memory is being extracted and that is not known until dispatch.
    /// A test wires a `RouterResolver` here to pin one client.
    pub resolver: Arc<dyn LlmCredentialResolver>,
    /// The `model:` field declared on the extractor definition, passed to the
    /// resolver as a preference. A resolver holding one fixed router honours
    /// it exactly; a store-backed one serves whatever model the namespace's
    /// own credential declares.
    pub model: String,
    pub cache: Option<Arc<Mutex<LlmCacheDb>>>,
    pub prompt: String,
    pub examples: Option<Value>,
    /// The declared response schema, retaining both the raw provider
    /// document and its validator, or `None` for free-form response mode.
    pub response_schema: Option<ResponseSchema>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub timeout: Duration,
}

/// Output-token ceiling for one LLM extraction call when the operator
/// sets no `[extractors.llm] max_tokens`.
///
/// The tier asks for a memory's whole typed graph as one JSON document,
/// so the budget scales with how much the memory SAYS, not how long it
/// is: a single dense paragraph — eight entities with their statements
/// and relations — needs several thousand output tokens. A ceiling too
/// low for the document cuts the JSON mid-token, and that reads
/// downstream as malformed output, so the memory lands with entities and
/// zero statements. The extractor names the budget in that failure
/// rather than retrying, because the retry regenerates the same prefix
/// and stops at the same ceiling.
///
/// On a reasoning model the budget also has to cover reasoning tokens:
/// one too small for them returns an empty completion every time and
/// bills for each attempt.
pub const DEFAULT_LLM_MAX_TOKENS: u32 = 4096;

impl LlmExtractor {
    pub const MAX_HYDE_QUESTIONS: usize = 8;

    /// Fully-wired extractor.
    pub fn new(
        id: ExtractorId,
        name: String,
        target: ExtractorTarget,
        confidence_threshold: f32,
        cache_ttl: Duration,
        inner: LlmExtractorInner,
    ) -> Self {
        Self {
            id,
            name,
            target,
            confidence_threshold,
            cache_ttl,
            inner: Some(Arc::new(inner)),
            degraded_reason: None,
            trigger: TriggerExpr::OnEncode,
        }
    }

    /// Attach the declared ENCODE-path trigger. The materializer calls
    /// this only when the `ExtractorDef` carried a `trigger` field;
    /// otherwise the default [`TriggerExpr::OnEncode`] set by the
    /// constructors stands. Builder-style so the many existing
    /// constructor call sites (tests, benches, the degraded paths) don't
    /// have to thread a trigger they never set.
    #[must_use]
    pub fn with_trigger(mut self, trigger: TriggerExpr) -> Self {
        self.trigger = trigger;
        self
    }

    /// Flat constructor used by `materialize_llm_extractor`. All
    /// of `LlmExtractorInner`'s fields are passed in directly so
    /// tests can build instances without round-tripping through
    /// the AST.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        id: ExtractorId,
        name: String,
        target: ExtractorTarget,
        resolver: Arc<dyn LlmCredentialResolver>,
        model: String,
        cache: Option<Arc<Mutex<LlmCacheDb>>>,
        prompt: String,
        examples: Option<Value>,
        response_schema: Option<ResponseSchema>,
        confidence_threshold: f32,
        cache_ttl: Duration,
        max_tokens: Option<u32>,
    ) -> Self {
        Self::new(
            id,
            name,
            target,
            confidence_threshold,
            cache_ttl,
            LlmExtractorInner {
                resolver,
                model,
                cache,
                prompt,
                examples,
                response_schema,
                max_tokens: max_tokens.unwrap_or(DEFAULT_LLM_MAX_TOKENS),
                temperature: 0.0,
                timeout: Duration::from_secs(30),
            },
        )
    }

    /// Degraded extractor — no LLM client wired. Every dispatch
    /// returns `SkippedDisabled(reason)` with the captured cause.
    /// The tier never attempted work, so its status must not feed
    /// the pipeline's partial-failure accounting.
    pub fn degraded(
        id: ExtractorId,
        name: String,
        target: ExtractorTarget,
        confidence_threshold: f32,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            id,
            name,
            target,
            confidence_threshold,
            cache_ttl: Duration::from_secs(DEFAULT_CACHE_TTL_SECS),
            inner: None,
            degraded_reason: Some(reason.into()),
            trigger: TriggerExpr::OnEncode,
        }
    }

    /// True iff a real LLM client is wired in.
    #[must_use]
    pub fn is_wired(&self) -> bool {
        self.inner.is_some()
    }

    /// Compile the operator-declared JSON schema. Returns `None`
    /// when `schema` is `None`; otherwise either the compiled
    /// validator or `Err` describing why compilation failed.
    pub fn compile_schema(schema: Option<&Value>) -> Result<Option<ResponseSchema>, String> {
        match schema {
            None => Ok(None),
            Some(v) => ResponseSchema::compile(v.clone()).map(Some),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_request(
        &self,
        inner: &LlmExtractorInner,
        // Model id of the credential resolved for this call — not
        // `inner.model`, which is only the declared preference.
        model: &str,
        memory_id: brain_core::MemoryId,
        memory_text: &str,
        speaker: Option<&str>,
        prior_entities: &[&EntityMention],
        extractor_context: Option<&ExtractorContext>,
        declared_entity_types: Option<&str>,
        candidate_predicates: Option<&str>,
        declared_kinds: Option<&str>,
        anchor_date: Option<&str>,
        now_unix_nanos: u64,
    ) -> (LlmRequest, BuildRequestStats) {
        // Fill the active-schema blocks before the per-memory render so the
        // extractor's vocabulary tracks the active schema (system + user
        // uploads) without baking any list into the template. The
        // entity-type + kind blocks are batch-level (identical for every
        // memory); the candidate-predicate block is per-memory (the top-K
        // existing predicates nearest THIS memory's text). A template
        // without a placeholder is left unchanged; an unfilled placeholder
        // renders empty.
        let prompt = substitute_schema_placeholders(
            &inner.prompt,
            declared_entity_types,
            candidate_predicates,
            declared_kinds,
            anchor_date,
        );
        let (mut user_body, mut stats) = render_prompt_with_context(
            &prompt,
            memory_text,
            prior_entities,
            extractor_context,
            now_unix_nanos,
            memory_id,
        );
        // Split the system context into two cacheable blocks: the role
        // block (stable across every call) and the schema block (stable
        // per schema version). Both are eligible for Anthropic's
        // ephemeral prompt cache. The per-call body lives in the user
        // message and is never cached — that's the surface area that
        // carries the bounded inferential context.
        append_turn_speaker(&mut user_body, speaker);
        stats.approx_input_tokens = approx_tokens_of(&user_body);
        let request = LlmRequest {
            model: model.to_string(),
            system_blocks: build_extractor_system_blocks(inner.examples.as_ref()),
            messages: vec![brain_llm::LlmMessage {
                role: brain_llm::LlmRole::User,
                content: user_body,
            }],
            response_schema: inner.response_schema.as_ref().map(|s| s.raw().clone()),
            temperature: inner.temperature,
            max_tokens: inner.max_tokens,
            timeout: inner.timeout,
        };
        (request, stats)
    }

    /// Render the exact user-message body that goes into the cache-key
    /// hash: the same placeholder substitution + context render as
    /// [`build_request`](Self::build_request), but with the wall-clock
    /// anchor (`now`) pinned to `0`.
    ///
    /// The only wall-clock input to the render is the neighbor recency
    /// hints (`T-Nh`); pinning `now` to `0` collapses them to a constant
    /// so the body is stable across calls, while every content-bearing
    /// input — memory text, prior entities, neighbor text + similarity,
    /// summary, and the substituted schema/anchor blocks — still flows
    /// into the body (and therefore the key). `memory_id` is used only
    /// for diagnostics inside the render, never emitted into the body, so
    /// two memories with identical text + context still share a key
    /// (the intended cross-memory dedup).
    #[allow(clippy::too_many_arguments)]
    fn render_cache_body(
        &self,
        inner: &LlmExtractorInner,
        memory_id: brain_core::MemoryId,
        memory_text: &str,
        speaker: Option<&str>,
        prior_entities: &[&EntityMention],
        extractor_context: Option<&ExtractorContext>,
        declared_entity_types: Option<&str>,
        candidate_predicates: Option<&str>,
        declared_kinds: Option<&str>,
        anchor_date: Option<&str>,
    ) -> String {
        let prompt = substitute_schema_placeholders(
            &inner.prompt,
            declared_entity_types,
            candidate_predicates,
            declared_kinds,
            anchor_date,
        );
        let (mut body, _stats) = render_prompt_with_context(
            &prompt,
            memory_text,
            prior_entities,
            extractor_context,
            0,
            memory_id,
        );
        append_turn_speaker(&mut body, speaker);
        body
    }

    /// The cache-key input hash `run` uses for `mem` under `ctx`.
    ///
    /// Folds the owning tenant (`mem.space`), the active schema version,
    /// and the fully materialized prompt-context body so that any change
    /// that would change the model's output — text, anchor date, declared
    /// types/kinds, candidate predicates, prior entities, bounded
    /// neighbor/summary context — yields a distinct key, and no two
    /// tenants ever share an entry. Exposed so callers (and tests) can
    /// address the exact row the extractor reads and writes.
    ///
    /// The degraded (no client wired) path never touches the cache, but
    /// still returns a tenant-isolated, deterministic hash over the
    /// memory text so the function is total.
    #[must_use]
    pub fn cache_input_hash(&self, ctx: &ExtractionContext<'_>, mem: &Memory) -> [u8; 32] {
        self.cache_input_hash_for(ctx, mem, mem.text.as_deref().unwrap_or(""))
    }

    fn cache_input_hash_for(
        &self,
        ctx: &ExtractionContext<'_>,
        mem: &Memory,
        text: &str,
    ) -> [u8; 32] {
        let space: [u8; 16] = mem.space.into();
        let Some(inner) = self.inner.as_ref() else {
            return hash_prompt_context(space, ctx.schema_version, text);
        };
        let prior_entities = collect_prior_entities(ctx, mem.id);
        let extractor_context = ctx.extractor_context.and_then(|map| map.get(&mem.id));
        let candidate_predicates = ctx
            .candidate_predicates
            .and_then(|map| map.get(&mem.id))
            .map(String::as_str);
        let anchor_date = anchor_date_iso(mem);
        let body = self.render_cache_body(
            inner,
            mem.id,
            text,
            mem.speaker.as_deref(),
            &prior_entities,
            extractor_context,
            ctx.declared_entity_types,
            candidate_predicates,
            ctx.declared_kinds,
            anchor_date.as_deref(),
        );
        hash_prompt_context(space, ctx.schema_version, &body)
    }

    fn project_turn(
        &self,
        parsed: &Value,
        mem: &Memory,
        turn: &str,
        offset: usize,
        id_base: u16,
    ) -> Vec<ExtractedItem> {
        use brain_metadata::{
            CandidateRefusal, SourceSpan, MAX_ARTIFACT_QUESTION_BYTES, MAX_DERIVED_QUESTIONS,
        };

        let mut items = self.project_value(parsed);
        project_occurrences(parsed, mem, turn, self.id.raw(), &mut items);
        if let Some(questions) = parsed.get("hyde_questions").and_then(Value::as_array) {
            items.extend(
                questions
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|text| !text.is_empty() && text.len() <= MAX_ARTIFACT_QUESTION_BYTES)
                    .take(Self::MAX_HYDE_QUESTIONS)
                    .map(|text| ExtractedItem::HypotheticalQuestion {
                        text: text.to_owned(),
                        extractor_id: self.id.raw(),
                    }),
            );
        }
        if parsed.get("questions").is_none() {
            return items;
        }
        items.retain(|item| !matches!(item, ExtractedItem::StatementMention(_)));
        let statements = parsed.get("statements").and_then(Value::as_array);
        for candidate in statements.into_iter().flatten() {
            match project_role_claim(candidate, turn, mem.speaker.as_deref(), self.id.raw()) {
                Ok(claim) if claim.confidence() >= self.confidence_threshold => items.push(claim),
                Ok(_) => {}
                Err(reason) => tracing::debug!(%reason, "extracted claim refused"),
            }
        }
        let questions = parsed.get("questions").and_then(Value::as_array);
        let mut retained = std::collections::HashSet::new();
        for candidate in questions.into_iter().flatten() {
            if retained.len() >= MAX_DERIVED_QUESTIONS {
                break;
            }
            let project = || -> Result<_, CandidateRefusal> {
                let question = candidate
                    .get("question")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|text| {
                        text.len() > 1
                            && text.len() <= MAX_ARTIFACT_QUESTION_BYTES
                            && text.ends_with('?')
                    })
                    .ok_or(CandidateRefusal::InvalidQuestion)?;
                let quote = candidate
                    .get("answer")
                    .and_then(Value::as_str)
                    .ok_or(CandidateRefusal::InvalidQuote)?;
                Ok((question, SourceSpan::locate(turn, quote)?))
            };
            match project() {
                Ok((question, answer)) if retained.insert(question) => {
                    items.push(ExtractedItem::AnsweredQuestion {
                        text: question.to_owned(),
                        answer,
                        extractor_id: self.id.raw(),
                    });
                }
                Ok(_) => {}
                Err(reason) => tracing::debug!(%reason, "extracted question refused"),
            }
        }
        if offset != 0 {
            items.retain_mut(|item| {
                let result = match item {
                    ExtractedItem::RoleClaim(claim) => {
                        claim.1.shift(offset).map(|span| claim.1 = span)
                    }
                    ExtractedItem::AnsweredQuestion { answer, .. } => {
                        answer.shift(offset).map(|span| *answer = span)
                    }
                    ExtractedItem::Occurrence { assertion, .. } => assertion
                        .as_ref()
                        .clone()
                        .in_batch(offset, id_base)
                        .map(|record| **assertion = record),
                    _ => Ok(()),
                };
                match result {
                    Ok(()) => true,
                    Err(reason) => {
                        tracing::debug!(%reason, "extraction span refused");
                        false
                    }
                }
            });
        }
        items
    }

    fn project_value(&self, parsed: &Value) -> Vec<ExtractedItem> {
        // Three response shapes are supported:
        //   1. `[item, item, ...]` — flat array. Each item is projected
        //      through the extractor's declared target.
        //   2. `{ "statements": [...], "relations": [...] }` — the
        //      schema prompt's structured shape. Each section is
        //      projected through the matching projector regardless of
        //      the extractor's declared target so a single LLM call can
        //      cover both kinds.
        //   3. A single item — wrapped in a one-element vec, same as
        //      shape 1.
        let mut out = Vec::new();
        match parsed {
            Value::Object(obj)
                if obj.contains_key("entities")
                    || obj.contains_key("statements")
                    || obj.contains_key("relations") =>
            {
                // ENTITIES ARE EXTRACTED IN THEIR OWN RIGHT, not as a
                // by-product of the triples.
                //
                // Deriving them from per-triple `subject_type` /
                // `object_type` fields instead — so an entity exists only if
                // some triple happens to mention it — costs three things. A
                // thing the memory is plainly about but asserts nothing
                // durable against is never stored at all. The same thing
                // named in two statements can be given two different types,
                // and whichever lands first wins permanently. And the typing
                // decision sits inside a per-triple field, which is where a
                // prompt matrix measured it being ignored — 0 of 20 novel
                // kinds typed as anything but the generic fallback.
                //
                // As its own section it is one decision per thing, made once.
                if let Some(Value::Array(arr)) = obj.get("entities") {
                    for v in arr {
                        if let Some(item) = project_named_entity(v, self.id.raw()) {
                            if item.confidence() >= self.confidence_threshold {
                                out.push(item);
                            }
                        }
                    }
                }
                if let Some(Value::Array(arr)) = obj.get("statements") {
                    for v in arr {
                        if let Some(item) = project_statement_open(v, self.id.raw()) {
                            if item.confidence() >= self.confidence_threshold {
                                out.push(item);
                            }
                        }
                    }
                }
                if let Some(Value::Array(arr)) = obj.get("relations") {
                    for v in arr {
                        if let Some(item) = project_relation_open(v, self.id.raw()) {
                            if item.confidence() >= self.confidence_threshold {
                                out.push(item);
                            }
                        }
                    }
                }
            }
            Value::Array(arr) => {
                for v in arr {
                    if let Some(item) = self.project_one(v) {
                        if item.confidence() >= self.confidence_threshold {
                            out.push(item);
                        }
                    }
                }
            }
            v => {
                if let Some(item) = self.project_one(v) {
                    if item.confidence() >= self.confidence_threshold {
                        out.push(item);
                    }
                }
            }
        }
        out
    }

    fn project_one(&self, v: &Value) -> Option<ExtractedItem> {
        match &self.target {
            ExtractorTarget::Entity { entity_type } => {
                project_entity(v, entity_type, self.id.raw())
            }
            ExtractorTarget::Statement { kind } => {
                project_statement(v, kind_to_byte(*kind), self.id.raw())
            }
            ExtractorTarget::Relation { relation_type } => {
                project_relation(v, relation_type, self.id.raw())
            }
            ExtractorTarget::EntityOrStatement => {
                if v.get("predicate").is_some() {
                    project_statement(v, 1, self.id.raw())
                } else if v.is_string() || v.get("name").is_some() {
                    project_entity(v, "brain:Entity", self.id.raw())
                } else {
                    None
                }
            }
        }
    }

    /// Run the supersession judge over a pair of statements. Returns
    /// `Supersedes` / `Contradicts` / `Coexists` per the prompt below, or
    /// a transport error when the extractor is degraded.
    ///
    /// No production call site. This is the `brain-extractors` half of
    /// `brain_metadata::statement::StatementJudge`, but nothing on the
    /// write path holds a `dyn StatementJudge`: the live supersession
    /// decision is made inside `statement_create`, which never asks a
    /// model.
    ///
    /// The judge reuses the LLM extractor's wired resolver + cache so
    /// deployments don't need a second transport, and the role block ships
    /// through the same Anthropic prompt-cache breakpoint as the extractor's
    /// role block so the steady-state input-token bill collapses on repeated
    /// judge invocations.
    ///
    /// The credential is resolved from **`namespace`**: a judgement about a
    /// tenant's statements is billed to that tenant's key, the same as the
    /// extraction that produced them. Without this the judge would quietly run
    /// on the house key while extraction ran on the tenant's.
    ///
    /// `keys` opens the mentions the prompt names the pair's entities by. A
    /// subject whose entities are all unnamed is judged on ids, because the
    /// spellings are sealed under keys this caller does not hold.
    pub async fn judge_supersedes_call(
        &self,
        namespace: &str,
        new: &Statement,
        existing: &Statement,
        rtxn: &ReadTransaction,
        keys: &dyn EntityKeys,
    ) -> Result<JudgeVerdict, JudgeError> {
        let Some(inner) = self.inner.as_ref() else {
            return Err(JudgeError::Transport(
                "judge unavailable: LLM extractor is degraded (no client wired)".into(),
            ));
        };

        let new_human = render_statement_human_readable(new, rtxn, keys)
            .map_err(|e| JudgeError::Transport(format!("render new statement: {e}")))?;
        let old_human = render_statement_human_readable(existing, rtxn, keys)
            .map_err(|e| JudgeError::Transport(format!("render existing statement: {e}")))?;

        let user_body = format!(
            "Two extracted statements share the same subject. Decide their relationship:\n\
             - SUPERSEDES if the new statement replaces the old (same attribute, new value).\n\
             - CONTRADICTS if both can't be true at once.\n\
             - COEXISTS if both can be true simultaneously (e.g. multiple skills, sequential roles).\n\n\
             Existing: {old_human}\n\
             New: {new_human}\n\n\
             Respond with exactly one word: SUPERSEDES, CONTRADICTS, or COEXISTS."
        );

        // Bill the judgement to the namespace whose statements are being
        // judged. `Unavailable` maps to Transport (the tier retries);
        // `Missing` is a credential-class refusal the operator can act on.
        let credential = match inner
            .resolver
            .client_for(namespace, Some(&inner.model))
            .await
        {
            CredentialOutcome::Ready(c) => c,
            CredentialOutcome::Missing => {
                return Err(JudgeError::Transport(format!(
                    "judge unavailable: {}",
                    inner.resolver.missing_reason(namespace)
                )));
            }
            CredentialOutcome::Unavailable => {
                return Err(JudgeError::Transport(format!(
                    "judge unavailable: llm credential for namespace {namespace} could not be resolved"
                )));
            }
        };
        let client = credential.client.clone();

        let request = LlmRequest {
            model: client.model().to_string(),
            system_blocks: vec![SystemBlock::cached(JUDGE_ROLE_BLOCK)],
            messages: vec![LlmMessage {
                role: LlmRole::User,
                content: user_body,
            }],
            response_schema: None,
            temperature: 0.0,
            // The verdict is one word. A ceiling this tight also bounds what a
            // model that ignored the instruction and started explaining itself
            // can bill for.
            max_tokens: 16,
            timeout: inner.timeout,
        };

        // Projected spend for this judgement, recorded before the call so an
        // operator watching a tenant's key can see what is about to be billed
        // against it. It is an observation, never a gate: a BYOK tenant's own
        // key is never rationed.
        if let Some(pricing) = ModelPricing::for_model(client.model()) {
            tracing::debug!(
                target: "brain_extractors::llm",
                model = client.model(),
                estimate_micro_usd = pricing.estimate_request_micro_usd(&request),
                "judge call projected spend",
            );
        }

        let resp = client
            .complete(request)
            .await
            .map_err(|e| JudgeError::Transport(llm_error_reason(&e)))?;
        parse_verdict(&resp.content)
    }
}

/// Stable role block sent on every judge call. The prompt cache reads
/// it on repeated calls so the steady-state input cost is bounded by
/// the per-call statement render only.
const JUDGE_ROLE_BLOCK: &str = "You are a knowledge-graph supersession judge for Brain. \
     Given two extracted statements about the same subject, decide whether the new statement \
     supersedes the old (same attribute, new value), contradicts it (both cannot be true at \
     once), or coexists with it (both can be true simultaneously — multiple skills, sequential \
     roles, parallel facts). Be conservative: if uncertain, prefer COEXISTS. Respond with one \
     word.";

/// Parse the judge's reply. Tolerant to surrounding punctuation,
/// trailing periods, and case — but rejects anything that doesn't
/// match one of the three verdicts so a model that drifted into
/// free-form explanation surfaces as a Parse error rather than
/// silently picking a default.
pub fn parse_verdict(s: &str) -> Result<JudgeVerdict, JudgeError> {
    let cleaned: String = s
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect::<String>()
        .to_ascii_uppercase();
    match cleaned.as_str() {
        x if x.starts_with("SUPERSEDES") => Ok(JudgeVerdict::Supersedes),
        x if x.starts_with("CONTRADICTS") => Ok(JudgeVerdict::Contradicts),
        x if x.starts_with("COEXISTS") => Ok(JudgeVerdict::Coexists),
        _ => Err(JudgeError::Parse(format!("unrecognized verdict: {s:?}"))),
    }
}

/// Render a [`Statement`] into a one-line human-readable phrase using
/// the name its subject's earliest surviving mention carries and the
/// predicate's qname. Used by the judge to give the LLM a stable, terse
/// rendering of the pair.
///
/// An entity with no readable mention renders as its id: it is unnamed,
/// and there is no name column to fall back to.
fn render_statement_human_readable(
    s: &Statement,
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
) -> Result<String, String> {
    let subject = match s.subject {
        SubjectRef::Entity(eid) => match entity_get(rtxn, keys, eid) {
            Ok(Some(brain_core::Entity {
                canonical_name: Some(name),
                ..
            })) => name,
            Ok(Some(_) | None) => format!("entity:{eid:?}"),
            Err(e) => return Err(format!("entity_get: {e}")),
        },
        SubjectRef::Memory(mid) => format!("memory:{mid:?}"),
        SubjectRef::Pending(audit) => format!("pending:{audit:?}"),
    };
    let predicate = match predicate_get(rtxn, s.predicate) {
        Ok(Some(p)) => p.canonical(),
        Ok(None) => format!("predicate:{}", s.predicate.raw()),
        Err(e) => return Err(format!("predicate_get: {e}")),
    };
    let object = match &s.object {
        StatementObject::Entity(eid) => match entity_get(rtxn, keys, *eid) {
            Ok(Some(brain_core::Entity {
                canonical_name: Some(name),
                ..
            })) => name,
            Ok(Some(_) | None) => format!("entity:{eid:?}"),
            Err(e) => return Err(format!("entity_get(object): {e}")),
        },
        StatementObject::Value(v) => render_value(v),
        StatementObject::Memory(mid) => format!("memory:{mid:?}"),
        StatementObject::Statement(sid) => format!("statement:{sid:?}"),
    };
    Ok(format!("{subject} {predicate} {object}"))
}

fn render_value(v: &StatementValue) -> String {
    match v {
        StatementValue::Text(s) => s.clone(),
        StatementValue::Integer(i) => i.to_string(),
        StatementValue::Float(f) => f.to_string(),
        StatementValue::Bool(b) => b.to_string(),
        StatementValue::UnixNanos(n) => format!("unix_ns:{n}"),
        StatementValue::Blob(b) => format!("<blob:{}>", b.len()),
    }
}

/// Pull `EntityMention`s for `memory_id` out of `ctx.prior_tier_items`.
/// Statement / relation mentions are filtered out — the LLM tier owns
/// predicate and relation extraction, and forwarding lower-tier guesses
/// would muddy its prompt. Returns an empty slice when no prior tier
/// ran (e.g. first tier in the pipeline) or no entities were extracted
/// for this memory.
pub fn collect_prior_entities<'a>(
    ctx: &'a ExtractionContext<'a>,
    memory_id: brain_core::MemoryId,
) -> Vec<&'a EntityMention> {
    let Some(map) = ctx.prior_tier_items else {
        return Vec::new();
    };
    let Some(items) = map.get(&memory_id) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| match item {
            ExtractedItem::EntityMention(em) => Some(em),
            _ => None,
        })
        .collect()
}

/// Constant role block sent on every LLM extractor call. Stable text, and
/// marked for caching, so Anthropic's ephemeral prompt cache serves it as
/// a cache hit after the first call within the 5-minute window.
///
/// The JSON-only sentence still earns its place even though both provider
/// clients now put the declared schema on the wire — Anthropic as a
/// forced tool call, OpenAI as `response_format: json_schema` — because
/// an extractor in free-form response mode declares no schema at all. For
/// that extractor the prompt is the only thing asking for a bare JSON
/// document, and a reply wrapped in prose or a code fence reaches the
/// parser with a non-JSON byte at offset 0 and costs the memory its whole
/// typed graph.
const ROLE_BLOCK: &str = "You are an entity, statement, and relation extractor for Brain. \
Read the user's text and emit a JSON response that conforms to the response schema. \
Be conservative: only emit items you are confident about, and include a confidence score in [0.0, 1.0] on each. \
Do not invent entities that are not present in the text. \
Reply with the JSON document ONLY: no preamble, no explanation, no Markdown code fences.";

/// Build the system blocks for an extractor call. Returns up to two
/// blocks, both marked `cache: true` so Anthropic's prompt cache
/// amortises the role + schema bytes across repeated calls. When the
/// operator did not declare examples we emit just the role block.
fn build_extractor_system_blocks(examples: Option<&Value>) -> Vec<SystemBlock> {
    let mut blocks = Vec::with_capacity(2);
    blocks.push(SystemBlock::cached(ROLE_BLOCK));
    if let Some(ex) = examples {
        let schema_text = format!(
            "Schema examples (the active schema declares these as canonical shapes):\n{}",
            serde_json::to_string_pretty(ex).unwrap_or_default(),
        );
        blocks.push(SystemBlock::cached(schema_text));
    }
    blocks
}

/// Side-channel stats returned alongside the rendered prompt so the
/// worker can publish `llm_neighbors_included` + `llm_tokens_per_query`
/// metrics without re-parsing the prompt body.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildRequestStats {
    /// Number of neighbor entries that survived the per-call token
    /// budget and made it into the rendered prompt. Distinct from
    /// the fetch's `top_m` because the budget may have trimmed some.
    pub neighbors_included: usize,
    /// Whether the rolling summary made it into the prompt. False
    /// when the summary was absent, when the worker chose not to
    /// pass one, or when the budget gate dropped it.
    pub summary_included: bool,
    /// Approximate input-token count of the final request, computed
    /// via `LlmRequest::approx_input_tokens()` semantics
    /// (`chars / 4`). The worker observes this on the
    /// `llm_tokens_per_query` histogram.
    pub approx_input_tokens: u64,
}

/// Render the complete user-message body: the operator's template
/// (with `{TEXT}` + `{PRIOR_ENTITIES}` substituted) plus the
/// bounded-context sections (`Recent context`, optional
/// `Rolling summary`). The context sections precede the memory text
/// so a reader (and the LLM) sees the history first, then the
/// current memory.
fn render_full_prompt(
    template: &str,
    memory_text: &str,
    prior_entities: &[&EntityMention],
    neighbors: &[&NeighborMemory],
    summary: Option<&str>,
    now_unix_nanos: u64,
    memory_id: brain_core::MemoryId,
) -> String {
    let base = render_prompt(template, memory_text, prior_entities, memory_id);
    let mut bounded = String::new();
    if !neighbors.is_empty() {
        bounded.push_str(&format_recent_context_section(neighbors, now_unix_nanos));
    }
    if let Some(s) = summary {
        if !s.is_empty() {
            bounded.push_str(&format_rolling_summary_section(s));
        }
    }
    if bounded.is_empty() {
        return base;
    }
    // Prepend bounded-context sections so the LLM reads "what came
    // before" → "what's now" in source order.
    let mut out = String::with_capacity(bounded.len() + base.len() + 4);
    out.push_str(&bounded);
    out.push_str("\n\n");
    out.push_str(&base);
    out
}

/// Bullet-list of neighbor memories ranked by similarity, with a
/// truncated text body and a "T-Nh" relative-time hint so the LLM
/// can tell recent context from stale priors.
fn format_recent_context_section(neighbors: &[&NeighborMemory], now_unix_nanos: u64) -> String {
    let mut s = String::from("## Recent context\n\n");
    s.push_str(
        "The following are the most similar prior memories from the same \
         context, ranked by similarity. Treat them as background — only \
         emit statements / relations that follow from the current memory \
         text below.\n\n",
    );
    for (i, n) in neighbors.iter().enumerate() {
        let rel = relative_time_hint(now_unix_nanos, n.created_at_unix_nanos);
        let body = truncate_chars(&n.text, NEIGHBOR_TEXT_CHAR_CAP_IN_PROMPT);
        s.push_str(&format!(
            "{}. (similarity={:.2}, {}) \"{}\" [turn={:032x}]\n",
            i + 1,
            n.similarity_score,
            rel,
            body,
            u128::from(n.memory_id)
        ));
    }
    s.push('\n');
    s
}

/// Optional rolling-summary block — single paragraph, capped at
/// [`SUMMARY_CHAR_CAP`] chars so a misbehaving summarizer can't blow
/// the prompt budget single-handedly.
fn format_rolling_summary_section(summary: &str) -> String {
    let mut s = String::from("## Rolling summary\n\n");
    s.push_str(&truncate_chars(summary, SUMMARY_CHAR_CAP));
    s.push_str("\n\n");
    s
}

/// Render a memory's anchor date as an ISO `YYYY-MM-DD` string for the
/// LLM prompt's `{ANCHOR_DATE}` placeholder. Prefers the client-supplied
/// event time (`occurred_at`), falling back to the server write time
/// (`created_at`), so a memory ingested today about a past event resolves
/// its relative expressions against when the event happened, not the ingest
/// date. Returns `None` when neither timestamp is usable (both zero, or the
/// instant falls outside the representable range) — the caller then renders
/// the placeholder empty and the prompt rule no-ops.
pub fn anchor_date_iso(mem: &Memory) -> Option<String> {
    let nanos = mem.occurred_at_unix_nanos.filter(|n| *n > 0).or_else(|| {
        mem.created_at_unix_ms
            .checked_mul(1_000_000)
            .filter(|n| *n > 0)
    })?;
    let dt = time::OffsetDateTime::from_unix_timestamp_nanos(i128::from(nanos)).ok()?;
    let date = dt.date();
    Some(format!(
        "{:04}-{:02}-{:02}",
        date.year(),
        u8::from(date.month()),
        date.day()
    ))
}

/// Render a "T-Nh" / "T-Nm" / "T-Ns" relative-time hint between two
/// monotonic timestamps. Both arguments are unix nanos; an `older >
/// now` case (clock skew) collapses to "T+0".
pub fn relative_time_hint(now_unix_nanos: u64, older_unix_nanos: u64) -> String {
    let Some(delta_ns) = now_unix_nanos.checked_sub(older_unix_nanos) else {
        return "T+0".into();
    };
    let delta_secs = delta_ns / 1_000_000_000;
    if delta_secs == 0 {
        return "T-0s".into();
    }
    let days = delta_secs / 86_400;
    if days > 0 {
        return format!("T-{days}d");
    }
    let hours = delta_secs / 3_600;
    if hours > 0 {
        return format!("T-{hours}h");
    }
    let minutes = delta_secs / 60;
    if minutes > 0 {
        return format!("T-{minutes}m");
    }
    format!("T-{delta_secs}s")
}

/// UTF-8-safe char-count truncation with an ellipsis suffix on
/// overflow. Mirrors the storage-layer helper of the same name in
/// `brain_ops::apply::encode_helpers`.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out = String::with_capacity(max_chars + 1);
    for ch in s.chars().take(max_chars) {
        out.push(ch);
    }
    out.push('…');
    out
}

/// Render the operator-declared prompt template with bounded LLM
/// context. Builds the standard prompt body then
/// inserts `Recent context` + `Rolling summary` sections before the
/// memory text. Enforces the per-call token budget: if the rendered
/// request exceeds [`LLM_INPUT_TOKEN_BUDGET`] the function drops the
/// summary first, then trims neighbors from the lowest-similarity
/// end until the request fits.
pub fn render_prompt_with_context(
    template: &str,
    memory_text: &str,
    prior_entities: &[&EntityMention],
    extractor_context: Option<&ExtractorContext>,
    now_unix_nanos: u64,
    memory_id: brain_core::MemoryId,
) -> (String, BuildRequestStats) {
    // No context wired (or empty) → fall back to the no-context render
    // and skip budget enforcement (the no-context path is already
    // inside the budget).
    let Some(ec) = extractor_context.filter(|c| !c.is_empty()) else {
        let body = render_prompt(template, memory_text, prior_entities, memory_id);
        let approx_input_tokens = approx_tokens_of(&body);
        return (
            body,
            BuildRequestStats {
                neighbors_included: 0,
                summary_included: false,
                approx_input_tokens,
            },
        );
    };

    // Order neighbors by descending similarity so trimming from the
    // tail drops the lowest-signal ones first. The fetch helper
    // returns retriever-order which is the same thing in practice,
    // but we re-sort defensively in case a future helper changes
    // ordering.
    let mut neighbors: Vec<&NeighborMemory> = ec.neighbors.iter().collect();
    neighbors.sort_by(|a, b| {
        b.similarity_score
            .partial_cmp(&a.similarity_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut include_summary = ec.summary.is_some();
    if ec.summary.is_none() {
        tracing::debug!(
            target: "brain_extractors::llm",
            memory_id = ?memory_id,
            "no rolling summary available; passing None to LLM extractor",
        );
    }

    // Render-loop: start with all neighbors and (when present) the
    // summary; if we're over budget, drop the summary; if still over,
    // peel neighbors off the tail until we fit. The memory text +
    // prior-entity block is the inviolable floor — neighbors[0..0]
    // and no summary still leaves the prompt the LLM needs to do its
    // primary job.
    let mut included = neighbors.len();
    loop {
        let body = render_full_prompt(
            template,
            memory_text,
            prior_entities,
            &neighbors[..included],
            if include_summary {
                ec.summary.as_deref()
            } else {
                None
            },
            now_unix_nanos,
            memory_id,
        );
        let tokens = approx_tokens_of(&body);
        if tokens <= LLM_INPUT_TOKEN_BUDGET {
            return (
                body,
                BuildRequestStats {
                    neighbors_included: included,
                    summary_included: include_summary,
                    approx_input_tokens: tokens,
                },
            );
        }
        if include_summary {
            include_summary = false;
            continue;
        }
        if included == 0 {
            // Floor hit. Return what we have — the prompt is still
            // the canonical memory + prior-entity block, the budget
            // just couldn't be met. Operators see this via the
            // `llm_tokens_per_query` p99.
            return (
                body,
                BuildRequestStats {
                    neighbors_included: 0,
                    summary_included: false,
                    approx_input_tokens: tokens,
                },
            );
        }
        included -= 1;
    }
}

/// Approximate input tokens for `s` using the same `chars / 4`
/// heuristic [`LlmRequest::approx_input_tokens`] uses. The system
/// blocks contribute a fixed cost across every call (cached after
/// the first); the per-call budget is dominated by the user message
/// so estimating off the user body alone is conservative enough for
/// gating.
fn approx_tokens_of(s: &str) -> u64 {
    (s.chars().count() as u64) / 4
}

/// Render the operator-declared prompt template against the runtime
/// values for this invocation. Two placeholders are supported:
///
/// - `{TEXT}` — the memory's text.
/// - `{PRIOR_ENTITIES}` — bullet list of entity mentions produced by
///   earlier tiers (pattern + classifier) for this memory. Empty
///   when no prior entities exist.
///
/// Templates that don't include `{TEXT}` get the standard input
/// section appended so prompts authored before the templating layer
/// landed still see the memory text. `{PRIOR_ENTITIES}` is silently
/// no-op when absent — when an operator's prompt doesn't anchor on
/// prior tier output, the LLM falls back to its own extraction.
/// Substitute the batch/per-memory schema blocks into the prompt
/// template: declared entity types, candidate predicates, declared
/// kinds, and the anchor date. Shared by [`LlmExtractor::build_request`]
/// (for the live call) and [`LlmExtractor::render_cache_body`] (for the
/// cache key) so the two can never drift — any block that reaches the
/// model also reaches the key. A template missing a placeholder is left
/// unchanged; an unfilled placeholder renders empty.
///
/// The anchor date is a complement to the deterministic apply-time
/// date->fact join (the primary Time-slot mechanism): it helps the LLM
/// classify actions as Event and set `event_at` for relative expressions
/// ("last Saturday", "in June") the pattern extractor missed. Empty when
/// the memory carries no usable timestamp — the prompt rule then no-ops.
pub fn substitute_schema_placeholders(
    template: &str,
    declared_entity_types: Option<&str>,
    candidate_predicates: Option<&str>,
    declared_kinds: Option<&str>,
    anchor_date: Option<&str>,
) -> String {
    template
        .replace(
            "{DECLARED_ENTITY_TYPES}",
            declared_entity_types.unwrap_or(""),
        )
        .replace("{CANDIDATE_PREDICATES}", candidate_predicates.unwrap_or(""))
        .replace("{DECLARED_KINDS}", declared_kinds.unwrap_or(""))
        .replace("{ANCHOR_DATE}", anchor_date.unwrap_or(""))
}

pub fn render_prompt(
    template: &str,
    memory_text: &str,
    prior_entities: &[&EntityMention],
    memory_id: brain_core::MemoryId,
) -> String {
    let prior_section = if prior_entities.is_empty() {
        String::new()
    } else {
        format_prior_entities_section(prior_entities)
    };
    if let Some(unfilled) = find_unfilled_placeholder(
        &template
            .replace("{TEXT}", "")
            .replace("{PRIOR_ENTITIES}", ""),
    ) {
        tracing::warn!(
            target: "brain_extractors::llm",
            memory_id = %format_args!("{:032x}", u128::from(memory_id)),
            placeholder = %unfilled,
            "llm prompt template contains an unfilled placeholder; leaving literal text in place",
        );
    }
    let mut out = template.to_string();
    let has_text_placeholder = out.contains("{TEXT}");
    out = out.replace("{TEXT}", memory_text);
    out = out.replace("{PRIOR_ENTITIES}", prior_section.trim_end());
    if !has_text_placeholder {
        // Fallback: append the standard text section so prompts that
        // predate the templating layer still receive the memory body.
        out.push_str("\n\nInput text:\n```\n");
        out.push_str(memory_text);
        out.push_str("\n```");
    }
    out
}

fn format_prior_entities_section(prior_entities: &[&EntityMention]) -> String {
    let mut s = String::from("\n\nPreviously extracted entities for this text:\n");
    for em in prior_entities {
        s.push_str(&format!(
            "- \"{}\" -> {} (confidence {:.2})\n",
            em.text, em.entity_type_qname, em.confidence
        ));
    }
    s.push_str(
        "\nUse these entities verbatim as subjects/objects in your output. \
         Do not re-extract them as new entities; only emit statements \
         and relations that involve them.\n",
    );
    s
}

/// Return the first `{IDENT}` placeholder in `s` whose ident is
/// uppercase + underscores only — that's the convention the templating
/// layer reserves. Lowercase / mixed-case curly fragments are left
/// alone so JSON examples in the prompt body don't get flagged.
pub fn find_unfilled_placeholder(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && bytes[j] != b'}' {
                j += 1;
            }
            if j < bytes.len() && j > start {
                let ident = &s[start..j];
                let looks_reserved = !ident.is_empty()
                    && ident
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit());
                if looks_reserved {
                    return Some(ident.to_string());
                }
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }
    None
}

fn kind_to_byte(k: StatementKindAst) -> u8 {
    // Wire convention is the `brain_core` kind byte + 1.
    match k {
        StatementKindAst::Fact => 1,
        StatementKindAst::Preference => 2,
        StatementKindAst::Event => 3,
        StatementKindAst::Attribute => 4,
        StatementKindAst::Relation => 5,
        StatementKindAst::Directive => 6,
        // `Any` only appears in query AST; extractors targeting
        // `Any` default to Fact (1).
        StatementKindAst::Any => 1,
    }
}

/// Map a kind NAME emitted by the LLM (case-insensitive, trimmed) to the
/// `StatementMention` wire byte (`brain_core` kind byte + 1). Any unknown
/// name falls back to `Fact` (1), the catch-all kind.
fn kind_from_name(s: &str) -> u8 {
    use brain_core::StatementKind;
    let core = match s.trim().to_ascii_lowercase().as_str() {
        "attribute" => StatementKind::Attribute,
        "relation" => StatementKind::Relation,
        "preference" => StatementKind::Preference,
        "event" => StatementKind::Event,
        "directive" => StatementKind::Directive,
        "fact" => StatementKind::Fact,
        _ => StatementKind::Fact,
    };
    core.as_u8() + 1
}

fn read_str(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(|x| x.as_str()).map(String::from)
}

/// Confidence assigned to an item when the LLM omits the (required)
/// `confidence` field. Deliberately low: an unstated confidence is low trust,
/// so the operator's `confidence_threshold` (default 0.7) decides retention
/// rather than the model getting the benefit of the doubt. It sits below
/// `RETRACT_MIN_CONFIDENCE` (0.7, in the worker) so a defaulted confidence can
/// never, on its own, drive a destructive retraction. Consistent with the
/// other tiers, which assign fixed conservative confidences (pattern 0.7,
/// temporal/classifier 0.6) rather than 1.0.
const DEFAULT_MISSING_CONFIDENCE: f32 = 0.5;

/// The LLM-emitted confidence when the model explicitly stated one, or `None`
/// when the (required) field is absent. Callers that must not act on an
/// unstated confidence (e.g. a destructive retraction) branch on the `None`.
fn read_conf_explicit(v: &Value) -> Option<f32> {
    v.get("confidence")
        .and_then(Value::as_f64)
        .map(|f| f as f32)
}

/// The item's confidence, falling back to the conservative
/// [`DEFAULT_MISSING_CONFIDENCE`] when the model omits the field — never 1.0,
/// which would grant an unstated confidence maximum trust.
fn read_conf(v: &Value) -> f32 {
    read_conf_explicit(v).unwrap_or(DEFAULT_MISSING_CONFIDENCE)
}

/// Whether the LLM marked the statement's object as a referenced entity (vs a
/// literal value). Default false → the apply pass keeps it a text value unless
/// it was already surfaced as an entity or the predicate constrains it.
fn read_object_is_entity(v: &Value) -> bool {
    v.get("object_is_entity")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Whether the LLM marked this statement's subject as the writing space
/// itself (first person, in any language). The model judges this from
/// meaning — there is no pronoun list anywhere — so it is language-neutral.
fn read_subject_is_self(v: &Value) -> bool {
    v.get("subject_is_self")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Whether the LLM marked this statement as a RETRACTION of a prior fact
/// ("not at Google anymore"). The model judges negation from meaning — no
/// keyword list — and the apply pass tombstones the matching current
/// statement(s) instead of creating a new row. Default false = a normal
/// positive assertion.
fn read_retract(v: &Value) -> bool {
    v.get("retract").and_then(Value::as_bool).unwrap_or(false)
}

/// The event time the LLM emits as an ISO date (`"event_at": "2020-01-01"`)
/// for Event-kind statements — resolved to unix-nanos here (models are
/// reliable at dates, not raw epoch-nanos). `None` when absent/unparseable.
fn read_event_at(v: &Value) -> Option<u64> {
    read_str(v, "event_at").and_then(|s| crate::pattern::temporal::parse_event_date(&s))
}

/// One named entity from the response's `entities` section: the thing the
/// memory is about, with the kind it is.
///
/// This is the whole of the LLM tier's entity extraction. It replaced
/// `typed_endpoint_mentions`, which derived entities from each statement's
/// `subject_type` / `object_type` and so could only ever see things that
/// appeared in a triple — and could give one thing two types when two
/// triples disagreed.
///
/// A bare type name is qualified as `brain:<Name>`, the label form every
/// entity type is offered under. The namespace is rewritten to the caller's
/// own tenant downstream in `resolver::resolve_entity_type`, so `brain:` here
/// means "unqualified", not "shared across tenants".
pub fn project_named_entity(v: &Value, extractor_id: u32) -> Option<ExtractedItem> {
    let text = read_str(v, "name")?;
    let text = text.trim().to_string();
    if text.is_empty() {
        return None;
    }
    // A date or relative-time phrase names no referent. Left in, it mints a
    // phantom node and pollutes the entity graph.
    if crate::resolver::is_temporal_expression_surface(&text) {
        return None;
    }
    let ty = read_str(v, "type")?;
    let ty = ty.trim().to_string();
    // A STRINGIFIED JSON LITERAL IS AN ABSENT TYPE, NOT A TYPE NAMED "null".
    //
    // The field is specified as a string, and a model with nothing to put in
    // it writes the literal as one. `acme:null` reached a live registry that
    // way and was applied to two entities. This is a WIRE-FORMAT rule: those
    // three words are JSON's own literals, spelled identically by every
    // emitter whatever language the content is in. Matched exactly and
    // case-sensitively, so a domain whose real kind is `Null` keeps it —
    // nothing here judges whether a word is meaningful, and a denylist of
    // English words would refuse `Object` to an astronomer while covering no
    // other language at all.
    if ty.is_empty() || matches!(ty.as_str(), "null" | "true" | "false") {
        return None;
    }
    let entity_type_qname = if ty.contains(':') {
        ty
    } else {
        format!("brain:{ty}")
    };
    Some(ExtractedItem::EntityMention(EntityMention {
        entity_type_qname,
        text,
        start: 0,
        end: 0,
        confidence: read_conf(v),
        extractor_id,
    }))
}

fn project_entity(v: &Value, entity_type: &str, extractor_id: u32) -> Option<ExtractedItem> {
    let text = if let Some(s) = v.as_str() {
        s.to_string()
    } else {
        read_str(v, "name").or_else(|| read_str(v, "text"))?
    };
    // Drop temporal spans the model tags as entities ("Last Friday", "Last
    // Fri", "yesterday"). A date/relative-time phrase names no referent; left
    // in, it mints a phantom Person node and pollutes the entity graph.
    if crate::resolver::is_temporal_expression_surface(&text) {
        return None;
    }
    Some(ExtractedItem::EntityMention(EntityMention {
        entity_type_qname: entity_type.to_string(),
        text,
        start: 0,
        end: 0,
        confidence: read_conf(v),
        extractor_id,
    }))
}

fn project_statement(v: &Value, kind: u8, extractor_id: u32) -> Option<ExtractedItem> {
    let predicate = read_str(v, "predicate")?;
    // LLM may emit `"is_stateful": true` to mark a per-extraction
    // statefulness signal. Default false: most LLM-coined facts are
    // cumulative observations, not stateful settings.
    let is_stateful = v
        .get("is_stateful")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let retract = read_retract(v);
    // A retraction is destructive: it tombstones a stored fact. Require the
    // model to have EXPLICITLY stated a confidence before we let it retire
    // anything — an omitted confidence must never drive a tombstone on a
    // default value the model never asserted. Drop the item rather than fall
    // back to a positive assertion, which would mint a fact from a "no longer
    // true" statement.
    if retract && read_conf_explicit(v).is_none() {
        return None;
    }
    Some(ExtractedItem::StatementMention(StatementMention {
        kind,
        subject_text: read_str(v, "subject"),
        predicate_qname: predicate,
        object_text: read_str(v, "object"),
        confidence: read_conf(v),
        extractor_id,
        is_stateful,
        subject_is_memory: false,
        object_is_entity: read_object_is_entity(v),
        event_at_unix_nanos: read_event_at(v),
        subject_is_self: read_subject_is_self(v),
        retract,
    }))
}

/// Project a statement entry from the structured-output shape
/// `{ "statements": [...] }`. Reads the predicate qname directly off
/// the LLM's emission so a single call can produce statements across
/// any declared predicate; the schema-gating in the worker takes care
/// of routing unknown predicates to `brain:fact`.
fn project_statement_open(v: &Value, extractor_id: u32) -> Option<ExtractedItem> {
    let predicate = read_str(v, "predicate")?;
    let is_stateful = v
        .get("is_stateful")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // The LLM may classify the statement via an optional `"kind"` name;
    // absent or unknown falls back to Fact (the catch-all).
    let kind = read_str(v, "kind")
        .map(|s| kind_from_name(&s))
        .unwrap_or_else(|| brain_core::StatementKind::Fact.as_u8() + 1);
    let retract = read_retract(v);
    // A retraction is destructive: require an EXPLICIT confidence before we
    // let it tombstone a stored fact (see `project_statement`). An omitted
    // confidence drops the item rather than defaulting into a tombstone or a
    // spurious positive assertion.
    if retract && read_conf_explicit(v).is_none() {
        return None;
    }
    Some(ExtractedItem::StatementMention(StatementMention {
        kind,
        subject_text: read_str(v, "subject"),
        predicate_qname: predicate,
        object_text: read_str(v, "object"),
        confidence: read_conf(v),
        extractor_id,
        is_stateful,
        subject_is_memory: false,
        object_is_entity: read_object_is_entity(v),
        event_at_unix_nanos: read_event_at(v),
        subject_is_self: read_subject_is_self(v),
        retract,
    }))
}

fn append_turn_speaker(body: &mut String, speaker: Option<&str>) {
    use std::fmt::Write as _;

    if let Some(speaker) = speaker {
        write!(
            body,
            "\n\nTurn speaker: {speaker:?}. Use this author as the reporter. Quote first-person roles from the turn verbatim. A narrated event keeps its named actor."
        ).expect("writing to a String is infallible");
    }
}

fn project_occurrences(
    parsed: &Value,
    mem: &Memory,
    turn: &str,
    extractor_id: u32,
    items: &mut Vec<ExtractedItem>,
) {
    use brain_metadata::{CandidateRefusal, OccurrenceAssertion, OccurrenceRole, SourceSpan};
    if parsed.get("version").and_then(Value::as_u64) != Some(1) {
        return;
    }
    let Some(records) = parsed.get("records").and_then(Value::as_array) else {
        return;
    };
    let mut ids = std::collections::HashSet::new();
    for record in records.iter().take(brain_metadata::MAX_OCCURRENCE_RECORDS) {
        let project = || {
            if record.get("turn").and_then(Value::as_str) != Some("current") {
                return Err(CandidateRefusal::InvalidShape);
            }
            let mut fields = record.clone();
            fields["time"] = match record.get("time").filter(|time| !time.is_null()) {
                Some(time) => occurrence_time(time, mem)?,
                None => Value::Null,
            };
            let candidate: brain_metadata::OccurrenceCandidate =
                serde_json::from_value(fields).map_err(|_| CandidateRefusal::InvalidShape)?;
            let roles = record
                .get("roles")
                .and_then(Value::as_array)
                .ok_or(CandidateRefusal::InvalidRole)?;
            let roles = roles
                .iter()
                .take(brain_metadata::MAX_OCCURRENCE_ROLES)
                .filter_map(|entry| {
                    let cite = || {
                        if entry.get("turn").and_then(Value::as_str) != Some("current") {
                            return Err(CandidateRefusal::InvalidRole);
                        }
                        let role: OccurrenceRole = serde_json::from_value(entry["role"].clone())
                            .map_err(|_| CandidateRefusal::InvalidRole)?;
                        let quote = entry["quote"]
                            .as_str()
                            .ok_or(CandidateRefusal::InvalidQuote)?;
                        Ok((role, SourceSpan::locate(turn, quote)?))
                    };
                    match cite() {
                        Ok(role) => Some(role),
                        Err(reason) => {
                            tracing::debug!(%reason, "occurrence role refused");
                            None
                        }
                    }
                })
                .collect();
            if candidate.local_id >= 8 {
                return Err(CandidateRefusal::InvalidShape);
            }
            let assertion = OccurrenceAssertion::cite(candidate, turn, roles)?
                .with_speaker(mem.speaker.as_deref());
            if let Some(link) = record.get("link").filter(|link| !link.is_null()) {
                match occurrence_link(link) {
                    Ok(citation) => return Ok(assertion.with_link(citation)),
                    Err(reason) => tracing::debug!(%reason, "occurrence link refused"),
                }
            }
            Ok(assertion)
        };
        match project() {
            Ok(assertion) if ids.insert(assertion.local_id()) => {
                items.push(ExtractedItem::Occurrence {
                    assertion: Box::new(assertion),
                    extractor_id,
                })
            }
            Ok(_) => {}
            Err(reason) => tracing::debug!(%reason, "occurrence assertion refused"),
        }
    }
}

fn occurrence_link(
    link: &Value,
) -> Result<brain_metadata::OccurrenceCitation, brain_metadata::CandidateRefusal> {
    use brain_metadata::{CandidateRefusal, OccurrenceCitation};
    let source = link["turn"]
        .as_str()
        .filter(|turn| turn.len() == 32)
        .and_then(|turn| u128::from_str_radix(turn, 16).ok())
        .map(brain_core::MemoryId::from_raw)
        .ok_or(CandidateRefusal::InvalidRole)?;
    let quote = link["quote"]
        .as_str()
        .filter(|quote| !quote.trim().is_empty())
        .ok_or(CandidateRefusal::InvalidQuote)?;
    let kind =
        serde_json::from_value(link["kind"].clone()).map_err(|_| CandidateRefusal::InvalidRole)?;
    Ok(OccurrenceCitation {
        kind,
        source: source.to_be_bytes(),
        quote: quote.to_owned(),
    })
}

fn occurrence_time(time: &Value, mem: &Memory) -> Result<Value, brain_metadata::CandidateRefusal> {
    let reference = time["reference_turn"].as_str() == Some("current");
    let anchor = reference
        .then(|| {
            mem.occurred_at_unix_nanos
                .filter(|nanos| *nanos != 0)
                .or_else(|| {
                    mem.created_at_unix_ms
                        .checked_mul(1_000_000)
                        .filter(|nanos| *nanos != 0)
                })
        })
        .flatten();
    let resolve = |absolute: &Value, offset: &Value| {
        if let Some(offset) = offset.as_i64() {
            let nanos = offset.checked_mul(1_000_000_000)?;
            return anchor?.checked_add_signed(nanos);
        }
        if reference
            || time["precision"].as_str() == Some("relative")
            || time["kind"].as_str() == Some("duration")
        {
            return None;
        }
        absolute.as_u64()
    };
    let start = resolve(&time["start_unix_nanos"], &time["start_offset_seconds"]);
    let end = resolve(&time["end_unix_nanos"], &time["end_offset_seconds"]);
    if matches!((start, end), (Some(start), Some(end)) if start > end) {
        return Err(brain_metadata::CandidateRefusal::InvalidPrecision);
    }
    Ok(serde_json::json!({
        "kind": time["kind"],
        "precision": time["precision"],
        "raw": time["raw"],
        "reference_turn": reference.then_some(mem.id.to_be_bytes()),
        "reference_unix_nanos": anchor,
        "start_unix_nanos": start,
        "end_unix_nanos": end,
    }))
}

fn project_role_claim(
    candidate: &Value,
    turn: &str,
    speaker: Option<&str>,
    extractor_id: u32,
) -> Result<ExtractedItem, brain_metadata::CandidateRefusal> {
    use brain_metadata::{CandidateRefusal, ClaimRoles, QualifiedName, SourceSpan, TimePrecision};

    let Some(ExtractedItem::StatementMention(mut claim)) =
        project_statement_open(candidate, extractor_id)
    else {
        return Err(CandidateRefusal::InvalidRole);
    };
    let name =
        QualifiedName::parse(&claim.predicate_qname).map_err(|_| CandidateRefusal::InvalidRole)?;
    brain_core::validate_namespace_name(name.namespace())
        .map_err(|_| CandidateRefusal::InvalidRole)?;
    brain_protocol::schema::validator::validate_predicate_name(name.name())
        .map_err(|_| CandidateRefusal::InvalidRole)?;

    let roles = candidate
        .get("roles")
        .ok_or(CandidateRefusal::InvalidRole)?;
    let optional = |key| match roles.get(key) {
        Some(Value::Null) => Ok(None),
        Some(Value::String(quote)) => SourceSpan::locate(turn, quote).map(Some),
        _ => Err(CandidateRefusal::InvalidRole),
    };
    let required = |key| optional(key)?.ok_or(CandidateRefusal::InvalidRole);
    let actor = required("actor")?;
    let predicate = required("predicate")?;
    let object = required("object")?;
    let place = optional("place")?;
    let reporter = optional("reporter")?;
    let time = match (optional("time")?, roles.get("time_precision")) {
        (None, Some(Value::Null)) => None,
        (Some(span), Some(Value::String(precision))) => {
            let precision = match precision.as_str() {
                "year" => TimePrecision::Year,
                "month" => TimePrecision::Month,
                "day" => TimePrecision::Day,
                "instant" => TimePrecision::Instant,
                "relative" => TimePrecision::Relative,
                _ => return Err(CandidateRefusal::InvalidPrecision),
            };
            Some((span, precision))
        }
        _ => return Err(CandidateRefusal::InvalidPrecision),
    };
    let claim_roles = ClaimRoles::new(actor, predicate, object, place, time, reporter);
    claim.subject_text = Some(
        claim_roles
            .actor_name(turn, speaker)
            .ok_or(CandidateRefusal::InvalidRole)?
            .to_owned(),
    );
    claim.subject_is_self = false;
    claim.object_text = Some(
        object
            .text(turn)
            .ok_or(CandidateRefusal::InvalidRole)?
            .to_owned(),
    );
    Ok(ExtractedItem::RoleClaim(Box::new((claim, claim_roles))))
}

/// Project a relation entry from the structured-output shape
/// `{ "relations": [...] }`. Reads the relation_type qname directly
/// off the LLM's emission.
fn project_relation_open(v: &Value, extractor_id: u32) -> Option<ExtractedItem> {
    let relation_type = read_str(v, "relation_type").or_else(|| read_str(v, "type"))?;
    let subject = read_str(v, "from").or_else(|| read_str(v, "subject"))?;
    let object = read_str(v, "to").or_else(|| read_str(v, "object"))?;
    Some(ExtractedItem::RelationMention(RelationMention {
        relation_type_qname: relation_type,
        subject_text: subject,
        object_text: object,
        confidence: read_conf(v),
        extractor_id,
    }))
}

fn project_relation(v: &Value, relation_type: &str, extractor_id: u32) -> Option<ExtractedItem> {
    let subject = read_str(v, "from").or_else(|| read_str(v, "subject"))?;
    let object = read_str(v, "to").or_else(|| read_str(v, "object"))?;
    Some(ExtractedItem::RelationMention(RelationMention {
        relation_type_qname: relation_type.to_string(),
        subject_text: subject,
        object_text: object,
        confidence: read_conf(v),
        extractor_id,
    }))
}
impl Extractor for LlmExtractor {
    fn id(&self) -> ExtractorId {
        self.id
    }

    fn kind(&self) -> ExtractorKind {
        ExtractorKind::Llm
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn is_wired(&self) -> bool {
        self.inner.is_some()
    }

    fn encode_trigger_decision(&self, mem: &Memory) -> TriggerDecision {
        evaluate_trigger_on_encode(&self.trigger, mem)
    }

    /// Run the whole micro-batch's LLM calls CONCURRENTLY rather than the
    /// default serial loop. Each memory's `run` is an independent network
    /// round-trip (build prompt → `client.complete().await` → cache →
    /// project), so overlapping them on the executor lane turns an
    /// N×round-trip drain into ~1×. Output stays input-aligned
    /// (`join_all` preserves order). A batch's provider spend is recorded,
    /// not capped, so concurrency changes what the batch costs per wall
    /// second and nothing about what it is allowed to cost.
    fn run_batch<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [Memory],
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Vec<ExtractionResult>> + Send + 'a>>
    {
        Box::pin(async move {
            let futs: Vec<_> = mems.iter().map(|m| self.run(ctx, m)).collect();
            futures_util::future::join_all(futs).await
        })
    }

    fn run<'a>(&'a self, ctx: &'a ExtractionContext<'a>, mem: &'a Memory) -> ExtractionFuture<'a> {
        const BATCH_BYTES: usize = 16 * 1024;
        let text = mem.text.as_deref().unwrap_or("");
        let occurrence_schema = self
            .inner
            .as_ref()
            .and_then(|inner| inner.response_schema.as_ref())
            .is_some_and(|schema| schema.raw().pointer("/properties/records").is_some());
        if !occurrence_schema || text.len() <= BATCH_BYTES {
            return self.run_turn(ctx, mem, text, 0, 0);
        }
        Box::pin(async move {
            let started = ctx.now_unix_nanos;
            let mut merged = ExtractionResult::success(Vec::new(), started, started);
            let mut offset = 0;
            let mut id_base = 0u16;
            while offset < text.len() {
                let end = text.floor_char_boundary((offset + BATCH_BYTES).min(text.len()));
                let mut batch = self
                    .run_turn(ctx, mem, &text[offset..end], offset, id_base)
                    .await;
                merged.cost_micro_usd = merged.cost_micro_usd.saturating_add(batch.cost_micro_usd);
                if batch.status != ExtractionStatus::Success {
                    return batch.with_cost(merged.cost_micro_usd);
                }
                merged.items.append(&mut batch.items);
                offset = end;
                let Some(next) = id_base.checked_add(8) else {
                    return ExtractionResult::failure(
                        "extraction input exceeds batch limit",
                        started,
                        started,
                    )
                    .with_cost(merged.cost_micro_usd)
                    .with_failure_class(ExtractionFailureClass::Permanent);
                };
                id_base = next;
            }
            merged
        })
    }
}

impl LlmExtractor {
    fn run_turn<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mem: &'a Memory,
        text: &'a str,
        offset: usize,
        id_base: u16,
    ) -> ExtractionFuture<'a> {
        Box::pin(async move {
            let started = ctx.now_unix_nanos;
            let Some(inner) = self.inner.as_ref() else {
                let reason = self
                    .degraded_reason
                    .as_deref()
                    .unwrap_or("llm extractor not wired");
                return ExtractionResult::skipped(
                    ExtractionStatus::SkippedDisabled,
                    reason,
                    started,
                );
            };
            let inner = inner.clone();

            // Which credential serves this memory's namespace. Resolved per
            // dispatch rather than baked at startup, because under BYOK it
            // depends on whose memory this is. Resolvers cache, so the steady
            // state is a map lookup.
            //
            // `Missing` is terminal — the tenant has no key and retrying will
            // not conjure one, so this is a SkippedDisabled audit row carrying
            // an operator-actionable reason. `Unavailable` is NOT terminal: it
            // is a transport-class failure so the worker retries with backoff
            // instead of permanently dropping this memory's grounding.
            // Per memory, not per batch: the system-default extractor serves
            // every namespace without its own, so sibling memories in one
            // sub-batch can belong to different tenants and therefore
            // different credentials.
            let mem_namespace = ctx.namespace_for(mem.id);
            let credential = match inner
                .resolver
                .client_for(mem_namespace, Some(&inner.model))
                .await
            {
                CredentialOutcome::Ready(c) => c,
                CredentialOutcome::Missing => {
                    return ExtractionResult::skipped(
                        ExtractionStatus::SkippedDisabled,
                        inner.resolver.missing_reason(mem_namespace),
                        started,
                    );
                }
                CredentialOutcome::Unavailable => {
                    return ExtractionResult::failure(
                        format!(
                            "llm credential for namespace {mem_namespace} unavailable; retrying"
                        ),
                        started,
                        started,
                    )
                    .with_failure_class(ExtractionFailureClass::Transient);
                }
            };
            let client = credential.client.clone();

            // Cache key hashes the full materialized prompt context (text +
            // anchor date + declared types/kinds + candidate predicates +
            // prior entities + bounded neighbor/summary context), the active
            // schema version, and the owning tenant (`mem.space`). Hashing
            // only the text would serve a stale/wrong extraction whenever any
            // of those changed — and would leak one tenant's extraction to
            // another for byte-identical text.
            let input_hash = if text.len() == mem.text.as_deref().map_or(0, str::len) {
                self.cache_input_hash(ctx, mem)
            } else {
                self.cache_input_hash_for(ctx, mem, text)
            };
            let model_id_hash = client.model_id_hash();
            let extractor_id_raw = self.id.raw();
            // The cache is reached only for a memory whose row names a subject:
            // the entry is sealed under that subject's key, and an entry no
            // erasure could reach is one the engine declines to create.
            let cache_entry = inner
                .cache
                .as_ref()
                .zip(ctx.llm_cache)
                .and_then(|(cache, scope)| {
                    scope
                        .keying
                        .get(&mem.id)
                        .map(|keying| (cache, keying, scope.keys))
                });
            let cache_request = LlmCacheRequest {
                extractor_id: extractor_id_raw,
                model_id: model_id_hash,
                content: &input_hash,
            };

            // ----- 1. Cache lookup ---------------------------------------------
            if let Some((cache, keying, keys)) = cache_entry {
                let read = cache_get(cache, keys, keying, &cache_request);
                if let Some(reason) = read.miss_reason() {
                    tracing::debug!(
                        target: "brain_extractors::llm",
                        extractor_id = extractor_id_raw,
                        reason,
                        "llm cache miss",
                    );
                }
                if let Some(response_blob) = read.into_hit() {
                    return match decode_cached(&response_blob) {
                        Ok(parsed) => {
                            let items = self.project_turn(&parsed, mem, text, offset, id_base);
                            ExtractionResult::success(items, started, started)
                        }
                        Err(e) => ExtractionResult::failure(
                            format!("cache decode failed: {e}"),
                            started,
                            started,
                        ),
                    };
                }
            }

            // ----- 2. Build request ---------------------------------------------
            // Pull prior-tier entity mentions for this memory so the
            // LLM gets canonical anchors without re-extracting them.
            // Statement / relation mentions from earlier tiers are
            // intentionally NOT forwarded: the LLM owns predicate /
            // relation extraction, and feeding back the classifier's
            // guesses would just confuse it.
            let prior_entities = collect_prior_entities(ctx, mem.id);
            // Bounded inferential context is added to the per-call
            // user message. The context map is keyed by memory id and
            // may be `None` (no neighbours computed) or absent for
            // this memory (no relevant neighbours found).
            let extractor_context = ctx.extractor_context.and_then(|map| map.get(&mem.id));
            // The candidate-predicate block is keyed by memory id: its top-K
            // nearest-predicate list depends on this memory's text embedding,
            // so it can't be shared batch-wide like the schema blocks.
            let candidate_predicates = ctx
                .candidate_predicates
                .and_then(|map| map.get(&mem.id))
                .map(String::as_str);
            // Anchor date the LLM resolves relative event expressions against:
            // the memory's client-supplied event time (`occurred_at`) if present,
            // else its server write time (`created_at`). Empty when neither is
            // usable — the prompt rule no-ops (see `{ANCHOR_DATE}` in build_request).
            let anchor_date = anchor_date_iso(mem);
            let (mut request, _stats) = self.build_request(
                &inner,
                client.model(),
                mem.id,
                text,
                mem.speaker.as_deref(),
                &prior_entities,
                extractor_context,
                ctx.declared_entity_types,
                candidate_predicates,
                ctx.declared_kinds,
                anchor_date.as_deref(),
                started,
            );
            // Projected spend for this extraction, recorded before the call so an
            // operator watching a tenant's key can see what is about to be billed
            // against it. It is an observation, never a gate: a BYOK tenant's own
            // key is never rationed.
            if let Some(pricing) = ModelPricing::for_model(client.model()) {
                tracing::debug!(
                    target: "brain_extractors::llm",
                    model = client.model(),
                    memory_id = ?mem.id,
                    estimate_micro_usd = pricing.estimate_request_micro_usd(&request),
                    "extraction call projected spend",
                );
            }

            // Provider cost this run incurs, summed across the first call
            // and any schema-retry call. Threaded onto the final result so
            // the run's extraction audit row and the cost metric carry real
            // spend instead of zero.
            let mut cost_micro: u64 = 0;

            // Total tokens this run consumes, summed across the first call
            // and any schema-retry call — mirrors `cost_micro`. The cached
            // row's `token_count` must reflect every token spent, else the
            // per-extractor cost report undercounts retried extractions.
            let mut total_tokens: u64 = 0;

            // ----- 3. First LLM call -------------------------------------------
            tracing::debug!(
                extractor_id = extractor_id_raw,
                memory_id = %format_args!("{:032x}", u128::from(mem.id)),
                attempt = 1,
                "extraction model call"
            );
            let resp1 = match client.complete(request.clone()).await {
                Ok(r) => r,
                Err(e) => {
                    // A billed completion that produced no usable content is still tenant spend.
                    return ExtractionResult::failure(llm_error_reason(&e), started, started)
                        .with_cost(e.billed_usage().map_or(0, |b| b.cost_micro_usd))
                        .with_failure_class(extraction_failure_class(&e));
                }
            };
            cost_micro = cost_micro.saturating_add(resp1.cost_micro_usd);
            total_tokens = total_tokens
                .saturating_add(resp1.tokens_in)
                .saturating_add(resp1.tokens_out);

            // ----- 4. Validate + retry-once ------------------------------------
            let parsed = match inner.response_schema.as_ref() {
                None => match parse_freeform(&resp1.content) {
                    Ok(v) => v,
                    // An evident JSON attempt that fails to parse (truncated,
                    // unbalanced) is malformed output. Never fall through to
                    // the plain-text projection below: that would mint the raw
                    // fragment (`{"subject": "Mirror"},{`) as an entity NAME.
                    Err(FreeformError::MalformedJson(e)) => {
                        tracing::warn!(
                            target: "brain_extractors::llm",
                            memory_id = %format_args!("{:032x}", u128::from(mem.id)),
                            extractor_id = extractor_id_raw,
                            truncated = resp1.truncated,
                            error = %e,
                            response_len = resp1.content.len(),
                            "llm extraction reply is malformed JSON",
                        );
                        return ExtractionResult::failure(
                            format!("response is malformed JSON: {e}"),
                            started,
                            started,
                        )
                        .with_cost(cost_micro)
                        .with_failure_class(ExtractionFailureClass::Permanent);
                    }
                    // A deliberate plain-text answer (e.g. an entity-target
                    // extractor replying with a bare name) keeps the bare
                    // string projection.
                    Err(FreeformError::PlainText) => Value::String(resp1.content.clone()),
                },
                Some(schema) => match schema.validate(&resp1.content) {
                    Ok(v) => v,
                    // The output was cut off at `max_tokens`. Retrying is
                    // pointless and not free: the prompt is unchanged, so
                    // the model regenerates the same prefix and stops at
                    // the same ceiling, and the operator pays twice to be
                    // told "schema validation failed twice" about a
                    // response that never had a schema problem. Fail once,
                    // and name the budget.
                    Err(_) if resp1.truncated => {
                        return ExtractionResult::failure(
                            format!(
                                "response truncated at max_tokens={} \
                                 (raise [extractors.llm] max_tokens, or the memory is \
                                 too dense to extract in one call)",
                                inner.max_tokens
                            ),
                            started,
                            started,
                        )
                        .with_cost(cost_micro)
                        .with_failure_class(ExtractionFailureClass::Permanent);
                    }
                    Err(error) if schema.raw().pointer("/properties/records").is_some() => {
                        return ExtractionResult::failure(error.to_string(), started, started)
                            .with_cost(cost_micro)
                            .with_failure_class(ExtractionFailureClass::Permanent);
                    }
                    Err(err1) => {
                        tracing::debug!(
                            target: "brain_extractors::llm",
                            memory_id = %format_args!("{:032x}", u128::from(mem.id)),
                            extractor_id = extractor_id_raw,
                            error = %err1,
                            response_len = resp1.content.len(),
                            "llm extraction reply failed schema validation; re-prompting once",
                        );
                        // Retry with the validation error in the prompt, plus
                        // the shape instruction the error itself cannot carry.
                        // A parse failure at offset 0 is almost always
                        // PACKAGING (prose, a fence) rather than a schema
                        // disagreement, and "retry with valid JSON" alone does
                        // not tell the model to drop the packaging — so at
                        // temperature 0 it sends the same bytes back and the
                        // retry is spent for nothing.
                        request.messages.push(brain_llm::LlmMessage {
                            role: brain_llm::LlmRole::Assistant,
                            content: resp1.content.clone(),
                        });
                        request.messages.push(brain_llm::LlmMessage {
                            role: brain_llm::LlmRole::User,
                            content: format!(
                                "Your previous response did not match the expected schema. \
                                 Error: {}. Reply again with the JSON document ONLY: \
                                 no explanation, no preamble, no Markdown code fences. \
                                 The first character of your reply must be {{ and the \
                                 last must be }}.",
                                err1.model_feedback()
                            ),
                        });
                        tracing::debug!(
                            extractor_id = extractor_id_raw,
                            memory_id = %format_args!("{:032x}", u128::from(mem.id)),
                            attempt = 2,
                            "extraction model call"
                        );
                        let resp2 = match client.complete(request).await {
                            Ok(r) => r,
                            Err(e) => {
                                // The first call already billed real provider
                                // spend; carry it onto the failure so the
                                // recorded cost covers both calls rather than
                                // reporting the failed run as free.
                                return ExtractionResult::failure(
                                    llm_error_reason(&e),
                                    started,
                                    started,
                                )
                                .with_cost(cost_micro.saturating_add(
                                    e.billed_usage().map_or(0, |b| b.cost_micro_usd),
                                ))
                                .with_failure_class(extraction_failure_class(&e));
                            }
                        };
                        cost_micro = cost_micro.saturating_add(resp2.cost_micro_usd);
                        total_tokens = total_tokens
                            .saturating_add(resp2.tokens_in)
                            .saturating_add(resp2.tokens_out);
                        match schema.validate(&resp2.content) {
                            Ok(v) => v,
                            // The retry ran long even though the first
                            // attempt did not: same ceiling, same verdict.
                            Err(_) if resp2.truncated => {
                                return ExtractionResult::failure(
                                    format!(
                                        "retry truncated at max_tokens={} \
                                         (first attempt failed validation: {err1})",
                                        inner.max_tokens
                                    ),
                                    started,
                                    started,
                                )
                                .with_cost(cost_micro)
                                .with_failure_class(ExtractionFailureClass::Permanent);
                            }
                            Err(err2) => {
                                // Two valid round-trips that both failed schema
                                // validation is a prompt/schema mismatch, not a
                                // provider blip — retrying the same prompt won't
                                // help, so it's permanent (terminal, no retry loop).
                                // Both calls billed real spend; carry the summed
                                // cost onto the failure so the recorded cost
                                // covers both calls — else a malformed prompt
                                // burns two API calls a cycle with nothing in
                                // the audit row to show for it.
                                // Name BOTH errors. `schema validation failed
                                // twice` alone is unactionable: it says the
                                // model disagreed with the compiled schema but
                                // not on what, so an operator cannot tell a
                                // wrong prompt from a wrong schema without
                                // attaching a debugger to a production worker.
                                // Both attempts are reported because they often
                                // differ — the retry carries err1 in its prompt,
                                // so a *changed* err2 means the model moved and
                                // an *identical* one means it did not.
                                tracing::warn!(
                                    target: "brain_extractors::llm",
                                    memory_id = %format_args!("{:032x}", u128::from(mem.id)),
                                    extractor_id = extractor_id_raw,
                                    attempt1_error = %err1,
                                    attempt2_error = %err2,
                                    attempt1_len = resp1.content.len(),
                                    attempt2_len = resp2.content.len(),
                                    "llm extraction reply failed schema validation twice",
                                );
                                return ExtractionResult::failure(
                                    format!(
                                        "schema validation failed twice \
                                         (attempt 1: {err1}; attempt 2: {err2})"
                                    ),
                                    started,
                                    started,
                                )
                                .with_cost(cost_micro)
                                .with_failure_class(ExtractionFailureClass::Permanent);
                            }
                        }
                    }
                },
            };

            // ----- 5. Cache write ----------------------------------------------
            if let Some((cache, keying, keys)) = cache_entry {
                let blob = parsed.to_string().into_bytes();
                let token_count = total_tokens.try_into().unwrap_or(u32::MAX);
                if let Err(e) = cache_put(
                    cache,
                    keys,
                    keying,
                    &cache_request,
                    &blob,
                    token_count,
                    started,
                    self.cache_ttl,
                ) {
                    tracing::warn!(
                        target: "brain_extractors::llm",
                        extractor_id = extractor_id_raw,
                        error = %e,
                        "llm cache write failed; continuing",
                    );
                }
            }

            // ----- 6. Project to ExtractedItem[] -------------------------------
            let items = self.project_turn(&parsed, mem, text, offset, id_base);
            ExtractionResult::success(items, started, started).with_cost(cost_micro)
        })
    }
}

fn decode_cached(blob: &[u8]) -> Result<Value, String> {
    let s = std::str::from_utf8(blob).map_err(|e| format!("non-UTF8 blob: {e}"))?;
    serde_json::from_str::<Value>(s).map_err(|e| format!("blob json parse: {e}"))
}

fn llm_error_reason(e: &LlmError) -> String {
    if let Some(retry_after) = e.retry_after_ms() {
        format!("rate limited: retry after {retry_after} ms")
    } else {
        e.to_string()
    }
}

/// Map a transport-layer [`LlmError`] onto the tier-agnostic
/// [`ExtractionFailureClass`] the worker uses to decide a failed memory's
/// fate. A transient provider fault keeps the memory queued for a backoff
/// retry; a permanent one (bad key, no balance, malformed request) is
/// terminal so it surfaces to the operator instead of looping.
fn extraction_failure_class(e: &LlmError) -> ExtractionFailureClass {
    match e.failure_class() {
        brain_llm::FailureClass::Transient => ExtractionFailureClass::Transient,
        brain_llm::FailureClass::Permanent => ExtractionFailureClass::Permanent,
    }
}

// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests;
