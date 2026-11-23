//! Write-time HyPE generation: hypothetical-question embeddings.
//!
//! HyPE is **mandatory and always-on**. There is no config flag to
//! disable it: every shard runs it, and the credential it depends on is
//! resolved per namespace from Brain's own credential store. The generator
//! is unconditionally wired into the extractor worker at shard spawn. A
//! namespace with no registered key still writes — the LLM tier reports
//! that it could not run, rather than the write failing.
//!
//! For each freshly-encoded memory the generator asks an LLM for several
//! diverse questions whose answer is the memory, embeds each locally, and
//! both persists the vectors (`hype_question_vectors` table) and inserts
//! them into the live per-shard [`HypeHnswIndex`]. At read time the user's
//! query vector probes that pool — a hit on a stored question maps back to
//! the owning memory, bridging the query↔memory phrasing gap that the
//! direct passage embedding misses.
//!
//! Cost lands entirely here, at write time: the generation LLM call is
//! cached (keyed on the memory text) so a re-ingest is free, and its spend
//! is recorded in the `llm_spend` ledger under the HyPE stage. The embedding
//! is the same local BGE model the rest of the write path uses.

use std::sync::Arc;
use std::time::Duration;

use brain_core::MemoryId;
use brain_embed::Dispatcher;
use brain_index::HypeHnswIndex;
use brain_llm::types::SystemBlock;
use brain_llm::{CredentialOutcome, LlmCredentialResolver, LlmMessage, LlmRequest, LlmRole};
use brain_metadata::llm_cache::{LlmResponse as CachedResponse, LLM_RESPONSES_TABLE};
use brain_metadata::{
    hype_neighborhood_hash_get, hype_neighborhood_hash_put, hype_vector_put,
    hype_vectors_delete_memory, llm_spend_add, tables::llm_spend::llm_spend_stage, LlmCacheDb,
    MetadataDb,
};
use parking_lot::{Mutex, RwLock};

/// Cache namespace for HyPE generations — ASCII "HYPE". Distinct from
/// any extraction tier's id so the two never collide in the shared
/// `llm_cache.redb`.
const HYPE_CACHE_EXTRACTOR_ID: u32 = 0x4859_5045;
/// Bump to invalidate cached generations after a prompt change.
const HYPE_CACHE_VERSION: u32 = 1;
/// Cached generation lifetime — long, since the memory text is immutable.
const HYPE_CACHE_TTL: Duration = Duration::from_secs(30 * 24 * 60 * 60);

/// Hard cap on questions stored per memory. The 17-byte storage key's
/// index byte allows 256; we generate far fewer but clamp defensively so
/// a runaway LLM reply can't overflow the `u8` index.
const MAX_QUESTIONS_PER_MEMORY: usize = 16;

/// Write-time HyPE generator. One per shard; cheap to hold (`Arc`
/// handles). Constructed only when the LLM tier is provisioned and HyPE
/// is enabled — otherwise the extractor worker leaves its slot `None` and
/// skips generation entirely.
#[derive(Clone)]
pub struct HypeGenerator {
    /// Resolves the credential for the namespace a memory belongs to.
    ///
    /// Was a single `Arc<dyn LlmClient>` fixed at shard spawn. Under BYOK the
    /// key that pays for HyPE generation must be the owning tenant's — HyPE is
    /// mandatory and runs on every write, so it is the largest LLM cost on the
    /// write path and the one most visibly mis-billed if it is wrong.
    resolver: Arc<dyn LlmCredentialResolver>,
    embedder: Arc<dyn Dispatcher>,
    index: Arc<RwLock<HypeHnswIndex>>,
    metadata: Arc<MetadataDb>,
    text_dispatcher: Arc<brain_ops::index::text_indexer::MemoryTextDispatcher>,
    cache: Arc<Mutex<LlmCacheDb>>,
    /// How many questions to ask for per memory (clamped to
    /// [`MAX_QUESTIONS_PER_MEMORY`]).
    num_questions: usize,
}

/// Outcome of one memory's generation, folded into the worker's
/// per-cycle bookkeeping.
#[derive(Debug, Default, Clone)]
pub struct HypeGenOutcome {
    /// Questions embedded + persisted + inserted.
    pub questions_written: usize,
    /// LLM micro-USD spent (0 on a cache hit).
    pub cost_micro_usd: u64,
    /// Why the stage could not run, as opposed to running and finding
    /// nothing. `None` is a stage that ran.
    ///
    /// A reason rather than a flag, because a flag alone is not actionable.
    /// Every failure path here has the cause in hand and passes it to
    /// `tracing`; returning a bare `true` would leave the stage record saying
    /// a write was degraded without saying what to fix, with the one place the
    /// answer exists being a log line nobody correlates to a memory id. An
    /// `Option<String>` also makes "failed, reason unknown" unrepresentable.
    ///
    /// HyPE stays best-effort — a failure here is logged, folded into a
    /// zero-question outcome, and never fails the surrounding write. What it
    /// must not be is INVISIBLE: publishing `StageOutcome::Empty` for every
    /// zero outcome, which the encode trace maps to `Ok`, makes "the namespace
    /// has no LLM provider key" and "this text warranted no questions"
    /// byte-identical in the trace. A degraded write then looks exactly like a
    /// healthy one, which is how a sandbox ends up with entities, no
    /// statements, an empty graph, and nothing anywhere saying why.
    pub failure: Option<String>,
}

/// A HyPE generation that could not produce questions, and what the attempt cost.
#[derive(Debug, Clone)]
pub struct HypeGenFailure {
    pub reason: String,
    pub cost_micro_usd: u64,
}

impl HypeGenOutcome {
    /// Whether the stage failed. The reason is [`Self::failure`].
    #[must_use]
    pub const fn failed(&self) -> bool {
        self.failure.is_some()
    }
}

impl HypeGenerator {
    pub fn new(
        resolver: Arc<dyn LlmCredentialResolver>,
        embedder: Arc<dyn Dispatcher>,
        index: Arc<RwLock<HypeHnswIndex>>,
        metadata: Arc<MetadataDb>,
        text_dispatcher: Arc<brain_ops::index::text_indexer::MemoryTextDispatcher>,
        cache: Arc<Mutex<LlmCacheDb>>,
        num_questions: usize,
    ) -> Self {
        Self {
            resolver,
            embedder,
            index,
            metadata,
            text_dispatcher,
            cache,
            num_questions: num_questions.clamp(1, MAX_QUESTIONS_PER_MEMORY),
        }
    }

    /// Generate, embed, persist, and index hypothetical questions for one
    /// memory. Best-effort: any failure (LLM transport, empty reply,
    /// embed error, redb error) is logged and yields a zero outcome
    /// rather than failing the surrounding extraction cycle — HyPE is a
    /// recall enhancement, never a correctness dependency.
    ///
    /// `neighborhood` is a terse rendering of the typed-graph facts already
    /// known about the entities this memory mentions (their statements and
    /// relation edges). It is empty for the first memory about a subject and
    /// fills in as the graph grows. Feeding it to the generator lets the LLM
    /// write *bridge* questions that span more than this one memory — e.g.
    /// "Where did Niraj's manager work before?" when the neighborhood already
    /// records the manager and their prior employer. Those bridge questions
    /// are embedded into the same HyPE pool the read path probes, so a
    /// multi-hop query resolves to a single cheap ANN lookup with no read-side
    /// LLM call.
    pub async fn generate_for(
        &self,
        namespace: &str,
        memory_id: MemoryId,
        text: &str,
        neighborhood: &str,
    ) -> HypeGenOutcome {
        if text.trim().is_empty() {
            return HypeGenOutcome::default();
        }

        let (questions, cost_micro) = match self
            .questions_for(
                namespace,
                text,
                neighborhood,
                llm_spend_stage::HYPE_GENERATE,
            )
            .await
        {
            Ok(qs) => qs,
            Err(e) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    error = %e.reason,
                    cost_micro_usd = e.cost_micro_usd,
                    "HyPE question generation failed; skipping",
                );
                return HypeGenOutcome {
                    failure: Some(e.reason),
                    cost_micro_usd: e.cost_micro_usd,
                    questions_written: 0,
                };
            }
        };
        let nbhd_hash = input_hash(text, neighborhood);
        if questions.is_empty() {
            // The model answered for this exact input and the answer held no
            // usable question. Mark the input answered so the refresh sweep,
            // which revisits every memory each cycle, does not put the same
            // question to the model again until the input itself changes.
            if let Err(error) = self.record_answered_input(memory_id, nbhd_hash) {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    %error,
                    "HyPE could not record an answered-but-empty generation",
                );
            }
            return HypeGenOutcome {
                questions_written: 0,
                cost_micro_usd: cost_micro,
                failure: None,
            };
        }

        // Embed each question with the query transform — at read time the
        // user query is embedded the same way, so question↔query cosine
        // is in-distribution.
        let mut vectors: Vec<[f32; 384]> = Vec::with_capacity(questions.len());
        // Each question is offloaded on its own: `Dispatcher` has no batch
        // form for query embeddings, and batching here would mean re-applying
        // `BGE_QUERY_PREFIX` at the call site and forking the dispatcher's
        // query/passage cache keying. The count is clamped to
        // `MAX_QUESTIONS_PER_MEMORY`, so one offload per question is cheap and
        // yields to the reactor between questions.
        for q in &questions {
            match brain_ops::embedding::embed_query_reactor_safe(&self.embedder, q).await {
                Ok(v) => vectors.push(v),
                Err(e) => {
                    tracing::warn!(
                        target: "brain_workers::hype",
                        memory_id = ?memory_id,
                        error = %e,
                        "HyPE question embed failed; skipping this question",
                    );
                }
            }
        }
        if vectors.is_empty() {
            return HypeGenOutcome {
                questions_written: 0,
                cost_micro_usd: cost_micro,
                failure: None,
            };
        }

        // Persist first (durable source of truth), then publish to the
        // live index. A crash between the two is harmless: boot rebuilds
        // the index from the persisted rows. `replace=false`: this is the
        // first generation for the memory, so there are no prior rows to
        // clear and the points are appended to the live index.
        match self.persist(memory_id, &vectors, nbhd_hash, false) {
            Ok(()) => {}
            Err(e) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    error = %e,
                    "HyPE vector persist failed; not indexing",
                );
                return HypeGenOutcome {
                    questions_written: 0,
                    cost_micro_usd: cost_micro,
                    // Questions were generated and then lost. That is a
                    // failure, not an absence.
                    failure: Some(format!("hype vector persist failed: {e}")),
                };
            }
        }
        {
            let mut idx = self.index.write();
            for v in &vectors {
                idx.insert(memory_id, v);
            }
        }

        // Capture the generated question TEXT into this memory's durable
        // write-artifact bundle (MEMORY_INSPECT). The vectors are the
        // retrieval artifact; the question strings are otherwise discarded
        // here, so the bundle is the only place they survive for inspection.
        // Best-effort — a failure never fails HyPE generation itself.
        if let Err(e) = brain_ops::memory_artifact::merge_hype_questions(
            &self.metadata,
            memory_id,
            questions.clone(),
        ) {
            tracing::warn!(
                target: "brain_workers::hype",
                memory_id = ?memory_id,
                error = %e,
                "artifact hype-question merge failed (vectors persisted; bundle questions deferred)",
            );
        }
        let mut failure = None;
        match brain_ops::index::text_indexer::reindex_with_questions(
            &self.metadata,
            &self.text_dispatcher,
            memory_id,
            questions,
        )
        .await
        {
            Ok(brain_ops::index::text_indexer::ReindexOutcome::Dispatched) => {}
            Ok(brain_ops::index::text_indexer::ReindexOutcome::MemoryAbsent) => {
                tracing::debug!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    "HyPE lexical reindex skipped; memory row absent",
                );
            }
            Ok(brain_ops::index::text_indexer::ReindexOutcome::MemoryInactive) => {
                tracing::debug!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    "HyPE lexical reindex skipped; memory row inactive",
                );
            }
            Ok(brain_ops::index::text_indexer::ReindexOutcome::TextMissing) => {
                tracing::debug!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    "HyPE lexical reindex skipped; text row missing",
                );
            }
            Err(error) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    error = %error,
                    "HyPE lexical reindex failed",
                );
                failure = Some(format!("hype lexical reindex failed: {error}"));
            }
        }

        HypeGenOutcome {
            questions_written: vectors.len(),
            cost_micro_usd: cost_micro,
            failure,
        }
    }

    /// Regenerate a memory's HyPE questions when its typed-graph neighborhood
    /// has grown since they were last generated — the Phase-3 refresh path.
    ///
    /// The bridge questions a multi-hop read needs ("Where did Niraj's manager
    /// work before?") can only be written once the connecting facts exist, but
    /// extraction is incremental: a memory is first HyPE'd against whatever
    /// graph existed at encode time, which may be empty. This recomputes the
    /// `(text, neighborhood)` hash and, **only if it differs** from the stored
    /// one, regenerates: the LLM is called (cache-keyed on the new pair, so a
    /// genuinely-changed neighborhood misses), the new vectors **replace** the
    /// old rows (delete-then-put) and the live index points are swapped via
    /// [`HypeHnswIndex::refresh_memory`]. A matching hash is a cheap no-op (one
    /// redb point read, no LLM). Best-effort, like [`Self::generate_for`].
    pub async fn refresh_for(
        &self,
        namespace: &str,
        memory_id: MemoryId,
        text: &str,
        neighborhood: &str,
    ) -> HypeGenOutcome {
        if text.trim().is_empty() || neighborhood.trim().is_empty() {
            return HypeGenOutcome::default();
        }
        let nbhd_hash = input_hash(text, neighborhood);

        // Gate: skip unless the neighborhood actually changed. The stored hash
        // is the one that produced the memory's current questions. On a read
        // error we fall through and regenerate — correctness over a saved call.
        if let Ok(rtxn) = self.metadata.read_txn() {
            if hype_neighborhood_hash_get(&rtxn, memory_id).ok().flatten() == Some(nbhd_hash) {
                return HypeGenOutcome::default();
            }
        }

        let (questions, cost_micro) = match self
            .questions_for(namespace, text, neighborhood, llm_spend_stage::HYPE_REFRESH)
            .await
        {
            Ok(qs) => qs,
            Err(e) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    error = %e.reason,
                    cost_micro_usd = e.cost_micro_usd,
                    "HyPE refresh generation failed; keeping prior questions",
                );
                return HypeGenOutcome {
                    failure: Some(e.reason),
                    cost_micro_usd: e.cost_micro_usd,
                    questions_written: 0,
                };
            }
        };
        if questions.is_empty() {
            // The model answered for this exact input and the answer held no
            // usable question. Mark the input answered so the refresh sweep,
            // which revisits every memory each cycle, does not put the same
            // question to the model again until the input itself changes.
            if let Err(error) = self.record_answered_input(memory_id, nbhd_hash) {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    %error,
                    "HyPE could not record an answered-but-empty refresh",
                );
            }
            return HypeGenOutcome {
                questions_written: 0,
                cost_micro_usd: cost_micro,
                failure: None,
            };
        }

        let mut vectors: Vec<[f32; 384]> = Vec::with_capacity(questions.len());
        for q in &questions {
            if let Ok(v) = brain_ops::embedding::embed_query_reactor_safe(&self.embedder, q).await {
                vectors.push(v);
            }
        }
        if vectors.is_empty() {
            return HypeGenOutcome {
                questions_written: 0,
                cost_micro_usd: cost_micro,
                failure: None,
            };
        }

        // Replace prior rows (delete-then-put) and advance the stored hash in
        // one txn, then swap the live index points.
        match self.persist(memory_id, &vectors, nbhd_hash, true) {
            Ok(()) => {}
            Err(e) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    error = %e,
                    "HyPE refresh persist failed; not reindexing",
                );
                return HypeGenOutcome {
                    questions_written: 0,
                    cost_micro_usd: cost_micro,
                    failure: Some(format!("hype refresh vector persist failed: {e}")),
                };
            }
        }
        self.index.write().refresh_memory(memory_id, &vectors);

        if let Err(error) = brain_ops::memory_artifact::merge_hype_questions(
            &self.metadata,
            memory_id,
            questions.clone(),
        ) {
            tracing::warn!(
                target: "brain_workers::hype",
                memory_id = ?memory_id,
                error = %error,
                "HyPE refresh artifact merge failed",
            );
        }
        let mut failure = None;
        match brain_ops::index::text_indexer::reindex_with_questions(
            &self.metadata,
            &self.text_dispatcher,
            memory_id,
            questions,
        )
        .await
        {
            Ok(brain_ops::index::text_indexer::ReindexOutcome::Dispatched) => {}
            Ok(brain_ops::index::text_indexer::ReindexOutcome::MemoryAbsent) => {
                tracing::debug!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    "HyPE refresh lexical reindex skipped; memory row absent",
                );
            }
            Ok(brain_ops::index::text_indexer::ReindexOutcome::MemoryInactive) => {
                tracing::debug!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    "HyPE refresh lexical reindex skipped; memory row inactive",
                );
            }
            Ok(brain_ops::index::text_indexer::ReindexOutcome::TextMissing) => {
                tracing::debug!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    "HyPE refresh lexical reindex skipped; text row missing",
                );
            }
            Err(error) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    error = %error,
                    "HyPE refresh lexical reindex failed",
                );
                failure = Some(format!("hype refresh lexical reindex failed: {error}"));
            }
        }

        HypeGenOutcome {
            questions_written: vectors.len(),
            cost_micro_usd: cost_micro,
            failure,
        }
    }

    /// Persist all question vectors for a memory in one write transaction,
    /// recording the `(text, neighborhood)` hash that produced them so the
    /// refresh worker can detect a later neighborhood change. When `replace`
    /// is set, every prior question row for the memory is deleted first, so a
    /// regeneration that yields fewer questions leaves no orphan rows.
    fn persist(
        &self,
        memory_id: MemoryId,
        vectors: &[[f32; 384]],
        neighborhood_hash: [u8; 32],
        replace: bool,
    ) -> Result<(), String> {
        let wtxn = self
            .metadata
            .write_txn()
            .map_err(|e| format!("hype write_txn: {e}"))?;
        if replace {
            hype_vectors_delete_memory(&wtxn, memory_id)
                .map_err(|e| format!("hype_vectors_delete_memory: {e}"))?;
        }
        for (i, v) in vectors.iter().enumerate() {
            let idx = u8::try_from(i).map_err(|_| "hype question index overflow".to_string())?;
            hype_vector_put(&wtxn, memory_id, idx, v)
                .map_err(|e| format!("hype_vector_put: {e}"))?;
        }
        hype_neighborhood_hash_put(&wtxn, memory_id, neighborhood_hash)
            .map_err(|e| format!("hype_neighborhood_hash_put: {e}"))?;
        wtxn.commit().map_err(|e| format!("hype commit: {e}"))?;
        Ok(())
    }

    /// Record the `(text, neighborhood)` input HyPE has already answered for
    /// this memory, leaving the stored question vectors untouched.
    ///
    /// The refresh gate compares against this hash, so it marks an input as
    /// answered rather than marking a generation as successful: a completed
    /// generation that yielded no usable questions has still consumed its
    /// answer for that exact input, and asking again returns the same thing.
    /// A changed neighborhood or changed memory text produces a different
    /// hash, which reopens the gate.
    fn record_answered_input(
        &self,
        memory_id: MemoryId,
        neighborhood_hash: [u8; 32],
    ) -> Result<(), String> {
        let wtxn = self
            .metadata
            .write_txn()
            .map_err(|e| format!("hype write_txn: {e}"))?;
        hype_neighborhood_hash_put(&wtxn, memory_id, neighborhood_hash)
            .map_err(|e| format!("hype_neighborhood_hash_put: {e}"))?;
        wtxn.commit().map_err(|e| format!("hype commit: {e}"))
    }

    /// Return the generated questions and the LLM cost (0 on a cache
    /// hit). Reads the shared LLM cache first; on a miss it calls the
    /// model and writes the reply back.
    async fn questions_for(
        &self,
        namespace: &str,
        text: &str,
        neighborhood: &str,
        stage: u8,
    ) -> Result<(Vec<String>, u64), HypeGenFailure> {
        // The cache key folds in the neighborhood: the same memory text with a
        // richer graph around it should regenerate (different bridge
        // questions), so a neighborhood change must miss the cache.
        let input_hash = input_hash(text, neighborhood);

        // Resolve before touching the cache: the credential scope is part of
        // the cache key, so a lookup without it could serve a row another
        // tenant's key paid for.
        let credential = match self.resolver.client_for(namespace, None).await {
            CredentialOutcome::Ready(c) => c,
            CredentialOutcome::Missing => {
                return Err(HypeGenFailure {
                    reason: format!("hype: {}", self.resolver.missing_reason(namespace)),
                    cost_micro_usd: 0,
                });
            }
            CredentialOutcome::Unavailable => {
                return Err(HypeGenFailure {
                    reason: format!("hype: llm credential for namespace {namespace} unavailable"),
                    cost_micro_usd: 0,
                });
            }
        };
        let client = credential.client.clone();
        let model_id_hash = client.model_id_hash();
        let scope = credential.scope.get();

        if let Some(blob) = self.cache_get(input_hash, model_id_hash, scope) {
            let raw = String::from_utf8_lossy(&blob);
            return Ok((parse_questions(&raw, self.num_questions), 0));
        }

        let req = LlmRequest {
            model: client.model().to_string(),
            system_blocks: vec![SystemBlock::cached(Self::system_prompt())],
            messages: vec![LlmMessage {
                role: LlmRole::User,
                content: Self::user_prompt(text, neighborhood, self.num_questions),
            }],
            response_schema: None,
            temperature: 0.3,
            // Must cover REASONING tokens, not just the questions. 256 was
            // sized for the visible output alone; on a reasoning model the
            // budget is spent thinking before a single question is written,
            // so every call returned empty, was treated as a transient
            // hiccup, and was retried on the next cycle forever — billed
            // each time, for nothing. Unused budget is not charged, so
            // sizing this for the slower case costs nothing in the fast one.
            max_tokens: 2048,
            timeout: Duration::from_secs(30),
        };
        let resp = match client.complete(req).await {
            Ok(resp) => {
                self.record_spend(namespace, stage, resp.cost_micro_usd);
                resp
            }
            Err(e) => {
                let cost_micro_usd = e.billed_usage().map_or(0, |b| b.cost_micro_usd);
                self.record_spend(namespace, stage, cost_micro_usd);
                return Err(HypeGenFailure {
                    reason: format!("hype llm transport: {e}"),
                    cost_micro_usd,
                });
            }
        };

        let questions = parse_questions(&resp.content, self.num_questions);
        if !questions.is_empty() {
            // Cache the raw reply so a re-ingest re-parses the same text
            // for free. A parse-empty reply is not cached (it may be a
            // transient model hiccup worth retrying next time).
            self.cache_put(
                input_hash,
                model_id_hash,
                scope,
                resp.content.clone().into_bytes(),
                resp.tokens_out as u32,
            );
        }
        Ok((questions, resp.cost_micro_usd))
    }

    /// Append `micro_usd` to the durable ledger for this namespace and stage.
    ///
    /// Its own short transaction, taken after the provider call has already
    /// returned: a redb write txn held across the `.await` would hold the
    /// metadata DB's single writer for the whole provider round-trip.
    ///
    /// Best-effort — a ledger write that fails is logged and never fails the
    /// generation, matching how the rest of HyPE treats its own failures. A
    /// zero is not written: a cache hit costs nothing and an empty row is
    /// noise in the reconciliation read.
    fn record_spend(&self, namespace: &str, stage: u8, micro_usd: u64) {
        if micro_usd == 0 {
            return;
        }
        let result = (|| -> Result<(), String> {
            let wtxn = self
                .metadata
                .write_txn()
                .map_err(|e| format!("write_txn: {e}"))?;
            llm_spend_add(&wtxn, namespace, stage, micro_usd)
                .map_err(|e| format!("llm_spend_add: {e}"))?;
            wtxn.commit().map_err(|e| format!("commit: {e}"))
        })();
        if let Err(error) = result {
            tracing::warn!(
                target: "brain_workers::hype",
                namespace,
                stage,
                micro_usd,
                %error,
                "failed to persist HyPE spend",
            );
        }
    }

    fn system_prompt() -> String {
        // Stable wording: Anthropic prompt caching keys on byte-identical
        // blocks, so any drift wipes the cache.
        "You generate retrieval questions for a memory database. Given a \
short piece of text, output diverse questions that this text answers — \
the questions a user might later ask to find this exact fact. Vary the \
phrasing and angle (who/what/when/where/why/how). Output ONE question \
per line, nothing else: no numbering, no preamble, no blank lines. Each \
line must end with a question mark."
            .to_owned()
    }

    fn user_prompt(text: &str, neighborhood: &str, n: usize) -> String {
        if neighborhood.trim().is_empty() {
            return format!(
                "Write {n} diverse questions that the following text answers.\n\nText:\n{text}"
            );
        }
        // With a neighborhood present, ask for a mix: questions the text answers
        // directly, PLUS bridge questions that chain the text through the
        // connected facts (so a later multi-hop query lands on a stored
        // question). The connected facts are context only — every question must
        // still be answerable from the text together with those facts.
        format!(
            "Write {n} diverse questions answerable from the text below. Include both \
direct questions the text answers on its own AND bridge questions that combine \
the text with one or more of the connected facts to follow a chain (for example, \
asking about an attribute of a person the text links to). Resolve names fully; \
do not use pronouns.\n\nText:\n{text}\n\nConnected facts:\n{neighborhood}"
        )
    }

    fn cache_get(&self, input_hash: [u8; 32], model_id_hash: u64, scope: u64) -> Option<Vec<u8>> {
        let db = self.cache.lock();
        let rtxn = db.read_txn().ok()?;
        let t = rtxn.open_table(LLM_RESPONSES_TABLE).ok()?;
        let key = (
            input_hash,
            HYPE_CACHE_EXTRACTOR_ID,
            HYPE_CACHE_VERSION,
            model_id_hash,
            scope,
        );
        let row = t.get(&key).ok().flatten()?;
        Some(row.value().response_blob)
    }

    fn cache_put(
        &self,
        input_hash: [u8; 32],
        model_id_hash: u64,
        scope: u64,
        blob: Vec<u8>,
        tokens: u32,
    ) {
        let now_nanos = now_unix_nanos();
        let expires = now_nanos.saturating_add(HYPE_CACHE_TTL.as_nanos() as u64);
        let mut db = self.cache.lock();
        let Ok(wtxn) = db.write_txn() else {
            return;
        };
        let key = (
            input_hash,
            HYPE_CACHE_EXTRACTOR_ID,
            HYPE_CACHE_VERSION,
            model_id_hash,
            scope,
        );
        let value = CachedResponse::new(blob, now_nanos, expires, tokens, model_id_hash);
        {
            let Ok(mut t) = wtxn.open_table(LLM_RESPONSES_TABLE) else {
                return;
            };
            if t.insert(&key, &value).is_err() {
                return;
            }
        }
        let _ = wtxn.commit();
    }
}

/// Parse a newline-delimited question list, stripping common list noise
/// (numbering, bullets, surrounding quotes), dropping non-questions and
/// blanks, deduping, and clamping to `num_questions`. Newline-delimited
/// output is far more robust to parse than JSON from a small model.
fn parse_questions(raw: &str, num_questions: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for line in raw.lines() {
        let mut s = line.trim();
        // Strip leading "1.", "1)", "-", "*", "•" list markers.
        s = s.trim_start_matches(|c: char| {
            c.is_ascii_digit() || matches!(c, '.' | ')' | '-' | '*' | '•' | ' ' | '\t')
        });
        let s = s.trim().trim_matches('"').trim();
        if s.len() < 8 || !s.contains('?') {
            continue;
        }
        let key = s.to_lowercase();
        if seen.insert(key) {
            out.push(s.to_string());
        }
        if out.len() >= num_questions {
            break;
        }
    }
    out
}

/// Hash of the `(text, neighborhood)` pair. Used both as the LLM-cache key
/// (a changed neighborhood must miss the cache and regenerate) and as the
/// stored neighborhood-gate hash the refresh worker compares against. A `0x00`
/// separator keeps `(text, nbhd)` and `(text+nbhd, "")` from colliding.
fn input_hash(text: &str, neighborhood: &str) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(text.as_bytes());
    hasher.update(&[0x00]);
    hasher.update(neighborhood.as_bytes());
    *hasher.finalize().as_bytes()
}

fn now_unix_nanos() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::{input_hash, parse_questions, HypeGenerator};
    use std::sync::Arc;

    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_index::{EntityHnswParams, HypeHnswIndex};
    use brain_llm::client::LlmFuture;
    use brain_llm::types::{LlmRequest, LlmResponse};
    use brain_llm::{FixedResolver, LlmClient};
    use brain_metadata::tables::hype::HYPE_QUESTION_VECTORS_TABLE;
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::tables::text::TEXTS_TABLE;
    use brain_metadata::LlmCacheDb;
    use brain_metadata::{hype_neighborhood_hash_get, hype_neighborhood_hash_put, MetadataDb};
    use parking_lot::{Mutex, RwLock};
    use tempfile::tempdir;

    struct UnparseableClient;

    impl LlmClient for UnparseableClient {
        fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
            Box::pin(async {
                Ok(LlmResponse {
                    // Prose with no question mark: `parse_questions` drops every line,
                    // so the call was billed and yielded nothing usable.
                    content: "I cannot write questions for this text.".to_string(),
                    tokens_in: 100,
                    tokens_out: 12,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                    cost_micro_usd: 900,
                    model_version: "test-model-1".to_string(),
                    truncated: false,
                })
            })
        }

        fn model(&self) -> &str {
            "test/unparseable"
        }

        fn model_id_hash(&self) -> u64 {
            0x7465_7374
        }
    }

    struct UnreachableEmbedder;

    impl Dispatcher for UnreachableEmbedder {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(
                async move { unreachable!("the zero-question branch returns before any embed") },
            )
        }

        fn embed_batch<'a>(&'a self, _texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(
                async move { unreachable!("the zero-question branch returns before any embed") },
            )
        }

        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0u8; 16]
        }
    }

    struct QuestionClient;

    impl LlmClient for QuestionClient {
        fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
            Box::pin(async {
                Ok(LlmResponse {
                    content: "What is this memory?".to_string(),
                    tokens_in: 1,
                    tokens_out: 1,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                    cost_micro_usd: 0,
                    model_version: "test-model-1".to_string(),
                    truncated: false,
                })
            })
        }

        fn model(&self) -> &str {
            "test/questions"
        }

        fn model_id_hash(&self) -> u64 {
            0x7175_6573
        }
    }

    struct QuestionEmbedder;

    impl Dispatcher for QuestionEmbedder {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async { Ok([1.0; VECTOR_DIM]) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[1.0; VECTOR_DIM]; texts.len()]) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn fingerprint(&self) -> [u8; 16] {
            [1; 16]
        }
    }

    fn generator_with_unparseable_llm() -> (HypeGenerator, Arc<MetadataDb>, tempfile::TempDir) {
        let dir = tempdir().unwrap();
        let metadata = Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let cache = Arc::new(Mutex::new(
            LlmCacheDb::open(dir.path().join("llm_cache.redb")).unwrap(),
        ));
        let index = Arc::new(RwLock::new(
            HypeHnswIndex::new(EntityHnswParams::default_v1()).unwrap(),
        ));
        let (text_dispatcher, text_receiver) =
            brain_ops::index::text_indexer::MemoryTextDispatcher::default_channel();
        let _ = &text_receiver;
        let generator = HypeGenerator::new(
            Arc::new(FixedResolver::new(Arc::new(UnparseableClient))),
            Arc::new(UnreachableEmbedder),
            index,
            Arc::clone(&metadata),
            Arc::new(text_dispatcher),
            cache,
            4,
        );
        (generator, metadata, dir)
    }

    fn generator_with_question_llm() -> (HypeGenerator, Arc<MetadataDb>, tempfile::TempDir) {
        let dir = tempdir().unwrap();
        let metadata = Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let cache = Arc::new(Mutex::new(
            LlmCacheDb::open(dir.path().join("llm_cache.redb")).unwrap(),
        ));
        let index = Arc::new(RwLock::new(
            HypeHnswIndex::new(EntityHnswParams::default_v1()).unwrap(),
        ));
        let (text_dispatcher, text_receiver) =
            brain_ops::index::text_indexer::MemoryTextDispatcher::default_channel();
        let _ = &text_receiver;
        let generator = HypeGenerator::new(
            Arc::new(FixedResolver::new(Arc::new(QuestionClient))),
            Arc::new(QuestionEmbedder),
            index,
            Arc::clone(&metadata),
            Arc::new(text_dispatcher),
            cache,
            1,
        );
        (generator, metadata, dir)
    }

    fn seed_invalid_memory_kind(metadata: &MetadataDb, memory_id: MemoryId) {
        let mut row = MemoryMetadata::new_active(
            memory_id,
            NamespaceId(1),
            SpaceId::NIL,
            SessionId::DEFAULT,
            0,
            0,
            MemoryKind::Episodic,
            [0; 16],
            1.0,
            1,
            0,
        );
        row.kind = u8::MAX;
        let wtxn = metadata.write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&memory_id.to_be_bytes(), &row).unwrap();
            let mut texts = wtxn.open_table(TEXTS_TABLE).unwrap();
            texts
                .insert(&memory_id.to_be_bytes(), &b"memory text"[..])
                .unwrap();
        }
        wtxn.commit().unwrap();
    }

    fn replace_hype_vector_table_with_incompatible_schema(metadata: &MetadataDb) {
        let wtxn = metadata.write_txn().unwrap();
        let _ = wtxn.open_table(HYPE_QUESTION_VECTORS_TABLE).unwrap();
        assert!(wtxn.delete_table(HYPE_QUESTION_VECTORS_TABLE).unwrap());
        let wrong_table = redb::TableDefinition::<[u8; 16], [u8; 1]>::new("hype_question_vectors");
        {
            let mut table = wtxn.open_table(wrong_table).unwrap();
            table.insert(&[0; 16], &[0]).unwrap();
        }
        wtxn.commit().unwrap();
    }

    #[test]
    fn parse_strips_numbering_and_bullets() {
        let raw =
            "1. Where did Caroline move from?\n- What country is Caroline from?\n* Who is Caroline?";
        let qs = parse_questions(raw, 6);
        assert_eq!(qs.len(), 3);
        assert_eq!(qs[0], "Where did Caroline move from?");
        assert_eq!(qs[1], "What country is Caroline from?");
        assert_eq!(qs[2], "Who is Caroline?");
    }

    #[test]
    fn parse_drops_non_questions_and_blanks() {
        let raw = "Here are some questions:\n\nWhat is the capital?\nshort\nThis is a statement.";
        let qs = parse_questions(raw, 6);
        assert_eq!(qs, vec!["What is the capital?".to_string()]);
    }

    #[test]
    fn parse_dedups_and_caps() {
        let raw = "What is X?\nWhat is X?\nWho is Y?\nWhen is Z?";
        let qs = parse_questions(raw, 2);
        assert_eq!(qs.len(), 2, "capped at num_questions");
        assert_eq!(qs[0], "What is X?");
        assert_eq!(qs[1], "Who is Y?", "duplicate skipped, next distinct kept");
    }

    #[test]
    fn answered_input_hash_closes_gate_and_changes_reopen_it() {
        let dir = tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let memory_id = MemoryId::from_be_bytes([7; 16]);
        let hash = input_hash("text", "nbhd");

        let rtxn = db.read_txn().unwrap();
        assert!(hype_neighborhood_hash_get(&rtxn, memory_id)
            .unwrap()
            .is_none());
        drop(rtxn);

        let wtxn = db.write_txn().unwrap();
        hype_neighborhood_hash_put(&wtxn, memory_id, hash).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            hype_neighborhood_hash_get(&rtxn, memory_id).unwrap(),
            Some(hash)
        );
        assert_ne!(input_hash("text", "nbhd"), input_hash("text", "other nbhd"));
    }

    #[tokio::test]
    async fn generate_marks_a_billed_but_unparseable_reply_as_answered() {
        let (generator, metadata, _dir) = generator_with_unparseable_llm();
        let memory_id = MemoryId::from_be_bytes([11; 16]);
        let text = "Caroline moved to Lisbon in 2019.";
        let neighborhood = "Caroline works_at Northwind";

        // Nothing is stored yet, so a hash found afterwards can only come from
        // the call under test.
        let rtxn = metadata.read_txn().unwrap();
        assert!(hype_neighborhood_hash_get(&rtxn, memory_id)
            .unwrap()
            .is_none());
        drop(rtxn);

        let outcome = generator
            .generate_for("ns-test", memory_id, text, neighborhood)
            .await;
        assert_eq!(outcome.questions_written, 0);
        assert!(
            outcome.failure.is_none(),
            "the model answered; it just answered uselessly"
        );

        // The gate must close on an input the model has already been paid for:
        // otherwise the sweep re-asks the provider and leaks money forever.
        let rtxn = metadata.read_txn().unwrap();
        assert_eq!(
            hype_neighborhood_hash_get(&rtxn, memory_id).unwrap(),
            Some(input_hash(text, neighborhood)),
        );
    }

    #[tokio::test]
    async fn refresh_marks_a_billed_but_unparseable_reply_as_answered() {
        let (generator, metadata, _dir) = generator_with_unparseable_llm();
        let memory_id = MemoryId::from_be_bytes([12; 16]);
        let text = "Caroline moved to Lisbon in 2019.";
        let neighborhood = "Caroline works_at Northwind";

        // Nothing is stored yet, so a hash found afterwards can only come from
        // the call under test.
        let rtxn = metadata.read_txn().unwrap();
        assert!(hype_neighborhood_hash_get(&rtxn, memory_id)
            .unwrap()
            .is_none());
        drop(rtxn);

        let outcome = generator
            .refresh_for("ns-test", memory_id, text, neighborhood)
            .await;
        assert_eq!(outcome.questions_written, 0);
        assert!(
            outcome.failure.is_none(),
            "the model answered; it just answered uselessly"
        );

        // The gate must close on an input the model has already been paid for:
        // otherwise the sweep re-asks the provider and leaks money forever.
        let rtxn = metadata.read_txn().unwrap();
        assert_eq!(
            hype_neighborhood_hash_get(&rtxn, memory_id).unwrap(),
            Some(input_hash(text, neighborhood)),
        );
    }

    #[tokio::test]
    async fn generate_reports_lexical_reindex_failure_after_vectors_are_written() {
        let (generator, metadata, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([21; 16]);
        seed_invalid_memory_kind(&metadata, memory_id);

        let outcome = generator
            .generate_for("ns-test", memory_id, "A memory with a question.", "facts")
            .await;

        assert!(outcome.failed());
        assert!(outcome
            .failure
            .as_deref()
            .is_some_and(|reason| reason.contains("lexical reindex")));
        assert_ne!(outcome.questions_written, 0);
    }

    #[tokio::test]
    async fn refresh_reports_lexical_reindex_failure_after_vectors_are_written() {
        let (generator, metadata, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([22; 16]);
        seed_invalid_memory_kind(&metadata, memory_id);

        let outcome = generator
            .refresh_for(
                "ns-test",
                memory_id,
                "A memory with a question.",
                "new facts",
            )
            .await;

        assert!(outcome.failed());
        assert!(outcome
            .failure
            .as_deref()
            .is_some_and(|reason| reason.contains("refresh lexical reindex")));
        assert_ne!(outcome.questions_written, 0);
    }

    #[tokio::test]
    async fn refresh_reports_vector_persist_failure() {
        let (generator, metadata, _dir) = generator_with_question_llm();
        replace_hype_vector_table_with_incompatible_schema(&metadata);

        let outcome = generator
            .refresh_for(
                "ns-test",
                MemoryId::from_be_bytes([23; 16]),
                "A memory.",
                "facts",
            )
            .await;

        assert!(outcome.failed());
        assert!(outcome
            .failure
            .as_deref()
            .is_some_and(|reason| reason.contains("refresh vector persist")));
        assert_eq!(outcome.questions_written, 0);
    }
}
