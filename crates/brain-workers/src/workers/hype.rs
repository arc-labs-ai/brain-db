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
//! goes through the same dispatcher the rest of the write path uses, so a
//! stored question and a read-time cue land in the one bound vector space.

use std::sync::Arc;
use std::time::Duration;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_embed::Dispatcher;
use brain_index::HypeHnswIndex;
use brain_llm::types::SystemBlock;
use brain_llm::{
    CredentialOutcome, LlmCredentialResolver, LlmError, LlmMessage, LlmRequest, LlmRole,
};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::{
    hype_generation_is_current, hype_generation_put, hype_vector_put, hype_vectors_delete_memory,
    llm_spend_add, tables::llm_spend::llm_spend_stage, HypeGeneration, LlmCacheDb,
    HYPE_EXTRACTOR_VERSION,
};
use brain_metadata::{
    llm_cache_get, llm_cache_put, LlmCacheKeying, LlmCacheRequest, SubjectDataKeys,
};
use brain_ops::metrics::ExtractorMetrics;
use brain_planner::executor::context::NamespaceStores;
use brain_planner::SharedMetadataDb;
use parking_lot::{Mutex, RwLock};

use super::cycle_deadline::CycleDeadline;
use crate::context::WorkerContext;

const HYPE_CALL_TIMEOUT: Duration = Duration::from_secs(30);
const HYPE_MIN_CALL_BUDGET: Duration = Duration::from_secs(1);

#[derive(Clone, Copy)]
pub(super) struct HypeCallBudget<'a> {
    deadline: CycleDeadline,
    metrics: &'a ExtractorMetrics,
    ctx: Option<&'a WorkerContext>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HypeInterruption {
    Shutdown,
    Deferred,
    TimedOut,
}

impl<'a> HypeCallBudget<'a> {
    pub(super) fn new(
        deadline: CycleDeadline,
        metrics: &'a ExtractorMetrics,
        ctx: Option<&'a WorkerContext>,
    ) -> Self {
        Self {
            deadline,
            metrics,
            ctx,
        }
    }

    fn deadline_interruption(
        self,
        memory_id: MemoryId,
        remaining: Duration,
        interruption: HypeInterruption,
    ) -> HypeInterruption {
        let outcome = match interruption {
            HypeInterruption::Deferred => {
                self.metrics.inc_hype_deadline_deferral();
                "deferred"
            }
            HypeInterruption::TimedOut => {
                self.metrics.inc_hype_deadline_timeout();
                "timed_out"
            }
            HypeInterruption::Shutdown => return interruption,
        };
        tracing::debug!(
            target: "brain_workers::hype",
            memory_id = %format_args!("{:032x}", memory_id.raw()),
            remaining_ms = u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX),
            outcome,
            "HyPE cycle deadline interrupted work",
        );
        interruption
    }

    async fn embed(
        self,
        embedder: &Arc<dyn Dispatcher>,
        memory_id: MemoryId,
        questions: &[String],
        cost_micro_usd: u64,
    ) -> Result<Vec<[f32; VECTOR_DIM]>, HypeInterruption> {
        let remaining = self.deadline.remaining();
        let vectors = if remaining.is_zero() {
            None
        } else {
            let work = embed_questions(embedder, memory_id, questions);
            match self.ctx {
                Some(ctx) => ctx
                    .until_shutdown(glommio::timer::timeout(remaining, async { Ok(work.await) }))
                    .await
                    .ok_or(HypeInterruption::Shutdown)?
                    .ok(),
                None => Some(work.await),
            }
        };
        vectors.ok_or_else(|| {
            self.metrics.add_llm_micro_usd(cost_micro_usd);
            self.deadline_interruption(
                memory_id,
                self.deadline.remaining(),
                HypeInterruption::TimedOut,
            )
        })
    }
}

/// Cache namespace for HyPE generations — ASCII "HYPE". Distinct from
/// any extraction tier's id so the two never collide in the shared
/// `llm_cache.redb`.
const HYPE_CACHE_EXTRACTOR_ID: u32 = 0x4859_5045;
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
    /// The namespace-store resolver. Every row HyPE writes — the question
    /// vectors, the neighborhood hash, the write-artifact bundle, the
    /// lexical reindex and the spend ledger — is a tenant row in the owning
    /// namespace's own database under `ns/<id>/`, never in the shard-level
    /// store. A generator handed a single `Arc<MetadataDb>` was handed the
    /// shard store by its wiring, so its vectors landed where no read and no
    /// boot rebuild ever looks.
    ///
    /// The namespace is read off the `MemoryId` the call carries (**I1**:
    /// the id packs `namespace | space_ord | slot | version`), so resolving
    /// the store needs no registry lookup.
    stores: NamespaceStores,
    text_dispatcher: Arc<brain_ops::index::text_indexer::MemoryTextDispatcher>,
    cache: Arc<Mutex<LlmCacheDb>>,
    /// How many questions to ask for per memory (clamped to
    /// [`MAX_QUESTIONS_PER_MEMORY`]).
    num_questions: usize,
    hype_cleanup: Arc<brain_ops::handlers::HypeCleanup>,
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

async fn prepare_hype<F: std::future::Future>(
    ctx: Option<&crate::context::WorkerContext>,
    work: F,
) -> Option<F::Output> {
    match ctx {
        Some(ctx) => ctx.until_shutdown(work).await,
        None => Some(work.await),
    }
}

impl HypeGenerator {
    pub fn new(
        resolver: Arc<dyn LlmCredentialResolver>,
        embedder: Arc<dyn Dispatcher>,
        index: Arc<RwLock<HypeHnswIndex>>,
        stores: NamespaceStores,
        text_dispatcher: Arc<brain_ops::index::text_indexer::MemoryTextDispatcher>,
        cache: Arc<Mutex<LlmCacheDb>>,
        num_questions: usize,
    ) -> Self {
        Self::new_with_hype_cleanup(
            resolver,
            embedder,
            index,
            stores,
            text_dispatcher,
            cache,
            num_questions,
            Arc::default(),
        )
    }

    pub fn new_with_hype_cleanup(
        resolver: Arc<dyn LlmCredentialResolver>,
        embedder: Arc<dyn Dispatcher>,
        index: Arc<RwLock<HypeHnswIndex>>,
        stores: NamespaceStores,
        text_dispatcher: Arc<brain_ops::index::text_indexer::MemoryTextDispatcher>,
        cache: Arc<Mutex<LlmCacheDb>>,
        num_questions: usize,
        hype_cleanup: Arc<brain_ops::handlers::HypeCleanup>,
    ) -> Self {
        Self {
            resolver,
            embedder,
            index,
            stores,
            text_dispatcher,
            cache,
            num_questions: num_questions.clamp(1, MAX_QUESTIONS_PER_MEMORY),
            hype_cleanup,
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
    pub(super) async fn generate_for(
        &self,
        namespace: &str,
        memory_id: MemoryId,
        text: &str,
        neighborhood: &str,
        budget: HypeCallBudget<'_>,
    ) -> Result<HypeGenOutcome, HypeInterruption> {
        if text.trim().is_empty() {
            return Ok(HypeGenOutcome::default());
        }
        let store = match self.stores.get(memory_id.namespace()) {
            Ok(store) => store,
            Err(error) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    %error,
                    "HyPE could not open the owning namespace's store; skipping",
                );
                return Ok(HypeGenOutcome {
                    questions_written: 0,
                    cost_micro_usd: 0,
                    failure: Some(format!("hype namespace store unopenable: {error}")),
                });
            }
        };

        let (questions, cost_micro) = match prepare_hype(
            budget.ctx,
            self.questions_for(
                &store,
                memory_id,
                namespace,
                text,
                neighborhood,
                llm_spend_stage::HYPE_GENERATE,
                budget,
            ),
        )
        .await
        .ok_or(HypeInterruption::Shutdown)??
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
                return Ok(HypeGenOutcome {
                    failure: Some(e.reason),
                    cost_micro_usd: e.cost_micro_usd,
                    questions_written: 0,
                });
            }
        };
        let nbhd_hash = input_hash(text, neighborhood);
        if questions.is_empty() {
            // The model answered for this exact input and the answer held no
            // usable question. Mark the input answered so the refresh sweep,
            // which revisits every memory each cycle, does not put the same
            // question to the model again until the input itself changes.
            if let Err(error) = self.record_answered_input(&store, memory_id, nbhd_hash) {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    %error,
                    "HyPE could not record an answered-but-empty generation",
                );
            }
            return Ok(HypeGenOutcome {
                questions_written: 0,
                cost_micro_usd: cost_micro,
                failure: None,
            });
        }

        // Embed every question with the query transform — at read time the
        // user query is embedded the same way, so question↔query cosine
        // is in-distribution.
        let vectors = budget
            .embed(&self.embedder, memory_id, &questions, cost_micro)
            .await?;
        if vectors.is_empty() {
            return Ok(HypeGenOutcome {
                questions_written: 0,
                cost_micro_usd: cost_micro,
                failure: None,
            });
        }

        // Persist first (durable source of truth), then publish to the
        // live index. A crash between the two is harmless: boot rebuilds
        // the index from the persisted rows. `replace=false`: this is the
        // first generation for the memory, so there are no prior rows to
        // clear and the points are appended to the live index.
        match Self::persist(&store, memory_id, &vectors, nbhd_hash, false) {
            Ok(()) => {}
            Err(e) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    error = %e,
                    "HyPE vector persist failed; not indexing",
                );
                return Ok(HypeGenOutcome {
                    questions_written: 0,
                    cost_micro_usd: cost_micro,
                    // Questions were generated and then lost. That is a
                    // failure, not an absence.
                    failure: Some(format!("hype vector persist failed: {e}")),
                });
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
        if let Err(e) =
            brain_ops::memory_artifact::merge_hype_questions(&store, memory_id, questions.clone())
        {
            tracing::warn!(
                target: "brain_workers::hype",
                memory_id = ?memory_id,
                error = %e,
                "artifact hype-question merge failed (vectors persisted; bundle questions deferred)",
            );
        }
        let mut failure = None;
        match brain_ops::index::text_indexer::reindex_with_questions(
            &store,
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

        Ok(HypeGenOutcome {
            questions_written: vectors.len(),
            cost_micro_usd: cost_micro,
            failure,
        })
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
    pub(super) async fn refresh_for(
        &self,
        namespace: &str,
        memory_id: MemoryId,
        text: &str,
        neighborhood: &str,
        budget: HypeCallBudget<'_>,
    ) -> Result<HypeGenOutcome, HypeInterruption> {
        if text.trim().is_empty() || neighborhood.trim().is_empty() {
            return Ok(HypeGenOutcome::default());
        }
        let store = match self.stores.get(memory_id.namespace()) {
            Ok(store) => store,
            Err(error) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    %error,
                    "HyPE refresh could not open the owning namespace's store; skipping",
                );
                return Ok(HypeGenOutcome {
                    questions_written: 0,
                    cost_micro_usd: 0,
                    failure: Some(format!("hype namespace store unopenable: {error}")),
                });
            }
        };
        let nbhd_hash = input_hash(text, neighborhood);

        // Gate: the stored questions are kept only when the memory's generation
        // record names BOTH the extractor version running now and this exact
        // `(text, neighborhood)` hash. A changed memory, a changed neighborhood
        // and a bumped extractor version each reopen the gate and re-run the
        // generator. The record is read out of the AID CACHE — the same file as
        // the vectors it gates, so a dropped cache reopens the gate instead of
        // locking it shut. A read error regenerates: correctness over a saved
        // call. A cold cache holds no record, so nothing is skipped.
        if let Some(aids) = store.aids() {
            if let Ok(rtxn) = aids.read_txn() {
                if hype_generation_is_current(&rtxn, memory_id, nbhd_hash).unwrap_or(false) {
                    return Ok(HypeGenOutcome::default());
                }
            }
        }

        let (questions, cost_micro) = match prepare_hype(
            budget.ctx,
            self.questions_for(
                &store,
                memory_id,
                namespace,
                text,
                neighborhood,
                llm_spend_stage::HYPE_REFRESH,
                budget,
            ),
        )
        .await
        .ok_or(HypeInterruption::Shutdown)??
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
                return Ok(HypeGenOutcome {
                    failure: Some(e.reason),
                    cost_micro_usd: e.cost_micro_usd,
                    questions_written: 0,
                });
            }
        };
        if questions.is_empty() {
            // The model answered for this exact input and the answer held no
            // usable question. Mark the input answered so the refresh sweep,
            // which revisits every memory each cycle, does not put the same
            // question to the model again until the input itself changes.
            if let Err(error) = self.record_answered_input(&store, memory_id, nbhd_hash) {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    %error,
                    "HyPE could not record an answered-but-empty refresh",
                );
            }
            return Ok(HypeGenOutcome {
                questions_written: 0,
                cost_micro_usd: cost_micro,
                failure: None,
            });
        }

        let vectors = budget
            .embed(&self.embedder, memory_id, &questions, cost_micro)
            .await?;
        if vectors.is_empty() {
            return Ok(HypeGenOutcome {
                questions_written: 0,
                cost_micro_usd: cost_micro,
                failure: None,
            });
        }

        let job_store = Arc::clone(&store);
        let index = Arc::clone(&self.index);
        if budget.deadline.expired() {
            return Err(budget.deadline_interruption(
                memory_id,
                Duration::ZERO,
                HypeInterruption::Deferred,
            ));
        }
        let replacement = self
            .hype_cleanup
            .run(move || {
                {
                    let rtxn = job_store.read_txn().map_err(|e| e.to_string())?;
                    let memories = rtxn.open_table(MEMORIES_TABLE).map_err(|e| e.to_string())?;
                    let row = memories
                        .get(&memory_id.to_be_bytes())
                        .map_err(|e| e.to_string())?;
                    if !row.is_some_and(|row| row.value().is_active()) {
                        return Ok(None);
                    }
                }
                Self::persist(&job_store, memory_id, &vectors, nbhd_hash, true)?;
                index.write().refresh_memory(memory_id, &vectors);
                Ok::<_, String>(Some(vectors.len()))
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|result| result);
        let questions_written = match replacement {
            Ok(Some(count)) => count,
            Ok(None) => {
                return Ok(HypeGenOutcome {
                    questions_written: 0,
                    cost_micro_usd: cost_micro,
                    failure: None,
                });
            }
            Err(e) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = %format_args!("{:032x}", memory_id.raw()),
                    error = %e,
                    "HyPE refresh persist failed; not reindexing",
                );
                return Ok(HypeGenOutcome {
                    questions_written: 0,
                    cost_micro_usd: cost_micro,
                    failure: Some(format!("hype refresh vector persist failed: {e}")),
                });
            }
        };

        if let Err(error) =
            brain_ops::memory_artifact::merge_hype_questions(&store, memory_id, questions.clone())
        {
            tracing::warn!(
                target: "brain_workers::hype",
                memory_id = ?memory_id,
                error = %error,
                "HyPE refresh artifact merge failed",
            );
        }
        let mut failure = None;
        match brain_ops::index::text_indexer::reindex_with_questions(
            &store,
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

        Ok(HypeGenOutcome {
            questions_written,
            cost_micro_usd: cost_micro,
            failure,
        })
    }

    /// Persist all question vectors for a memory in one write transaction,
    /// recording the `(text, neighborhood)` hash that produced them so the
    /// refresh worker can detect a later neighborhood change. When `replace`
    /// is set, every prior question row for the memory is deleted first, so a
    /// regeneration that yields fewer questions leaves no orphan rows.
    fn persist(
        store: &SharedMetadataDb,
        memory_id: MemoryId,
        vectors: &[[f32; VECTOR_DIM]],
        neighborhood_hash: [u8; 32],
        replace: bool,
    ) -> Result<(), String> {
        // No cache, nothing persisted: the questions stay in the live HNSW for
        // this run and are regenerated after a restart. §4a's aids are never
        // authoritative, so this is a cost in ranking and never in answers.
        let Some(aids) = store.aids() else {
            return Ok(());
        };
        let wtxn = aids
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
        hype_generation_put(&wtxn, memory_id, HypeGeneration::current(neighborhood_hash))
            .map_err(|e| format!("hype_generation_put: {e}"))?;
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
        store: &SharedMetadataDb,
        memory_id: MemoryId,
        neighborhood_hash: [u8; 32],
    ) -> Result<(), String> {
        let Some(aids) = store.aids() else {
            return Ok(());
        };
        let wtxn = aids
            .write_txn()
            .map_err(|e| format!("hype write_txn: {e}"))?;
        hype_generation_put(&wtxn, memory_id, HypeGeneration::current(neighborhood_hash))
            .map_err(|e| format!("hype_generation_put: {e}"))?;
        wtxn.commit().map_err(|e| format!("hype commit: {e}"))
    }

    /// Return the generated questions and the LLM cost (0 on a cache
    /// hit). Reads the shared LLM cache first; on a miss it calls the
    /// model and writes the reply back.
    #[allow(clippy::too_many_arguments)]
    async fn questions_for(
        &self,
        store: &SharedMetadataDb,
        memory_id: MemoryId,
        namespace: &str,
        text: &str,
        neighborhood: &str,
        stage: u8,
        budget: HypeCallBudget<'_>,
    ) -> Result<Result<(Vec<String>, u64), HypeGenFailure>, HypeInterruption> {
        // The cache key folds in the neighborhood: the same memory text with a
        // richer graph around it should regenerate (different bridge
        // questions), so a neighborhood change must miss the cache.
        let input_hash = input_hash(text, neighborhood);

        // Resolve the credential first: with none there is no model to ask, and
        // nothing a cache could usefully answer.
        let credential = match self.resolver.client_for(namespace, None).await {
            CredentialOutcome::Ready(c) => c,
            CredentialOutcome::Missing => {
                return Ok(Err(HypeGenFailure {
                    reason: format!("hype: {}", self.resolver.missing_reason(namespace)),
                    cost_micro_usd: 0,
                }));
            }
            CredentialOutcome::Unavailable => {
                return Ok(Err(HypeGenFailure {
                    reason: format!("hype: llm credential for namespace {namespace} unavailable"),
                    cost_micro_usd: 0,
                }));
            }
        };
        let client = credential.client.clone();
        let model_id_hash = client.model_id_hash();

        // The cache holds the generation sealed under the memory's own subject
        // key, because the questions quote the text. A memory naming no subject
        // is not cached.
        let cache_entry = cache_keying(store, memory_id);
        let cache_request = cache_request(&input_hash, model_id_hash);
        if let Some(blob) = cache_entry
            .as_ref()
            .and_then(|keying| self.cache_get(store, keying, &cache_request))
        {
            let raw = String::from_utf8_lossy(&blob);
            return Ok(Ok((parse_questions(&raw, self.num_questions), 0)));
        }

        let remaining = budget.deadline.remaining();
        if remaining < HYPE_MIN_CALL_BUDGET {
            return Err(budget.deadline_interruption(
                memory_id,
                remaining,
                HypeInterruption::Deferred,
            ));
        }
        let model = client.model().to_string();
        let system_blocks = vec![SystemBlock::cached(Self::system_prompt())];
        let messages = vec![LlmMessage {
            role: LlmRole::User,
            content: Self::user_prompt(text, neighborhood, self.num_questions),
        }];
        let remaining = budget.deadline.remaining();
        if remaining.is_zero() {
            return Err(budget.deadline_interruption(
                memory_id,
                remaining,
                HypeInterruption::Deferred,
            ));
        }
        let cycle_limited = remaining <= HYPE_CALL_TIMEOUT;
        let req = LlmRequest {
            model,
            system_blocks,
            messages,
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
            timeout: HYPE_CALL_TIMEOUT.min(remaining),
        };
        let resp = match client.complete(req).await {
            Err(LlmError::Timeout) if cycle_limited => {
                return Err(budget.deadline_interruption(
                    memory_id,
                    budget.deadline.remaining(),
                    HypeInterruption::TimedOut,
                ));
            }
            Ok(resp) => {
                self.record_spend(store, namespace, stage, resp.cost_micro_usd);
                resp
            }
            Err(e) => {
                let cost_micro_usd = e.billed_usage().map_or(0, |b| b.cost_micro_usd);
                self.record_spend(store, namespace, stage, cost_micro_usd);
                return Ok(Err(HypeGenFailure {
                    reason: format!("hype llm transport: {e}"),
                    cost_micro_usd,
                }));
            }
        };

        let questions = parse_questions(&resp.content, self.num_questions);
        if !questions.is_empty() {
            // Cache the raw reply so a re-ingest re-parses the same text
            // for free. A parse-empty reply is not cached (it may be a
            // transient model hiccup worth retrying next time).
            if let Some(keying) = cache_entry.as_ref() {
                self.cache_put(
                    store,
                    keying,
                    &cache_request,
                    resp.content.as_bytes(),
                    resp.tokens_out as u32,
                );
            }
        }
        Ok(Ok((questions, resp.cost_micro_usd)))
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
    fn record_spend(&self, store: &SharedMetadataDb, namespace: &str, stage: u8, micro_usd: u64) {
        if micro_usd == 0 {
            return;
        }
        let result = (|| -> Result<(), String> {
            let wtxn = store.write_txn().map_err(|e| format!("write_txn: {e}"))?;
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

    fn cache_get(
        &self,
        store: &SharedMetadataDb,
        keying: &LlmCacheKeying,
        request: &LlmCacheRequest<'_>,
    ) -> Option<Vec<u8>> {
        let keys = store.entity_keys().ok()?;
        let db = self.cache.lock();
        let rtxn = db.read_txn().ok()?;
        llm_cache_get(&rtxn, Some(keys as &dyn SubjectDataKeys), keying, request).into_hit()
    }

    fn cache_put(
        &self,
        store: &SharedMetadataDb,
        keying: &LlmCacheKeying,
        request: &LlmCacheRequest<'_>,
        blob: &[u8],
        tokens: u32,
    ) {
        let Ok(keys) = store.entity_keys() else {
            return;
        };
        let mut db = self.cache.lock();
        let Ok(wtxn) = db.write_txn() else {
            return;
        };
        let written = llm_cache_put(
            &wtxn,
            Some(keys as &dyn SubjectDataKeys),
            keying,
            request,
            blob,
            tokens,
            now_unix_nanos(),
            HYPE_CACHE_TTL,
        );
        if written.is_ok() {
            let _ = wtxn.commit();
        }
    }
}

/// The cache request for one HyPE generation.
///
/// Its version component is [`HYPE_EXTRACTOR_VERSION`], the same number that
/// stamps the stored generation record: one constant serves the generation gate
/// and the response cache, so a bump reopens the gate and misses the cache
/// together and the two cannot name different generators. Both the read and the
/// write of the cache go through here, so neither can key on anything else.
fn cache_request(input_hash: &[u8; 32], model_id_hash: u64) -> LlmCacheRequest<'_> {
    LlmCacheRequest {
        extractor_id: HYPE_CACHE_EXTRACTOR_ID,
        extractor_version: HYPE_EXTRACTOR_VERSION,
        model_id: model_id_hash,
        content: input_hash,
    }
}

/// What the sealed cache keys one memory's HyPE generation by, read off the
/// memory's own committed row. `None` when the row is absent or names no
/// subject: such a memory is not cached.
fn cache_keying(store: &SharedMetadataDb, memory_id: MemoryId) -> Option<LlmCacheKeying> {
    let rtxn = store.read_txn().ok()?;
    LlmCacheKeying::of_memory(&rtxn, memory_id).ok()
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
/// (a changed neighborhood must miss the cache and regenerate) and as the input
/// half of the stored generation record the refresh gate compares against. A
/// `0x00` separator keeps `(text, nbhd)` and `(text+nbhd, "")` from colliding.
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

/// Embed a memory's questions, as one pass when the provider takes the batch.
///
/// A batch is one fate: a provider that cannot answer every row fails the
/// whole set, so a refused batch is retried one question at a time and a
/// single refused question then costs only itself. Questions that do not
/// embed are absent from the result, so the caller reads its length rather
/// than assuming one vector per question.
async fn embed_questions(
    embedder: &Arc<dyn Dispatcher>,
    memory_id: MemoryId,
    questions: &[String],
) -> Vec<[f32; VECTOR_DIM]> {
    match brain_ops::embedding::embed_query_batch_reactor_safe(embedder, questions.to_vec()).await {
        Ok(vectors) => return vectors,
        Err(error) => {
            tracing::warn!(
                target: "brain_workers::hype",
                memory_id = ?memory_id,
                %error,
                "HyPE question batch refused; embedding one question at a time",
            );
        }
    }
    let mut vectors: Vec<[f32; VECTOR_DIM]> = Vec::with_capacity(questions.len());
    for question in questions {
        match brain_ops::embedding::embed_query_reactor_safe(embedder, question).await {
            Ok(vector) => vectors.push(vector),
            Err(error) => {
                tracing::warn!(
                    target: "brain_workers::hype",
                    memory_id = ?memory_id,
                    %error,
                    "HyPE question embed failed; skipping this question",
                );
            }
        }
    }
    vectors
}

#[cfg(test)]
mod tests {
    use super::{
        cache_request, input_hash, parse_questions, CycleDeadline, HypeCallBudget, HypeGenerator,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, VECTOR_DIM};
    use brain_embed::Dispatcher;
    use brain_index::{EntityHnswParams, HypeHnswIndex};
    use brain_llm::client::LlmFuture;
    use brain_llm::types::{LlmRequest, LlmResponse};
    use brain_llm::{FixedResolver, LlmClient};
    use brain_metadata::aids::tables::HYPE_QUESTION_VECTORS_TABLE;
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::LlmCacheDb;
    use brain_metadata::{
        hype_generation_get, hype_generation_put, HypeGeneration, MetadataDb,
        HYPE_EXTRACTOR_VERSION,
    };
    use brain_ops::metrics::ExtractorMetrics;
    use brain_planner::executor::context::NamespaceStores;
    use parking_lot::{Mutex, RwLock};
    use tempfile::tempdir;

    fn test_budget(metrics: &ExtractorMetrics) -> HypeCallBudget<'_> {
        HypeCallBudget::new(
            CycleDeadline::new(Instant::now(), Duration::from_secs(60)),
            metrics,
            None,
        )
    }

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
    #[derive(Default)]
    struct DeadlineOverrunningQuestionClient {
        replied: AtomicBool,
    }

    impl LlmClient for DeadlineOverrunningQuestionClient {
        fn complete<'a>(&'a self, request: LlmRequest) -> LlmFuture<'a> {
            Box::pin(async move {
                tokio::time::sleep(request.timeout + Duration::from_millis(10)).await;
                self.replied.store(true, Ordering::Relaxed);
                QuestionClient.complete(request).await
            })
        }

        fn model(&self) -> &str {
            QuestionClient.model()
        }

        fn model_id_hash(&self) -> u64 {
            QuestionClient.model_id_hash()
        }
    }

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

    /// Holds one tenant's credential and nothing else. A generation that reaches
    /// any other namespace resolves Missing, which is what a tenant's key being
    /// asked for under the system namespace looks like in production.
    struct TenantOnlyResolver {
        namespace: &'static str,
    }

    impl brain_llm::LlmCredentialResolver for TenantOnlyResolver {
        fn client_for<'a>(
            &'a self,
            namespace: &'a str,
            _preferred_model: Option<&'a str>,
        ) -> brain_llm::CredentialFuture<'a> {
            let serves = namespace == self.namespace;
            Box::pin(async move {
                if serves {
                    brain_llm::CredentialOutcome::Ready(brain_llm::ResolvedCredential {
                        client: Arc::new(QuestionClient) as Arc<dyn LlmClient>,
                        scope: brain_llm::CredentialScope::HOUSE,
                    })
                } else {
                    brain_llm::CredentialOutcome::Missing
                }
            })
        }

        fn can_serve(&self, namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
            Some(namespace == self.namespace)
        }

        fn missing_reason(&self, namespace: &str) -> String {
            format!("namespace `{namespace}` has no LLM provider credential")
        }
    }

    #[derive(Default)]
    struct HangingEmbedder(std::sync::atomic::AtomicUsize);

    impl Dispatcher for HangingEmbedder {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(std::future::pending())
        }

        fn embed_batch<'a>(&'a self, _texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Box::pin(std::future::pending())
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    #[test]
    fn hype_generate_times_out_while_embedding() {
        let (mut generator, _stores, _dir) = generator_with_question_llm();
        let embedder = Arc::new(HangingEmbedder::default());
        generator.embedder = embedder.clone();
        let fixture_dir = tempdir().unwrap();
        let fixture =
            crate::test_support::shard_fixture(fixture_dir.path(), Arc::new(QuestionEmbedder));
        let ctx = crate::context::WorkerContext {
            ops: std::rc::Rc::new(
                brain_ops::test_support::ops_context_for_tests_owning_tempdir(fixture.executor),
            ),
            shutdown: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        glommio::LocalExecutor::default().run(async {
            let memory_id = MemoryId::from_be_bytes([31; 16]);
            let metrics = ExtractorMetrics::new();
            let started = Instant::now();
            let duration = Duration::from_secs(2);
            let limit = duration + Duration::from_millis(500);
            let deadline = CycleDeadline::new(started, duration);
            let result = glommio::timer::timeout(limit, async {
                Ok(generator
                    .generate_for(
                        "ns-test",
                        memory_id,
                        "A memory with a question.",
                        "facts",
                        HypeCallBudget::new(deadline, &metrics, Some(&ctx)),
                    )
                    .await)
            })
            .await
            .expect("generation must end at the cycle deadline");
            assert!(matches!(result, Err(super::HypeInterruption::TimedOut)));
            assert!(deadline.expired());
            assert!(started.elapsed() < limit);
            assert_eq!(embedder.0.load(std::sync::atomic::Ordering::Relaxed), 1);
            let metrics = metrics.snapshot();
            assert_eq!(metrics.hype_deadline_timeouts_total, 1);
            assert_eq!(metrics.hype_deadline_deferrals_total, 0);
        });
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

    /// The generator plus the resolver it writes through. A test resolves
    /// its own store with `stores.get(memory_id.namespace())` — the store
    /// the generator must have chosen for that memory, which is the whole
    /// property here: the shard-level store is not among them.
    fn generator_with_unparseable_llm() -> (HypeGenerator, NamespaceStores, tempfile::TempDir) {
        let dir = tempdir().unwrap();
        let shard: brain_planner::SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let stores = NamespaceStores::new(shard, dir.path().to_path_buf()).with_key_sources(
            Arc::new(brain_planner::executor::context::FixtureKeySources),
        );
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
            stores.clone(),
            Arc::new(text_dispatcher),
            cache,
            4,
        );
        (generator, stores, dir)
    }

    /// The generator plus the resolver it writes through. A test resolves
    /// its own store with `stores.get(memory_id.namespace())` — the store
    /// the generator must have chosen for that memory, which is the whole
    /// property here: the shard-level store is not among them.
    fn generator_with_question_llm() -> (HypeGenerator, NamespaceStores, tempfile::TempDir) {
        generator_with_client(Arc::new(QuestionClient))
    }

    fn generator_with_client(
        client: Arc<dyn LlmClient>,
    ) -> (HypeGenerator, NamespaceStores, tempfile::TempDir) {
        let dir = tempdir().unwrap();
        let shard: brain_planner::SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let stores = NamespaceStores::new(shard, dir.path().to_path_buf()).with_key_sources(
            Arc::new(brain_planner::executor::context::FixtureKeySources),
        );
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
            Arc::new(FixedResolver::new(client)),
            Arc::new(QuestionEmbedder),
            index,
            stores.clone(),
            Arc::new(text_dispatcher),
            cache,
            1,
        );
        (generator, stores, dir)
    }

    /// A generator whose only credential belongs to `tenant`.
    fn generator_for_tenant_only(
        tenant: &'static str,
    ) -> (HypeGenerator, NamespaceStores, tempfile::TempDir) {
        let dir = tempdir().unwrap();
        let shard: brain_planner::SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let stores = NamespaceStores::new(shard, dir.path().to_path_buf()).with_key_sources(
            Arc::new(brain_planner::executor::context::FixtureKeySources),
        );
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
            Arc::new(TenantOnlyResolver { namespace: tenant }),
            Arc::new(QuestionEmbedder),
            index,
            stores.clone(),
            Arc::new(text_dispatcher),
            cache,
            1,
        );
        (generator, stores, dir)
    }

    /// A generation is billed to the namespace it is handed, and to no other.
    /// The tenant's namespace resolves the tenant's credential; the system
    /// namespace resolves nothing and the stage reports why.
    #[tokio::test]
    async fn generation_resolves_the_credential_of_the_namespace_it_is_handed() {
        let (generator, _stores, _dir) = generator_for_tenant_only("support_copilot");
        let memory_id = MemoryId::from_be_bytes([31; 16]);
        let text = "Caroline moved to Lisbon in 2019.";

        let served = generator
            .generate_for(
                "support_copilot",
                memory_id,
                text,
                "facts",
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();
        assert!(
            !served.failed(),
            "the tenant's own namespace resolves the tenant's credential: {:?}",
            served.failure,
        );
        assert!(served.questions_written > 0);

        let refused = generator
            .generate_for(
                "brain",
                MemoryId::from_be_bytes([32; 16]),
                text,
                "facts",
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();
        let reason = refused
            .failure
            .expect("the system namespace holds no credential");
        assert!(
            reason.contains("brain"),
            "the refusal names the namespace that was asked for: {reason}",
        );
    }

    fn seed_invalid_memory_kind(metadata: &MetadataDb, memory_id: MemoryId) {
        seed_active_memory(metadata, memory_id, Some(u8::MAX));
    }

    fn seed_active_memory(metadata: &MetadataDb, memory_id: MemoryId, raw_kind: Option<u8>) {
        let mut row = MemoryMetadata::new_active(
            memory_id,
            NamespaceId(1),
            SpaceId::NIL,
            SessionId::DEFAULT,
            0,
            0,
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            1.0,
            1,
            0,
        );
        if let Some(kind) = raw_kind {
            row.kind = kind;
        }
        let wtxn = metadata.write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&memory_id.to_be_bytes(), &row).unwrap();
        }
        {
            brain_metadata::tables::memory_payload::put_text_self_scoped(
                &wtxn,
                Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
                memory_id,
                b"memory text",
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// A memory row that names a subject, with that subject's data key minted in
    /// the store's own key source: what a first-party write leaves behind.
    fn seed_memory_naming_a_subject(metadata: &MetadataDb, memory_id: MemoryId) {
        use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
        let row = MemoryMetadata::new_active(
            memory_id,
            NamespaceId(1),
            SpaceId::NIL,
            SessionId::DEFAULT,
            0,
            0,
            Some(brain_metadata::tables::memory::MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            1.0,
            1,
            0,
        );
        let wtxn = metadata.write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&memory_id.to_be_bytes(), &row).unwrap();
        }
        wtxn.commit().unwrap();
        // The store's key source mints a subject's data key at its first seal.
        metadata
            .entity_keys()
            .unwrap()
            .seal_subject_payload(
                FIXTURE_SUBJECT,
                &brain_metadata::RowAad::new("ns-test".into(), "probe".into(), "probe"),
                b"mint",
            )
            .unwrap();
    }

    /// A generation quotes the memory it came from, so it is cached sealed
    /// under that memory's subject key and is not readable from the cache file.
    #[tokio::test]
    async fn a_generation_is_cached_sealed_under_the_memorys_subject() {
        use redb::ReadableTableMetadata;
        let (generator, stores, dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([31; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        seed_memory_naming_a_subject(&metadata, memory_id);

        let outcome = generator
            .generate_for(
                "ns-test",
                memory_id,
                "A memory with a question.",
                "facts",
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();
        assert_ne!(outcome.questions_written, 0);

        let sealed_rows = {
            let db = generator.cache.lock();
            let rtxn = db.read_txn().unwrap();
            rtxn.open_table(brain_metadata::llm_cache::scoped::LLM_RESPONSES_SEALED_TABLE)
                .unwrap()
                .len()
                .unwrap()
        };
        assert_eq!(
            sealed_rows, 1,
            "the generation was cached under the subject"
        );

        let needle = b"What is this memory?";
        let raw = std::fs::read(dir.path().join("llm_cache.redb")).unwrap();
        assert!(
            !raw.windows(needle.len()).any(|w| w == needle),
            "the cached generation must not be readable from the cache file",
        );
    }

    /// A memory naming no subject is not cached: an entry no subject's erasure
    /// could reach is one the engine declines to create.
    #[tokio::test]
    async fn a_generation_for_a_memory_naming_no_subject_is_not_cached() {
        use redb::ReadableTableMetadata;
        let (generator, stores, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([32; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        seed_invalid_memory_kind(&metadata, memory_id);

        let _ = generator
            .generate_for(
                "ns-test",
                memory_id,
                "A memory with a question.",
                "facts",
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();

        let db = generator.cache.lock();
        let rtxn = db.read_txn().unwrap();
        let rows = rtxn
            .open_table(brain_metadata::llm_cache::scoped::LLM_RESPONSES_SEALED_TABLE)
            .unwrap()
            .len()
            .unwrap();
        assert_eq!(rows, 0, "nothing was cached for a subject-less memory");
    }

    /// The aid cache a namespace store opened beside itself. Every store this
    /// module's tests use is a real per-namespace store, so it has one.
    fn aids(metadata: &MetadataDb) -> &brain_metadata::AidsCache {
        metadata
            .aids()
            .expect("a namespace store opens its aid cache beside the row store")
    }

    fn replace_hype_vector_table_with_incompatible_schema(metadata: &MetadataDb) {
        let wtxn = aids(metadata).write_txn().unwrap();
        let inner = wtxn.inner();
        let _ = inner.open_table(HYPE_QUESTION_VECTORS_TABLE).unwrap();
        assert!(inner.delete_table(HYPE_QUESTION_VECTORS_TABLE).unwrap());
        let wrong_table = redb::TableDefinition::<[u8; 16], [u8; 1]>::new("hype_question_vectors");
        {
            let mut table = inner.open_table(wrong_table).unwrap();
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

    /// One number serves the generation gate and the LLM response cache, so the
    /// two cannot name different generators. A version that reopened the gate
    /// while the cache still answered from the previous generator's reply would
    /// hand the new version the old version's questions and bill nothing for
    /// it, which is a bump that silently did not happen.
    #[test]
    fn one_extractor_version_serves_both_the_gate_and_the_llm_cache_key() {
        let request = cache_request(&[3u8; 32], 7);
        assert_eq!(
            request.extractor_version, HYPE_EXTRACTOR_VERSION,
            "the cache request's version component IS the extractor version",
        );
        assert_eq!(
            HypeGeneration::current([3u8; 32]).extractor_version,
            request.extractor_version,
            "and it is the same number the stored generation record carries",
        );
    }

    #[test]
    fn answered_input_hash_closes_gate_and_changes_reopen_it() {
        let dir = tempdir().unwrap();
        let db = brain_metadata::AidsCache::open(dir.path().join(brain_metadata::AIDS_CACHE_FILE))
            .unwrap();
        let memory_id = MemoryId::from_be_bytes([7; 16]);
        let hash = input_hash("text", "nbhd");

        let rtxn = db.read_txn().unwrap();
        assert!(hype_generation_get(&rtxn, memory_id).unwrap().is_none());
        drop(rtxn);

        let wtxn = db.write_txn().unwrap();
        hype_generation_put(&wtxn, memory_id, HypeGeneration::current(hash)).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            hype_generation_get(&rtxn, memory_id).unwrap(),
            Some(HypeGeneration::current(hash))
        );
        assert_ne!(input_hash("text", "nbhd"), input_hash("text", "other nbhd"));
    }

    #[tokio::test]
    async fn generate_marks_a_billed_but_unparseable_reply_as_answered() {
        let (generator, stores, _dir) = generator_with_unparseable_llm();
        let memory_id = MemoryId::from_be_bytes([11; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        let text = "Caroline moved to Lisbon in 2019.";
        let neighborhood = "Caroline works_at Northwind";

        // Nothing is stored yet, so a hash found afterwards can only come from
        // the call under test.
        let rtxn = aids(&metadata).read_txn().unwrap();
        assert!(hype_generation_get(&rtxn, memory_id).unwrap().is_none());
        drop(rtxn);

        let outcome = generator
            .generate_for(
                "ns-test",
                memory_id,
                text,
                neighborhood,
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();
        assert_eq!(outcome.questions_written, 0);
        assert!(
            outcome.failure.is_none(),
            "the model answered; it just answered uselessly"
        );

        // The gate must close on an input the model has already been paid for:
        // otherwise the sweep re-asks the provider and leaks money forever.
        let rtxn = aids(&metadata).read_txn().unwrap();
        assert_eq!(
            hype_generation_get(&rtxn, memory_id).unwrap(),
            Some(HypeGeneration::current(input_hash(text, neighborhood))),
        );
    }

    #[tokio::test]
    async fn refresh_marks_a_billed_but_unparseable_reply_as_answered() {
        let (generator, stores, _dir) = generator_with_unparseable_llm();
        let memory_id = MemoryId::from_be_bytes([12; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        let text = "Caroline moved to Lisbon in 2019.";
        let neighborhood = "Caroline works_at Northwind";

        // Nothing is stored yet, so a hash found afterwards can only come from
        // the call under test.
        let rtxn = aids(&metadata).read_txn().unwrap();
        assert!(hype_generation_get(&rtxn, memory_id).unwrap().is_none());
        drop(rtxn);

        let outcome = generator
            .refresh_for(
                "ns-test",
                memory_id,
                text,
                neighborhood,
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();
        assert_eq!(outcome.questions_written, 0);
        assert!(
            outcome.failure.is_none(),
            "the model answered; it just answered uselessly"
        );

        // The gate must close on an input the model has already been paid for:
        // otherwise the sweep re-asks the provider and leaks money forever.
        let rtxn = aids(&metadata).read_txn().unwrap();
        assert_eq!(
            hype_generation_get(&rtxn, memory_id).unwrap(),
            Some(HypeGeneration::current(input_hash(text, neighborhood))),
        );
    }

    #[tokio::test]
    async fn generate_reports_lexical_reindex_failure_after_vectors_are_written() {
        let (generator, stores, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([21; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        seed_invalid_memory_kind(&metadata, memory_id);

        let outcome = generator
            .generate_for(
                "ns-test",
                memory_id,
                "A memory with a question.",
                "facts",
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();

        assert!(outcome.failed());
        assert!(outcome
            .failure
            .as_deref()
            .is_some_and(|reason| reason.contains("lexical reindex")));
        assert_ne!(outcome.questions_written, 0);
    }

    #[tokio::test]
    async fn refresh_reports_lexical_reindex_failure_after_vectors_are_written() {
        let (generator, stores, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([22; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        seed_invalid_memory_kind(&metadata, memory_id);

        let outcome = generator
            .refresh_for(
                "ns-test",
                memory_id,
                "A memory with a question.",
                "new facts",
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();

        assert!(outcome.failed());
        assert!(outcome
            .failure
            .as_deref()
            .is_some_and(|reason| reason.contains("refresh lexical reindex")));
        assert_ne!(outcome.questions_written, 0);
    }

    #[tokio::test]
    async fn refresh_reports_vector_persist_failure() {
        let (generator, stores, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([23; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        seed_invalid_memory_kind(&metadata, memory_id);
        replace_hype_vector_table_with_incompatible_schema(&metadata);

        let outcome = generator
            .refresh_for(
                "ns-test",
                memory_id,
                "A memory.",
                "facts",
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();

        assert!(outcome.failed());
        assert!(outcome
            .failure
            .as_deref()
            .is_some_and(|reason| reason.contains("refresh vector persist")));
        assert_eq!(outcome.questions_written, 0);
    }

    fn seed_stale_vector(metadata: &MetadataDb, memory_id: MemoryId) {
        let wtxn = aids(metadata).write_txn().unwrap();
        brain_metadata::hype_vector_put(&wtxn, memory_id, u8::MAX, &[1.0; VECTOR_DIM]).unwrap();
        wtxn.commit().unwrap();
    }

    fn has_stale_vector(metadata: &MetadataDb, memory_id: MemoryId) -> bool {
        let mut key = [u8::MAX; 17];
        key[..16].copy_from_slice(&memory_id.to_be_bytes());
        let rtxn = aids(metadata).read_txn().unwrap();
        let table = rtxn
            .inner()
            .open_table(HYPE_QUESTION_VECTORS_TABLE)
            .unwrap();
        table.get(&key).unwrap().is_some()
    }

    #[tokio::test]
    async fn refresh_replaces_hype_rows_after_worker_admission() {
        let (generator, stores, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([24; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        seed_active_memory(&metadata, memory_id, None);
        seed_stale_vector(&metadata, memory_id);
        let text = "A memory with a question.";
        let neighborhood = "new facts";
        let fence = generator.hype_cleanup.restore_fence().await;
        let metrics = ExtractorMetrics::new();
        let mut refresh = std::pin::pin!(generator.refresh_for(
            "ns-test",
            memory_id,
            text,
            neighborhood,
            test_budget(&metrics),
        ));

        assert!(futures_lite::future::poll_once(refresh.as_mut())
            .await
            .is_none());
        assert!(has_stale_vector(&metadata, memory_id));
        assert_eq!(generator.index.read().len(), 0);
        drop(fence);
        let outcome = tokio::time::timeout(Duration::from_secs(5), refresh)
            .await
            .unwrap()
            .unwrap();

        assert_eq!(outcome.questions_written, 1);
        assert_eq!(generator.index.read().len(), 1);
        assert!(!has_stale_vector(&metadata, memory_id));
        let rtxn = aids(&metadata).read_txn().unwrap();
        assert!(brain_metadata::hype_has_vectors(&rtxn, memory_id).unwrap());
        assert_eq!(
            hype_generation_get(&rtxn, memory_id).unwrap(),
            Some(HypeGeneration::current(input_hash(text, neighborhood))),
        );
    }

    #[tokio::test]
    async fn refresh_queued_before_forget_does_not_repopulate_inactive_memory() {
        use brain_ops::write::phase::TombstoneMode;
        use brain_ops::write::{Phase, TombstoneTarget, Write, WriteId};

        let (generator, stores, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([25; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        seed_active_memory(&metadata, memory_id, None);
        let fence = generator.hype_cleanup.restore_fence().await;
        let metrics = ExtractorMetrics::new();
        let mut refresh = std::pin::pin!(generator.refresh_for(
            "ns-test",
            memory_id,
            "A memory with a question.",
            "new facts",
            test_budget(&metrics),
        ));
        assert!(futures_lite::future::poll_once(refresh.as_mut())
            .await
            .is_none());
        let wtxn = metadata.write_txn().unwrap();
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id: memory_id,
                mode: TombstoneMode::Soft,
            },
            reason: 1,
            at_unix_nanos: 2,
        };
        let write =
            Write::single(WriteId::new(), SpaceId::NIL, phase).with_namespace(NamespaceId(1));
        brain_ops::apply::memory::apply_tombstone_memory(&wtxn, &write.phases[0], &write).unwrap();
        wtxn.commit().unwrap();
        drop(fence);

        let outcome = tokio::time::timeout(Duration::from_secs(5), refresh)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(outcome.questions_written, 0);
        assert!(outcome.failure.is_none());
        assert_eq!(generator.index.read().len(), 0);
        let rtxn = aids(&metadata).read_txn().unwrap();
        assert!(!brain_metadata::hype_has_vectors(&rtxn, memory_id).unwrap());
        assert!(hype_generation_get(&rtxn, memory_id).unwrap().is_none());
    }

    #[tokio::test]
    async fn refresh_keeps_prior_vectors_when_cycle_deadline_passes_after_the_call() {
        let client = Arc::new(DeadlineOverrunningQuestionClient::default());
        let (generator, stores, _dir) = generator_with_client(client.clone());
        let memory_id = MemoryId::from_be_bytes([26; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        seed_active_memory(&metadata, memory_id, None);
        seed_stale_vector(&metadata, memory_id);
        let _fence = generator.hype_cleanup.restore_fence().await;
        let metrics = ExtractorMetrics::new();
        let budget = HypeCallBudget::new(
            CycleDeadline::new(
                Instant::now(),
                super::HYPE_MIN_CALL_BUDGET + Duration::from_millis(250),
            ),
            &metrics,
            None,
        );
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            generator.refresh_for("ns-test", memory_id, "A memory.", "facts", budget),
        )
        .await
        .unwrap();

        assert!(matches!(outcome, Err(super::HypeInterruption::TimedOut)));
        assert!(client.replied.load(Ordering::Relaxed));
        assert_eq!(metrics.snapshot().hype_deadline_timeouts_total, 1);
        assert_eq!(metrics.snapshot().hype_deadline_deferrals_total, 0);
        assert!(has_stale_vector(&metadata, memory_id));
        let rtxn = aids(&metadata).read_txn().unwrap();
        assert!(hype_generation_get(&rtxn, memory_id).unwrap().is_none());
    }

    /// The gate does not invalidate what it should not: a record naming this
    /// build's extractor version AND this exact `(text, neighborhood)` stops
    /// the refresh before the model is asked, which is the only thing that
    /// makes a per-cycle sweep affordable.
    #[tokio::test]
    async fn a_current_generation_record_skips_the_refresh_generator() {
        let (generator, stores, _dir) = generator_with_question_llm();
        let memory_id = MemoryId::from_be_bytes([31; 16]);
        let metadata = stores.get(memory_id.namespace()).unwrap();
        let text = "A memory with a question.";
        let neighborhood = "facts";
        {
            let wtxn = aids(&metadata).write_txn().unwrap();
            hype_generation_put(
                &wtxn,
                memory_id,
                HypeGeneration::current(input_hash(text, neighborhood)),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let outcome = generator
            .refresh_for(
                "ns-test",
                memory_id,
                text,
                neighborhood,
                test_budget(&ExtractorMetrics::new()),
            )
            .await
            .unwrap();

        assert_eq!(
            outcome.questions_written, 0,
            "nothing was regenerated: the stored record is this build's",
        );
        assert_eq!(
            outcome.cost_micro_usd, 0,
            "and the model was never asked, which is what the gate is for",
        );
        assert!(outcome.failure.is_none());
    }

    /// An extractor version bump invalidates. The input is byte-identical, so
    /// the version is the only thing that can reopen the gate — and it must, in
    /// both directions: a record from an older generator and a record from a
    /// newer one are both "not what this build would produce", which is why the
    /// version is compared for equality rather than ordered.
    #[tokio::test]
    async fn an_extractor_version_that_is_not_this_builds_reopens_the_gate() {
        let text = "A memory with a question.";
        let neighborhood = "facts";
        for (slot, foreign_version) in [
            (41u8, HYPE_EXTRACTOR_VERSION.wrapping_sub(1)),
            (42u8, HYPE_EXTRACTOR_VERSION.wrapping_add(1)),
        ] {
            let (generator, stores, _dir) = generator_with_question_llm();
            let memory_id = MemoryId::from_be_bytes([slot; 16]);
            let metadata = stores.get(memory_id.namespace()).unwrap();
            seed_active_memory(&metadata, memory_id, None);
            {
                let wtxn = aids(&metadata).write_txn().unwrap();
                hype_generation_put(
                    &wtxn,
                    memory_id,
                    HypeGeneration {
                        extractor_version: foreign_version,
                        input_hash: input_hash(text, neighborhood),
                    },
                )
                .unwrap();
                wtxn.commit().unwrap();
            }

            let outcome = generator
                .refresh_for(
                    "ns-test",
                    memory_id,
                    text,
                    neighborhood,
                    test_budget(&ExtractorMetrics::new()),
                )
                .await
                .unwrap();

            assert_ne!(
                outcome.questions_written, 0,
                "version {foreign_version} is not this build's, so the stored \
                 questions are another generator's and must be replaced",
            );
            let rtxn = aids(&metadata).read_txn().unwrap();
            assert_eq!(
                hype_generation_get(&rtxn, memory_id).unwrap(),
                Some(HypeGeneration::current(input_hash(text, neighborhood))),
                "and the record now names this build, so the next pass skips",
            );
        }
    }
}
