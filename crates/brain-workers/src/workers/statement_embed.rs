//! StatementEmbedWorker — populates the per-shard Statement HNSW.
//!
//! ## Why this exists
//!
//! `StatementHnswIndex` ships with insert/search APIs and the
//! `SemanticRetriever` reads through it in `SemanticScope::Statement` /
//! `Both` modes, but until this worker landed there was no producer:
//! statements were committed to redb by the extractor pipeline and
//! nothing ever added their embeddings to the HNSW. As a result the
//! retrieval query path's statement-corpus semantic retriever returned
//! zero hits and retrieval recall over statements degenerated to BM25 +
//! graph only — the single biggest gap on the Recall@10 path.
//!
//! ## Flow
//!
//! 1. `statement_create` / `statement_supersede` insert a row into the
//!    `STATEMENT_EMBED_QUEUE_TABLE` redb table inside the same write
//!    txn that lands the statement (see
//!    `brain_metadata::statement::crud::insert_new_statement`). The
//!    queue is durable so a shard restart between the extractor commit
//!    and the worker drain doesn't lose embeddings.
//! 2. Every `interval` (default 1 s) the worker reads up to
//!    `max_per_tick` queue rows, loads each statement, builds a
//!    `subject + predicate + object` text, embeds batches per space using
//!    the owning namespace and space's credential, inserts the vectors into
//!    [`StatementHnswIndex`], then opens a write txn and removes the
//!    drained queue rows. The cycle is bounded by the worker's
//!    `max_runtime`: a forward pass cannot be interrupted, so the
//!    budget is checked between batches and a row the cycle did not
//!    reach keeps its queue entry for the next tick.
//! 3. Missing / tombstoned / superseded rows surfaced by the peek are skipped
//!    and removed from the queue; the worker never embeds a row that
//!    `SemanticRetriever` would post-filter away.
//!
//! ## Idempotency
//!
//! Re-running the worker on the same statement is safe by design:
//! [`StatementHnswIndex::insert`] errors on duplicate ids, so we
//! check `contains` before inserting; any row that's already in the
//! HNSW is dropped from the queue with no re-embed. A crash between
//! HNSW insert and queue delete just costs an idempotent re-embed on
//! restart.
use redb::ReadableTable;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use brain_core::StatementId;
use brain_core::{Slot, Statement, StatementKind, StatementObject, SubjectRef};
use brain_embed::{Dispatcher, EmbedError, VECTOR_DIM};
use brain_index::statement_hnsw::StatementHnswIndex;
use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_metadata::aids::question::{statement_question_has_vectors, statement_question_put};
use brain_metadata::entity::ops::entity_get;
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::embed_text::{bound_embed_text, EMBED_TEXT_MAX_BYTES};
use brain_metadata::statement::{
    render_embed_text, render_statement_value, statement_embed_queue_peek,
    statement_embed_queue_remove_many, statement_get,
};
use brain_metadata::tables::statement::STATEMENTS_TABLE;
use brain_ops::StatementEmbedMetrics;
use brain_planner::executor::context::NamespaceStores;
use brain_planner::SharedMetadataDb;
use parking_lot::{Mutex, RwLock};

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;

use crate::error::WorkerError;
use crate::worker::Worker;

/// Per-tick limits. Neither bounds the cycle's wall clock: a full
/// `max_per_tick` queue is eight 32-wide forward passes, and the
/// question bridge adds one more pass per statement on top of them.
/// Batching amortises a pass to about three quarters of what its rows
/// cost separately, so no per-pass figure brings that count inside the
/// worker's 5 s `max_runtime`. The budget is what ends a loaded tick;
/// the rows it did not reach stay in the queue.
#[derive(Clone, Copy, Debug)]
pub struct StatementEmbedKnobs {
    /// How many statements to send to the embedding endpoint in one
    /// `embed_batch` call. A wider batch amortises request overhead
    /// across more rows; it is also the granularity at which the cycle
    /// checks its `max_runtime`, so it bounds how far past the budget a
    /// tick can run to one embedding request.
    pub batch_size: usize,
    /// Hard cap on rows the worker pulls off the queue per cycle.
    /// Bounds the peek's read txn and the per-tick allocation; it is not
    /// the drain rate, because a loaded tick ends on `max_runtime` well
    /// before it reaches this cap.
    pub max_per_tick: usize,
}

pub const DEFAULT_BATCH_SIZE: usize = 32;
pub const DEFAULT_MAX_PER_TICK: usize = 256;

impl Default for StatementEmbedKnobs {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_BATCH_SIZE,
            max_per_tick: DEFAULT_MAX_PER_TICK,
        }
    }
}

const MAX_EMBED_ATTEMPTS: u8 = 5;
const MAX_RETRY_ENTRIES: usize = 4096;

#[derive(Default)]
struct RetryRows {
    rows: BTreeMap<StatementId, RetryRow>,
    oldest: BTreeSet<(u64, StatementId)>,
    next_age: u64,
}

struct RetryRow {
    age: u64,
    attempts: u8,
    phase: RetryPhase,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetryPhase {
    Batched,
    Isolated,
    Retired,
}

impl RetryRows {
    fn entry(&mut self, id: StatementId) -> &mut RetryRow {
        if self.rows.len() == MAX_RETRY_ENTRIES && !self.rows.contains_key(&id) {
            let (_, oldest) = self.oldest.pop_first().expect("retry rows have ages");
            self.rows.remove(&oldest);
        }
        self.rows.entry(id).or_insert_with(|| {
            let age = self.next_age;
            self.oldest.insert((age, id));
            self.next_age += 1;
            RetryRow {
                age,
                attempts: 0,
                phase: RetryPhase::Batched,
            }
        })
    }

    fn remove(&mut self, id: StatementId) {
        if let Some(row) = self.rows.remove(&id) {
            self.oldest.remove(&(row.age, id));
        }
    }

    fn phase(&self, id: StatementId) -> RetryPhase {
        self.rows
            .get(&id)
            .map_or(RetryPhase::Batched, |row| row.phase)
    }

    fn attempt_exhausted(&mut self, id: StatementId) -> bool {
        let row = self.entry(id);
        row.attempts = row.attempts.saturating_add(1);
        if row.attempts >= MAX_EMBED_ATTEMPTS {
            row.phase = RetryPhase::Retired;
        }
        row.phase == RetryPhase::Retired
    }
}

struct EmbedTick {
    started: Instant,
    failures: EmbedFailures,
}

#[derive(Default)]
struct EmbedFailures {
    failed: usize,
    rejected_batches: usize,
    poisoned: usize,
    exhausted: usize,
    diagnostic: Option<(&'static str, Option<u16>)>,
}

impl EmbedFailures {
    fn record(&mut self, error: &EmbedError, rows: usize) {
        self.failed += rows;
        let diagnostic = match error {
            EmbedError::ProviderError {
                provider, status, ..
            } => (*provider, Some(*status)),
            EmbedError::ProviderAuth { provider }
            | EmbedError::ProviderTimeout { provider }
            | EmbedError::ProviderRateLimit { provider, .. }
            | EmbedError::ProviderTransport { provider, .. }
            | EmbedError::ProviderDecode { provider, .. }
            | EmbedError::ProviderRowCountMismatch { provider, .. }
            | EmbedError::ProviderRuntimeUnavailable { provider } => (*provider, None),
            _ => ("unknown", None),
        };
        if self.diagnostic.is_none_or(|(_, status)| status.is_none()) {
            self.diagnostic = Some(diagnostic);
        }
    }

    fn log(&self) {
        if self.failed != 0 || self.rejected_batches != 0 {
            let (provider, status) = self.diagnostic.unwrap_or(("unknown", None));
            tracing::warn!(
                target: "brain_workers::statement_embed",
                failed = self.failed,
                rejected_batches = self.rejected_batches,
                poisoned = self.poisoned,
                exhausted = self.exhausted,
                provider,
                status,
                "statement embedding failures",
            );
        }
    }
}

async fn embed_checked(
    embedder: &Arc<dyn Dispatcher>,
    texts: Vec<String>,
) -> Result<Vec<[f32; VECTOR_DIM]>, EmbedError> {
    let expected = texts.len();
    let vectors = brain_ops::embedding::embed_batch_reactor_safe(embedder, texts).await?;
    if vectors.len() != expected {
        return Err(EmbedError::ProviderRowCountMismatch {
            provider: "unknown",
            expected,
            got: vectors.len(),
        });
    }
    Ok(vectors)
}

pub struct StatementEmbedWorker {
    config: WorkerConfig,
    knobs: StatementEmbedKnobs,
    /// The namespace-store resolver. The embed queue is a tenant table: it
    /// is written by `statement_create` into the namespace's own database
    /// under `ns/<id>/`, which is never the shard-level store. A worker
    /// handed a single `Arc<MetadataDb>` was handed the shard store by its
    /// wiring and drained a queue that is always empty, so statement
    /// semantic search stayed dead wherever rows were seeded.
    stores: NamespaceStores,
    statement_hnsw: Arc<RwLock<StatementHnswIndex>>,
    metrics: Option<Arc<StatementEmbedMetrics>>,
    retries: Mutex<RetryRows>,
    /// Optional per-statement question-bridge index. When wired (the shard
    /// constructs it only when the bridge capability is enabled), each
    /// eligible statement also gets a few templated questions embedded into
    /// this pool — the per-statement analogue of HyPE. `None` leaves the
    /// worker doing exactly its original statement-embed work (zero extra
    /// cost on the default path).
    question_bridge: Option<Arc<RwLock<StatementQuestionHnswIndex>>>,
}

impl StatementEmbedWorker {
    /// Construct a worker over the namespace stores and shard statement index.
    /// Embedding uses the owning namespace and space's credential, falling back
    /// to the operator's dispatcher in the cycle context when none is registered.
    #[must_use]
    pub fn new(stores: NamespaceStores, statement_hnsw: Arc<RwLock<StatementHnswIndex>>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::StatementEmbed),
            knobs: StatementEmbedKnobs::default(),
            stores,
            statement_hnsw,
            metrics: None,
            retries: Mutex::default(),
            question_bridge: None,
        }
    }

    /// Wire the per-statement question-bridge index. When set, each tick also
    /// generates + embeds templated questions for the eligible statements it
    /// processes, idempotent on the statement's own stored question vectors.
    #[must_use]
    pub fn with_question_bridge(mut self, bridge: Arc<RwLock<StatementQuestionHnswIndex>>) -> Self {
        self.question_bridge = Some(bridge);
        self
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    #[must_use]
    pub fn with_knobs(mut self, knobs: StatementEmbedKnobs) -> Self {
        self.knobs = knobs;
        self
    }

    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<StatementEmbedMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Run a single tick. Public so integration tests can drive the
    /// worker without spinning up the full scheduler.
    pub async fn tick(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        let started = Instant::now();
        if let Some(m) = &self.metrics {
            m.inc_cycles();
        }
        let mut tick = EmbedTick {
            started,
            failures: EmbedFailures::default(),
        };
        let result = self.sweep(ctx, &mut tick).await;
        tick.failures.log();
        if let Some(m) = &self.metrics {
            m.observe_batch_duration(started.elapsed().as_secs_f64());
        }
        result
    }

    async fn sweep(&self, ctx: &WorkerContext, tick: &mut EmbedTick) -> Result<usize, WorkerError> {
        let mut total = 0usize;
        for (namespace_id, metadata) in self.stores.sweep_namespaces() {
            if self.out_of_budget(ctx, tick.started) {
                break;
            }
            let namespace = {
                let rtxn = self.stores.shared().read_txn().map_err(|e| {
                    WorkerError::Internal(format!("namespace registry read_txn: {e}"))
                })?;
                brain_metadata::namespace::namespace_name(&rtxn, namespace_id)
                    .map_err(|e| WorkerError::Internal(format!("namespace_name: {e}")))?
            };
            let Some(namespace) = namespace else {
                // An unnamed tenant cannot be billed to its own credential.
                // Leave its queue intact rather than charging the operator.
                tracing::warn!(
                    target: "brain_workers::statement_embed",
                    namespace_id = namespace_id.raw(),
                    "namespace name missing; leaving statement queue for next tick",
                );
                continue;
            };
            total = total.saturating_add(self.drain_store(&metadata, &namespace, ctx, tick).await?);
        }
        Ok(total)
    }

    /// Drain one namespace store's embed queue.
    async fn drain_store(
        &self,
        metadata: &SharedMetadataDb,
        namespace: &str,
        ctx: &WorkerContext,
        tick: &mut EmbedTick,
    ) -> Result<usize, WorkerError> {
        // 1. Snapshot the queue head.
        let pending: Vec<StatementId> = {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| WorkerError::Internal(format!("read_txn: {e}")))?;
            statement_embed_queue_peek(&rtxn, self.knobs.max_per_tick)
                .map_err(|e| WorkerError::Internal(format!("peek queue: {e}")))?
                .into_iter()
                .map(|(id, _ts)| id)
                .collect()
        };
        if pending.is_empty() {
            return Ok(0);
        }

        // 2. Resolve each id to a `(StatementId, embed_text)` pair.
        //    Rows that are no longer current / tombstoned / pending-
        //    subject / un-decodable are collected separately for queue
        //    cleanup (so a doomed row doesn't linger in the queue
        //    forever).
        // Each space pays with its narrowest registered credential. A batch
        // must never carry another space's text through that credential.
        let mut to_embed: BTreeMap<[u8; 16], Vec<(StatementId, String)>> = BTreeMap::new();
        let mut already_in_hnsw: Vec<StatementId> = Vec::new();
        let mut to_drop: Vec<StatementId> = Vec::new();
        {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| WorkerError::Internal(format!("read_txn: {e}")))?;
            let hnsw = self.statement_hnsw.read();
            for id in &pending {
                if ctx.is_shutdown() {
                    break;
                }
                if self.retries.lock().phase(*id) == RetryPhase::Retired {
                    to_drop.push(*id);
                    continue;
                }
                if hnsw.contains(*id) {
                    already_in_hnsw.push(*id);
                    continue;
                }
                let statement = match statement_get(&rtxn, *id) {
                    Ok(Some(s)) => s,
                    Ok(None) => {
                        // A missing statement leaves a stale queue entry with
                        // no text or billing space. Retire it without embedding.
                        tracing::warn!(
                            target: "brain_workers::statement_embed",
                            statement_id = ?id,
                            "statement row missing; retiring stale embed queue entry",
                        );
                        to_drop.push(*id);
                        continue;
                    }
                    Err(e) => {
                        tracing::warn!(
                            target: "brain_workers::statement_embed",
                            statement_id = ?id,
                            error = %e,
                            "statement_get failed; leaving queue row for next tick",
                        );
                        continue;
                    }
                };
                if !is_eligible_for_embedding(&statement) {
                    to_drop.push(*id);
                    continue;
                }
                // The embed text names the statement's subject and object
                // entities, and an entity's name lives on a per-subject
                // mention. A space with no key source renders no name, so the
                // row stays queued rather than embedding a nameless text.
                let Ok(keys) = metadata.entity_keys() else {
                    continue;
                };
                match render_embed_text(&rtxn, keys, &statement) {
                    Ok(text) => {
                        if let Some(space) = statement_space(&rtxn, *id)? {
                            to_embed.entry(space).or_default().push((*id, text));
                        } else {
                            // An absent row cannot supply a billing space, so
                            // retire its stale queue entry without embedding.
                            tracing::warn!(
                                target: "brain_workers::statement_embed",
                                statement_id = ?id,
                                "statement row missing; retiring stale embed queue entry",
                            );
                            to_drop.push(*id);
                        }
                    }
                    Err(reason) => {
                        tracing::debug!(
                            target: "brain_workers::statement_embed",
                            statement_id = ?id,
                            reason,
                            "statement not renderable for embedding; dropping from queue",
                        );
                        to_drop.push(*id);
                    }
                }
            }
        }

        // 3. Embed in chunks of `batch_size` and insert into HNSW.
        let mut embedded: Vec<StatementId> = Vec::with_capacity(pending.len());
        let mut retry_drops = Vec::new();
        let mut blocked_spaces = BTreeSet::new();
        let chunk = self.knobs.batch_size.clamp(1, MAX_RETRY_ENTRIES);
        'spaces: for (space, rows) in to_embed {
            let Ok(embedder) = brain_ops::handlers::embed_credential::embedder_for(
                &ctx.ops,
                namespace,
                space,
                brain_ops::handlers::embed_credential::EmbedUse::Read,
            )
            .await
            else {
                // Credential admission leaves both queues pending for this space.
                blocked_spaces.insert(space);
                continue;
            };
            let mut offset = 0;
            while offset < rows.len() {
                if self.out_of_budget(ctx, tick.started) {
                    break 'spaces;
                }
                let end = {
                    let retries = self.retries.lock();
                    let width = rows[offset..]
                        .iter()
                        .take(chunk)
                        .take_while(|(id, _)| retries.phase(*id) == RetryPhase::Batched)
                        .count()
                        .max(1);
                    offset + width
                };
                let slice = &rows[offset..end];
                let texts = slice.iter().map(|(_, text)| text.clone()).collect();
                let vectors = match embed_checked(&embedder, texts).await {
                    Ok(vectors) => vectors,
                    Err(error) if error.is_permanent() && slice.len() > 1 => {
                        tick.failures.rejected_batches += 1;
                        tick.failures.record(&error, 0);
                        let mut retries = self.retries.lock();
                        for (id, _) in slice {
                            retries.entry(*id).phase = RetryPhase::Isolated;
                        }
                        continue;
                    }
                    Err(error) if error.is_permanent() => {
                        self.record_failure(&mut tick.failures, &error, 1);
                        let id = slice[0].0;
                        self.retries.lock().entry(id).phase = RetryPhase::Retired;
                        retry_drops.push(id);
                        tick.failures.poisoned += 1;
                        offset = end;
                        continue;
                    }
                    Err(error) => {
                        self.record_failure(&mut tick.failures, &error, slice.len());
                        let mut retries = self.retries.lock();
                        if !matches!(error, EmbedError::ProviderAuth { .. }) {
                            for (id, _) in slice {
                                if retries.attempt_exhausted(*id) {
                                    retry_drops.push(*id);
                                    tick.failures.exhausted += 1;
                                }
                            }
                        }
                        blocked_spaces.insert(space);
                        break;
                    }
                };
                offset = end;
                let mut hnsw = self.statement_hnsw.write();
                for ((id, _), vec) in slice.iter().zip(vectors) {
                    if hnsw.contains(*id) {
                        embedded.push(*id);
                        continue;
                    }
                    match hnsw.insert(*id, &vec) {
                        Ok(()) => embedded.push(*id),
                        Err(e) => {
                            tracing::warn!(
                                target: "brain_workers::statement_embed",
                                statement_id = ?id,
                                error = %e,
                                "StatementHnswIndex::insert failed; leaving queue row \
                                 for next tick",
                            );
                        }
                    }
                }
            }
        }

        {
            let mut retries = self.retries.lock();
            for &id in &embedded {
                retries.remove(id);
            }
        }

        // Only indexed rows can wait on question-bridge generation.
        let mut bridge_deferred = Vec::new();
        if self.question_bridge.is_some() {
            let bridge_pending: Vec<_> = embedded.iter().chain(&already_in_hnsw).copied().collect();
            match self
                .embed_question_bridge(
                    metadata,
                    namespace,
                    &bridge_pending,
                    ctx,
                    blocked_spaces,
                    tick,
                )
                .await
            {
                Ok(deferred) => bridge_deferred = deferred,
                Err(e) => {
                    bridge_deferred = bridge_pending;
                    tracing::warn!(
                        target: "brain_workers::statement_embed",
                        error = %e,
                        "question-bridge storage failed; retaining indexed rows",
                    );
                }
            }
        }

        // 5. Drop embedded / already indexed rows unless the question bridge
        //    deferred them. Missing and ineligible statements are retired even
        //    when the bridge runs out of time: they have no questions to embed.
        let mut removable: Vec<StatementId> =
            Vec::with_capacity(embedded.len() + already_in_hnsw.len() + to_drop.len());
        removable.extend_from_slice(&embedded);
        removable.extend_from_slice(&already_in_hnsw);
        removable.retain(|id| !bridge_deferred.contains(id));
        removable.extend_from_slice(&to_drop);
        removable.extend_from_slice(&retry_drops);
        if !removable.is_empty() {
            let wtxn = metadata
                .write_txn()
                .map_err(|e| WorkerError::Internal(format!("write_txn: {e}")))?;
            statement_embed_queue_remove_many(&wtxn, &removable)
                .map_err(|e| WorkerError::Internal(format!("queue remove: {e}")))?;
            wtxn.commit()
                .map_err(|e| WorkerError::Internal(format!("queue commit: {e}")))?;
            let mut retries = self.retries.lock();
            for id in removable {
                retries.remove(id);
            }
        }

        if let Some(m) = &self.metrics {
            m.add_rows_embedded(embedded.len() as u64);
            m.add_rows_skipped((already_in_hnsw.len() + to_drop.len() + retry_drops.len()) as u64);
        }

        Ok(embedded.len() + already_in_hnsw.len() + to_drop.len())
    }

    fn out_of_budget(&self, ctx: &WorkerContext, started: Instant) -> bool {
        ctx.is_shutdown() || started.elapsed() >= self.config.max_runtime
    }

    fn record_failure(&self, failures: &mut EmbedFailures, error: &EmbedError, rows: usize) {
        failures.record(error, rows);
        if let Some(metrics) = &self.metrics {
            for _ in 0..rows {
                metrics.inc_embed_errors();
            }
        }
    }

    /// Generate + embed + persist templated questions for the eligible
    /// statements in `pending`, skipping any that already own question
    /// vectors. Inserts the vectors into the bridge HNSW and persists them to
    /// the `statement_question_vectors` table in the store's AID CACHE (§2's
    /// `aids.cache`) so a restart rebuilds without re-embedding.
    ///
    /// With no cache attached nothing is persisted and nothing is skipped: the
    /// bridge is filled in RAM for this run and rebuilt from the templates
    /// after a restart. That is a cold cache, not a failure — the questions are
    /// templated from the statement's own row, so re-deriving them needs the
    /// embedder and neither an LLM nor a network.
    ///
    /// Returns statements whose bridge generation must resume on a later tick.
    /// Those statements keep their queue entries.
    async fn embed_question_bridge(
        &self,
        metadata: &SharedMetadataDb,
        namespace: &str,
        pending: &[StatementId],
        ctx: &WorkerContext,
        mut blocked_spaces: BTreeSet<[u8; 16]>,
        tick: &mut EmbedTick,
    ) -> Result<Vec<StatementId>, WorkerError> {
        let Some(bridge) = self.question_bridge.as_ref() else {
            return Ok(Vec::new());
        };
        let aids = metadata.aids();
        let mut deferred: Vec<StatementId> = Vec::new();

        // Render questions for statements that lack them. Each question is
        // tagged with the reified-fact slot it leaves unbound (Object / Subject
        // / Time) so a read-time hit projects the matched slot's value.
        let mut to_generate: Vec<PendingQuestions> = Vec::new();
        {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| WorkerError::Internal(format!("read_txn: {e}")))?;
            // The generation gate reads the AID CACHE, because that is where
            // the vectors are. It has to be the same file they are written to:
            // a gate in the row store would outlive a dropped cache and say
            // "already generated" about vectors that no longer exist.
            let aid_rtxn = match aids {
                Some(cache) => Some(
                    cache
                        .read_txn()
                        .map_err(|e| WorkerError::Internal(format!("aid read_txn: {e}")))?,
                ),
                None => None,
            };
            for (i, &id) in pending.iter().enumerate() {
                if self.out_of_budget(ctx, tick.started) {
                    deferred.extend_from_slice(&pending[i..]);
                    break;
                }
                if let Some(aid_rtxn) = aid_rtxn.as_ref() {
                    if statement_question_has_vectors(aid_rtxn, id)
                        .map_err(|e| WorkerError::Internal(format!("has_question_vectors: {e}")))?
                    {
                        continue;
                    }
                }
                let Some(statement) = statement_get(&rtxn, id)
                    .map_err(|e| WorkerError::Internal(format!("statement_get: {e}")))?
                else {
                    continue;
                };
                if !is_eligible_for_embedding(&statement) {
                    continue;
                }
                let Ok(keys) = metadata.entity_keys() else {
                    continue;
                };
                let questions = render_bridge_questions(&rtxn, keys, &statement);
                if !questions.is_empty() {
                    if let Some(space) = statement_space(&rtxn, id)? {
                        to_generate.push((id, space, questions));
                    }
                }
            }
        }
        if to_generate.is_empty() {
            return Ok(deferred);
        }

        // Each batch carries one statement's questions on its owning space's
        // credential, then inserts + persists. `u8` index caps a statement at 256 questions;
        // we generate a handful, so the cast is safe.
        for (i, (id, space, questions)) in to_generate.iter().enumerate() {
            if self.out_of_budget(ctx, tick.started) {
                deferred.extend(to_generate[i..].iter().map(|(id, _, _)| *id));
                break;
            }
            if blocked_spaces.contains(space) {
                deferred.push(*id);
                continue;
            }
            let Ok(embedder) = brain_ops::handlers::embed_credential::embedder_for(
                &ctx.ops,
                namespace,
                *space,
                brain_ops::handlers::embed_credential::EmbedUse::Read,
            )
            .await
            else {
                blocked_spaces.insert(*space);
                deferred.push(*id);
                continue;
            };
            let owned = questions.iter().map(|(_, q)| q.clone()).collect();
            let vectors = match embed_checked(&embedder, owned).await {
                Ok(vectors) => vectors,
                Err(error) => {
                    self.record_failure(&mut tick.failures, &error, 1);
                    let permanent = error.is_permanent();
                    tracing::debug!(
                        target: "brain_workers::statement_embed",
                        statement_id = %uuid::Uuid::from_bytes(id.to_bytes()),
                        permanent,
                        "question-bridge embedding failed",
                    );
                    if permanent {
                        self.retries.lock().entry(*id).phase = RetryPhase::Retired;
                        tick.failures.poisoned += 1;
                    } else {
                        blocked_spaces.insert(*space);
                        if !matches!(error, EmbedError::ProviderAuth { .. })
                            && self.retries.lock().attempt_exhausted(*id)
                        {
                            tick.failures.exhausted += 1;
                        } else {
                            deferred.push(*id);
                        }
                    }
                    continue;
                }
            };
            if let Some(cache) = aids {
                let wtxn = cache
                    .write_txn()
                    .map_err(|e| WorkerError::Internal(format!("aid write_txn: {e}")))?;
                for (index, ((slot, _q), v)) in questions.iter().zip(&vectors).enumerate() {
                    let qi = u8::try_from(index).unwrap_or(u8::MAX);
                    // Persist the (question_index, slot, vector) triple so a
                    // restart rebuilds the slot-tagged index without
                    // re-embedding.
                    statement_question_put(&wtxn, *id, qi, *slot, v)
                        .map_err(|e| WorkerError::Internal(format!("question_put: {e}")))?;
                }
                wtxn.commit()
                    .map_err(|e| WorkerError::Internal(format!("question commit: {e}")))?;
            }
            {
                let mut idx = bridge.write();
                // Insert each question under the slot it leaves unbound, so a
                // read-time hit knows exactly which slot to project.
                for ((slot, _q), v) in questions.iter().zip(&vectors) {
                    idx.insert(*id, *slot, v);
                }
            }
        }
        Ok(deferred)
    }
}

/// Each statement is billed to the credential registered for its stored space.
/// One statement's pending question points: the statement, the space whose
/// credential pays for the embedding, and each question's slot and text.
type PendingQuestions = (StatementId, [u8; 16], Vec<(Slot, String)>);

fn statement_space(
    rtxn: &redb::ReadTransaction,
    id: StatementId,
) -> Result<Option<[u8; 16]>, WorkerError> {
    let table = rtxn
        .open_table(STATEMENTS_TABLE)
        .map_err(|e| WorkerError::Internal(format!("statement scope table: {e}")))?;
    let row = table
        .get(&id.to_bytes())
        .map_err(|e| WorkerError::Internal(format!("statement scope: {e}")))?;
    Ok(row.map(|row| row.value().space_id_bytes))
}

impl Worker for StatementEmbedWorker {
    fn name(&self) -> &'static str {
        WorkerKind::StatementEmbed.name()
    }

    fn kind(&self) -> WorkerKind {
        WorkerKind::StatementEmbed
    }

    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(self.tick(ctx))
    }
}

// ---------------------------------------------------------------------------
// Statement → embed text.
// ---------------------------------------------------------------------------

/// A statement is eligible for the Statement HNSW iff it is current
/// (`is_current` is derived from `tombstoned + superseded_by` —
/// matches the `SemanticRetriever` post-filter chain) and the subject
/// is a resolved entity (the embed text needs a real name). Anything
/// else is dropped from the queue.
fn is_eligible_for_embedding(s: &Statement) -> bool {
    if s.tombstoned {
        return false;
    }
    if s.superseded_by.is_some() {
        return false;
    }
    if !matches!(s.subject, SubjectRef::Entity(_)) {
        return false;
    }
    true
}

/// Render `(subject, predicate, object)` to the canonical embed text
/// per `crates/brain-index/src/statement_hnsw.rs` module docs.
///
/// `Err(reason)` indicates the statement is structurally fine but
/// cannot produce a useful embedding (subject entity missing,
/// predicate gone, etc.). Caller drops the queue row in that case.
/// Render a few templated questions whose answer is this statement — the
/// zero-LLM per-statement question bridge — one question PER FILLED SLOT of the
/// reified fact, each tagged with the [`Slot`] it leaves unbound.
///
/// A statement is a slotted record `(subject, predicate, object, time)`. A
/// bridge question is generated by omitting exactly one slot, so the omitted
/// slot is known by construction — no interrogative-word heuristics. At read
/// time a hit's slot tells the reader which slot to project:
///   - **Object** (always): "what is {subject}'s {predicate}?" — the object is
///     the unbound slot, answered by the stored object.
///   - **Subject** (when the object renders to natural text): "who {predicate}
///     {object}?" — the subject is unbound, answered by the subject entity.
///   - **Time** (for any `kind == Event`, with or without a distinct
///     `event_at_unix_nanos`): "when did {subject} {predicate}?" — the time is
///     unbound, answered by the statement's event time when present, else the
///     evidence memory's `occurred_at`.
///
/// Questions use the subject or object surface and predicate words within the
/// statement embedding byte budget. Returns empty when the subject entity or
/// predicate can't be resolved.
fn render_bridge_questions(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
    s: &Statement,
) -> Vec<(Slot, String)> {
    let SubjectRef::Entity(subject_id) = s.subject else {
        return Vec::new();
    };
    let Some(subject) = entity_get(rtxn, keys, subject_id).ok().flatten() else {
        return Vec::new();
    };
    let Some(predicate) = predicate_get(rtxn, s.predicate).ok().flatten() else {
        return Vec::new();
    };
    // An unnamed subject has no surface to ask a question about.
    let Some(subj) = subject.canonical_name else {
        return Vec::new();
    };
    // Predicate names are snake/compound; render as spaced words so the
    // question reads naturally ("works_at" → "works at").
    let pred = predicate.name.replace(['_', '-'], " ");
    let pred = pred.trim();
    if subj.trim().is_empty() || pred.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<(Slot, String)> = Vec::new();
    // Object slot — always. Same surface as the original object-only bridge.
    out.push((Slot::Object, format!("what is {subj}'s {pred}?")));
    out.push((Slot::Object, format!("what {pred} does {subj} have?")));
    out.push((Slot::Object, format!("{subj} {pred}")));

    // Subject slot — only when the object renders to a natural surface (an
    // entity name or a literal value). A memory/statement-ref object has no
    // readable surface, so the "who … {object}?" question would be nonsense.
    if let Some(obj) = render_object_text(rtxn, keys, &s.object) {
        let obj = obj.trim();
        if !obj.is_empty() {
            out.push((Slot::Subject, format!("who {pred} {obj}?")));
        }
    }

    // Time slot — for ANY Event, whether or not it carries a distinct
    // `event_at_unix_nanos`. An Event temporally happened, so "when did S P?" is
    // always a meaningful question: the reader answers it from the statement's
    // own `event_at` when present, else falls back to the evidence memory's
    // `occurred_at`. Gating on `event_at.is_some()` would leave every dateless
    // action (the common case for extracted actions) with no "when" bridge and
    // therefore unanswerable to a temporal cue. A non-Event fact has no
    // occurrence time, so it contributes no Time question.
    if s.kind == StatementKind::Event {
        out.push((Slot::Time, format!("when did {subj} {pred}?")));
    }

    for (_, question) in &mut out {
        let end = bound_embed_text(question, EMBED_TEXT_MAX_BYTES).len();
        question.truncate(end);
    }
    out
}

/// Render a statement object to natural text for a bridge question, or `None`
/// when it has no readable surface (a memory/statement reference, or an
/// entity that is gone or unnamed). Reuses the
/// same entity-name / value rendering as the durable statement-embed text so
/// the subject-slot question reads the object the same way the object-slot
/// question reads the subject.
fn render_object_text(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
    object: &StatementObject,
) -> Option<String> {
    match object {
        StatementObject::Entity(eid) => entity_get(rtxn, keys, *eid)
            .ok()
            .flatten()
            .and_then(|e| e.canonical_name),
        StatementObject::Value(v) => Some(render_statement_value(v)),
        StatementObject::Memory(_) | StatementObject::Statement(_) => None,
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use std::rc::Rc;
    /// Drive a cycle the way the shard does — inside a glommio executor.
    ///
    /// The worker is a `spawn_local` task in production, and its embed
    /// offload asks the executor for a blocking pool. Driving `tick` on a
    /// bare `block_on` leaves glommio's scoped thread-local unset, so the
    /// offload panics; running the cycle on a real executor is both what
    /// fixes that and what makes these tests exercise the path that ships.
    fn on_shard<T>(fut: impl std::future::Future<Output = T>) -> T {
        glommio::LocalExecutorBuilder::new(glommio::Placement::Unbound)
            .make()
            .expect("local executor for worker cycle")
            .run(fut)
    }

    fn __ts() -> brain_metadata::RowScope {
        brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
    }

    use super::*;
    use brain_core::{Entity, EntityType, EvidenceEntry, EvidenceRef};
    use brain_core::{
        EntityId, ExtractorId, MemoryId, PredicateId, SessionId, StatementKind, StatementValue,
    };
    use brain_embed::{EmbedBatchFuture, EmbedFuture};
    use brain_index::statement_hnsw::StatementHnswParams;

    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::statement::{statement_create, statement_tombstone};
    use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::tables::statement::STATEMENT_EMBED_QUEUE_TABLE;
    use brain_metadata::MetadataDb;

    use redb::ReadableTableMetadata;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Deterministic dispatcher that embeds based on a hash of the
    /// input text. Sparse one-hot-ish vectors so HNSW maps distinct
    /// texts to distinct neighbourhoods.
    #[derive(Debug)]
    struct HashDispatcher {
        embed_count: AtomicUsize,
        batches: std::sync::Mutex<Vec<Vec<String>>>,
    }

    impl HashDispatcher {
        fn new() -> Self {
            Self {
                embed_count: AtomicUsize::new(0),
                batches: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    /// Unit vector keyed on a hash of the text, so distinct texts land in
    /// distinct HNSW neighbourhoods and every vector is normalisable.
    fn one_hot(text: &str) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        let h = blake3::hash(text.as_bytes());
        let bytes = h.as_bytes();
        let idx =
            (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize) % VECTOR_DIM;
        v[idx] = 1.0;
        v
    }

    impl Dispatcher for HashDispatcher {
        fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.embed_count.fetch_add(1, Ordering::Relaxed);
                Ok(one_hot(text))
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.batches
                    .lock()
                    .unwrap()
                    .push(texts.iter().map(|text| (*text).to_string()).collect());
                let mut out = Vec::with_capacity(texts.len());
                for text in texts {
                    out.push(self.embed(text).await?);
                }
                Ok(out)
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0xAB; 16]
        }
    }

    /// Registered namespace and space credentials, with namespace inheritance.
    #[derive(Debug, Default)]
    struct CredentialResolver {
        credentials: BTreeMap<(String, [u8; 16]), Arc<HashDispatcher>>,
    }

    impl brain_ops::embed_credential::TenantEmbedderResolver for CredentialResolver {
        fn embedder_for(
            &self,
            namespace: &str,
            space: [u8; 16],
        ) -> Result<
            Option<Arc<dyn Dispatcher>>,
            brain_ops::embed_credential::TenantEmbedderResolutionError,
        > {
            Ok(self
                .credentials
                .get(&(namespace.to_string(), space))
                .or_else(|| self.credentials.get(&(namespace.to_string(), [0; 16])))
                .map(|dispatcher| dispatcher.clone() as Arc<dyn Dispatcher>))
        }
    }

    /// Dispatcher whose embedding request costs a fixed wall clock per batch,
    /// whatever the batch's width. Lets a test drive the cycle's
    /// `max_runtime` ceiling without an embedding endpoint: the cycle
    /// enforces its budget between embedding requests.
    struct SlowDispatcher {
        per_batch: std::time::Duration,
        batches: AtomicUsize,
    }

    impl SlowDispatcher {
        fn new(per_batch: std::time::Duration) -> Self {
            Self {
                per_batch,
                batches: AtomicUsize::new(0),
            }
        }
    }

    impl Dispatcher for SlowDispatcher {
        fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.batches.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(self.per_batch);
                Ok(one_hot(text))
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.batches.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(self.per_batch);
                Ok(texts.iter().map(|t| one_hot(t)).collect())
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0xEF; 16]
        }
    }

    struct FaultDispatcher {
        calls: AtomicUsize,
        fault: fn(&[&str]) -> Option<EmbedError>,
    }

    impl FaultDispatcher {
        fn new(fault: fn(&[&str]) -> Option<EmbedError>) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                fault,
            }
        }
    }

    impl Dispatcher for FaultDispatcher {
        fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::Relaxed);
                (self.fault)(&[text]).map_or_else(|| Ok(one_hot(text)), Err)
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::Relaxed);
                (self.fault)(texts)
                    .map_or_else(|| Ok(texts.iter().map(|t| one_hot(t)).collect()), Err)
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0xCD; 16]
        }
    }

    /// Dispatcher that records the thread each pass was polled on, and
    /// declares its own thread occupancy. A pass that only waits belongs on
    /// the shard's reactor; one that occupies the thread polling it belongs
    /// on a blocking lane.
    struct ThreadLoggingDispatcher {
        occupies: bool,
        threads: std::sync::Mutex<Vec<std::thread::ThreadId>>,
        names: std::sync::Mutex<Vec<String>>,
    }

    impl ThreadLoggingDispatcher {
        fn new(occupies: bool) -> Arc<Self> {
            Arc::new(Self {
                occupies,
                threads: std::sync::Mutex::new(Vec::new()),
                names: std::sync::Mutex::new(Vec::new()),
            })
        }

        fn threads(&self) -> Vec<std::thread::ThreadId> {
            self.threads.lock().expect("pass thread log").clone()
        }

        fn names(&self) -> Vec<String> {
            self.names.lock().expect("pass thread name log").clone()
        }

        fn record(&self) {
            self.threads
                .lock()
                .expect("pass thread log")
                .push(std::thread::current().id());
            self.names.lock().expect("pass thread name log").push(
                std::thread::current()
                    .name()
                    .unwrap_or("unnamed")
                    .to_string(),
            );
        }
    }

    impl Dispatcher for ThreadLoggingDispatcher {
        fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.record();
                Ok(one_hot(text))
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.record();
                Ok(texts.iter().map(|t| one_hot(t)).collect())
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            self.occupies
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0xA7; 16]
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        /// The store the worker's sweep reaches. Every seed lands here.
        metadata: Arc<MetadataDb>,
        /// The resolver the worker is constructed over — the same one the
        /// context carries, so the sweep reaches `metadata`.
        stores: NamespaceStores,
        /// The shard-level store. `sweep_targets()` visits one store per
        /// `ns/<id>` directory and **never** this one, so a row seeded here
        /// is a row no worker in this crate ever reaches.
        shard: Arc<MetadataDb>,
        hnsw: Arc<RwLock<StatementHnswIndex>>,
        worker_ctx: WorkerContext,
    }

    fn build_worker_ctx(
        shard_root: &std::path::Path,
        dispatcher: Arc<dyn Dispatcher>,
    ) -> (WorkerContext, Arc<MetadataDb>, Arc<MetadataDb>) {
        // Credential resolution and the operator fallback use this same
        // context in tests and in the shard scheduler.
        let crate::test_support::ShardParts {
            shard,
            stores,
            index,
            hnsw_writer,
        } = crate::test_support::shard_parts(shard_root);
        let bounds = brain_core::bounds::MachineBounds {
            open_namespace_stores_per_shard: 3,
            ..Default::default()
        };
        let stores = stores.with_admission(
            brain_planner::executor::context::NamespaceStorePartition::new(
                brain_core::MemoryBudget::from_sensed(None),
                &bounds,
            ),
        );
        let writer = Arc::new(brain_ops::writer::RealWriterHandle::new(
            stores.clone(),
            hnsw_writer,
        ));
        let executor = crate::test_support::executor_over(&stores, index, dispatcher, writer);
        let metadata = crate::test_support::tenant_store(&executor);
        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        (
            WorkerContext {
                ops,
                shutdown: Arc::new(AtomicBool::new(false)),
            },
            metadata,
            shard,
        )
    }

    fn fixture() -> Fixture {
        fixture_with_dispatcher(Arc::new(HashDispatcher::new()))
    }

    fn fixture_with_dispatcher(dispatcher: Arc<dyn Dispatcher>) -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let hnsw = Arc::new(RwLock::new(
            StatementHnswIndex::new(StatementHnswParams::default_v1()).unwrap(),
        ));
        let (worker_ctx, metadata, shard) = build_worker_ctx(dir.path(), dispatcher);
        let stores = worker_ctx.ops.executor.stores.clone();
        Fixture {
            _dir: dir,
            metadata,
            stores,
            shard,
            hnsw,
            worker_ctx,
        }
    }

    fn now() -> u64 {
        1_700_000_000_000_000_000
    }

    /// Evidence belongs to the same namespace and space as the statement.
    fn seed_evidence_memory(wtxn: &redb::WriteTransaction) -> MemoryId {
        seed_evidence_memory_in_scope(
            wtxn,
            __ts(),
            MemoryId::pack(1, SessionId::DEFAULT.into(), 0),
        )
    }

    fn seed_evidence_memory_in_scope(
        wtxn: &redb::WriteTransaction,
        scope: brain_metadata::RowScope,
        id: MemoryId,
    ) -> MemoryId {
        let row = MemoryMetadata::new_active(
            id,
            scope.namespace(),
            scope.space(),
            SessionId::DEFAULT,
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            16,
            now(),
        );
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&id.to_be_bytes(), row).unwrap();
        }
        memory_scope_index_put(
            wtxn,
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
        id
    }

    /// Seed a single Fact statement with a Person subject + object and
    /// an `is_stateful = false` predicate. Returns the StatementId.
    fn seed_statement(metadata: &Arc<MetadataDb>, n: u8) -> StatementId {
        seed_statement_in_scope(metadata, n, __ts())
    }

    fn seed_statement_in_scope(
        metadata: &Arc<MetadataDb>,
        n: u8,
        scope: brain_metadata::RowScope,
    ) -> StatementId {
        let wtxn = metadata.write_txn().unwrap();

        let subj_id = EntityId::new();
        let obj_id = EntityId::new();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &Entity::new_active(
                subj_id,
                EntityType::PERSON_ID,
                format!("Subject{n}"),
                format!("subject{n}"),
                now(),
            ),
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &Entity::new_active(
                obj_id,
                EntityType::PERSON_ID,
                format!("Object{n}"),
                format!("object{n}"),
                now(),
            ),
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();

        // Open-vocabulary intern matches the path the LLM extractor
        // takes when a brain:fact wildcard predicate lands; the
        // resulting row is `is_stateful=false` so each seeded
        // statement is its own current row (no auto-supersede).
        let pred_id = predicate_intern_or_get(
            &wtxn,
            brain_metadata::DeclScope::base("test"),
            &format!("p_{n}"),
            0,
            now(),
        )
        .unwrap();

        let stmt_id = StatementId::new();
        let evidence = EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            seed_evidence_memory_in_scope(
                &wtxn,
                scope,
                MemoryId::pack(scope.namespace_id, u64::from(n) + 1, 0),
            ),
            brain_core::SourceGroup::from_group_id(1),
            0.9,
            now(),
            ExtractorId::from(0),
        )]);
        let s = Statement::new_root(
            stmt_id,
            StatementKind::Fact,
            SubjectRef::Entity(subj_id),
            pred_id,
            StatementObject::Entity(obj_id),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(0),
            now(),
            1,
        );

        let id = statement_create(&wtxn, scope, brain_core::SessionId::DEFAULT, &s, now()).unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn queue_len(metadata: &Arc<MetadataDb>) -> u64 {
        let rtxn = metadata.read_txn().unwrap();
        let t = rtxn.open_table(STATEMENT_EMBED_QUEUE_TABLE).unwrap();
        t.len().unwrap()
    }

    fn namespace_store(fx: &Fixture, name: &str) -> (SharedMetadataDb, brain_metadata::RowScope) {
        let wtxn = fx.shard.write_txn().unwrap();
        let namespace =
            brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, now()).unwrap();
        wtxn.commit().unwrap();
        let metadata = fx.stores.get(namespace).unwrap();
        let scope = brain_metadata::RowScope::from_bytes(namespace.raw(), [0xA1; 16]);
        (metadata, scope)
    }

    fn install_credentials(fx: &mut Fixture, resolver: CredentialResolver) {
        Rc::get_mut(&mut fx.worker_ctx.ops)
            .unwrap()
            .tenant_embedder_resolver = Some(Arc::new(resolver));
    }

    fn question_bridge() -> Arc<RwLock<StatementQuestionHnswIndex>> {
        Arc::new(RwLock::new(
            StatementQuestionHnswIndex::new(
                brain_index::statement_question_hnsw::statement_question_default_params(),
            )
            .unwrap(),
        ))
    }

    fn assert_routed_texts(dispatcher: &HashDispatcher, subjects: &[u8]) {
        let batches = dispatcher.batches.lock().unwrap();
        // One statement batch and one question batch per statement.
        assert_eq!(batches.len(), subjects.len() + 1);
        assert_eq!(batches[0].len(), subjects.len());
        for batch in batches.iter() {
            for text in batch {
                assert!(
                    subjects.iter().any(|n| {
                        text.contains(&format!("Subject{n}"))
                            || text.contains(&format!("Object{n}"))
                    }),
                    "credential received another scope's text: {text}",
                );
            }
        }
    }

    // ---------- Pure-function tests (no MetadataDb wiring) ----------

    #[test]
    fn ineligible_filters_match_post_filter_chain() {
        // Build the simplest possible Statement value and flip each
        // disqualifying flag in turn to assert
        // `is_eligible_for_embedding`'s contract.
        let id = StatementId::new();
        let subj = EntityId::new();
        let mut s = Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(subj),
            PredicateId::from(1),
            StatementObject::Entity(EntityId::new()),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            now(),
            1,
        );
        assert!(is_eligible_for_embedding(&s));
        s.tombstoned = true;
        assert!(!is_eligible_for_embedding(&s));
        s.tombstoned = false;
        s.superseded_by = Some(StatementId::new());
        assert!(!is_eligible_for_embedding(&s));
        s.superseded_by = None;
        s.subject = SubjectRef::Pending(brain_core::AuditId::new());
        assert!(!is_eligible_for_embedding(&s));
    }

    /// Seed an entity-subject statement with an entity object and an optional
    /// `event_at`, returning its id. Used to drive `render_bridge_questions`
    /// against real entity/predicate rows.
    fn seed_event_statement(
        metadata: &Arc<MetadataDb>,
        n: u8,
        event_at: Option<u64>,
    ) -> StatementId {
        let wtxn = metadata.write_txn().unwrap();
        let subj_id = EntityId::new();
        let obj_id = EntityId::new();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            __ts(),
            &Entity::new_active(
                subj_id,
                EntityType::PERSON_ID,
                format!("Melanie{n}"),
                format!("melanie{n}"),
                now(),
            ),
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            __ts(),
            &Entity::new_active(
                obj_id,
                EntityType::PERSON_ID,
                format!("CharityRace{n}"),
                format!("charityrace{n}"),
                now(),
            ),
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        let pred_id = predicate_intern_or_get(
            &wtxn,
            brain_metadata::DeclScope::base("test"),
            "ran",
            0,
            now(),
        )
        .unwrap();
        let stmt_id = StatementId::new();
        let evidence = EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            seed_evidence_memory(&wtxn),
            brain_core::SourceGroup::from_group_id(1),
            0.9,
            now(),
            ExtractorId::from(0),
        )]);
        let kind = if event_at.is_some() {
            StatementKind::Event
        } else {
            StatementKind::Fact
        };
        let mut s = Statement::new_root(
            stmt_id,
            kind,
            SubjectRef::Entity(subj_id),
            pred_id,
            StatementObject::Entity(obj_id),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(0),
            now(),
            1,
        );
        s.event_at_unix_nanos = event_at;
        let id =
            statement_create(&wtxn, __ts(), brain_core::SessionId::DEFAULT, &s, now()).unwrap();
        wtxn.commit().unwrap();
        id
    }

    #[test]
    fn bridge_questions_tag_every_filled_slot() {
        // An entity-subject event fact with an entity object and an event time
        // yields Object + Subject + Time questions, each tagged with the slot
        // it leaves unbound.
        let fx = fixture();
        let id = seed_event_statement(&fx.metadata, 0, Some(now()));
        let rtxn = fx.metadata.read_txn().unwrap();
        let s = statement_get(&rtxn, id).unwrap().unwrap();
        let qs = render_bridge_questions(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            &s,
        );

        let has = |slot: Slot| qs.iter().any(|(sl, _)| *sl == slot);
        assert!(has(Slot::Object), "object slot always generated");
        assert!(
            has(Slot::Subject),
            "subject slot generated for entity object"
        );
        assert!(has(Slot::Time), "time slot generated when event_at is set");
        // Surfaces are natural text (full subject/object names, spaced pred).
        assert!(qs
            .iter()
            .any(|(sl, q)| *sl == Slot::Time && q.contains("Melanie0") && q.contains("ran")));
        assert!(qs
            .iter()
            .any(|(sl, q)| *sl == Slot::Subject && q.contains("CharityRace0")));
    }

    #[test]
    fn bridge_questions_bound_large_values_at_utf8_boundary() {
        let fx = fixture();
        let id = seed_event_statement(&fx.metadata, 0, Some(now()));
        let rtxn = fx.metadata.read_txn().unwrap();
        let mut statement = statement_get(&rtxn, id).unwrap().unwrap();
        let prefix = "who ran ";
        let object_prefix = "x".repeat(EMBED_TEXT_MAX_BYTES - prefix.len() - 1);
        let expected = format!("{prefix}{object_prefix}");
        for bytes in [16 * 1024, 40 * 1024] {
            let tail = "x".repeat(bytes - object_prefix.len() - '🙂'.len_utf8());
            let value = format!("{object_prefix}🙂{tail}");
            assert_eq!(value.len(), bytes);
            statement.object = StatementObject::Value(StatementValue::Text(value));
            let questions = render_bridge_questions(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                &statement,
            );
            assert!(questions
                .iter()
                .all(|(_, text)| text.len() <= EMBED_TEXT_MAX_BYTES));
            let (_, question) = questions
                .iter()
                .find(|(slot, _)| *slot == Slot::Subject)
                .unwrap();
            assert_eq!(question, &expected);
        }
    }

    #[test]
    fn bridge_questions_omit_time_slot_without_event_at() {
        // A fact with no event time carries no answerable "when …" question, so
        // the Time slot is not generated; Object + Subject still are.
        let fx = fixture();
        let id = seed_event_statement(&fx.metadata, 1, None);
        let rtxn = fx.metadata.read_txn().unwrap();
        let s = statement_get(&rtxn, id).unwrap().unwrap();
        let qs = render_bridge_questions(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            &s,
        );
        assert!(qs.iter().any(|(sl, _)| *sl == Slot::Object));
        assert!(qs.iter().any(|(sl, _)| *sl == Slot::Subject));
        assert!(
            !qs.iter().any(|(sl, _)| *sl == Slot::Time),
            "no time slot without event_at"
        );
    }

    #[test]
    fn bridge_questions_include_time_slot_for_dateless_event() {
        // C1 temporal: a dateless Event (an extracted action with no distinct
        // date) still gets a "when did S P?" Time question — the reader answers
        // it from the evidence memory's `occurred_at`. Built in-memory because
        // `statement_create` rejects an Event with `event_at = None`; here we
        // exercise the pure renderer over persisted entity/predicate deps.
        let fx = fixture();
        let subj_id = EntityId::new();
        let obj_id = EntityId::new();
        let pred_id;
        let evidence_memory;
        {
            let wtxn = fx.metadata.write_txn().unwrap();
            evidence_memory = seed_evidence_memory(&wtxn);
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                __ts(),
                &Entity::new_active(
                    subj_id,
                    EntityType::PERSON_ID,
                    "Melanie".to_string(),
                    "melanie".to_string(),
                    now(),
                ),
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                __ts(),
                &Entity::new_active(
                    obj_id,
                    EntityType::PERSON_ID,
                    "CharityRace".to_string(),
                    "charityrace".to_string(),
                    now(),
                ),
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            pred_id = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("test"),
                "participated_in",
                0,
                now(),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let evidence = EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            evidence_memory,
            brain_core::SourceGroup::from_group_id(1),
            0.9,
            now(),
            ExtractorId::from(0),
        )]);
        let mut s = Statement::new_root(
            StatementId::new(),
            StatementKind::Event,
            SubjectRef::Entity(subj_id),
            pred_id,
            StatementObject::Entity(obj_id),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(0),
            now(),
            1,
        );
        // The whole point: an Event with NO distinct event time.
        s.event_at_unix_nanos = None;

        let rtxn = fx.metadata.read_txn().unwrap();
        let qs = render_bridge_questions(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            &s,
        );
        assert!(
            qs.iter()
                .any(|(sl, q)| *sl == Slot::Time && q.contains("Melanie")),
            "dateless Event must still get a Time bridge question",
        );
        assert!(qs.iter().any(|(sl, _)| *sl == Slot::Object));
        assert!(qs.iter().any(|(sl, _)| *sl == Slot::Subject));
    }

    #[test]
    fn render_value_covers_every_variant() {
        assert_eq!(
            render_statement_value(&StatementValue::Text("hi".into())),
            "hi"
        );
        assert_eq!(render_statement_value(&StatementValue::Integer(-42)), "-42");
        assert_eq!(render_statement_value(&StatementValue::Float(3.5)), "3.5");
        assert_eq!(render_statement_value(&StatementValue::Bool(true)), "true");
        assert_eq!(
            render_statement_value(&StatementValue::UnixNanos(1_700_000_000_000_000_000)),
            "1700000000000000000"
        );
        assert_eq!(
            render_statement_value(&StatementValue::Blob(vec![0u8; 5])),
            "blob:5"
        );
    }

    // ---------- Integration tests against MetadataDb + HNSW ----------

    #[test]
    fn registered_namespace_pays_for_statements_and_question_bridge() {
        let operator = Arc::new(HashDispatcher::new());
        let tenant = Arc::new(HashDispatcher::new());
        let mut fx = fixture_with_dispatcher(operator.clone());
        let (metadata, scope) = namespace_store(&fx, "acme");
        let id = seed_statement_in_scope(&metadata, 1, scope);
        let mut resolver = CredentialResolver::default();
        resolver
            .credentials
            .insert(("acme".to_string(), [0; 16]), tenant.clone());
        install_credentials(&mut fx, resolver);
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_question_bridge(question_bridge());

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 1);
        assert!(fx.hnsw.read().contains(id));
        assert_eq!(queue_len(&metadata), 0);
        assert_routed_texts(&tenant, &[1]);
        assert_eq!(operator.embed_count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn credential_overload_defers_statement_rows() {
        use brain_metadata::llm_credential::LlmCredentialError;
        use brain_ops::embed_credential::{TenantEmbedderResolutionError, TenantEmbedderResolver};

        #[derive(Debug)]
        struct Resolver {
            calls: AtomicUsize,
            busy_from_call: usize,
            tenant: Arc<HashDispatcher>,
        }

        impl TenantEmbedderResolver for Resolver {
            fn embedder_for(
                &self,
                namespace: &str,
                space: [u8; 16],
            ) -> Result<Option<Arc<dyn Dispatcher>>, TenantEmbedderResolutionError> {
                assert_eq!((namespace, space), ("acme", [0xA1; 16]));
                let call = self.calls.fetch_add(1, Ordering::Relaxed);
                if call >= self.busy_from_call {
                    return Err(TenantEmbedderResolutionError::CredentialLookup(
                        LlmCredentialError::StoresBusy,
                    ));
                }
                Ok(Some(self.tenant.clone()))
            }
        }

        // Exercise overload at both selection sites. The bridge-only
        // case pauses after the statement vector has already been installed.
        for busy_from_call in [0, 1] {
            let operator = Arc::new(HashDispatcher::new());
            let tenant = Arc::new(HashDispatcher::new());
            let mut fx = fixture_with_dispatcher(operator.clone());
            let (metadata, scope) = namespace_store(&fx, "acme");
            let id = seed_statement_in_scope(&metadata, 1, scope);
            Rc::get_mut(&mut fx.worker_ctx.ops)
                .unwrap()
                .tenant_embedder_resolver = Some(Arc::new(Resolver {
                calls: AtomicUsize::new(0),
                busy_from_call,
                tenant: tenant.clone(),
            }));
            let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
                .with_question_bridge(question_bridge());

            assert_eq!(
                on_shard(worker.tick(&fx.worker_ctx)).unwrap(),
                busy_from_call
            );
            assert_eq!(operator.embed_count.load(Ordering::Relaxed), 0);
            assert_eq!(tenant.embed_count.load(Ordering::Relaxed), busy_from_call);
            assert_eq!(queue_len(&metadata), 1, "overload must keep the queue row");

            let mut recovered = CredentialResolver::default();
            recovered
                .credentials
                .insert(("acme".into(), [0; 16]), tenant.clone());
            install_credentials(&mut fx, recovered);
            assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 1);
            assert!(fx.hnsw.read().contains(id));
            assert_eq!(queue_len(&metadata), 0);
            assert_routed_texts(&tenant, &[1]);
            assert_eq!(operator.embed_count.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn namespace_without_credential_uses_operator_for_both_embedding_sites() {
        let operator = Arc::new(HashDispatcher::new());
        let mut fx = fixture_with_dispatcher(operator.clone());
        let (metadata, scope) = namespace_store(&fx, "unregistered");
        seed_statement_in_scope(&metadata, 2, scope);
        install_credentials(&mut fx, CredentialResolver::default());
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_question_bridge(question_bridge());

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 1);
        assert_eq!(queue_len(&metadata), 0);
        assert_routed_texts(&operator, &[2]);
    }

    #[test]
    fn two_namespaces_in_one_cycle_each_use_their_own_credential() {
        let operator = Arc::new(HashDispatcher::new());
        let acme = Arc::new(HashDispatcher::new());
        let other = Arc::new(HashDispatcher::new());
        let mut fx = fixture_with_dispatcher(operator.clone());
        let (acme_store, acme_scope) = namespace_store(&fx, "acme");
        let (other_store, other_scope) = namespace_store(&fx, "other");
        let acme_id = seed_statement_in_scope(&acme_store, 3, acme_scope);
        let other_id = seed_statement_in_scope(&other_store, 4, other_scope);
        let resolver = CredentialResolver {
            credentials: BTreeMap::from([
                (("acme".to_string(), [0; 16]), acme.clone()),
                (("other".to_string(), [0; 16]), other.clone()),
            ]),
        };
        install_credentials(&mut fx, resolver);
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_question_bridge(question_bridge());

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 2);
        assert!(fx.hnsw.read().contains(acme_id));
        assert!(fx.hnsw.read().contains(other_id));
        assert_eq!(queue_len(&acme_store), 0);
        assert_eq!(queue_len(&other_store), 0);
        assert_routed_texts(&acme, &[3]);
        assert_routed_texts(&other, &[4]);
        assert_eq!(operator.embed_count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn spaces_with_different_credentials_never_share_a_batch() {
        let operator = Arc::new(HashDispatcher::new());
        let inherited = Arc::new(HashDispatcher::new());
        let space_owned = Arc::new(HashDispatcher::new());
        let mut fx = fixture_with_dispatcher(operator.clone());
        let (metadata, first_scope) = namespace_store(&fx, "acme");
        let second_scope =
            brain_metadata::RowScope::from_bytes(first_scope.namespace_id, [0xB2; 16]);
        for (n, scope) in [
            (5, first_scope),
            (6, second_scope),
            (7, first_scope),
            (8, second_scope),
        ] {
            seed_statement_in_scope(&metadata, n, scope);
        }
        let resolver = CredentialResolver {
            credentials: BTreeMap::from([
                (("acme".to_string(), [0; 16]), inherited.clone()),
                (
                    ("acme".to_string(), second_scope.space_id_bytes),
                    space_owned.clone(),
                ),
            ]),
        };
        install_credentials(&mut fx, resolver);
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_question_bridge(question_bridge());

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 4);
        assert_eq!(fx.hnsw.read().len(), 4);
        assert_eq!(queue_len(&metadata), 0);
        assert_routed_texts(&inherited, &[5, 7]);
        assert_routed_texts(&space_owned, &[6, 8]);
        assert_eq!(operator.embed_count.load(Ordering::Relaxed), 0);
    }

    /// The worker reads through the **resolver**, so it finds a row a tenant
    /// store holds and nothing the shard-level store holds.
    ///
    /// The ninth instance of one defect class: a worker taking a single
    /// `Arc<MetadataDb>` is handed the shard store by its wiring, and
    /// `sweep_targets()` visits one store per `ns/<id>` directory and never
    /// that one. The embed queue is written by `statement_create` into the
    /// namespace's own database, so the worker drained a queue that is always
    /// empty and statement semantic search stayed dead wherever rows were
    /// seeded.
    ///
    /// Two decoys in the shard store, because one alone is ambiguous: an
    /// embeddable statement there must not reach the HNSW, and a queue row
    /// naming no statement must still be in that queue afterwards — a visited
    /// store would have dropped it as unembeddable, which is the one signal
    /// that does not depend on whether the shard store happens to be keyed.
    #[test]
    fn the_sweep_reaches_a_tenant_store_and_never_the_shared_one() {
        let fx = fixture();
        let tenant = seed_statement(&fx.metadata, 1);
        let decoy = seed_statement(&fx.shard, 2);
        let dangling = StatementId::new();
        {
            let wtxn = fx.shard.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(STATEMENT_EMBED_QUEUE_TABLE).unwrap();
                t.insert(&dangling.to_bytes(), &now()).unwrap();
            }
            wtxn.commit().unwrap();
        }
        assert_eq!(queue_len(&fx.metadata), 1);
        assert_eq!(queue_len(&fx.shard), 2);

        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone());
        let processed = on_shard(worker.tick(&fx.worker_ctx)).unwrap();

        assert_eq!(processed, 1, "one row, and it is the tenant store's");
        assert!(
            fx.hnsw.read().contains(tenant),
            "the row the tenant store holds must be embedded",
        );
        assert!(
            !fx.hnsw.read().contains(decoy),
            "a row only the shard store holds must never be embedded",
        );
        assert_eq!(queue_len(&fx.metadata), 0, "the tenant queue drained");
        assert_eq!(
            queue_len(&fx.shard),
            2,
            "the shard store's queue is untouched, including the row a visit would have dropped",
        );
    }

    #[test]
    fn tick_embeds_pending_statements_and_marks_them() {
        let fx = fixture();
        let ids: Vec<StatementId> = (0..5).map(|i| seed_statement(&fx.metadata, i)).collect();
        assert_eq!(queue_len(&fx.metadata), 5);

        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone());

        let processed = on_shard(worker.tick(&fx.worker_ctx)).unwrap();
        assert_eq!(processed, 5);
        for id in &ids {
            assert!(
                fx.hnsw.read().contains(*id),
                "statement {id:?} missing from HNSW"
            );
        }
        assert_eq!(queue_len(&fx.metadata), 0, "queue drained");
    }

    #[test]
    fn tick_retires_missing_statement_without_reporting_an_embed() {
        let dispatcher = Arc::new(HashDispatcher::new());
        let fx = fixture_with_dispatcher(dispatcher.clone());
        let missing = seed_statement(&fx.metadata, 0);
        {
            let wtxn = fx.metadata.write_txn().unwrap();
            {
                let mut statements = wtxn.open_table(STATEMENTS_TABLE).unwrap();
                statements.remove(&missing.to_bytes()).unwrap();
            }
            wtxn.commit().unwrap();
        }
        assert_eq!(queue_len(&fx.metadata), 1);
        {
            let rtxn = fx.metadata.read_txn().unwrap();
            assert!(statement_get(&rtxn, missing).unwrap().is_none());
            assert_eq!(statement_space(&rtxn, missing).unwrap(), None);
        }

        let metrics = Arc::new(StatementEmbedMetrics::new());
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_metrics(metrics.clone());

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 1);
        assert_eq!(queue_len(&fx.metadata), 0, "stale entry retired");
        assert!(!fx.hnsw.read().contains(missing));
        assert_eq!(dispatcher.embed_count.load(Ordering::Relaxed), 0);
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.rows_embedded_total, 0);
        assert_eq!(snapshot.rows_skipped_total, 1);
        assert_eq!(snapshot.embed_errors_total, 0);

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 0);
        assert_eq!(queue_len(&fx.metadata), 0, "stale entry stays retired");
        assert_eq!(dispatcher.embed_count.load(Ordering::Relaxed), 0);
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.cycles_total, 2);
        assert_eq!(snapshot.rows_embedded_total, 0);
        assert_eq!(snapshot.rows_skipped_total, 1, "retirement counted once");
    }

    #[test]
    fn tick_embeds_present_statement_alongside_stale_queue_entry() {
        let dispatcher = Arc::new(HashDispatcher::new());
        let fx = fixture_with_dispatcher(dispatcher.clone());
        let present = seed_statement(&fx.metadata, 0);
        let missing = StatementId::new();
        {
            let wtxn = fx.metadata.write_txn().unwrap();
            {
                let mut queue = wtxn.open_table(STATEMENT_EMBED_QUEUE_TABLE).unwrap();
                queue.insert(&missing.to_bytes(), &now()).unwrap();
            }
            wtxn.commit().unwrap();
        }
        assert_eq!(queue_len(&fx.metadata), 2);

        let metrics = Arc::new(StatementEmbedMetrics::new());
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_metrics(metrics.clone());

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 2);
        assert_eq!(queue_len(&fx.metadata), 0);
        assert!(fx.hnsw.read().contains(present));
        assert!(!fx.hnsw.read().contains(missing));
        assert_eq!(dispatcher.embed_count.load(Ordering::Relaxed), 1);
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.rows_embedded_total, 1);
        assert_eq!(snapshot.rows_skipped_total, 1);
        assert_eq!(snapshot.embed_errors_total, 0);
    }

    #[test]
    fn stale_queue_entry_is_retired_even_when_question_bridge_defers() {
        let fx = fixture();
        let missing = StatementId::new();
        {
            let wtxn = fx.metadata.write_txn().unwrap();
            {
                let mut queue = wtxn.open_table(STATEMENT_EMBED_QUEUE_TABLE).unwrap();
                queue.insert(&missing.to_bytes(), &now()).unwrap();
            }
            wtxn.commit().unwrap();
        }
        let metrics = Arc::new(StatementEmbedMetrics::new());
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_metrics(metrics.clone())
            .with_question_bridge(question_bridge());
        let started = Instant::now() - worker.config.max_runtime;

        // A missing statement has no bridge work, even after the cycle budget expires.
        let processed = on_shard(worker.drain_store(
            &fx.metadata,
            "test",
            &fx.worker_ctx,
            &mut EmbedTick {
                started,
                failures: EmbedFailures::default(),
            },
        ))
        .unwrap();
        assert_eq!(processed, 1);
        assert_eq!(queue_len(&fx.metadata), 0);
        assert!(!fx.hnsw.read().contains(missing));
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.rows_embedded_total, 0);
        assert_eq!(snapshot.rows_skipped_total, 1);
    }

    #[test]
    fn a_waiting_provider_embeds_on_the_reactor_and_takes_no_blocking_lane() {
        let embedder = ThreadLoggingDispatcher::new(false);
        let fx = fixture_with_dispatcher(embedder.clone());
        for i in 0..3 {
            seed_statement(&fx.metadata, i);
        }
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone());
        let reactor = on_shard(async {
            worker.tick(&fx.worker_ctx).await.expect("tick");
            std::thread::current().id()
        });
        let passes = embedder.threads();
        assert!(!passes.is_empty(), "the tick embedded nothing to measure");
        for thread in passes {
            assert_eq!(
                thread, reactor,
                "a provider whose pass is a wait must be awaited on the shard's own reactor, \
                 holding no blocking lane for the round trip"
            );
        }
    }

    #[test]
    fn a_provider_that_occupies_its_thread_still_runs_off_the_reactor() {
        let embedder = ThreadLoggingDispatcher::new(true);
        let fx = fixture_with_dispatcher(embedder.clone());
        for i in 0..3 {
            seed_statement(&fx.metadata, i);
        }
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone());
        let reactor = on_shard(async {
            worker.tick(&fx.worker_ctx).await.expect("tick");
            std::thread::current().id()
        });
        let passes = embedder.threads();
        assert!(!passes.is_empty(), "the tick embedded nothing to measure");
        for thread in passes {
            assert_ne!(
                thread, reactor,
                "an uninterruptible pass must keep off the thread the shard's other tasks run on"
            );
        }
        for name in embedder.names() {
            assert!(
                name.starts_with("brain-embed-intra-"),
                "an uninterruptible pass must run inside the intra-op pool that confines its \
                 matmul, not on whichever Rayon pool happens to be current; ran on {name}"
            );
        }
    }

    #[test]
    fn tick_skips_tombstoned_statements() {
        let fx = fixture();
        let active = seed_statement(&fx.metadata, 0);
        let dead = seed_statement(&fx.metadata, 1);
        {
            let wtxn = fx.metadata.write_txn().unwrap();
            statement_tombstone(&wtxn, dead, brain_core::TombstoneReason::UserRequest, now())
                .unwrap();
            wtxn.commit().unwrap();
        }
        // statement_tombstone removed the queue row already; only the
        // active statement remains pending.
        assert_eq!(queue_len(&fx.metadata), 1);

        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone());
        let processed = on_shard(worker.tick(&fx.worker_ctx)).unwrap();
        assert_eq!(processed, 1);
        assert!(fx.hnsw.read().contains(active));
        assert!(!fx.hnsw.read().contains(dead));
    }

    #[test]
    fn tick_respects_max_per_tick() {
        let fx = fixture();
        for i in 0..20 {
            seed_statement(&fx.metadata, i);
        }
        assert_eq!(queue_len(&fx.metadata), 20);

        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone()).with_knobs(
            StatementEmbedKnobs {
                batch_size: 5,
                max_per_tick: 7,
            },
        );

        let processed = on_shard(worker.tick(&fx.worker_ctx)).unwrap();
        assert_eq!(processed, 7, "max_per_tick honoured");
        assert_eq!(queue_len(&fx.metadata), 13);
        assert_eq!(fx.hnsw.read().len(), 7);
    }

    #[test]
    fn tick_idempotent_on_re_run() {
        let fx = fixture();
        seed_statement(&fx.metadata, 0);
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone());

        let first = on_shard(worker.tick(&fx.worker_ctx)).unwrap();
        assert_eq!(first, 1);
        assert_eq!(fx.hnsw.read().len(), 1);

        // Re-run: queue drained, nothing to embed. Idempotent.
        let second = on_shard(worker.tick(&fx.worker_ctx)).unwrap();
        assert_eq!(second, 0);
        assert_eq!(fx.hnsw.read().len(), 1, "no duplicate inserts");
    }

    #[test]
    fn tick_isolates_one_poison_row_in_a_full_batch() {
        let dispatcher = Arc::new(FaultDispatcher::new(|texts| {
            texts
                .iter()
                .any(|text| text.contains("p_31"))
                .then(|| EmbedError::ProviderError {
                    provider: "test",
                    status: 400,
                    message: "synthetic rejection".into(),
                })
        }));
        let fx = fixture_with_dispatcher(dispatcher.clone());
        let ids: Vec<_> = (0..32).map(|n| seed_statement(&fx.metadata, n)).collect();
        let metrics = Arc::new(StatementEmbedMetrics::new());
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_metrics(metrics.clone());

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 31);
        assert_eq!(queue_len(&fx.metadata), 0);
        let index = fx.hnsw.read();
        assert_eq!(index.len(), 31);
        assert!(ids[..31].iter().all(|id| index.contains(*id)));
        assert!(!index.contains(ids[31]));
        assert_eq!(dispatcher.calls.load(Ordering::Relaxed), 33);
        assert_eq!(metrics.snapshot().embed_errors_total, 1);
    }

    #[test]
    fn timeout_stops_the_space_and_retires_the_row_on_the_fifth_attempt() {
        for total in [1, 8] {
            let dispatcher = Arc::new(FaultDispatcher::new(|_| {
                Some(EmbedError::ProviderTimeout { provider: "test" })
            }));
            let fx = fixture_with_dispatcher(dispatcher.clone());
            for n in 0..total {
                seed_statement(&fx.metadata, n);
            }
            let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone()).with_knobs(
                StatementEmbedKnobs {
                    batch_size: 1,
                    ..Default::default()
                },
            );

            for attempt in 1..=5 {
                assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 0);
                assert_eq!(dispatcher.calls.load(Ordering::Relaxed), attempt);
                let remaining = if attempt == 5 { total - 1 } else { total };
                assert_eq!(queue_len(&fx.metadata), u64::from(remaining));
            }
            assert_eq!(fx.hnsw.read().len(), 0);
        }
    }

    #[test]
    fn credential_failure_never_consumes_the_row_retry_budget() {
        let dispatcher = Arc::new(FaultDispatcher::new(|_| {
            Some(EmbedError::ProviderAuth { provider: "test" })
        }));
        let fx = fixture_with_dispatcher(dispatcher.clone());
        for n in 0..2 {
            seed_statement(&fx.metadata, n);
        }
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_knobs(StatementEmbedKnobs {
                batch_size: 1,
                ..Default::default()
            })
            .with_question_bridge(question_bridge());
        for attempt in 1..=6 {
            assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 0);
            assert_eq!(dispatcher.calls.load(Ordering::Relaxed), attempt);
            assert_eq!(queue_len(&fx.metadata), 2);
        }
        assert!(worker.retries.lock().rows.is_empty());
    }

    #[test]
    fn permanent_bridge_failure_retires_the_trigger_but_keeps_the_statement_vector() {
        let dispatcher = Arc::new(FaultDispatcher::new(|texts| {
            (texts.len() > 1).then(|| EmbedError::ProviderDecode {
                provider: "test",
                detail: "synthetic failure".into(),
            })
        }));
        let fx = fixture_with_dispatcher(dispatcher.clone());
        let id = seed_statement(&fx.metadata, 0);
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_question_bridge(question_bridge());

        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 1);
        assert!(fx.hnsw.read().contains(id));
        assert_eq!(queue_len(&fx.metadata), 0);
        assert_eq!(on_shard(worker.tick(&fx.worker_ctx)).unwrap(), 0);
        assert_eq!(dispatcher.calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn transient_bridge_failure_retries_only_the_questions() {
        let dispatcher = Arc::new(FaultDispatcher::new(|texts| {
            (texts.len() > 1).then_some(EmbedError::ProviderTimeout { provider: "test" })
        }));
        let fx = fixture_with_dispatcher(dispatcher.clone());
        let id = seed_statement(&fx.metadata, 0);
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_question_bridge(question_bridge());

        for attempt in 1..=5 {
            on_shard(worker.tick(&fx.worker_ctx)).unwrap();
            assert!(fx.hnsw.read().contains(id));
            assert_eq!(dispatcher.calls.load(Ordering::Relaxed), 1 + attempt);
            assert_eq!(queue_len(&fx.metadata), if attempt < 5 { 1 } else { 0 });
        }
    }

    #[test]
    fn retry_bookkeeping_caps_both_indexes_and_evicts_the_oldest_entry() {
        for seen in [MAX_RETRY_ENTRIES + 1, 2 * MAX_RETRY_ENTRIES] {
            let mut retries = RetryRows::default();
            for i in 0..seen {
                let id = StatementId::from_uuid(uuid::Uuid::from_u128(i as u128));
                assert!(!retries.attempt_exhausted(id));
            }
            assert_eq!(retries.rows.len(), MAX_RETRY_ENTRIES);
            assert_eq!(retries.oldest.len(), MAX_RETRY_ENTRIES);
            assert_eq!(
                retries.oldest.first().unwrap().0,
                (seen - MAX_RETRY_ENTRIES) as u64
            );
        }
    }

    #[test]
    fn tick_stops_at_max_runtime_and_leaves_queue() {
        // A forward pass is uninterruptible, so the cycle's only chance to
        // honour `max_runtime` is between batches. Twenty batches at 50 ms
        // each is 1 s of passes against a 120 ms budget: the cycle must stop
        // at the budget, embed only the batches that fit, and leave every
        // row it did not reach in the queue.
        let dispatcher = Arc::new(SlowDispatcher::new(std::time::Duration::from_millis(50)));
        let fx = fixture_with_dispatcher(dispatcher.clone());
        for i in 0..40 {
            seed_statement(&fx.metadata, i);
        }
        assert_eq!(queue_len(&fx.metadata), 40);

        let budget = std::time::Duration::from_millis(120);
        let mut cfg = WorkerConfig::defaults_for(WorkerKind::StatementEmbed);
        cfg.max_runtime = budget;
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_config(cfg)
            .with_knobs(StatementEmbedKnobs {
                batch_size: 2,
                max_per_tick: 40,
            });

        let started = Instant::now();
        let processed = on_shard(worker.tick(&fx.worker_ctx)).unwrap();
        let elapsed = started.elapsed();

        assert!(
            processed < 40,
            "cycle drained the whole queue past its budget: processed {processed}",
        );
        assert_eq!(
            queue_len(&fx.metadata),
            40 - processed as u64,
            "rows the cycle did not reach must keep their queue entries",
        );
        assert_eq!(
            fx.hnsw.read().len(),
            processed,
            "every processed row landed"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "cycle ran {elapsed:?} against a {budget:?} budget",
        );
        assert!(
            dispatcher.batches.load(Ordering::Relaxed) < 20,
            "every batch ran, so the budget bounded nothing",
        );
    }

    #[test]
    fn question_bridge_stops_at_max_runtime_and_keeps_queue_rows() {
        // The bridge embeds one batch per statement, so it is the longer half
        // of a loaded cycle. It is bounded by the same budget, and because the
        // queue row is the only trigger for bridge generation, a statement the
        // budget stopped short of keeps its row.
        let dispatcher = Arc::new(SlowDispatcher::new(std::time::Duration::from_millis(50)));
        let fx = fixture_with_dispatcher(dispatcher.clone());
        for i in 0..20 {
            seed_statement(&fx.metadata, i);
        }
        assert_eq!(queue_len(&fx.metadata), 20);

        let bridge = Arc::new(RwLock::new(
            StatementQuestionHnswIndex::new(
                brain_index::statement_question_hnsw::statement_question_default_params(),
            )
            .unwrap(),
        ));
        let budget = std::time::Duration::from_millis(200);
        let mut cfg = WorkerConfig::defaults_for(WorkerKind::StatementEmbed);
        cfg.max_runtime = budget;
        let worker = StatementEmbedWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_config(cfg)
            .with_question_bridge(bridge.clone());

        let started = Instant::now();
        on_shard(worker.tick(&fx.worker_ctx)).unwrap();
        let elapsed = started.elapsed();

        assert_eq!(fx.hnsw.read().len(), 20, "the durable embed completed");
        let remaining = queue_len(&fx.metadata);
        assert!(
            remaining > 0,
            "statements the bridge did not reach must keep their queue rows",
        );
        assert!(
            remaining < 20,
            "the bridge must make progress before the budget stops it",
        );
        assert!(
            elapsed < std::time::Duration::from_millis(700),
            "cycle ran {elapsed:?} against a {budget:?} budget",
        );
    }
}
