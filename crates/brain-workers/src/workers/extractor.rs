//! `ExtractorWorker` — drains the post-ENCODE extractor queue and
//! materialises entity / statement / relation / mention-edge rows
//! from the three-tier extractor framework's output.
//!
//! ## Why this exists
//!
//! Before this worker landed, ENCODE wrote a memory row and a vector
//! into HNSW and stopped there. The phase bodies's entities,
//! statements, and relations only appeared when an operator hand-wrote
//! them through `ENTITY_CREATE` / `STATEMENT_CREATE` / `RELATION_CREATE`
//! wire ops. ExtractorWorker turns ENCODE into a typed-graph-rich
//! operation: every encoded memory runs through pattern + classifier +
//! LLM tiers, items are resolved against the entity registry, and the
//! resulting graph rows are written transactionally.
//!
//! ## Flow per cycle
//!
//! 1. Drain up to `drain_per_cycle` `(memory_id, text)` pairs from the
//!    writer-fed channel.
//! 2. For each pair: probe the per-memory audit table; skip if already
//!    processed (queue-replay idempotency).
//! 3. Build a `brain_extractors::Memory` and an `ExtractionContext`.
//! 4. Run every enabled extractor in the registry.
//! 5. Merge the per-extractor outputs into one `Vec<ExtractedItem>`.
//! 6. Apply the merged result inside one redb write txn:
//!    - Resolve each `EntityMention` via the resolver gauntlet
//!      (exact / alias / trigram-fuzzy / create).
//!    - Write one `Mentions` edge per resolved entity
//!      (memory → entity, asymmetric).
//!    - Resolve each `StatementMention` / `RelationMention` against
//!      the in-cycle `surface → EntityId` map, intern the predicate /
//!      relation_type, and call the internal write helpers.
//! 7. Record an `ExtractorPipelineAuditEntry` and commit.
//!
//! ## Backpressure and failure
//!
//! - Full channel: writer drops the enqueue with a warn (encode never
//!   fails). Backfill is the recovery path.
//! - Per-memory apply and gate failures use bounded, widening retries;
//!   deterministic failures and exhausted retries receive a durable
//!   terminal failure audit and leave the extraction queue.
//! - LLM tier unavailable: the registered LLM extractor returns
//!   `Failure(reason)` deterministically; pattern + classifier still run.
//! - A transient LLM-tier failure retries with widening backoff under a bounded
//!   budget. It is charged to the memory only when the provider is demonstrably
//!   reachable; an exhausted memory gets a terminal audit row and leaves the
//!   extraction queue.
use brain_core::derivation_timing::{
    self, Attempt as StageAttempt, Cycle as StageCycle, Outcome as TimingOutcome,
    Sample as StageSample, Stage as TimingStage, UncitedRestatement,
};
use brain_core::nodes::{IngestedAt, SourceContext};
use brain_extractors::framework::extractor::ExtractionOverflow;
use brain_llm::client::ProviderCallDiagnostics;
use brain_metadata::{CandidateRefusal, StatementWriteTransaction, MAX_DERIVATION_CANDIDATES};
use futures_util::future::LocalBoxFuture;
use futures_util::stream::{FuturesUnordered, StreamExt as _};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::num::NonZeroUsize;
use std::ops::Bound::Included;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{oneshot, Semaphore};

use super::cycle_deadline::CycleDeadline;
use super::space_backoff::{
    ProviderAdmission, SpaceBackoff, FAULT_BACKOFF_BASE_MS, NO_CREDENTIAL_RETRY_MS,
};
use super::space_entity_index::{SpaceEntityIndexPort, SpaceEntityPhase};
use super::{
    ActiveDerivationInput, CommitGate, DerivationMemberOutcome, SpaceDerivationCommitted,
    SpaceDerivationInput, SpaceDerivationMember, SpaceDerivationPort, SpaceDerivationPortError,
    SpaceDerivationStages, SpaceDerivationTarget, SpaceStep, StepStop,
};
use brain_core::nodes::assertion_derivation::{
    AdmitFailure, ComposeFailure, ComposeLimits, ComposedAssertions, DerivationError,
    DerivationReceipt, DetectFailure, DetectedSpans, StageState,
    MAX_DERIVATION_CANDIDATES as MAX_ASSERTION_CANDIDATES, MAX_DETECTED_SPANS, MAX_SLOT_DOWNGRADES,
};
use brain_core::{
    AuditId, EntityId, ExtractorId, Memory as CoreMemory, MemoryId, MemoryKind, Salience,
    SessionId, SpaceId,
};
use brain_core::{StatementKind, StatementObject, StatementValue, SubjectRef};
use brain_extractors::classifier::model::{ClassifyBudget, ClassifyProgress};
use brain_extractors::classifier::ClassifierDetectionConfig;
use brain_extractors::framework::assertion_stages::{
    extract_with_settled_detection, ComposePort, ComposeStageLimits, ComposeWindowLimits,
    ComposeWindowsError, DetectInput, DetectLimits, DetectPort, ExtractionObservation,
    ExtractionPlan, MemoryOrigin, StageOutput,
};
use brain_extractors::framework::extractor::BatchRowOutcome;
use brain_extractors::{
    build_registry_from_definitions,
    resolver::{
        resolve_or_create_with_deps, Disambiguation, EmbeddingDeps, EntityDisambiguator,
        PendingVerdict, PrecomputedVerdicts, ResolutionTier, ResolverError, StagedEntityVectors,
    },
    EntityMention, ExtractedItem, ExtractionContext, ExtractionFailureClass, ExtractionResult,
    ExtractionStatus, Extractor, ExtractorContext, ExtractorRegistry, LlmCacheContext,
    MaterializeDeps, StatementMention, TriggerDecision, SYSTEM_NAMESPACE,
};
use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_metadata::audit_write;
use brain_metadata::relation::types::relation_type_intern_or_get;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::tables::audit::{
    extraction_status, resolution_outcome, ExtractionAudit, ResolutionAudit,
};
use brain_metadata::tables::edge::{
    self, derived_by, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use brain_metadata::tables::extractor_audit::{
    apply_attempts, clear_apply_attempts, pipeline_status, record_apply_failure, record_extracted,
    tier_status, transient_budget_spent, ApplyAttemptKey, ApplyAttemptScope, ApplyAttempts,
    ExtractorItemCounts, ExtractorPipelineAuditEntry, TransientRetryBudget,
};
use brain_metadata::tables::predicate::{PREDICATES_TABLE, PREDICATE_EMBEDDINGS_TABLE};
use brain_metadata::tables::relation::RELATION_TYPE_EMBEDDINGS_TABLE;
use brain_metadata::{
    entity_get_inside_wtxn, pipeline_has_extracted, resolution_audit_write, retraction_matches,
    MAX_DERIVATIONS_PER_RECORD,
};
use brain_metadata::{llm_spend_add, tables::llm_spend::llm_spend_stage};
use brain_ops::apply::encode_helpers::{
    fetch_extractor_context, ExtractorContextError, ExtractorContextFetchConfig,
    DEFAULT_EXTRACTOR_CONTEXT_TOP_M,
};
use brain_ops::apply::{RedbFault, StorageFault};
use brain_ops::writer::extractor_writes::{
    relation_create_internal, statement_create_internal, RelationCreatePayload,
    StatementCreatePayload,
};
use brain_ops::{
    CausalEdgeEnqueue, CausalEdgeMetrics, ExtractorEnqueue, ExtractorItemKind, ExtractorMetrics,
    ResolverOutcome, TierKind as MetricTierKind, TierStatus as MetricTierStatus,
};
use futures_lite::FutureExt;
use glommio::timer::sleep;
use parking_lot::{Mutex, RwLock};
use redb::ReadableTable;
use tracing::{debug, trace, warn};

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;
use brain_planner::executor::context::NamespaceStores;
use futures_lite::future::block_on;

mod commit_scheduler;
mod member_lifecycle;
mod offer_check;
mod space_metrics;
mod space_permits;
mod space_visits;
mod space_wants;
mod step_bound;

use brain_core::commit_counts::HeldBack;
use brain_core::conflict_key::ConflictKeys;
use brain_core::derivation_order::OriginKey;
use brain_core::retry_backoff::RetryBackoff;
use brain_llm::providers::limiter::ProviderSlots;
use commit_scheduler::CommitScheduler;
use member_lifecycle::{
    ClaimRef, Dequeued, Eligibility, KeptComposition, MemberLifecycle, Released, Resubmission,
    Submission, SweepVerdict,
};
use offer_check::{
    mark_restated, offer_is_stale, reads_offer, replaces_first, uncited_restatements, MemoryWords,
};
use space_permits::{PreparationPermit, SpacePermitLimits, SpacePermits};
use space_visits::{SpaceVisits, VisitOrder};
use space_wants::SpaceWants;
use step_bound::{BoundedPort, StepBound};

type MetadataStore = brain_planner::SharedMetadataDb;

/// Worker-specific knobs that don't fit `WorkerConfig`. Defaults
/// match the plan's "200ms–2s per memory with LLM, 6ms without"
/// latency budget. The cycle admits work within `max_runtime`.
#[derive(Clone, Copy, Debug)]
pub struct ExtractorKnobs {
    /// Hard cap on memories drained per cycle. Lower than AutoEdge's
    /// 256 because extraction is heavier (pattern + classifier inference
    /// + LLM round-trip).
    pub drain_per_cycle: usize,
    /// When `true`, the worker probes the per-memory audit table and
    /// skips memories that have already been processed. The plan's
    /// "queue-replay idempotency" guard. Set to `false` for tests
    /// that want to drive multiple extraction passes against the same
    /// memory (e.g., re-extraction backfill).
    pub skip_already_extracted: bool,
    /// Number of memories the pipeline batches into one classifier
    /// forward pass. Single-input model inference is ~4s on CPU
    /// (DeBERTa-v3-small + BiLSTM + span head); a batched backbone
    /// pass over 8 rows completes in ~1-2x the single-input cost
    /// because the GEMMs saturate the CPU's vector units. Tunable via
    /// `[workers.extractor] batch_size` in the server config for ops
    /// who need to balance throughput against per-encode tail latency.
    pub batch_size: usize,
}

pub const DEFAULT_EXTRACTOR_DRAIN_PER_CYCLE: usize = 32;
pub const DEFAULT_EXTRACTOR_SKIP_AUDITED: bool = true;
/// How many rows `load_pending_batch` over-drains per `want`: it scans up
/// to `want * FACTOR` front rows (bounded by [`EXTRACTION_QUEUE_MAX_SCAN`])
/// to page past a front window stuck in transient-failure backoff, so a
/// due row deeper in the queue is still found and processed this cycle
/// instead of being starved behind the backing-off front.
const EXTRACTION_QUEUE_OVERDRAIN_FACTOR: usize = 8;

/// Hard ceiling on rows scanned per `load_pending_batch` call so the
/// over-drain stays bounded even when `want` is large and the whole front
/// of the queue is backing off.
const EXTRACTION_QUEUE_MAX_SCAN: usize = 1024;

/// Micro-batches a derivation cycle may have in flight at once.
///
/// The window is counted in memories, because everything this worker overlaps
/// shares the shard's one request lane and what grows with the overlap is
/// memories resident, not batches. Never zero: a cycle that launches no batch
/// derives nothing from a queue that is not empty.
#[must_use]
/// One of `namespace`'s micro-batches: the configured width, never wider than
/// the namespace's share of its provider key's adaptive window, so a refusal
/// that halves the window narrows the next micro-batch. A namespace with no
/// registry row runs at the configured width; its memories are refused
/// before any call.
fn namespace_fanout(
    stores: &NamespaceStores,
    namespace: brain_core::NamespaceId,
    configured: usize,
) -> usize {
    let name = stores.shared().read_txn().ok().and_then(|rtxn| {
        brain_metadata::namespace::namespace_name(&rtxn, namespace)
            .ok()
            .flatten()
    });
    name.map_or(configured, |name| {
        brain_llm::providers::pool::namespace_slots(&name).fanout(configured)
    })
}

fn overlapped_batches(bounds: &brain_core::bounds::MachineBounds, micro_batch: usize) -> usize {
    (bounds.inflight_memories / micro_batch.max(1)).max(1)
}

/// Bytes a single namespace's rendered vocabulary block is budgeted at.
///
/// The block lists a namespace's declared entity types, predicates and
/// relation types as prompt text. A schema large enough to exceed this is
/// possible but not typical, and the consequence of under-pricing it is
/// only that the batch runs alongside slightly more than it should — the
/// per-memory terms dominate the estimate by orders of magnitude.
const VOCABULARY_BYTES_PER_NAMESPACE_ESTIMATE: u64 = 8 * 1024;

impl Default for ExtractorKnobs {
    fn default() -> Self {
        Self {
            drain_per_cycle: DEFAULT_EXTRACTOR_DRAIN_PER_CYCLE,
            skip_already_extracted: DEFAULT_EXTRACTOR_SKIP_AUDITED,
            batch_size: brain_core::bounds::active().llm_fanout,
        }
    }
}

/// Wiring bundle for the CausalEdgeWorker fan-out. When the
/// ExtractorWorker writes a statement whose predicate qname matches
/// `whitelist_qnames`, it pushes the new `StatementId` onto `sender`
/// so the CausalEdgeWorker can walk the cause/effect graph. The
/// extractor never blocks: on a full channel it bumps `metrics.drops`
/// and moves on (the statement is still committed; the auto-edge
/// derivation is just deferred until the next live causal statement
/// or a future re-extraction).
///
/// The qname-vs-id check happens here (not via `PredicateId`) because
/// the ExtractorWorker already has the parsed `(namespace, name)`
/// from `sm.predicate_qname` and the CausalEdgeWorker independently
/// validates predicate ids on its side. Matching by qname avoids a
/// circular dependency on the CausalEdgeWorker's resolved set.
#[derive(Clone)]
pub struct CausalEdgeFeed {
    pub sender: flume::Sender<CausalEdgeEnqueue>,
    pub metrics: Arc<CausalEdgeMetrics>,
    /// `(namespace, name)` pairs whose presence triggers an enqueue.
    /// Substrate-only deployments leave this empty by construction
    /// (no `[workers.causal_edge]` wiring) and the filter never fires.
    pub whitelist_qnames: std::collections::HashSet<(String, String)>,
}

/// Per-shard ExtractorWorker. Owns the receiver end of the writer's
/// extractor channel.
pub struct ExtractorWorker {
    config: WorkerConfig,
    knobs: ExtractorKnobs,
    retry_policy: ExtractorRetryPolicy,
    queue: flume::Receiver<ExtractorEnqueue>,
    next_wake: Mutex<Option<Instant>>,
    space_input: Option<flume::Receiver<()>>,
    /// Shared with the writer's enqueue path; both sides bump the
    /// same atomics. Defaults to a fresh local instance when the
    /// scheduler doesn't wire one.
    metrics: Arc<ExtractorMetrics>,
    /// Optional fan-out to the CausalEdgeWorker. `None` when causal
    /// derivation is disabled at the shard (or when no causal predicate
    /// names are configured). When `Some`, the worker checks each
    /// newly-written statement's qname against `whitelist_qnames` and
    /// `try_send`s matching `StatementId`s.
    causal_edge: Option<CausalEdgeFeed>,
    /// Per-shard question-bridge pool. When wired, a statement this worker
    /// retires — the predecessor of an auto-superseding write, or a statement
    /// an extracted retraction tombstoned — has its question points tombstoned
    /// so the pool stops spending probe slots on it. `None` on a shard with no
    /// bridge, where there are no probe slots to reclaim.
    question_bridge: Option<Arc<RwLock<StatementQuestionHnswIndex>>>,
    /// Optional entity-HNSW + embedder bundle passed through to the
    /// resolver as tier-3b. `None` means the resolver runs in plain
    /// 4-tier mode (no embedding probe, no synchronous HNSW population
    /// on entity create). Substrate-only deployments and tests that
    /// don't care about entity-paraphrase resolution leave this unset;
    /// production shards stamp the per-shard `EntityHnswIndex` +
    /// shared embedder dispatcher.
    embed_deps: Option<EmbeddingDeps>,
    /// Optional disambiguator consulted when the embedding probe lands
    /// in the ambiguous band. `None` means the resolver keeps its
    /// existing behaviour (Create + enqueue merge proposal) for every
    /// partial match. Production shards stamp this with the
    /// `EntityDisambiguator` built from the shared LLM client when the
    /// credential the memory's namespace registered is
    /// present at startup.
    entity_disambiguator: Option<Arc<EntityDisambiguator>>,
    /// Each member's extraction between its queue row and the owner's answer
    /// for its commit: its one claim, its exact-space schedule, its
    /// namespace-sweep ladder and its kept composition.
    members: Mutex<MemberLifecycle>,
    /// Where the next listing of hinted spaces starts.
    space_visits: Mutex<SpaceVisits>,
    /// Classifier cursors and results for still-queued memories. Capacity follows the
    /// configured wake queue; fresh work waits when every slot holds pending
    /// progress, so incomplete state is never evicted.
    classifier_progress: Mutex<ClassifierProgressState>,
    /// Unix nanos of the most recent successful LLM-tier run on this shard.
    /// A transient LLM failure within the policy's
    /// [`ExtractorRetryPolicy::provider_reachable_window_nanos`] of a
    /// success is charged to the memory; without that evidence it is charged
    /// to the provider and spends only the absolute attempt budget. In-memory
    /// rather than durable: a restart falls back to charging the provider,
    /// which is the direction that preserves a memory's grounding.
    last_llm_success_unix_nanos: AtomicU64,
    /// Materialize dependencies + tier gate captured at shard spawn so
    /// the worker can rebuild the registry when a `SCHEMA_UPLOAD` adds
    /// or changes an extractor. `None` (tests, substrate deployments)
    /// leaves the registry static: the dirty flag is never consumed and
    /// the boot-time registry serves for the shard's lifetime.
    rebuild_deps: Option<RegistryRebuildDeps>,
    /// The exact-space owner. `None` leaves exact-space extraction queues
    /// undrained; production shards always wire it.
    space_derivation: Option<Rc<dyn SpaceDerivationPort>>,
    space_detector: Option<Rc<dyn DetectPort>>,
    space_composer: Option<Rc<dyn ComposePort>>,
    space_stage_timeouts: SpaceStageTimeouts,
    space_permit_limits: SpacePermitLimits,
    /// When each space whose write queue was full may be reached again.
    space_backoff: Mutex<SpaceBackoff>,
    /// When the namespace sweep may run again after a store it swept could
    /// not be read.
    sweep_backoff: Mutex<SpaceBackoff>,
    /// The exact-space entity-vector phase. `None` leaves exact-space entity
    /// embed queues undrained; production shards always wire it.
    space_entity_index: Option<SpaceEntityPhase>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ClassifierProgressScope {
    namespace_id: brain_core::NamespaceId,
    space_id: brain_core::SpaceId,
    memory_id: MemoryId,
}

impl ClassifierProgressScope {
    fn new(
        namespace_id: brain_core::NamespaceId,
        space_id: brain_core::SpaceId,
        memory_id: MemoryId,
    ) -> Self {
        Self {
            namespace_id,
            space_id,
            memory_id,
        }
    }

    fn for_memory(memory: &CoreMemory) -> Self {
        Self::new(memory.id.namespace(), memory.space, memory.id)
    }

    fn for_row_scope(scope: brain_metadata::RowScope, memory_id: MemoryId) -> Self {
        Self::new(scope.namespace(), scope.space(), memory_id)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ClassifierProgressKey {
    scope: ClassifierProgressScope,
    extractor_id: brain_core::ExtractorId,
}

#[derive(Clone)]
struct CompletedTierResult {
    extractor: Weak<dyn Extractor>,
    input: blake3::Hash,
    result: Arc<ExtractionResult>,
}

impl CompletedTierResult {
    fn input_hash(memory: &CoreMemory, labels: Option<&[String]>) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        for value in [memory.text.as_deref()]
            .into_iter()
            .flatten()
            .chain(labels.into_iter().flatten().map(String::as_str))
        {
            hash.update(&(value.len() as u64).to_le_bytes());
            hash.update(value.as_bytes());
        }
        hash.update(&[u8::from(memory.text.is_some()), u8::from(labels.is_some())]);
        hash.finalize()
    }

    fn matches(
        &self,
        extractor: &Arc<dyn Extractor>,
        memory: &CoreMemory,
        labels: Option<&[String]>,
    ) -> bool {
        self.extractor.ptr_eq(&Arc::downgrade(extractor))
            && self.input == Self::input_hash(memory, labels)
    }
}

#[derive(Default)]
struct ClassifierRetry {
    attempts: u32,
    due: u64,
}

#[derive(Default)]
struct ClassifierMemoryState {
    retry: Option<ClassifierRetry>,
    cursors: HashMap<ExtractorId, ClassifyProgress>,
    completed: HashMap<ExtractorId, CompletedTierResult>,
}

#[derive(Default)]
struct ClassifierBatchState {
    cursors: HashMap<ClassifierProgressKey, ClassifyProgress>,
    completed: HashMap<ClassifierProgressKey, CompletedTierResult>,
}

#[derive(Default)]
struct ClassifierProgressState {
    capacity: usize,
    entries: HashMap<ClassifierProgressScope, ClassifierMemoryState>,
    reserved: std::collections::HashSet<ClassifierProgressScope>,
}

impl ClassifierProgressState {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: HashMap::new(),
            reserved: std::collections::HashSet::new(),
        }
    }

    fn admit(&mut self, scope: ClassifierProgressScope) -> bool {
        self.admit_at(scope, now_unix_nanos())
    }

    fn is_due(&self, scope: ClassifierProgressScope, now: u64) -> bool {
        self.entries
            .get(&scope)
            .and_then(|entry| entry.retry.as_ref())
            .is_none_or(|retry| retry.due <= now)
    }

    fn admit_at(&mut self, scope: ClassifierProgressScope, now: u64) -> bool {
        if self.entries.contains_key(&scope) {
            return self.is_due(scope, now);
        }
        if self.reserved.contains(&scope)
            || self.entries.len().saturating_add(self.reserved.len()) >= self.capacity
        {
            return false;
        }
        self.reserved.insert(scope);
        true
    }

    fn reconcile(
        &mut self,
        scope: ClassifierProgressScope,
        outcome: &mut PipelineOutcome,
        now: u64,
        backoff: RetryBackoff,
    ) {
        self.reserved.remove(&scope);
        let cursors = std::mem::take(&mut outcome.classifier_progress);
        let completed = std::mem::take(&mut outcome.completed_tiers);
        if self.entries.contains_key(&scope)
            || !cursors.is_empty()
            || outcome.classification == ClassifierDisposition::Unavailable
            || !completed.is_empty()
        {
            let entry = self.entries.entry(scope).or_default();
            if outcome.classification == ClassifierDisposition::Unavailable {
                let attempts = entry
                    .retry
                    .as_ref()
                    .map_or(1, |retry| retry.attempts.saturating_add(1));
                entry.retry = Some(ClassifierRetry {
                    attempts,
                    due: now.saturating_add(backoff.delay_nanos(attempts)),
                });
            } else {
                entry.retry = None;
            }
            entry.cursors.retain(|extractor_id, _| {
                outcome.classifier_seen.contains(extractor_id)
                    && !outcome.classifier_completed.contains(extractor_id)
                    && !completed.contains_key(extractor_id)
            });
            entry.cursors.extend(cursors);
            entry.completed = completed;
            if entry.cursors.is_empty() && entry.completed.is_empty() && entry.retry.is_none() {
                self.entries.remove(&scope);
            }
        }
    }

    fn complete(&mut self, scope: ClassifierProgressScope) {
        self.reserved.remove(&scope);
        self.entries.remove(&scope);
    }

    fn retain_exact_owner(
        &mut self,
        namespace_id: brain_core::NamespaceId,
        memory_id: MemoryId,
        owner: Option<ClassifierProgressScope>,
    ) {
        self.entries.retain(|scope, _| {
            scope.namespace_id != namespace_id
                || scope.memory_id != memory_id
                || Some(*scope) == owner
        });
        self.reserved.retain(|scope| {
            scope.namespace_id != namespace_id
                || scope.memory_id != memory_id
                || Some(*scope) == owner
        });
    }

    fn release_reservation(&mut self, scope: ClassifierProgressScope) {
        self.reserved.remove(&scope);
    }

    /// Capture the active classifier cursors for the requested scopes.
    fn snapshot(
        &self,
        scopes: impl Iterator<Item = ClassifierProgressScope>,
    ) -> ClassifierBatchState {
        let mut batch = ClassifierBatchState::default();
        for scope in scopes {
            if let Some(entry) = self.entries.get(&scope) {
                let key = |extractor_id| ClassifierProgressKey {
                    scope,
                    extractor_id,
                };
                batch.cursors.extend(
                    entry
                        .cursors
                        .iter()
                        .map(|(&id, progress)| (key(id), progress.clone())),
                );
                batch.completed.extend(
                    entry
                        .completed
                        .iter()
                        .map(|(&id, result)| (key(id), result.clone())),
                );
            }
        }
        batch
    }
}

struct ClassifierProgressPermit<'a> {
    state: &'a Mutex<ClassifierProgressState>,
    reserved: Vec<ClassifierProgressScope>,
}

impl Drop for ClassifierProgressPermit<'_> {
    fn drop(&mut self) {
        if self.reserved.is_empty() {
            return;
        }
        let mut state = self.state.lock();
        for scope in self.reserved.drain(..) {
            state.release_reservation(scope);
        }
    }
}

/// The heavy dependencies a registry rebuild needs: the classifier
/// model / LLM router / cache bundle (`MaterializeDeps`) and the
/// deploy-time per-tier gate. Captured once at shard spawn and reused
/// on every live rebuild so the request path never has to thread them.
#[derive(Clone)]
pub struct RegistryRebuildDeps {
    /// Shared classifier and provider resources for materializing definitions.
    pub deps: MaterializeDeps,
}

impl ExtractorWorker {
    /// Wire up the worker. The matching `flume::Sender` must be
    /// installed on the writer via `RealWriterHandle::set_extractor_sender`
    /// before any ENCODE runs; otherwise the queue stays empty.
    #[must_use]
    pub fn new(queue: flume::Receiver<ExtractorEnqueue>) -> Self {
        let progress_capacity = queue.capacity().unwrap_or(EXTRACTION_QUEUE_MAX_SCAN).max(1);
        let bounds = brain_core::bounds::active();
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::Extractor),
            knobs: ExtractorKnobs::default(),
            retry_policy: ExtractorRetryPolicy::default(),
            queue,
            next_wake: Mutex::new(Some(Instant::now())),
            space_input: None,
            metrics: Arc::new(ExtractorMetrics::new()),
            causal_edge: None,
            question_bridge: None,
            embed_deps: None,
            entity_disambiguator: None,
            members: Mutex::new(MemberLifecycle::new(bounds.derivation_preparation_bytes)),
            space_visits: Mutex::new(SpaceVisits::default()),
            classifier_progress: Mutex::new(ClassifierProgressState::new(progress_capacity)),
            last_llm_success_unix_nanos: AtomicU64::new(0),
            rebuild_deps: None,
            space_derivation: None,
            space_detector: None,
            space_composer: None,
            space_stage_timeouts: SpaceStageTimeouts::DEFAULT,
            space_permit_limits: SpacePermitLimits::from_bounds(bounds),
            space_backoff: Mutex::new(SpaceBackoff::default()),
            sweep_backoff: Mutex::new(SpaceBackoff::default()),
            space_entity_index: None,
        }
    }

    pub fn with_compose_window_tokens(mut self, tokens: Option<std::num::NonZeroU32>) -> Self {
        if let Some(tokens) = tokens {
            self.space_stage_timeouts.window_tokens = tokens.get() as usize;
        }
        self
    }

    pub fn with_space_input(mut self, input: flume::Receiver<()>) -> Self {
        self.space_input = Some(input);
        self
    }

    /// Wire the exact-space owner. The namespace sweep and exact-space phase
    /// share the cycle's admission budget.
    #[must_use]
    pub fn with_space_derivation(mut self, port: Rc<dyn SpaceDerivationPort>) -> Self {
        self.space_derivation = Some(port);
        self
    }

    /// Supply independently implemented detection and composition for exact-space attempts.
    #[must_use]
    pub fn with_space_stages(
        mut self,
        detector: Rc<dyn DetectPort>,
        composer: Rc<dyn ComposePort>,
    ) -> Self {
        self.space_detector = Some(detector);
        self.space_composer = Some(composer);
        self
    }

    /// Wire the exact-space entity-vector owner. Each cycle then embeds the
    /// queued entity names of up to
    /// [`SPACE_ENTITY_TARGETS_PER_CYCLE`](super::space_entity_index::SPACE_ENTITY_TARGETS_PER_CYCLE)
    /// spaces after the derivation phase, inside the same deadline.
    #[must_use]
    pub fn with_space_entity_index(mut self, port: Rc<dyn SpaceEntityIndexPort>) -> Self {
        self.space_entity_index = Some(SpaceEntityPhase::new(port));
        self
    }

    /// Configure retry and provider-attribution policy for extraction work.
    #[must_use]
    pub fn with_retry_policy(mut self, policy: ExtractorRetryPolicy) -> Self {
        self.retry_policy = policy;
        self
    }

    /// Wire the registry-rebuild dependencies. Without this call the
    /// worker never rebuilds the registry: the boot-time registry is
    /// static and a `SCHEMA_UPLOAD` that adds an extractor only takes
    /// effect after a restart. Production shards set this so the
    /// registry refreshes live. Tests and substrate deployments that
    /// don't exercise schema-driven extractor changes leave it unset.
    #[must_use]
    pub fn with_registry_rebuild_deps(mut self, deps: MaterializeDeps) -> Self {
        if self.space_detector.is_none() {
            self.space_detector = brain_extractors::materialize_classifier_extractor(
                &deps,
                ClassifierDetectionConfig::default(),
            )
            .map(|detector| Rc::new(detector) as Rc<dyn DetectPort>);
        }
        self.rebuild_deps = Some(RegistryRebuildDeps { deps });
        self
    }

    /// Wire the resolver's tier-3b embedding path. Without this call
    /// the resolver runs without HNSW + embedder and never returns
    /// `ResolutionTier::Embedding`. Production shards always set this
    /// from their per-shard `EntityHnswIndex` + the shared embedder
    /// dispatcher; tests opt out by leaving the bundle unset.
    #[must_use]
    pub fn with_embed_deps(mut self, deps: EmbeddingDeps) -> Self {
        self.embed_deps = Some(deps);
        self
    }

    /// Wire the partial-match disambiguator. Without this call the
    /// resolver keeps its existing behaviour (mint + enqueue merge
    /// proposal) for every ambiguous-band candidate. Production shards
    /// set this when the LLM tier is provisioned via env; tests that
    /// don't care about disambiguation leave it unset.
    #[must_use]
    pub fn with_entity_disambiguator(mut self, disambiguator: Arc<EntityDisambiguator>) -> Self {
        self.entity_disambiguator = Some(disambiguator);
        self
    }

    /// Wire the CausalEdgeWorker fan-out. Without this call the
    /// extractor never enqueues onto the causal channel — useful for
    /// tests that don't care about edge derivation and for substrate-
    /// only deployments where no causal predicates are declared.
    #[must_use]
    pub fn with_causal_edge_feed(mut self, feed: CausalEdgeFeed) -> Self {
        self.causal_edge = Some(feed);
        self
    }

    /// Wire the per-shard question-bridge pool. Without this call the worker
    /// retires statements in redb but leaves their question points spending
    /// probe slots until the shard restarts.
    #[must_use]
    pub fn with_question_bridge(mut self, bridge: Arc<RwLock<StatementQuestionHnswIndex>>) -> Self {
        self.question_bridge = Some(bridge);
        self
    }

    /// Install the shared metric handle. Production wires this with
    /// the same `Arc<ExtractorMetrics>` it handed to
    /// `RealWriterHandle::set_extractor_metrics`.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<ExtractorMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Read accessor — tests assert on counter state through this.
    #[must_use]
    pub fn metrics(&self) -> Arc<ExtractorMetrics> {
        self.metrics.clone()
    }

    /// Override the scheduler config (interval / batch_size /
    /// max_runtime / enabled). Tests use this to shorten the cycle;
    /// operators wire it from `[workers.extractor]` TOML.
    #[must_use]
    pub fn with_config(mut self, config: WorkerConfig) -> Self {
        self.config = config;
        self
    }

    /// Override the worker-specific knobs.
    #[must_use]
    pub fn with_knobs(mut self, knobs: ExtractorKnobs) -> Self {
        self.knobs = knobs;
        self
    }

    /// Read accessor for tests.
    #[must_use]
    pub fn knobs(&self) -> ExtractorKnobs {
        self.knobs
    }
}

impl Worker for ExtractorWorker {
    fn name(&self) -> &'static str {
        WorkerKind::Extractor.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::Extractor
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn event_driven(&self) -> bool {
        true
    }

    fn wait_for_work(&self) -> Pin<Box<dyn Future<Output = ()> + '_>> {
        let next_wake = *self.next_wake.lock();
        Box::pin(crate::derivation_probe::timed(
            crate::derivation_probe::Stage::CycleWait,
            wait_for_extraction(&self.queue, next_wake, self.space_input.as_ref()),
        ))
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_extractor_cycle(self, ctx))
    }
}

async fn do_extractor_cycle(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    crate::derivation_probe::timed(
        crate::derivation_probe::Stage::CycleTotal,
        do_extractor_cycle_inner(worker, ctx),
    )
    .await
}

async fn wait_for_extraction(
    queue: &flume::Receiver<ExtractorEnqueue>,
    next_wake: Option<Instant>,
    space_input: Option<&flume::Receiver<()>>,
) {
    let hint = async {
        if queue.recv_async().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    let timer = async {
        match next_wake {
            Some(due) => sleep(due.saturating_duration_since(Instant::now())).await,
            None => std::future::pending::<()>().await,
        }
    };
    let space_hint = async {
        if let Some(input) = space_input {
            if input.recv_async().await.is_ok() {
                return;
            }
        }
        std::future::pending::<()>().await;
    };
    hint.or(space_hint).or(timer).await;
}

/// Run the extractor's queue processing against an explicitly supplied fixture store.
#[doc(hidden)]
pub async fn drain_fixture_records(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
    records: &brain_planner::SharedMetadataDb,
) -> Result<usize, WorkerError> {
    let config = worker.config();
    let pending = load_pending_batch_in_store(worker, records, config.batch_size)
        .map_err(WorkerError::Ops)?;
    let deadline = CycleDeadline::new(Instant::now(), config.max_runtime);
    Ok(process_chunk(worker, ctx, records, &pending, deadline)
        .await
        .drained)
}

async fn do_extractor_cycle_inner(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let cfg = worker.config.clone();
    if ctx.is_shutdown() {
        return Ok(0);
    }
    if cfg.batch_size == 0 {
        // A worker that drains nothing has no wake of its own: it sleeps
        // until a hint arrives.
        *worker.next_wake.lock() = None;
        return Ok(0);
    }

    let cycle_cap = worker.knobs.drain_per_cycle;
    let micro_batch = worker.knobs.batch_size.max(1);
    *worker.next_wake.lock() = None;
    maybe_rebuild_registry(worker, ctx);
    // Channel entries are wake hints. The durable queue owns pending work.
    for _ in 0..worker.queue.len() {
        if worker.queue.try_recv().is_err() {
            break;
        }
        glommio::executor().yield_if_needed().await;
        if ctx.is_shutdown() {
            return Ok(0);
        }
    }

    let started = Instant::now();
    let started_unix = now_unix_nanos();
    let deadline = CycleDeadline::new(started, cfg.max_runtime);

    // ONE read of the durable queue for the whole cycle, chunked below into
    // micro-batches.
    //
    // This is what makes overlapping micro-batches safe. A queue row is
    // removed only after extraction settles, so a read taken while other
    // batches are still in flight would hand back the very
    // ids those batches are working on — two batches extracting the same
    // memory. One read, partitioned into disjoint chunks, makes that
    // impossible by construction, and costs one read transaction per cycle
    // instead of `drain_per_cycle / batch_size` of them.
    // Micro-batches are independent of one another: each resolves its own
    // texts, runs its own pipeline, and settles its own durable queue rows and
    // stage announcements. Running them strictly one after another made every
    // batch wait on the previous batch's LLM round-trips, which is the longest
    // convoy on the derivation path. They overlap instead, inside a window
    // counted in memories rather than in batches, because everything this
    // worker overlaps shares the shard's one request lane: see
    // `brain_core::bounds::MachineBounds::inflight_memories`.
    //
    // Stop launching at the cycle deadline or on shutdown. A launched
    // batch settles committed work and leaves deferred work queued.
    let mut work = ChunkReport::default();
    let mut remaining = cycle_cap;
    let mut queue_read_failed = false;
    let stop_launching = || ctx.is_shutdown() || deadline.expired();
    let targets = ctx.ops.executor.stores.sweep_namespaces();
    prune_classifier_progress(worker, &targets);
    let namespaces: Vec<_> = targets
        .into_iter()
        .map(|(namespace, _)| namespace)
        .collect();
    let sweep_due = worker.sweep_backoff.lock().phase_due(started_unix);
    for namespace in namespaces.into_iter().filter(|_| sweep_due) {
        if stop_launching() || remaining == 0 {
            break;
        }
        let Some((_, store, _)) = ctx
            .ops
            .executor
            .stores
            .next_open_namespace(Included(namespace), namespace)
        else {
            continue;
        };
        let cycle_ids = match crate::derivation_probe::timed_sync(
            crate::derivation_probe::Stage::LoadPending,
            || load_pending_batch_in_store(worker, &store, remaining),
        ) {
            Ok(p) => p,
            Err(e) => {
                warn!(
                    target: "brain_workers::extractor",
                    error = %e,
                    "extraction queue drain failed",
                );
                queue_read_failed = true;
                Vec::new()
            }
        };
        remaining = remaining.saturating_sub(cycle_ids.len());
        let micro_batch = namespace_fanout(&ctx.ops.executor.stores, namespace, micro_batch);
        let max_in_flight = overlapped_batches(brain_core::bounds::active(), micro_batch);
        work += crate::derivation_probe::timed(
            crate::derivation_probe::Stage::Chunks,
            run_bounded_concurrently(
                cycle_ids
                    .chunks(micro_batch)
                    .map(|chunk| process_chunk(worker, ctx, &store, chunk, deadline)),
                max_in_flight,
                stop_launching,
            ),
        )
        .await;
        drop(store);
    }

    let mut space_backing_off = 0;
    let mut space_hinted = false;
    let mut space_unvisited = 0;
    let mut in_flight = 0;
    if let Some(port) = worker.space_derivation.as_deref() {
        // Exact-space derivation runs for as long as writes keep it busy; the
        // entity-vector phase keeps its cadence beside it.
        let (running, finished) = flume::bounded::<()>(1);
        let derivation = async {
            let horizon =
                CycleDeadline::new(Instant::now(), worker.space_stage_timeouts.run_horizon());
            let space = run_space_phase(worker, ctx, port, horizon, now_unix_nanos).await;
            drop(running);
            space
        };
        let entities_beside = async {
            let Some(entity_phase) = worker.space_entity_index.as_ref() else {
                return;
            };
            loop {
                let due = async {
                    sleep(cfg.interval).await;
                    true
                }
                .or(async {
                    let _ = finished.recv_async().await;
                    false
                })
                .await;
                if !due || ctx.is_shutdown() {
                    break;
                }
                let pass = CycleDeadline::new(Instant::now(), cfg.max_runtime);
                let phase_started = Instant::now();
                let entities = entity_phase
                    .run(ctx, &|| ctx.is_shutdown() || pass.expired())
                    .await;
                entities.log(phase_started.elapsed().as_millis() as u64);
            }
        };
        let (space, ()) = futures_util::future::join(derivation, entities_beside).await;
        work.drained += space.settled;
        work.deferred += space.deferred;
        work.stale += space.stale;
        space_backing_off = space.backing_off;
        space_hinted = space.hinted;
        space_unvisited = space.unvisited;
        in_flight = space.in_flight;
    }

    let mut entity_pending = false;
    if let Some(entity_phase) = worker.space_entity_index.as_ref() {
        let phase_started = Instant::now();
        let entities = entity_phase.run(ctx, &stop_launching).await;
        entities.log(phase_started.elapsed().as_millis() as u64);
        entity_pending = entities.stored() != 0;
    }

    let now = now_unix_nanos();
    let classifier_due = worker
        .classifier_progress
        .lock()
        .entries
        .values()
        .filter_map(|entry| entry.retry.as_ref().map(|retry| retry.due))
        .filter(|&due| due > started_unix)
        .min();
    let space_due = worker.members.lock().next_retry_after(started_unix);
    let owner_due = worker.space_backoff.lock().next_due(started_unix);
    let sweep_due = worker.sweep_backoff.lock().next_due(started_unix);
    let entity_due = worker
        .space_entity_index
        .as_ref()
        .and_then(|phase| phase.next_due(started_unix));
    let retry = [classifier_due, space_due, owner_due, sweep_due, entity_due]
        .into_iter()
        .flatten()
        .min()
        .map(|due| Duration::from_nanos(due.saturating_sub(now)));
    let continuation = if work.drained != 0 || remaining == 0 || entity_pending || space_hinted {
        Some(Duration::ZERO)
    } else if queue_read_failed
        || deadline.expired()
        || space_unvisited != 0
        || ((work.deferred != 0 || space_backing_off != 0) && retry.is_none())
    {
        Some(cfg.interval)
    } else {
        None
    };
    let next = continuation
        .into_iter()
        .chain(retry)
        .min()
        .and_then(|delay| Instant::now().checked_add(delay));
    let mut scheduled = worker.next_wake.lock();
    *scheduled = scheduled.take().into_iter().chain(next).min();
    drop(scheduled);

    let elapsed = started.elapsed();
    worker.metrics.observe_cycle_duration(elapsed.as_secs_f64());
    CycleSummary {
        work,
        cycle_ms: elapsed.as_millis() as u64,
        in_flight,
    }
    .log();
    Ok(work.drained)
}

#[derive(Clone, Copy, Default)]
struct ChunkReport {
    drained: usize,
    deferred: usize,
    /// Deferred members the owner answered stale: each reloads next cycle.
    stale: usize,
    partial: usize,
}

impl std::ops::AddAssign for ChunkReport {
    fn add_assign(&mut self, other: Self) {
        self.drained += other.drained;
        self.deferred += other.deferred;
        self.stale += other.stale;
        self.partial += other.partial;
    }
}

struct CycleSummary {
    work: ChunkReport,
    cycle_ms: u64,
    in_flight: usize,
}

impl CycleSummary {
    fn log(&self) {
        let ChunkReport {
            drained,
            deferred,
            stale,
            partial,
        } = self.work;
        let cycle_ms = self.cycle_ms;
        let in_flight = self.in_flight;
        if deferred == 0 {
            trace!(
                drained,
                cycle_ms,
                deferred,
                stale,
                partial,
                in_flight,
                "extractor cycle"
            );
        } else {
            tracing::info!(
                drained,
                cycle_ms,
                deferred,
                stale,
                partial,
                in_flight,
                "extractor cycle"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Exact-space phase.
// ---------------------------------------------------------------------------

/// What one cycle's exact-space derivation run did: the scheduler's one
/// summary, rendered by [`SpacePhaseReport::log`].
#[derive(Clone, Copy, Default)]
struct SpacePhaseReport {
    /// Spaces loaded into a lane, a space reloaded after its lane ended included.
    spaces: usize,
    scheduled: usize,
    /// Peak admitted preparations, including results awaiting ordered settlement.
    in_flight: usize,
    /// Peak preparations holding a provider call slot.
    calls_peak: usize,
    /// Peak rows held loaded and unsettled.
    loaded_peak: usize,
    /// Peak bytes held by loaded, unsettled rows, against the resident bound.
    loaded_peak_bytes: u64,
    /// Memories whose derivation the owner committed, abandoned ones included.
    settled: usize,
    abandoned: usize,
    /// Memories left queued for a later cycle by the classifier budget, the
    /// deadline, shutdown, or a batch the owner committed only in part.
    deferred: usize,
    /// Deferred members the owner answered stale: their attempt was
    /// superseded, and each reloads against the current snapshot.
    stale: usize,
    /// Memories waiting until their next extraction attempt.
    backing_off: usize,
    /// Members composed a second time because an earlier member committed a
    /// cell their composition was not offered.
    offers_refreshed: usize,
    statements: u32,
    /// Commit batches sent to the owner.
    batches: usize,
    /// An owner queue was full; the phase stopped admitting new work.
    queue_full: bool,
    /// The phase consumed a write hint, so queued work may remain unseen by
    /// the scheduler's wait.
    hinted: bool,
    /// The longest retry hint a full queue answered, in milliseconds.
    max_retry_after_ms: u32,
    /// Listed spaces the run stopped before loading; a later cycle must.
    unvisited: usize,
}

impl SpacePhaseReport {
    /// One DEBUG summary per phase, and one WARN when detection timed out.
    fn log(&self, phase_ms: u64, timing: &StageCycle, detect_deadline: Duration) {
        if self.spaces == 0 && !self.queue_full {
            return;
        }
        let detect_deadlines = timing.count(TimingStage::Detect, TimingOutcome::Deadline);
        if detect_deadlines > 0 {
            warn!(
                target: "brain_workers::extractor",
                members = detect_deadlines,
                deadline_ms = detect_deadline.as_millis() as u64,
                phase_ms,
                "detection passed its deadline; members remain queued for catch-up",
            );
        }
        let p50 = |stage| timing.percentile(stage, 50);
        let p95 = |stage| timing.percentile(stage, 95);
        debug!(
            target: "brain_workers::extractor",
            spaces = self.spaces,
            scheduled = self.scheduled,
            in_flight = self.in_flight,
            calls_peak = self.calls_peak,
            loaded_peak = self.loaded_peak,
            loaded_peak_bytes = self.loaded_peak_bytes,
            unvisited = self.unvisited,
            settled = self.settled,
            abandoned = self.abandoned,
            deferred = self.deferred,
            stale = self.stale,
            backing_off = self.backing_off,
            offers_refreshed = self.offers_refreshed,
            statements = self.statements,
            batches = self.batches,
            queue_full = self.queue_full,
            max_retry_after_ms = self.max_retry_after_ms,
            phase_ms,
            queue_wait_p50_ms = p50(TimingStage::QueueWait),
            queue_wait_p95_ms = p95(TimingStage::QueueWait),
            segment_p50_ms = p50(TimingStage::Segment),
            segment_p95_ms = p95(TimingStage::Segment),
            detect_p50_ms = p50(TimingStage::Detect),
            detect_p95_ms = p95(TimingStage::Detect),
            hint_wait_p50_ms = p50(TimingStage::HintWait),
            hint_wait_p95_ms = p95(TimingStage::HintWait),
            compose_p50_ms = p50(TimingStage::Compose),
            compose_p95_ms = p95(TimingStage::Compose),
            compose_first_byte_p50_ms = p50(TimingStage::ComposeFirstByte),
            compose_first_byte_p95_ms = p95(TimingStage::ComposeFirstByte),
            locate_validate_p50_ms = p50(TimingStage::LocateValidate),
            locate_validate_p95_ms = p95(TimingStage::LocateValidate),
            safety_net_p50_ms = p50(TimingStage::SafetyNet),
            safety_net_p95_ms = p95(TimingStage::SafetyNet),
            ground_p50_ms = p50(TimingStage::Ground),
            ground_p95_ms = p95(TimingStage::Ground),
            ordered_commit_wait_p50_ms = p50(TimingStage::OrderedCommitWait),
            ordered_commit_wait_p95_ms = p95(TimingStage::OrderedCommitWait),
            admit_commit_p50_ms = p50(TimingStage::AdmitCommit),
            admit_commit_p95_ms = p95(TimingStage::AdmitCommit),
            entity_resolution_p50_ms = p50(TimingStage::EntityResolution),
            entity_resolution_p95_ms = p95(TimingStage::EntityResolution),
            statement_indexing_p50_ms = p50(TimingStage::StatementIndexing),
            statement_indexing_p95_ms = p95(TimingStage::StatementIndexing),
            lexical_publication_p50_ms = p50(TimingStage::LexicalPublication),
            lexical_publication_p95_ms = p95(TimingStage::LexicalPublication),
            end_to_end_p50_ms = p50(TimingStage::EndToEnd),
            end_to_end_p95_ms = p95(TimingStage::EndToEnd),
            "extractor space phase",
        );
    }

    /// Adds what a run's feed and settlements did to the listing's report.
    fn merge_run(&mut self, run: Self) {
        self.spaces += run.spaces;
        self.unvisited += run.unvisited;
        self.hinted |= run.hinted;
        self.merge_settlements(run);
    }

    fn merge_settlements(&mut self, other: Self) {
        self.scheduled += other.scheduled;
        self.settled += other.settled;
        self.abandoned += other.abandoned;
        self.deferred += other.deferred;
        self.stale += other.stale;
        self.backing_off += other.backing_off;
        self.offers_refreshed += other.offers_refreshed;
        self.statements = self.statements.saturating_add(other.statements);
        self.batches += other.batches;
        if other.queue_full {
            self.note_queue_full(other.max_retry_after_ms);
        }
    }

    fn note_queue_full(&mut self, retry_after_ms: u32) {
        self.queue_full = true;
        self.max_retry_after_ms = self.max_retry_after_ms.max(retry_after_ms);
    }

    fn note_pending_error(&mut self, error: &SpaceDerivationPortError) {
        match error {
            SpaceDerivationPortError::QueueFull { retry_after_ms } => {
                self.note_queue_full(*retry_after_ms)
            }
            SpaceDerivationPortError::SpaceGone => {}
            SpaceDerivationPortError::NoCredential(_) | SpaceDerivationPortError::OwnerClosing => {
                debug!(
                    target: "brain_workers::extractor",
                    %error,
                    "exact-space derivation pending listing failed",
                );
            }
            SpaceDerivationPortError::Refused(_)
            | SpaceDerivationPortError::Unavailable(_)
            | SpaceDerivationPortError::StepStopped { .. }
            | SpaceDerivationPortError::MissingContributor { .. } => {
                warn!(
                    target: "brain_workers::extractor",
                    %error,
                    "exact-space derivation pending listing failed",
                );
            }
        }
    }
}

/// What the pipeline decided for one exact-space memory.
enum SpaceVerdict {
    Settle(Box<SpaceDerivationMember>),
    /// Stays queued; a later cycle runs it again.
    Deferred,
    /// Stays queued until its transient-failure backoff elapses.
    BackingOff,
    Fault(SpaceDerivationPortError),
}

/// A space's position in its ordered commit stream: write LSN, then memory id.
type SpaceOrder = (Option<u64>, MemoryId);

fn space_order(input: &SpaceDerivationInput) -> SpaceOrder {
    match input.active() {
        Some(active) => active_order(active),
        None => (None, input.memory_id()),
    }
}

fn active_order(input: &ActiveDerivationInput) -> SpaceOrder {
    (Some(input.attempt().source_revision()), input.memory_id())
}

/// One space's open lane: its rows in commit order, and the one ordered
/// commit stream that settles them. At most one lane per space is open.
struct SpaceLane {
    target: SpaceDerivationTarget,
    /// Loaded memories forgotten since they were queued, in commit order.
    /// They settle stale before any active row and are never composed.
    stale: Vec<MemoryId>,
    /// Loaded active rows in commit order, all ordered after the stale ones.
    inputs: Vec<Rc<ActiveDerivationInput>>,
    admission: Semaphore,
    /// Rows scheduled after the snapshot, all ordered after its last row.
    refilled: Cell<usize>,
    refill_tail: Cell<Option<SpaceOrder>>,
    /// Resident bytes of every active row the lane scheduled, snapshot and
    /// refills.
    scheduled_bytes: Cell<u64>,
    /// Rows still waiting to settle, including completed preparations.
    unsettled: Cell<usize>,
    /// Resident results that no longer need first-pass admission.
    prepared: Cell<usize>,
    /// Resident bytes of the launched rows that have not settled.
    unsettled_bytes: Cell<u64>,
    /// Refills the feed sent and the scheduling loop has not yet received;
    /// the lane stays open for them.
    refills: Cell<usize>,
    /// No further row is launched into this lane; its stream is ending.
    closing: Cell<bool>,
    /// Queued rows remain behind the lane's last scheduled row.
    truncated: Cell<bool>,
}

impl SpaceLane {
    /// `inputs` in commit order, stale rows first; `bytes` is the resident
    /// bytes of its active rows.
    fn new(target: SpaceDerivationTarget, inputs: Vec<SpaceDerivationInput>, bytes: u64) -> Self {
        let mut stale = Vec::new();
        let mut active = Vec::with_capacity(inputs.len());
        for input in inputs {
            match input {
                SpaceDerivationInput::Stale(memory_id) => stale.push(memory_id),
                SpaceDerivationInput::Active(input) => active.push(Rc::new(input)),
            }
        }
        Self {
            target,
            stale,
            inputs: active,
            admission: Semaphore::new(1),
            refilled: Cell::new(0),
            refill_tail: Cell::new(None),
            scheduled_bytes: Cell::new(bytes),
            unsettled: Cell::new(0),
            prepared: Cell::new(0),
            unsettled_bytes: Cell::new(0),
            refills: Cell::new(0),
            closing: Cell::new(false),
            truncated: Cell::new(false),
        }
    }

    fn active(&self) -> &[Rc<ActiveDerivationInput>] {
        &self.inputs
    }

    /// Rows this lane scheduled for the space, snapshot and refills.
    fn scheduled(&self) -> usize {
        self.stale.len() + self.inputs.len() + self.refilled.get()
    }

    /// The last scheduled row's order; a refill takes only rows after it.
    fn tail(&self) -> Option<SpaceOrder> {
        self.refill_tail.get().or_else(|| {
            self.inputs
                .last()
                .map(|input| active_order(input))
                .or_else(|| self.stale.last().map(|memory_id| (None, *memory_id)))
        })
    }

    fn note_refill(&self, rows: &[Rc<ActiveDerivationInput>], bytes: u64) {
        if let Some(last) = rows.last() {
            self.refilled.set(self.refilled.get() + rows.len());
            self.refill_tail.set(Some(active_order(last)));
            self.scheduled_bytes.set(self.scheduled_bytes.get() + bytes);
        }
    }

    /// Nothing launched is unsettled and no refill is on its way: the lane's
    /// commit stream may end.
    fn drained(&self) -> bool {
        self.unsettled.get() == 0 && self.refills.get() == 0
    }
}

/// One run of exact-space derivation within an extractor cycle.
///
/// Derivation runs as one continuous pipeline: the run lists hinted spaces,
/// loads them while the bytes its memories hold stay under the shard's
/// resident bound, and starts each memory's provider call as soon as its
/// tenant's call slot frees.
/// Each memory commits through its space's ordered stream as soon as it and
/// every earlier row of the space are done, and a settled row makes room for
/// the next space or the next rows of an open one. While other spaces wait a
/// lane schedules at most its share of the resident bound and is then served
/// again behind them, so every space with queued work is loaded once per round.
/// A memory holds a call slot only while it composes; a result waiting for the
/// rows ahead of it holds bytes only.
/// A write hint, and a listing every worker interval, bring newly queued
/// spaces into the run. The run ends when nothing is left to load and every
/// open lane has settled, or at its `horizon` or shutdown: admission closes,
/// preparations admitted within the last composition request bound are
/// cancelled and stay queued, and older ones run to their own deadline.
async fn run_space_phase(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
    port: &dyn SpaceDerivationPort,
    horizon: CycleDeadline,
    now: impl Fn() -> u64,
) -> SpacePhaseReport {
    let bounded = BoundedPort::new(
        port,
        StepBound::new(ctx, worker.space_stage_timeouts.step()),
    );
    let port: &dyn SpaceDerivationPort = &bounded;
    let phase_started = Instant::now();
    let timing = StageCycle::new();
    let mut report = SpacePhaseReport::default();
    let stop = || ctx.is_shutdown() || horizon.expired();
    let provider = {
        let backoff = worker.space_backoff.lock();
        let now = now();
        if stop() || !backoff.phase_due(now) {
            return report;
        }
        backoff.provider_admission(now)
    };
    if provider == ProviderAdmission::Held {
        return report;
    }
    let Ok((targets, omitted)) = list_spaces(worker, port, &now, &mut report).await else {
        return report;
    };
    if !targets.is_empty() {
        let cycle = SpaceCycle::new(
            worker,
            ctx,
            port,
            horizon,
            now,
            &timing,
            worker
                .space_permit_limits
                .new_pool(provider == ProviderAdmission::Probe),
        );
        let run = cycle.run(targets, omitted).await;
        report.merge_run(run);
        report.in_flight = cycle.permits.peak();
        report.calls_peak = cycle.permits.calls_peak();
        report.loaded_peak = cycle.loaded_peak.get();
        report.loaded_peak_bytes = cycle.loaded_peak_bytes.get();
    }
    report.log(
        phase_started.elapsed().as_millis() as u64,
        &timing,
        worker.space_stage_timeouts.detect,
    );
    report
}

/// One listing of hinted spaces in visit order. The page starts after the
/// last space visited, whether or not it had work, so spaces that load
/// nothing never hold the page while others wait; the omitted retry target
/// comes on top of the page, first or last by turns. A failed listing defers
/// the next one and answers `Err`.
async fn list_spaces(
    worker: &ExtractorWorker,
    port: &dyn SpaceDerivationPort,
    now: &impl Fn() -> u64,
    report: &mut SpacePhaseReport,
) -> Result<(Vec<SpaceDerivationTarget>, Option<SpaceDerivationTarget>), ()> {
    let Some(targets_limit) = NonZeroUsize::new(SPACES_LISTED_PER_CYCLE) else {
        return Err(());
    };
    let mut cursor = worker.space_visits.lock().cursor();
    let listed = port.pending_spaces(targets_limit, &mut cursor).await;
    let targets = match listed {
        Ok(targets) => targets,
        Err(error) => {
            worker.space_visits.lock().listing_failed(cursor);
            let delay = match error {
                SpaceDerivationPortError::QueueFull { retry_after_ms } => retry_after_ms,
                _ => FAULT_BACKOFF_BASE_MS,
            };
            worker.space_backoff.lock().defer_phase(now(), delay);
            report.note_pending_error(&error);
            return Err(());
        }
    };
    let targets: Vec<_> = targets
        .into_iter()
        .filter(|target| {
            let due = worker.space_backoff.lock().space_due(*target, now());
            if !due {
                skipped_space(*target, SpaceSkip::BackingOff);
            }
            due
        })
        .collect();
    let VisitOrder { targets, omitted } =
        worker
            .space_visits
            .lock()
            .order(targets, cursor, &worker.members.lock(), |target| {
                worker.space_backoff.lock().space_due(*target, now())
            });
    Ok((targets, omitted))
}
/// Hinted spaces a space phase lists beyond the ones it visits, so the visit
/// order can rotate through every hinted space.
const SPACES_LISTED_PER_CYCLE: usize = 64;

/// Why a hinted space produced no derivation lane this cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpaceSkip {
    /// The space is waiting out an earlier fault or a full owner queue.
    BackingOff,
    /// Shutdown, the cycle deadline or a full owner queue stopped the visits.
    Stopped,
    /// The space had no queued member to derive.
    Empty,
    /// Every queued member is waiting for its next extraction attempt.
    MembersBackingOff,
    /// Loading the space's queued members failed.
    LoadError,
}

impl SpaceSkip {
    fn as_str(self) -> &'static str {
        match self {
            Self::BackingOff => "backing_off",
            Self::Stopped => "stopped",
            Self::Empty => "empty",
            Self::MembersBackingOff => "members_backing_off",
            Self::LoadError => "load_error",
        }
    }
}

fn skipped_space(target: SpaceDerivationTarget, reason: SpaceSkip) {
    debug!(
        target: "brain_workers::extractor",
        namespace = target.namespace().raw(),
        space = %target.space().0,
        reason = reason.as_str(),
        "exact-space derivation skipped space",
    );
}

fn note_space_error(
    worker: &ExtractorWorker,
    target: SpaceDerivationTarget,
    error: SpaceDerivationPortError,
    now: u64,
    report: &mut SpacePhaseReport,
) {
    match error {
        SpaceDerivationPortError::QueueFull { retry_after_ms } => {
            worker
                .space_backoff
                .lock()
                .queue_full(target, now, retry_after_ms);
            report.note_queue_full(retry_after_ms);
        }
        SpaceDerivationPortError::SpaceGone => {
            worker.members.lock().forget_target(target);
            worker.space_backoff.lock().forget(target);
        }
        SpaceDerivationPortError::OwnerClosing => {
            debug!(
                target: "brain_workers::extractor",
                namespace = target.namespace().raw(),
                space = %target.space().0,
                "exact-space derivation stopped: the owner is shutting down",
            );
        }
        SpaceDerivationPortError::StepStopped {
            step,
            stop: StepStop::Shutdown,
        } => {
            debug!(
                target: "brain_workers::extractor",
                namespace = target.namespace().raw(),
                space = %target.space().0,
                %step,
                "exact-space derivation stopped: the worker is shutting down",
            );
        }
        error @ SpaceDerivationPortError::NoCredential(_) => {
            let delay_ms = worker
                .space_backoff
                .lock()
                .hold(target, now, NO_CREDENTIAL_RETRY_MS);
            debug!(
                target: "brain_workers::extractor",
                namespace = target.namespace().raw(),
                space = %target.space().0,
                %error,
                delay_ms,
                "exact-space derivation credential hold",
            );
        }
        error @ (SpaceDerivationPortError::Refused(_)
        | SpaceDerivationPortError::Unavailable(_)
        | SpaceDerivationPortError::StepStopped { .. }
        | SpaceDerivationPortError::MissingContributor { .. }) => {
            let delay_ms = worker.space_backoff.lock().fault(target, now);
            if delay_ms == FAULT_BACKOFF_BASE_MS {
                warn!(
                    target: "brain_workers::extractor",
                    namespace = target.namespace().raw(),
                    space = %target.space().0,
                    %error,
                    delay_ms,
                    "exact-space derivation owner fault",
                );
            } else {
                debug!(
                    target: "brain_workers::extractor",
                    namespace = target.namespace().raw(),
                    space = %target.space().0,
                    %error,
                    delay_ms,
                    "exact-space derivation owner fault",
                );
            }
        }
    }
}

/// The space's queued rows in commit order, reading at most `rows` untracked
/// queue rows beyond its tracked retries; `true` beside them when the read
/// filled its page, so more rows may be queued behind it.
async fn load_space(
    worker: &ExtractorWorker,
    port: &dyn SpaceDerivationPort,
    target: SpaceDerivationTarget,
    rows: usize,
    now: &impl Fn() -> u64,
    report: &mut SpacePhaseReport,
) -> Result<(Vec<SpaceDerivationInput>, bool), SpaceDerivationPortError> {
    let ids: Vec<_> = worker.members.lock().tracked_page(target);
    let tracked = if ids.is_empty() {
        Vec::new()
    } else {
        port.load_tracked(target, ids.clone()).await?
    };
    let scan = queue_scan(rows.saturating_add(ids.len()));
    let mut inputs = port.load(target, scan).await?;
    let full_page = inputs.len() >= scan.get();
    let mut seen: HashSet<_> = inputs.iter().map(SpaceDerivationInput::memory_id).collect();
    inputs.extend(
        tracked
            .into_iter()
            .filter(|input| seen.insert(input.memory_id())),
    );
    let scan_time = now();
    {
        let mut members = worker.members.lock();
        for id in ids {
            if !seen.contains(&id) {
                members.dequeue(target, id);
            }
        }
        // Stale fences can release tracked slots before eligibility is decided.
        for input in inputs.iter().filter_map(SpaceDerivationInput::active) {
            members.refresh(target, input);
        }
        let accepts_new = members.accepts_new(target);
        inputs.retain(|input| {
            if input.is_stale() {
                return true;
            }
            match members.eligibility(target, input.memory_id(), scan_time) {
                Eligibility::Due => true,
                Eligibility::Waiting => {
                    report.backing_off += 1;
                    false
                }
                // Untracked rows cannot consume the cycle budget when every
                // tracked slot is taken. A due tracked receipt can still
                // settle.
                Eligibility::Untracked => {
                    report.deferred += usize::from(!accepts_new);
                    accepts_new
                }
            }
        });
    }
    inputs.sort_unstable_by_key(space_order);
    Ok((inputs, full_page))
}

/// A queue read of `rows` rows, within one scan page and never empty.
fn queue_scan(rows: usize) -> NonZeroUsize {
    NonZeroUsize::new(rows.clamp(1, EXTRACTION_QUEUE_MAX_SCAN)).unwrap_or(NonZeroUsize::MIN)
}

/// The most rows `bytes` can hold, every row at least one memory's minimum
/// preparation: at least one row and at most one queue page.
fn rows_within(bytes: u64) -> usize {
    usize::try_from(bytes / brain_core::bounds::PER_MEMORY_PREP_BYTES)
        .unwrap_or(usize::MAX)
        .clamp(1, EXTRACTION_QUEUE_MAX_SCAN)
}

/// Rows taken in commit order while their resident bytes fit a budget, at
/// most [`rows_within`] rows. The first row that does not fit ends the run,
/// so the rows taken are a prefix. A holder that holds nothing takes its
/// first row whatever its size, so a memory larger than its share still runs.
struct Fit {
    budget: u64,
    rows: usize,
    taken: usize,
    bytes: u64,
    first_free: bool,
    full: bool,
}

impl Fit {
    fn new(budget: u64, holds_nothing: bool) -> Self {
        Self {
            budget,
            rows: rows_within(budget),
            taken: 0,
            bytes: 0,
            first_free: holds_nothing,
            full: false,
        }
    }

    /// Takes a row of `bytes` when it fits; `false` for it and every later
    /// row once one does not.
    fn take(&mut self, bytes: u64) -> bool {
        let fits = (self.taken == 0 && self.first_free)
            || (self.taken < self.rows && self.bytes.saturating_add(bytes) <= self.budget);
        if self.full || !fits {
            self.full = true;
            return false;
        }
        self.taken += 1;
        self.bytes += bytes;
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpaceProgress {
    Advanced,
    Blocked,
}

struct SpaceCycle<'a, F> {
    worker: &'a ExtractorWorker,
    ctx: &'a WorkerContext,
    port: &'a dyn SpaceDerivationPort,
    /// Past the horizon the run admits and loads nothing more, and ends once
    /// its lanes settle.
    horizon: CycleDeadline,
    now: F,
    timing: &'a StageCycle,
    permits: SpacePermits,
    /// Open lanes by space; a space has at most one.
    lanes: RefCell<HashMap<SpaceDerivationTarget, Rc<SpaceLane>>>,
    /// Provider call permits per namespace, shared by its lanes.
    tenants: RefCell<HashMap<brain_core::NamespaceId, Rc<ProviderSlots>>>,
    /// Spaces whose lane stopped settling, with the instant from which the
    /// run may load them again.
    parked: RefCell<HashMap<SpaceDerivationTarget, Instant>>,
    /// Spaces whose lane settled memories with rows still queued behind it;
    /// each is served again behind the spaces already waiting.
    requeued: RefCell<Vec<SpaceDerivationTarget>>,
    /// Disconnected at the horizon, which every preparation in flight hears.
    horizon_passed: (RefCell<Option<flume::Sender<()>>>, flume::Receiver<()>),
    /// Disconnected once the scheduling loop hears shutdown, which every
    /// lane's commit stream and the feed hear.
    stopped: (RefCell<Option<flume::Sender<()>>>, flume::Receiver<()>),
    /// Rows loaded into lanes, or on their way, and not yet settled.
    loaded: Cell<usize>,
    loaded_peak: Cell<usize>,
    /// Resident bytes of those rows, against the shard's resident bound.
    loaded_bytes: Cell<u64>,
    loaded_peak_bytes: Cell<u64>,
    /// Wakes the feed when loaded rows settle or a lane closes.
    room: (flume::Sender<()>, flume::Receiver<()>),
    /// Wakes the scheduling loop when a lane has nothing left unsettled.
    idle: (flume::Sender<()>, flume::Receiver<()>),
}

/// What the feed hands the scheduling loop.
enum SpaceFeed {
    /// A newly loaded space; its active rows are launched in order.
    Lane(Rc<SpaceLane>),
    /// Rows queued behind an open lane's last scheduled row, possibly none.
    Rows(Rc<SpaceLane>, Vec<Rc<ActiveDerivationInput>>),
}

/// What woke the scheduling loop.
enum SpaceWake {
    Progress,
    Fed(SpaceFeed),
    FeedEnded,
    Settled(SpaceSettled),
    Horizon,
    Shutdown,
}

/// What an open lane may take when it is served.
enum Refill {
    /// Rows holding up to this many more resident bytes.
    Room(u64),
    /// Nothing until the spaces waiting behind it are loaded: it has
    /// scheduled its share.
    Yield,
    /// Nothing: it holds its share, or rows are already on their way.
    Full,
}

/// What woke the feed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FeedWake {
    /// Loaded rows settled or a lane closed.
    Room,
    /// A write queued work somewhere on the shard.
    Hint,
    /// A worker interval passed since the run last listed pending spaces.
    Listing,
    /// The scheduling loop heard shutdown.
    Stopped,
}

/// A lane whose commit stream ended, its report, and whether it advanced.
type SpaceSettled = (Rc<SpaceLane>, SpacePhaseReport, bool);

async fn space_write_hint(input: Option<&flume::Receiver<()>>) {
    if let Some(input) = input {
        if input.recv_async().await.is_ok() {
            return;
        }
    }
    std::future::pending::<()>().await;
}

enum SpaceTaskResult<'a> {
    Prepared {
        member: Box<SpaceDerivationMember>,
        ordered: OrderedTiming<'a>,
        hold: PreparationHold<'a>,
    },
    Deferred,
    /// A transient failure charged the retry ladder; the memory stays queued
    /// and later members of its space may settle before it.
    BackingOff,
    Skipped,
    Fault(SpaceDerivationPortError),
}

type SpaceReceiver<'a> = (
    Rc<ActiveDerivationInput>,
    oneshot::Receiver<SpaceTaskResult<'a>>,
);

/// What a prepared member holds until the owner answers its commit: its
/// resident bytes and its claim.
struct PreparationHold<'a> {
    _memory: PreparationPermit<'a>,
    claim: Submission<'a>,
}

impl<'a, F> SpaceCycle<'a, F> {
    fn new(
        worker: &'a ExtractorWorker,
        ctx: &'a WorkerContext,
        port: &'a dyn SpaceDerivationPort,
        horizon: CycleDeadline,
        now: F,
        timing: &'a StageCycle,
        permits: SpacePermits,
    ) -> Self {
        let (passed, passing) = flume::bounded(1);
        let (stop, stopping) = flume::bounded(1);
        Self {
            worker,
            ctx,
            port,
            horizon,
            now,
            timing,
            permits,
            lanes: RefCell::default(),
            tenants: RefCell::default(),
            parked: RefCell::default(),
            requeued: RefCell::default(),
            horizon_passed: (RefCell::new(Some(passed)), passing),
            stopped: (RefCell::new(Some(stop)), stopping),
            loaded: Cell::new(0),
            loaded_peak: Cell::new(0),
            loaded_bytes: Cell::new(0),
            loaded_peak_bytes: Cell::new(0),
            room: flume::bounded(1),
            idle: flume::bounded(1),
        }
    }
}

impl<F: Fn() -> u64> SpaceCycle<'_, F> {
    /// The feed and the scheduling loop run side by side on the shard: the
    /// feed loads spaces and rows as room frees, and the loop launches one
    /// scoped task per row and polls one ordered commit stream per lane.
    async fn run(
        &self,
        listed: Vec<SpaceDerivationTarget>,
        omitted: Option<SpaceDerivationTarget>,
    ) -> SpacePhaseReport {
        let mut wants = SpaceWants::default();
        for target in listed {
            wants.push(target);
        }
        // The feed holds at most the resident bound plus one queue page.
        let (feed, fed) = flume::unbounded();
        let (mut report, driven) =
            futures_util::future::join(self.feed(wants, omitted, feed), self.drive(fed)).await;
        report.merge_settlements(driven);
        report
    }

    /// Loads waiting spaces and refills open lanes while room is left. A
    /// write hint, and every worker interval, list newly queued spaces; a hint
    /// also queues every open lane for a refill, and freed room queues every
    /// lane with rows left behind it. Ends once no lane is open and nothing
    /// more may be loaded; spaces still waiting then are left for the next run.
    async fn feed(
        &self,
        mut wants: SpaceWants,
        omitted: Option<SpaceDerivationTarget>,
        feed: flume::Sender<SpaceFeed>,
    ) -> SpacePhaseReport {
        let mut report = SpacePhaseReport::default();
        let mut omitted = omitted;
        let interval = self.worker.config.interval;
        let mut listed = Instant::now();
        let mut running = true;
        loop {
            self.take_requeued(&mut wants);
            if !self
                .serve(&mut wants, &mut omitted, &feed, &mut report)
                .await
            {
                break;
            }
            self.take_requeued(&mut wants);
            if self.lanes.borrow().is_empty() && (wants.is_empty() || self.loads_stopped(&report)) {
                break;
            }
            let wake = async {
                let _ = self.room.1.recv_async().await;
                FeedWake::Room
            }
            .or(async {
                space_write_hint(self.worker.space_input.as_ref()).await;
                FeedWake::Hint
            })
            .or(async {
                // A run that loads nothing more lists nothing more.
                if self.loads_stopped(&report) {
                    std::future::pending::<()>().await;
                }
                sleep(interval.saturating_sub(listed.elapsed())).await;
                FeedWake::Listing
            })
            .or(async {
                if !running {
                    std::future::pending::<()>().await;
                }
                let _ = self.stopped.1.recv_async().await;
                FeedWake::Stopped
            })
            .await;
            if wake == FeedWake::Stopped {
                running = false;
                continue;
            }
            if wake == FeedWake::Room {
                for (target, lane) in self.lanes.borrow().iter() {
                    if lane.truncated.get() {
                        wants.push(*target);
                    }
                }
                continue;
            }
            report.hinted |= wake == FeedWake::Hint;
            if self.loads_stopped(&report) {
                continue;
            }
            listed = Instant::now();
            if let Ok((pending, _)) =
                list_spaces(self.worker, self.port, &self.now, &mut report).await
            {
                let lanes = self.lanes.borrow();
                for target in pending {
                    if !lanes.contains_key(&target) {
                        wants.push(target);
                    }
                }
            }
            if wake == FeedWake::Hint {
                for target in self.lanes.borrow().keys() {
                    wants.push(*target);
                }
            }
        }
        self.take_requeued(&mut wants);
        for target in wants.drain() {
            report.unvisited += 1;
            skipped_space(target, SpaceSkip::Stopped);
        }
        report
    }

    /// Queues the spaces whose lanes settled memories with rows left, behind
    /// the spaces already waiting.
    fn take_requeued(&self, wants: &mut SpaceWants) {
        for target in self.requeued.borrow_mut().drain(..) {
            wants.push(target);
        }
    }

    /// Serves waiting spaces while the loaded rows' bytes leave room under the
    /// resident bound; the omitted retry target is loaded whatever the room. A space
    /// whose lane is closing waits for the lane to end. `false` once the
    /// scheduling loop is gone.
    async fn serve(
        &self,
        wants: &mut SpaceWants,
        omitted: &mut Option<SpaceDerivationTarget>,
        feed: &flume::Sender<SpaceFeed>,
        report: &mut SpacePhaseReport,
    ) -> bool {
        let mut later = Vec::new();
        let mut yielded = Vec::new();
        loop {
            let next = if self.has_room() {
                wants.pop()
            } else {
                omitted.filter(|target| wants.take(*target))
            };
            let Some(target) = next else {
                // A lane that yielded its refill to waiting spaces takes it
                // once none is left waiting.
                if yielded.is_empty() || self.waiting_spaces(wants) != 0 {
                    break;
                }
                for target in yielded.drain(..) {
                    wants.push(target);
                }
                continue;
            };
            if Some(target) == *omitted {
                *omitted = None;
            }
            let open = self.lanes.borrow().get(&target).cloned();
            match open {
                Some(lane) if lane.closing.get() || lane.admission.is_closed() => {
                    later.push(target);
                }
                Some(lane) => {
                    let room = match self.refill_room(&lane, wants) {
                        Refill::Room(bytes) => bytes,
                        Refill::Yield => {
                            yielded.push(target);
                            continue;
                        }
                        Refill::Full => continue,
                    };
                    if !self.admits_refill() {
                        continue;
                    }
                    lane.refills.set(lane.refills.get() + 1);
                    let rows = self.refill_rows(&lane, room).await;
                    let bytes = rows.iter().map(|input| self.charge(input)).sum();
                    lane.note_refill(&rows, bytes);
                    self.hold(rows.len(), bytes);
                    if feed.send(SpaceFeed::Rows(lane, rows)).is_err() {
                        return false;
                    }
                }
                None if self
                    .parked
                    .borrow()
                    .get(&target)
                    .is_some_and(|until| Instant::now() < *until) => {}
                None if self.loads_stopped(report) => later.push(target),
                None => {
                    if !self
                        .worker
                        .space_backoff
                        .lock()
                        .space_due(target, (self.now)())
                    {
                        skipped_space(target, SpaceSkip::BackingOff);
                        continue;
                    }
                    self.parked.borrow_mut().remove(&target);
                    let share = self.share(self.waiting_spaces(wants) + 1);
                    if let Some(lane) = self.load(target, share, report).await {
                        if feed.send(SpaceFeed::Lane(lane)).is_err() {
                            return false;
                        }
                    }
                }
            }
        }
        for target in later {
            wants.push(target);
        }
        true
    }

    /// The bytes one lane may hold unsettled: the resident bound split
    /// evenly between the open lanes and `waiting` spaces. A lone space takes
    /// the whole bound.
    fn share(&self, waiting: usize) -> u64 {
        let holders = self.lanes.borrow().len().saturating_add(waiting).max(1);
        self.worker.space_permit_limits.resident_bytes() / holders as u64
    }

    /// Room for one more memory of the smallest size under the resident
    /// bound, or nothing held at all.
    fn has_room(&self) -> bool {
        let held = self.loaded_bytes.get();
        held == 0
            || held.saturating_add(brain_core::bounds::PER_MEMORY_PREP_BYTES)
                <= self.worker.space_permit_limits.resident_bytes()
    }

    /// Bytes `input` holds from load until its ordered commit settles.
    fn charge(&self, input: &ActiveDerivationInput) -> u64 {
        self.worker.space_permit_limits.charge(input.text().len())
    }

    /// Spaces holding no lane that wait to be loaded.
    fn waiting_spaces(&self, wants: &SpaceWants) -> usize {
        let lanes = self.lanes.borrow();
        wants.count(|target| !lanes.contains_key(target)) + self.requeued.borrow().len()
    }

    /// Bytes an open lane may take now: up to its share of the resident
    /// bound, and none once it has scheduled its share while other spaces
    /// wait, so it ends and is served again behind them. A lane holding
    /// nothing may always take one row. One refill at a time.
    fn refill_room(&self, lane: &SpaceLane, wants: &SpaceWants) -> Refill {
        if lane.refills.get() != 0 {
            return Refill::Full;
        }
        let waiting = self.waiting_spaces(wants);
        let share = self.share(waiting);
        if waiting != 0 && lane.scheduled_bytes.get() >= share {
            return Refill::Yield;
        }
        let held = lane.unsettled_bytes.get();
        let room = share.saturating_sub(held);
        if held != 0 && room < brain_core::bounds::PER_MEMORY_PREP_BYTES {
            return Refill::Full;
        }
        Refill::Room(room)
    }

    /// Loads the space's first queued active rows whose resident bytes fit
    /// `share`, at least one, and every stale row before them, into a new
    /// open lane.
    async fn load(
        &self,
        target: SpaceDerivationTarget,
        share: u64,
        report: &mut SpacePhaseReport,
    ) -> Option<Rc<SpaceLane>> {
        report.spaces += 1;
        self.worker.space_visits.lock().visited(target);
        let backing_off = report.backing_off;
        // One row past the most the share could hold tells whether rows
        // remain behind it.
        let peek = rows_within(share).saturating_add(1);
        match load_space(self.worker, self.port, target, peek, &self.now, report).await {
            Ok((mut inputs, full_page)) if !inputs.is_empty() => {
                let queued = inputs.len();
                let mut fit = Fit::new(share, true);
                inputs.retain(|input| match input.active() {
                    None => true,
                    Some(active) => fit.take(self.charge(active)),
                });
                let lane = Rc::new(SpaceLane::new(target, inputs, fit.bytes));
                lane.truncated.set(full_page || lane.scheduled() < queued);
                lane.refills.set(1);
                self.hold(lane.active().len(), fit.bytes);
                self.lanes.borrow_mut().insert(target, Rc::clone(&lane));
                Some(lane)
            }
            Ok(_) if backing_off == report.backing_off => {
                skipped_space(target, SpaceSkip::Empty);
                self.worker.space_backoff.lock().forget(target);
                None
            }
            Ok(_) => {
                skipped_space(target, SpaceSkip::MembersBackingOff);
                None
            }
            Err(error) => {
                skipped_space(target, SpaceSkip::LoadError);
                note_space_error(self.worker, target, error, (self.now)(), report);
                None
            }
        }
    }

    /// New spaces are loaded until shutdown, the horizon, a full owner queue
    /// or closed admission.
    fn loads_stopped(&self, report: &SpacePhaseReport) -> bool {
        self.ctx.is_shutdown()
            || self.horizon.expired()
            || report.queue_full
            || self.permits.closed()
    }

    fn hold(&self, rows: usize, bytes: u64) {
        let loaded = self.loaded.get() + rows;
        self.loaded.set(loaded);
        self.loaded_peak.set(self.loaded_peak.get().max(loaded));
        let held = self.loaded_bytes.get() + bytes;
        self.loaded_bytes.set(held);
        self.loaded_peak_bytes
            .set(self.loaded_peak_bytes.get().max(held));
    }

    fn unhold(&self, rows: usize, bytes: u64) {
        if rows == 0 {
            return;
        }
        self.loaded.set(self.loaded.get() - rows);
        self.loaded_bytes.set(self.loaded_bytes.get() - bytes);
        let _ = self.room.0.try_send(());
    }

    /// Settlement consumed `rows` of the lane's launched rows, holding
    /// `bytes`.
    fn release(&self, lane: &SpaceLane, rows: usize, bytes: u64) {
        lane.unsettled.set(lane.unsettled.get() - rows);
        lane.unsettled_bytes.set(lane.unsettled_bytes.get() - bytes);
        self.unhold(rows, bytes);
        if lane.unsettled.get() == 0 {
            let _ = self.idle.0.try_send(());
        }
    }

    /// Launches every fed row, round-robin between the lanes fed together,
    /// and closes the commit stream of each lane with nothing left to settle.
    /// Ends once the feed has ended and every launched row and lane settled.
    async fn drive(&self, fed: flume::Receiver<SpaceFeed>) -> SpacePhaseReport {
        let mut report = SpacePhaseReport::default();
        let mut tasks: FuturesUnordered<LocalBoxFuture<'_, ()>> = FuturesUnordered::new();
        let mut settlements: FuturesUnordered<LocalBoxFuture<'_, SpaceSettled>> =
            FuturesUnordered::new();
        let mut orders = HashMap::new();
        let mut feeding = true;
        let mut horizon_open = true;
        let mut running = true;
        while feeding || !tasks.is_empty() || !settlements.is_empty() {
            let wake = async {
                if tasks.next().await.is_none() {
                    std::future::pending::<()>().await;
                }
                SpaceWake::Progress
            }
            .or(async {
                match settlements.next().await {
                    Some(settled) => SpaceWake::Settled(settled),
                    None => std::future::pending().await,
                }
            })
            .or(async {
                if !feeding {
                    std::future::pending::<()>().await;
                }
                match fed.recv_async().await {
                    Ok(item) => SpaceWake::Fed(item),
                    Err(_) => SpaceWake::FeedEnded,
                }
            })
            .or(async {
                let _ = self.idle.1.recv_async().await;
                SpaceWake::Progress
            })
            .or(async {
                if !horizon_open {
                    std::future::pending::<()>().await;
                }
                sleep(self.horizon.remaining()).await;
                SpaceWake::Horizon
            })
            .or(async {
                if !running {
                    std::future::pending::<()>().await;
                }
                self.ctx.wait_for_shutdown().await;
                SpaceWake::Shutdown
            })
            .await;
            match wake {
                SpaceWake::Progress => {}
                SpaceWake::FeedEnded => feeding = false,
                SpaceWake::Horizon => {
                    horizon_open = false;
                    self.close_at_horizon();
                }
                SpaceWake::Shutdown => {
                    running = false;
                    horizon_open = false;
                    self.close_at_horizon();
                    drop(self.stopped.0.borrow_mut().take());
                }
                SpaceWake::Settled((lane, settled, advanced)) => {
                    self.lanes.borrow_mut().remove(&lane.target);
                    orders.remove(&lane.target);
                    if !advanced {
                        let retry = Duration::from_millis(u64::from(FAULT_BACKOFF_BASE_MS));
                        self.parked
                            .borrow_mut()
                            .insert(lane.target, Instant::now() + retry);
                    } else if lane.truncated.get() && settled.settled != 0 {
                        self.requeued.borrow_mut().push(lane.target);
                    }
                    report.merge_settlements(settled);
                    let _ = self.room.0.try_send(());
                }
                SpaceWake::Fed(item) => {
                    let mut launches = Vec::new();
                    for item in std::iter::once(item).chain(fed.try_iter()) {
                        match item {
                            SpaceFeed::Lane(lane) => {
                                lane.refills.set(lane.refills.get() - 1);
                                let (order, receivers) = flume::unbounded();
                                orders.insert(lane.target, order);
                                let rows = lane.active().to_vec();
                                let settling = Rc::clone(&lane);
                                settlements.push(Box::pin(async move {
                                    let (settled, advanced) =
                                        self.settle(&settling, receivers).await;
                                    (settling, settled, advanced)
                                }));
                                launches.push((lane, rows.into_iter()));
                            }
                            SpaceFeed::Rows(lane, rows) => {
                                lane.refills.set(lane.refills.get() - 1);
                                launches.push((lane, rows.into_iter()));
                            }
                        }
                    }
                    let mut launched = true;
                    while launched {
                        launched = false;
                        for (lane, rows) in &mut launches {
                            let Some(input) = rows.next() else {
                                continue;
                            };
                            launched = true;
                            let bytes = self.charge(&input);
                            match orders
                                .get(&lane.target)
                                .and_then(|order| self.launch(lane, input, order))
                            {
                                Some(task) => {
                                    tasks.push(task);
                                    report.scheduled += 1;
                                }
                                None => self.unhold(1, bytes),
                            }
                        }
                    }
                }
            }
            self.close_drained(&mut orders);
            glommio::executor().yield_if_needed().await;
        }
        report
    }

    /// Admission closes and every preparation not yet running its own
    /// deadline is cancelled, its memory left queued.
    fn close_at_horizon(&self) {
        self.permits.close_admission();
        drop(self.horizon_passed.0.borrow_mut().take());
        let _ = self.room.0.try_send(());
    }

    /// Ends the commit stream of every open lane with nothing launched left
    /// unsettled and no refill on its way.
    fn close_drained<T>(&self, orders: &mut HashMap<SpaceDerivationTarget, T>) {
        let lanes = self.lanes.borrow();
        orders.retain(|target, _| {
            let Some(lane) = lanes.get(target) else {
                return false;
            };
            if !lane.drained() {
                return true;
            }
            lane.closing.set(true);
            false
        });
    }

    /// Queue the row's ordered receiver and return its preparation task.
    /// `None` when the space's settlement has already stopped. A preparation
    /// not yet admitted is cancelled when settlement stops or the horizon
    /// passes, its memory left queued. One already admitted when settlement
    /// stops runs on under the horizon's cancellation, and its finished stage
    /// results are kept for the memory's next attempt: provider work an
    /// attempt started is never discarded for a lane that ended.
    fn launch<'s>(
        &'s self,
        lane: &Rc<SpaceLane>,
        input: Rc<ActiveDerivationInput>,
        order: &flume::Sender<SpaceReceiver<'s>>,
    ) -> Option<LocalBoxFuture<'s, ()>> {
        let (mut answer, receive) = oneshot::channel();
        order.send((input.clone(), receive)).ok()?;
        lane.unsettled.set(lane.unsettled.get() + 1);
        lane.unsettled_bytes
            .set(lane.unsettled_bytes.get() + self.charge(&input));
        let lane = Rc::clone(lane);
        Some(Box::pin(async move {
            let admitted = Cell::new(None);
            let mut preparing = std::pin::pin!(self.prepare(&lane, Rc::clone(&input), &admitted));
            let settled = {
                let stopped = std::pin::pin!(async {
                    answer.closed().await;
                    false
                }
                .or(async {
                    self.cancelled_at_horizon(&admitted).await;
                    true
                }));
                match futures_util::future::select(preparing.as_mut(), stopped).await {
                    futures_util::future::Either::Left((result, _)) => Ok(result),
                    futures_util::future::Either::Right((horizon, _)) => Err(horizon),
                }
            };
            let closed = match settled {
                Ok(result) => {
                    if let Err(result) = answer.send(result) {
                        self.keep_unsettled(lane.target, &input, result);
                    }
                    return;
                }
                Err(horizon) => !horizon,
            };
            if closed && admitted.get().is_some() {
                let finished = async { Some(preparing.await) }
                    .or(async {
                        self.cancelled_at_horizon(&admitted).await;
                        None
                    })
                    .await;
                if let Some(result) = finished {
                    self.keep_unsettled(lane.target, &input, result);
                }
            }
        }))
    }

    /// Resolves once the horizon has passed for a preparation admitted
    /// within the last composition request bound, or not admitted at all: it
    /// is cancelled and its memory stays queued, uncharged. One admitted
    /// earlier runs to its own deadline, so a memory cancelled at one horizon
    /// is not cancelled at the next.
    async fn cancelled_at_horizon(&self, admitted: &Cell<Option<Instant>>) {
        let _ = self.horizon_passed.1.recv_async().await;
        let bound = self.worker.space_stage_timeouts.compose;
        if admitted.get().is_some_and(|at| at.elapsed() >= bound) {
            std::future::pending::<()>().await;
        }
    }

    /// Admission is open until shutdown, the horizon or a closed pool.
    fn admission_closed(&self) -> bool {
        self.ctx.is_shutdown() || self.permits.closed() || self.horizon.expired()
    }

    fn admits_refill(&self) -> bool {
        !self.admission_closed()
    }

    /// The active rows queued after the lane's last scheduled row whose
    /// resident bytes fit `room`, in commit order, and one row whatever its
    /// size when the lane holds nothing; the lane is marked truncated when
    /// more remain. Rows with retry state and stale rows wait for the next
    /// load, which owns their bookkeeping.
    async fn refill_rows(&self, lane: &SpaceLane, room: u64) -> Vec<Rc<ActiveDerivationInput>> {
        let tracked = self.worker.members.lock().tracked_in(lane.target);
        // One row past the room tells whether rows remain behind it.
        let scan = queue_scan(
            lane.unsettled
                .get()
                .saturating_add(rows_within(room))
                .saturating_add(tracked)
                .saturating_add(1),
        );
        let rows = match self.port.load(lane.target, scan).await {
            Ok(rows) => rows,
            Err(error) => {
                debug!(
                    target: "brain_workers::extractor",
                    namespace = lane.target.namespace().raw(),
                    space = %lane.target.space().0,
                    %error,
                    "exact-space refill load failed",
                );
                return Vec::new();
            }
        };
        let full_page = rows.len() >= scan.get();
        let tail = lane.tail();
        let mut active: Vec<_> = {
            let members = self.worker.members.lock();
            if !members.accepts_new(lane.target) {
                return Vec::new();
            }
            rows.into_iter()
                .filter_map(|input| match input {
                    SpaceDerivationInput::Active(input) => Some(input),
                    SpaceDerivationInput::Stale(_) => None,
                })
                .filter(|input| {
                    Some(active_order(input)) > tail
                        && !members.is_tracked(lane.target, input.memory_id())
                })
                .collect()
        };
        active.sort_unstable_by_key(active_order);
        let mut fit = Fit::new(room, lane.unsettled_bytes.get() == 0);
        let rows = active
            .iter()
            .take_while(|input| fit.take(self.charge(input)))
            .count();
        lane.truncated.set(full_page || active.len() > rows);
        active.truncate(rows);
        active.into_iter().map(Rc::new).collect()
    }

    /// The provider call slots of the namespace `input` belongs to, shared
    /// by every lane of that namespace in this run.
    fn tenant(
        &self,
        target: SpaceDerivationTarget,
        input: &ActiveDerivationInput,
    ) -> Rc<ProviderSlots> {
        Rc::clone(
            self.tenants
                .borrow_mut()
                .entry(target.namespace())
                .or_insert_with(|| {
                    Rc::new(
                        self.worker
                            .space_permit_limits
                            .new_tenant(input.namespace_name()),
                    )
                }),
        )
    }

    /// Derives one memory once it holds its permits; `admitted` records when
    /// it took them.
    async fn prepare<'s>(
        &'s self,
        lane: &SpaceLane,
        input: Rc<ActiveDerivationInput>,
        admitted: &Cell<Option<Instant>>,
    ) -> SpaceTaskResult<'s> {
        if self.admission_closed() {
            return SpaceTaskResult::Deferred;
        }
        let Ok(turn) = lane.admission.acquire().await else {
            return SpaceTaskResult::Deferred;
        };
        if self.admission_closed() {
            return SpaceTaskResult::Deferred;
        }
        let bytes = self.charge(&input);
        let tenant = self.tenant(lane.target, &input);
        let Ok(permits) = self
            .permits
            .acquire_until(&tenant, bytes, self.horizon)
            .await
        else {
            return SpaceTaskResult::Deferred;
        };
        drop(turn);
        if self.admission_closed() || lane.admission.is_closed() {
            return SpaceTaskResult::Deferred;
        }
        let target = lane.target;
        // A member another claim holds, or an untracked member of a space
        // with no tracked slot left, stays queued.
        let Ok(preparation) = MemberLifecycle::claim(&self.worker.members, target, &input) else {
            return SpaceTaskResult::Skipped;
        };
        admitted.set(Some(Instant::now()));
        if let Err(error) = input.require_contributor() {
            return SpaceTaskResult::Fault(error);
        }
        let launched_at = (self.now)();
        // The stage state belongs only to admitted work.
        let kept = preparation.resume(&input);
        let resumed = kept.is_some();
        let verdict = match kept {
            Some((attempt, findings, composed)) => {
                SpaceDerivationMember::resumed(&input, attempt, findings, composed)
                    .map_or_else(SpaceVerdict::Fault, |member| {
                        SpaceVerdict::Settle(Box::new(member))
                    })
            }
            None => {
                Box::pin(derive_space_member(
                    self,
                    preparation.claim(),
                    target,
                    &input,
                    SpaceAttemptKind::Initial,
                ))
                .await
            }
        };
        let ordered = OrderedTiming::new(
            self.port,
            target,
            input,
            self.timing,
            matches!(verdict, SpaceVerdict::Settle(_)),
        );
        match verdict {
            SpaceVerdict::Settle(member) => {
                if !resumed
                    && matches!(member.stages(), SpaceDerivationStages::Completed { .. })
                    && self
                        .worker
                        .space_backoff
                        .lock()
                        .provider_recovered(launched_at)
                {
                    self.permits.recover();
                }
                SpaceTaskResult::Prepared {
                    member,
                    ordered,
                    hold: PreparationHold {
                        _memory: permits.prepared(),
                        claim: preparation.submit(),
                    },
                }
            }
            SpaceVerdict::Deferred => SpaceTaskResult::Deferred,
            SpaceVerdict::BackingOff => SpaceTaskResult::BackingOff,
            SpaceVerdict::Fault(error) => SpaceTaskResult::Fault(error),
        }
    }

    /// Settles the lane's rows in commit order until its stream ends or
    /// settlement stops; `true` when the lane advanced to its end.
    async fn settle(
        &self,
        lane: &SpaceLane,
        receivers: flume::Receiver<SpaceReceiver<'_>>,
    ) -> (SpacePhaseReport, bool) {
        let mut report = SpacePhaseReport::default();
        let result = self.commit_ordered(lane, &receivers, &mut report).await;
        // Settlement has stopped: the unsettled suffix is cancelled and the
        // bytes its prepared results hold are released. Finished results are
        // kept for the members' next attempt.
        lane.admission.close();
        for (input, mut receive) in receivers.drain() {
            if let Ok(result) = receive.try_recv() {
                self.keep_unsettled(lane.target, &input, result);
            }
        }
        drop(receivers);
        self.release(lane, lane.unsettled.get(), lane.unsettled_bytes.get());
        let advanced = matches!(result, Ok(SpaceProgress::Advanced));
        match result {
            Ok(SpaceProgress::Advanced) if lane.scheduled() != 0 => {
                self.worker.space_backoff.lock().forget(lane.target);
            }
            Ok(SpaceProgress::Advanced) => {}
            Ok(SpaceProgress::Blocked) => {
                report.deferred = lane
                    .scheduled()
                    .saturating_sub(report.settled + report.backing_off);
            }
            Err(error) => {
                if matches!(error, SpaceDerivationPortError::QueueFull { .. }) {
                    self.permits.close_admission();
                }
                report.deferred = lane
                    .scheduled()
                    .saturating_sub(report.settled + report.backing_off);
                note_space_error(self.worker, lane.target, error, (self.now)(), &mut report);
            }
        }
        (report, advanced)
    }

    /// Commits the lane's results as they finish. A result commits in the
    /// next batch unless the owner holds it back; a held result waits in the
    /// lane's [`CommitScheduler`] for exactly the writes it depends on, and
    /// any still held when the lane ends stays queued with its stage results
    /// kept.
    async fn commit_ordered<'s>(
        &self,
        lane: &SpaceLane,
        receivers: &flume::Receiver<SpaceReceiver<'s>>,
        report: &mut SpacePhaseReport,
    ) -> Result<SpaceProgress, SpaceDerivationPortError> {
        for ids in lane.stale.chunks(MAX_DERIVATIONS_PER_RECORD) {
            if self.ctx.is_shutdown() {
                return Ok(SpaceProgress::Blocked);
            }
            commit_stale_batch(self.worker, self.ctx, self.port, lane.target, ids, report).await?;
        }
        let mut scheduler = CommitScheduler::new(None);
        let mut running: FuturesUnordered<
            LocalBoxFuture<'s, (Rc<ActiveDerivationInput>, SpaceTaskResult<'s>)>,
        > = FuturesUnordered::new();
        let mut holds: HashMap<MemoryId, PreparationHold<'s>> = HashMap::new();
        let mut ready = ReadySettlements::default();
        let mut refreshing = None;
        let mut refreshed = None;
        let mut launching = true;
        let mut settled = Ok(SpaceProgress::Advanced);
        'lane: loop {
            if self.ctx.is_shutdown() {
                settled = Ok(SpaceProgress::Blocked);
                break;
            }
            if let Some(result) = refreshed.take() {
                ready.insert_refreshed(&mut scheduler, result);
            }
            if refreshing.is_none() {
                for (_, settle) in scheduler.take_ready_behind(ready.first_offer()) {
                    ready.insert(settle);
                }
            }
            let offer_frontier = scheduler.offer_frontier();
            if let Some(mut batch) = ready.group(refreshing.is_none(), offer_frontier) {
                if let Some(offer) = batch.offer.as_ref().filter(|settle| settle.check_offer()) {
                    if let Some(fresh) = fresh_offer(self.port, lane.target, offer).await {
                        let offer = batch.offer.take().expect("checked offer");
                        if let Some(origin) = input_origin(&offer.input) {
                            scheduler.launched(origin);
                        }
                        report.offers_refreshed += 1;
                        refreshing = Some(PendingRefresh::new(self, lane.target, offer, fresh));
                    }
                }
                let members = batch.members();
                if members.is_empty() {
                    continue;
                }
                let charges: Vec<_> = members
                    .iter()
                    .map(|settle| (settle.input.memory_id(), self.charge(&settle.input)))
                    .collect();
                let gate = scheduler.gate(ready.first_offer());
                let mut held = Vec::new();
                let progress = while_refreshing(
                    &mut refreshing,
                    &mut refreshed,
                    commit_space_round(
                        self.worker,
                        self.ctx,
                        self.port,
                        lane.target,
                        Round {
                            members,
                            gate,
                            held: &mut held,
                        },
                        &self.now,
                        report,
                    ),
                )
                .await;
                for (id, bytes) in charges {
                    if !held
                        .iter()
                        .any(|(settle, _, _)| settle.input.memory_id() == id)
                    {
                        holds.remove(&id);
                        lane.prepared.set(lane.prepared.get() - 1);
                        self.release(lane, 1, bytes);
                    }
                }
                for (settle, cause, keys) in held {
                    match input_origin(&settle.input) {
                        Some(origin) => scheduler.hold(origin, cause, keys, settle),
                        None => keep_member(self.worker, lane.target, &settle.input, settle.member),
                    }
                }
                if !matches!(progress, Ok(SpaceProgress::Advanced)) {
                    settled = progress;
                    break;
                }
                continue;
            }
            if refreshing.is_none()
                && lane.prepared.get() != 0
                && lane.unsettled.get() == lane.prepared.get()
                && lane.refills.get() == 0
            {
                break;
            }
            if !launching && running.is_empty() {
                let Some(pending) = refreshing.take() else {
                    break;
                };
                ready.insert_refreshed(&mut scheduler, pending.finish().await);
                continue;
            }
            let next = async {
                if launching {
                    LaneEvent::Launched(receivers.recv_async().await.ok())
                } else {
                    std::future::pending().await
                }
            }
            .or(async {
                if running.is_empty() {
                    std::future::pending().await
                } else {
                    LaneEvent::Finished(running.next().await.map(Box::new))
                }
            })
            .or(async {
                let _ = self.stopped.1.recv_async().await;
                LaneEvent::Stopped
            });
            let next = if let Some(pending) = refreshing.as_mut() {
                match futures_util::future::select(pending.running.as_mut(), std::pin::pin!(next))
                    .await
                {
                    futures_util::future::Either::Left((result, _)) => {
                        let pending = refreshing.take().expect("completed offer refresh");
                        ready.insert_refreshed(
                            &mut scheduler,
                            PendingRefresh::choose(pending.original, result),
                        );
                        continue;
                    }
                    futures_util::future::Either::Right((event, _)) => event,
                }
            } else {
                next.await
            };
            let mut finished = Vec::new();
            match next {
                LaneEvent::Launched(Some((input, receive))) => {
                    if let Some(origin) = input_origin(&input) {
                        scheduler.launched(origin);
                    }
                    running.push(Box::pin(async move {
                        (input, receive.await.unwrap_or(SpaceTaskResult::Deferred))
                    }));
                    continue;
                }
                LaneEvent::Launched(None) => {
                    launching = false;
                    continue;
                }
                LaneEvent::Finished(Some(result)) => finished.push(*result),
                LaneEvent::Finished(None) => continue,
                LaneEvent::Stopped => {
                    settled = Ok(SpaceProgress::Blocked);
                    break;
                }
            }
            while let Some(Some(result)) = futures_util::FutureExt::now_or_never(running.next()) {
                finished.push(result);
            }
            if self.ctx.is_shutdown() {
                self.keep_all_unsettled(lane.target, finished);
                settled = Ok(SpaceProgress::Blocked);
                break;
            }
            for (input, result) in finished {
                let origin = input_origin(&input);
                if let Some(origin) = origin {
                    scheduler.finished(origin);
                }
                match result {
                    SpaceTaskResult::Prepared {
                        member,
                        ordered,
                        hold,
                    } => {
                        if let (Some(origin), SpaceDerivationStages::DetectionCatchUp(_)) =
                            (origin, member.stages())
                        {
                            scheduler.left_uncommitted(origin);
                        }
                        let claim = hold.claim.claim();
                        holds.insert(input.memory_id(), hold);
                        lane.prepared.set(lane.prepared.get() + 1);
                        ready.insert(SpaceSettle {
                            input,
                            member: *member,
                            timing: ordered,
                            refresh: OfferRefresh::Allowed,
                            claim,
                        });
                        continue;
                    }
                    SpaceTaskResult::Deferred => {
                        lane.admission.close();
                        if settled.is_ok() {
                            settled = Ok(SpaceProgress::Blocked);
                        }
                    }
                    SpaceTaskResult::Skipped => report.deferred += 1,
                    SpaceTaskResult::BackingOff => report.backing_off += 1,
                    SpaceTaskResult::Fault(error) => {
                        lane.admission.close();
                        settled = Err(error);
                    }
                }
                self.release(lane, 1, self.charge(&input));
                if let Some(origin) = origin {
                    scheduler.left_uncommitted(origin);
                }
            }
            if settled.is_err() {
                break 'lane;
            }
        }
        lane.admission.close();
        if (scheduler.holds() || !ready.is_empty())
            && matches!(settled, Ok(SpaceProgress::Advanced))
        {
            settled = Ok(SpaceProgress::Blocked);
        }
        // An offer refresh still composing finishes unless the worker stops;
        // its chosen composition is kept like every other unsettled result.
        let refreshing = match refreshing {
            Some(pending) if !self.ctx.is_shutdown() => Some(pending.finish().await),
            Some(pending) => Some(pending.original),
            None => None,
        };
        for settle in ready
            .into_iter()
            .chain(refreshed)
            .chain(refreshing)
            .chain(scheduler.take_all())
        {
            keep_member(self.worker, lane.target, &settle.input, settle.member);
        }
        // Results that finished behind the point where settlement stopped
        // are kept for the members' next attempt.
        while let Some(Some((input, result))) =
            futures_util::FutureExt::now_or_never(running.next())
        {
            self.keep_unsettled(lane.target, &input, result);
            self.release(lane, 1, self.charge(&input));
        }
        drop(holds);
        settled
    }

    fn keep_all_unsettled<'a>(
        &self,
        target: SpaceDerivationTarget,
        results: impl IntoIterator<Item = (Rc<ActiveDerivationInput>, SpaceTaskResult<'a>)>,
    ) {
        for (input, result) in results {
            self.keep_unsettled(target, &input, result);
        }
    }

    /// Keeps a prepared member's completed stage results for its next
    /// attempt; any other result is dropped.
    fn keep_unsettled(
        &self,
        target: SpaceDerivationTarget,
        input: &ActiveDerivationInput,
        result: SpaceTaskResult<'_>,
    ) {
        if let SpaceTaskResult::Prepared { member, .. } = result {
            keep_member(self.worker, target, input, *member);
        }
    }
}

/// Keeps the completed stage results of a member that was not committed.
fn keep_member(
    worker: &ExtractorWorker,
    target: SpaceDerivationTarget,
    input: &ActiveDerivationInput,
    member: SpaceDerivationMember,
) {
    if let Some((attempt, findings, composed)) = member.into_completed() {
        worker.members.lock().keep(
            target,
            KeptComposition::new(attempt, Arc::clone(input.text()), findings, composed),
        );
    }
}

const MAX_DETECT_GROUP_WINDOWS: usize = 4096;

#[derive(Clone, Copy)]
struct SpaceStageTimeouts {
    detect: Duration,
    compose: Duration,
    step: Duration,
    window_tokens: usize,
}

impl SpaceStageTimeouts {
    /// The composition shares two provider read-idle bounds across admission,
    /// all windows, and follow-up calls. A composition without a valid result
    /// at that deadline takes the retry ladder. Every step of a run that
    /// awaits the owner or the blocking pool is held to one composition
    /// request bound.
    const DEFAULT: Self = Self {
        detect: Duration::from_secs(60),
        compose: brain_llm::PROVIDER_READ_IDLE.saturating_mul(2),
        step: brain_llm::PROVIDER_READ_IDLE.saturating_mul(2),
        window_tokens: brain_extractors::framework::assertion_stages::DEFAULT_COMPOSE_WINDOW_TOKENS
            as usize,
    };

    /// How long one exact-space run admits work: two composition request
    /// bounds, so a memory admitted in a run's first half finishes any one
    /// request before the run ends.
    fn run_horizon(self) -> Duration {
        self.compose.saturating_mul(2)
    }

    /// The bound on every step of a run that awaits the owner or the
    /// blocking pool.
    fn step(self) -> Duration {
        self.step
    }
}

async fn load_apply_attempts(
    ctx: &WorkerContext,
    key: ApplyAttemptKey,
) -> Result<Option<ApplyAttempts>, SpaceDerivationPortError> {
    let store = Arc::clone(ctx.ops.executor.stores.shared());
    let span = tracing::Span::current();
    brain_blocking::spawn(move || {
        span.in_scope(|| {
            let txn = store.read_txn().map_err(apply_audit_unavailable)?;
            apply_attempts(&txn, key).map_err(apply_audit_unavailable)
        })
    })
    .await
}

fn apply_audit_unavailable(error: impl std::fmt::Display) -> SpaceDerivationPortError {
    SpaceDerivationPortError::Unavailable(format!("extractor apply audit: {error}"))
}

async fn persist_apply_failure(
    ctx: &WorkerContext,
    scope: ApplyAttemptScope,
    receipt: DerivationReceipt,
    now: u64,
    max: u32,
    terminal: bool,
) -> Result<(DerivationReceipt, u32, bool), SpaceDerivationPortError> {
    let store = Arc::clone(ctx.ops.executor.stores.shared());
    let span = tracing::Span::current();
    brain_blocking::spawn(move || {
        span.in_scope(|| {
            let mut txn = store.write_txn().map_err(apply_audit_unavailable)?;
            txn.set_durability(redb::Durability::Immediate)
                .map_err(apply_audit_unavailable)?;
            let (attempts, abandon) =
                record_apply_failure(&txn, scope, &receipt, now, max, terminal)
                    .map_err(apply_audit_unavailable)?;
            txn.commit().map_err(apply_audit_unavailable)?;
            Ok((receipt, attempts, abandon))
        })
    })
    .await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpaceAttemptKind {
    Initial,
    Restatement,
}

async fn derive_space_member(
    cycle: &SpaceCycle<'_, impl Fn() -> u64>,
    claim: ClaimRef<'_>,
    target: SpaceDerivationTarget,
    input: &ActiveDerivationInput,
    kind: SpaceAttemptKind,
) -> SpaceVerdict {
    let SpaceCycle {
        worker,
        ctx,
        port,
        timing,
        now,
        ..
    } = cycle;
    let planned = worker.members.lock().failure(target, input.memory_id());
    if let Some(receipt) = planned {
        let member = SpaceDerivationMember::failed(input, receipt);
        return member.map_or_else(SpaceVerdict::Fault, |member| {
            SpaceVerdict::Settle(Box::new(member))
        });
    }

    let scope = ApplyAttemptScope::new(target.namespace(), target.space(), input.attempt());
    let audit = StepBound::new(ctx, worker.space_stage_timeouts.step());
    if kind == SpaceAttemptKind::Initial {
        let key = ApplyAttemptKey::new(target.namespace(), target.space(), input.memory_id());
        match audit
            .run(SpaceStep::ApplyAudit, load_apply_attempts(ctx, key))
            .await
        {
            Ok(Some(row)) => {
                // A superseded row is still owned by this memory until
                // settlement.
                if row.matches(scope) {
                    match row.abandonment() {
                        Ok(Some(receipt)) => {
                            return abandonment_verdict(
                                input,
                                plan_abandonment(claim, input, receipt, now()),
                            );
                        }
                        Ok(None) => {}
                        Err(error) => return SpaceVerdict::Fault(apply_audit_unavailable(error)),
                    }
                }
                if claim.record_attempts(input).is_err() {
                    return released(input.memory_id());
                }
            }
            Ok(None) => {}
            Err(error) => return SpaceVerdict::Fault(error),
        }
    }

    let attempt_timing = StageAttempt::new();
    if let Some(enqueued) = input.enqueued_at_unix_nanos() {
        attempt_timing.add(
            TimingStage::QueueWait,
            Duration::from_nanos(now().saturating_sub(enqueued)),
            TimingOutcome::Success,
        );
    }
    let provider = ProviderCallDiagnostics::timing_only();
    let resolved = worker
        .rebuild_deps
        .as_ref()
        .and_then(|deps| deps.deps.composer(input.namespace_name()));
    let composer = worker
        .space_composer
        .as_deref()
        .or_else(|| resolved.as_ref().map(|port| port as &dyn ComposePort));
    let detector = worker.space_detector.as_deref();
    if input.detection_catch_up() && detector.is_none() {
        let failure = SpaceStageFailure::Detect(DetectFailure::Unavailable);
        return charge_failed_attempt(cycle, claim, input, scope, audit, failure).await;
    }
    let result = ctx
        .until_shutdown(derive_space_attempt(
            input,
            detector,
            composer,
            worker.space_stage_timeouts,
            Some(ExtractionObservation {
                timing: &attempt_timing,
                provider: &provider,
            }),
        ))
        .await;
    if let Some(elapsed) = provider.first_byte() {
        attempt_timing.add(
            TimingStage::ComposeFirstByte,
            elapsed,
            attempt_timing.sample(TimingStage::Compose).outcome,
        );
    } else {
        let compose = attempt_timing.sample(TimingStage::Compose);
        if compose.outcome > TimingOutcome::Success {
            attempt_timing.add(
                TimingStage::ComposeFirstByte,
                compose.elapsed,
                compose.outcome,
            );
        }
    }
    for stage in TimingStage::PIPELINE {
        crate::derivation_probe::memory_stage(
            timing,
            input.memory_id(),
            stage,
            attempt_timing.sample(stage),
        );
    }
    let usage = provider.usage();
    if result.is_some() {
        space_metrics::record_attempt(
            &worker.metrics,
            detector.is_some(),
            &attempt_timing,
            provider.cost_micro_usd(),
        );
    }
    port.observe_pipeline(
        target,
        input.memory_id(),
        input.attempt().source_revision(),
        &attempt_timing,
        usage,
    );
    let [tokens_in, tokens_cached, tokens_out, tokens_reasoning] = usage;
    debug!(
        target: "brain_workers::derivation_probe",
        memory_id = %format_args!("{:032x}", u128::from(input.memory_id())),
        tokens_in, tokens_cached, tokens_out, tokens_reasoning,
        safety_net_ran = attempt_timing.sample(TimingStage::SafetyNet).outcome != TimingOutcome::Skipped,
        "derivation compose usage",
    );
    if let Some(delay) = resolved
        .as_ref()
        .and_then(|composer| composer.retry_after_ms())
    {
        worker.space_backoff.lock().provider_throttled(now(), delay);
        cycle.permits.close_admission();
    }

    let member = match result {
        Some(Ok((findings, composed))) => {
            worker
                .last_llm_success_unix_nanos
                .store(now(), Ordering::Relaxed);
            SpaceDerivationMember::new(input, findings, composed)
                .map(|member| member.with_usage(brain_metadata::DerivationUsage::reported(usage)))
        }
        Some(Err(failure)) => {
            match failure.route(kind, input.detection_catch_up(), detector.is_some()) {
                FailureRoute::Defer => return SpaceVerdict::Deferred,
                FailureRoute::Pace => {
                    return match claim.defer(input, 1, now(), worker.retry_policy.backoff) {
                        Ok(_) => SpaceVerdict::BackingOff,
                        Err(Released) => released(input.memory_id()),
                    };
                }
                FailureRoute::RecordCatchUp(reason) => {
                    SpaceDerivationMember::detection_catch_up(input, reason)
                }
                FailureRoute::Charge => {
                    return charge_failed_attempt(cycle, claim, input, scope, audit, failure).await;
                }
            }
        }
        None => return SpaceVerdict::Deferred,
    };
    member.map_or_else(SpaceVerdict::Fault, |member| {
        SpaceVerdict::Settle(Box::new(member))
    })
}

/// Spend one attempt of the write's durable budget on `failure`, or all of it
/// when the failure is terminal. The write retries on the widening ladder
/// until the budget is spent, then settles as failed with the failed stage
/// and its cause in its receipt.
async fn charge_failed_attempt(
    cycle: &SpaceCycle<'_, impl Fn() -> u64>,
    claim: ClaimRef<'_>,
    input: &ActiveDerivationInput,
    scope: ApplyAttemptScope,
    audit: StepBound<'_>,
    failure: SpaceStageFailure,
) -> SpaceVerdict {
    let SpaceCycle {
        worker, ctx, now, ..
    } = cycle;
    let terminal = failure.is_terminal();
    let receipt = match failed_attempt(failure) {
        Ok(receipt) => receipt,
        Err(error) => return SpaceVerdict::Fault(error),
    };
    let now = now();
    let max = worker.retry_policy.max_apply_attempts_per_memory;
    let persisted = audit.run(
        SpaceStep::ApplyAudit,
        persist_apply_failure(ctx, scope, receipt, now, max, terminal),
    );
    let (receipt, attempts, abandon) = match persisted.await {
        Ok(saved) => saved,
        Err(error) => return SpaceVerdict::Fault(error),
    };
    if !abandon {
        return match claim.defer(input, attempts, now, worker.retry_policy.backoff) {
            Ok(_) => SpaceVerdict::BackingOff,
            Err(Released) => released(input.memory_id()),
        };
    }
    abandonment_verdict(input, plan_abandonment(claim, input, receipt, now))
}

/// What a commit the owner did not answer charges the members it carried.
/// A write fails only after a failure recorded for it: a commit stopped by
/// shutdown or by its step deadline never spends an attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UnansweredCommit {
    /// The owner refused the batch or could not take it: each member spends
    /// one attempt of its durable budget.
    Charge,
    /// The commit outlived its step deadline and may still land: nothing is
    /// charged, and each member waits one backoff step.
    Pace,
    /// The worker is shutting down: nothing is charged and the members stay
    /// queued for the next run.
    Stopped,
    /// The owner asked for the batch later, is closing, or no longer holds
    /// the space: nothing is charged.
    Leave,
}

impl UnansweredCommit {
    fn of(error: &SpaceDerivationPortError) -> Self {
        match error {
            SpaceDerivationPortError::Refused(_) | SpaceDerivationPortError::Unavailable(_) => {
                Self::Charge
            }
            SpaceDerivationPortError::StepStopped {
                stop: StepStop::Deadline { .. },
                ..
            } => Self::Pace,
            SpaceDerivationPortError::StepStopped {
                stop: StepStop::Shutdown,
                ..
            } => Self::Stopped,
            SpaceDerivationPortError::QueueFull { .. }
            | SpaceDerivationPortError::SpaceGone
            | SpaceDerivationPortError::OwnerClosing
            | SpaceDerivationPortError::NoCredential(_)
            | SpaceDerivationPortError::MissingContributor { .. } => Self::Leave,
        }
    }
}

/// A member whose claim no longer holds it stays with its holder, and
/// nothing is committed on that claim's behalf.
fn released(memory: MemoryId) -> SpaceVerdict {
    log_released(memory);
    SpaceVerdict::Deferred
}

fn log_released(memory: MemoryId) {
    debug!(
        target: "brain_workers::extractor",
        memory_id = %format_args!("{:032x}", memory.raw()),
        "exact-space member left its claim; nothing is committed for it",
    );
}

fn abandonment_verdict(
    input: &ActiveDerivationInput,
    planned: Result<SpaceDerivationMember, AbandonmentError>,
) -> SpaceVerdict {
    match planned {
        Ok(member) => SpaceVerdict::Settle(Box::new(member)),
        Err(AbandonmentError::Released(Released)) => released(input.memory_id()),
        Err(AbandonmentError::Port(error)) => SpaceVerdict::Fault(error),
    }
}

/// After the owner refused a failed member's commit, its next commit waits
/// one more backoff step. A member whose attempts are not spent while its
/// commit carried a failure receipt is a fault in the worker's bookkeeping.
fn resubmit_failed(claim: ClaimRef<'_>, memory: MemoryId, now: u64, backoff: RetryBackoff) {
    match claim.resubmit_later(now, backoff) {
        Ok(Resubmission::Scheduled(_)) => {}
        Ok(Resubmission::NotFailed) => warn!(
            target: "brain_workers::extractor",
            memory_id = %format_args!("{:032x}", memory.raw()),
            "exact-space member committed a failure receipt but its attempts are not spent",
        ),
        Err(Released) => log_released(memory),
    }
}

/// Why a member's failure was not planned.
#[derive(Debug, thiserror::Error)]
enum AbandonmentError {
    /// The failed member could not be built.
    #[error(transparent)]
    Port(#[from] SpaceDerivationPortError),
    /// The claim no longer holds the member: nothing commits it as failed.
    #[error(transparent)]
    Released(#[from] Released),
}

/// The claimed member's attempts are spent: it commits `receipt` as failed
/// from now on, starting with the member this answers. A claim that no
/// longer holds its member plans nothing.
fn plan_abandonment(
    claim: ClaimRef<'_>,
    input: &ActiveDerivationInput,
    receipt: DerivationReceipt,
    now: u64,
) -> Result<SpaceDerivationMember, AbandonmentError> {
    let member = SpaceDerivationMember::failed(input, receipt.clone())?;
    claim.fail(input, receipt, now)?;
    Ok(member)
}

async fn derive_space_attempt(
    input: &ActiveDerivationInput,
    detector: Option<&dyn DetectPort>,
    composer: Option<&dyn ComposePort>,
    timeouts: SpaceStageTimeouts,
    observation: Option<ExtractionObservation<'_>>,
) -> Result<(StageOutput<DetectedSpans>, StageOutput<ComposedAssertions>), SpaceStageFailure> {
    let attempt = input.attempt();
    let schema = attempt.schema();
    let limits = DetectLimits {
        max_group_windows: MAX_DETECT_GROUP_WINDOWS,
        max_findings: MAX_DETECTED_SPANS,
    };
    let detect = DetectInput {
        memory_id: input.memory_id(),
        text: input.text(),
        schema,
        deadline: Instant::now() + timeouts.detect,
        limits,
    };
    let Some(composer) = composer else {
        if let Some(observation) = observation {
            observation
                .timing
                .add(TimingStage::Compose, Duration::ZERO, TimingOutcome::Failed);
        }
        let findings = detect
            .complete(Vec::new())
            .map_err(SpaceStageFailure::Detect)?;
        return Err(SpaceStageFailure::Compose(
            findings
                .into_value()
                .unavailable(DetectFailure::Unavailable),
            ComposeFailure::ProviderRefused.into(),
        ));
    };
    let (findings, composed) = extract_with_settled_detection(
        detector,
        detect,
        composer,
        MemoryOrigin::of_attempt(attempt),
        ExtractionPlan {
            compose: ComposeStageLimits {
                max_document_bytes: brain_protocol::MAX_PAYLOAD_BYTES,
                candidates: ComposeLimits {
                    max_candidates: MAX_ASSERTION_CANDIDATES,
                    max_roles: MAX_SLOT_DOWNGRADES,
                },
            },
            windows: ComposeWindowLimits::for_prompt(timeouts.window_tokens, 1),
            timeout: timeouts.compose,
        },
        sleep,
        observation,
    )
    .await
    .map_err(SpaceStageFailure::Detect)?;
    match composed {
        Ok(composed) => Ok((findings, composed)),
        Err(failure) => Err(SpaceStageFailure::Compose(findings.into_value(), failure)),
    }
}

enum SpaceStageFailure {
    Detect(DetectFailure),
    Compose(DetectedSpans, ComposeWindowsError),
}

impl SpaceStageFailure {
    fn class(&self) -> brain_core::nodes::assertion_derivation::FailureClass {
        match self {
            Self::Detect(reason) => reason.class(),
            Self::Compose(_, error) => error.reason().class(),
        }
    }

    fn is_deferred(&self) -> bool {
        self.class() == brain_core::nodes::assertion_derivation::FailureClass::Deferred
    }

    /// A failure that another attempt would repeat spends the retry budget at
    /// once.
    fn is_terminal(&self) -> bool {
        self.class().is_terminal()
    }

    /// What this failure does to its write. A restatement never settles a
    /// write. A first attempt whose detection is unavailable records the
    /// write for detection catch-up, so composition waits for detection.
    /// Detection backpressure during catch-up retries after the ladder's
    /// first delay without spending an attempt. Any other deferral leaves the
    /// row queued. Every remaining failure, catch-up included, spends the
    /// write's attempt budget.
    fn route(&self, kind: SpaceAttemptKind, catch_up: bool, detecting: bool) -> FailureRoute {
        if kind != SpaceAttemptKind::Initial {
            return FailureRoute::Defer;
        }
        match self {
            Self::Detect(reason) if detecting && !catch_up && !self.is_terminal() => {
                FailureRoute::RecordCatchUp(*reason)
            }
            Self::Detect(DetectFailure::Deferred) if catch_up => FailureRoute::Pace,
            _ if self.is_deferred() => FailureRoute::Defer,
            _ => FailureRoute::Charge,
        }
    }
}

/// The one decision a failed attempt makes about its write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FailureRoute {
    /// The row stays queued for a later cycle; no attempt is spent.
    Defer,
    /// The row retries after the ladder's first delay; no attempt is spent.
    Pace,
    /// The write settles as awaiting detection catch-up.
    RecordCatchUp(DetectFailure),
    /// The failure spends the write's durable attempt budget, all of it when
    /// terminal; an exhausted budget settles the write as failed.
    Charge,
}

fn failed_attempt(
    failure: SpaceStageFailure,
) -> Result<DerivationReceipt, SpaceDerivationPortError> {
    match failure {
        SpaceStageFailure::Detect(reason) => DerivationReceipt::new(
            StageState::Failed(reason),
            StageState::NotRun,
            StageState::NotRun,
        ),
        SpaceStageFailure::Compose(findings, error) => {
            let (reason, windows) = error.into_parts();
            DerivationReceipt::new(
                findings.into_receipt(),
                StageState::Failed(reason),
                StageState::NotRun,
            )
            .and_then(|receipt| receipt.with_failed_compose_windows(windows))
        }
    }
    .map_err(receipt_refusal)
}

fn rolled_back_attempt(
    findings: &DetectedSpans,
    composed: &ComposedAssertions,
) -> Result<DerivationReceipt, SpaceDerivationPortError> {
    let outcomes = composed.receipt_rows(findings).map_err(receipt_refusal)?;
    DerivationReceipt::new(
        findings.clone().into_receipt(),
        StageState::Completed(outcomes),
        StageState::Failed(AdmitFailure::OwnerRefused),
    )
    .map_err(receipt_refusal)
}

fn receipt_refusal(error: DerivationError) -> SpaceDerivationPortError {
    SpaceDerivationPortError::Refused(error.to_string())
}

/// A memory the pipeline settled, waiting for its commit.
/// What a lane waits on next: a row launched or a result finished.
enum LaneEvent<'s> {
    Launched(Option<SpaceReceiver<'s>>),
    Finished(Option<Box<(Rc<ActiveDerivationInput>, SpaceTaskResult<'s>)>>),
    Stopped,
}

/// One round's members, what they commit behind, and where the round hands
/// the members the owner holds back.
struct Round<'h, 'a> {
    members: Vec<SpaceSettle<'a>>,
    gate: CommitGate,
    held: &'h mut Vec<HeldSettle<'a>>,
}

/// A result the owner held back, with why it waits and the keys its
/// preparation reported.
type HeldSettle<'a> = (SpaceSettle<'a>, HeldBack, ConflictKeys);

/// The write a row derives from: its source revision.
fn input_origin(input: &ActiveDerivationInput) -> Option<OriginKey> {
    OriginKey::new(input.attempt().source_revision())
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum OfferRefresh {
    Allowed,
    Used,
}

struct SpaceSettle<'a> {
    input: Rc<ActiveDerivationInput>,
    member: SpaceDerivationMember,
    timing: OrderedTiming<'a>,
    refresh: OfferRefresh,
    /// The member's claim, held in the lane's preparation holds.
    claim: ClaimRef<'a>,
}

impl SpaceSettle<'_> {
    fn reads_offer(&self) -> bool {
        match self.member.stages() {
            SpaceDerivationStages::Completed { composed, .. } => reads_offer(
                self.input.kind(),
                composed,
                memory_words(&self.input, &self.member),
            ),
            SpaceDerivationStages::Failed(_) | SpaceDerivationStages::DetectionCatchUp(_) => false,
        }
    }

    fn check_offer(&self) -> bool {
        self.refresh == OfferRefresh::Allowed
    }

    fn order(&self) -> (Option<OriginKey>, MemoryId) {
        (input_origin(&self.input), self.input.memory_id())
    }
}

type ReadyByOrigin<'a> = BTreeMap<(Option<OriginKey>, MemoryId), SpaceSettle<'a>>;

#[derive(Default)]
struct ReadySettlements<'a> {
    independent: ReadyByOrigin<'a>,
    offers: ReadyByOrigin<'a>,
}

impl<'a> ReadySettlements<'a> {
    fn insert(&mut self, settle: SpaceSettle<'a>) {
        let queue = if settle.reads_offer() || settle.refresh == OfferRefresh::Used {
            &mut self.offers
        } else {
            &mut self.independent
        };
        queue.insert(settle.order(), settle);
    }

    fn insert_refreshed(
        &mut self,
        scheduler: &mut CommitScheduler<SpaceSettle<'a>>,
        result: SpaceSettle<'a>,
    ) {
        if let Some(origin) = input_origin(&result.input) {
            scheduler.finished(origin);
        }
        self.insert(result);
    }

    fn first_offer(&self) -> Option<OriginKey> {
        self.offers
            .first_key_value()
            .and_then(|((origin, _), _)| *origin)
    }

    fn group(
        &mut self,
        offer_available: bool,
        frontier: Option<OriginKey>,
    ) -> Option<ReadyGroup<'a>> {
        let first = self.offers.first_key_value().map(|(key, _)| *key);
        let earlier_independent = first.is_some_and(|offer| {
            self.independent
                .first_key_value()
                .is_some_and(|(key, _)| *key < offer)
        });
        let mut cut = None;
        let offer = if offer_available
            && !earlier_independent
            && self
                .first_offer()
                .is_some_and(|origin| frontier.is_none_or(|before| before >= origin))
        {
            let offer = self.offers.pop_first().map(|(_, settle)| settle);
            cut = self.offers.first_key_value().map(|(key, _)| *key);
            offer
        } else {
            if offer_available && earlier_independent {
                cut = first;
            }
            None
        };
        let mut independent = Vec::new();
        let limit = MAX_DERIVATIONS_PER_RECORD - usize::from(offer.is_some());
        while independent.len() < limit {
            let Some((key, _)) = self.independent.first_key_value() else {
                break;
            };
            if cut.is_some_and(|cut| *key >= cut) {
                break;
            }
            independent.push(self.independent.pop_first().expect("available member").1);
        }
        if offer.is_none() && independent.is_empty() {
            return None;
        }
        Some(ReadyGroup { offer, independent })
    }

    fn is_empty(&self) -> bool {
        self.independent.is_empty() && self.offers.is_empty()
    }

    fn into_iter(self) -> impl Iterator<Item = SpaceSettle<'a>> {
        self.independent
            .into_values()
            .chain(self.offers.into_values())
    }
}

struct ReadyGroup<'a> {
    offer: Option<SpaceSettle<'a>>,
    independent: Vec<SpaceSettle<'a>>,
}

impl<'a> ReadyGroup<'a> {
    fn members(self) -> Vec<SpaceSettle<'a>> {
        let Self {
            offer,
            mut independent,
        } = self;
        if let Some(offer) = offer {
            let at = independent.partition_point(|member| member.order() <= offer.order());
            independent.insert(at, offer);
        }
        independent
    }
}

enum CommitTiming {
    Skipped,
    Waiting(Instant),
    Committing(Instant),
    Returned,
}

struct OrderedTiming<'a> {
    port: &'a dyn SpaceDerivationPort,
    target: SpaceDerivationTarget,
    input: Rc<ActiveDerivationInput>,
    cycle: &'a StageCycle,
    current: CommitTiming,
    admission: Option<StageSample>,
}

impl<'a> OrderedTiming<'a> {
    fn new(
        port: &'a dyn SpaceDerivationPort,
        target: SpaceDerivationTarget,
        input: Rc<ActiveDerivationInput>,
        cycle: &'a StageCycle,
        ready: bool,
    ) -> Self {
        let current = if ready {
            CommitTiming::Waiting(Instant::now())
        } else {
            CommitTiming::Skipped
        };
        Self {
            port,
            target,
            input,
            cycle,
            current,
            admission: None,
        }
    }

    fn record(&self, stage: TimingStage, elapsed: Duration, outcome: TimingOutcome) {
        let memory = self.input.memory_id();
        let sample = StageSample { elapsed, outcome };
        crate::derivation_probe::memory_stage(self.cycle, memory, stage, sample);
        self.port.observe_stage(
            self.target,
            memory,
            self.input.attempt().source_revision(),
            stage,
            sample,
        );
    }

    fn start_commit(&mut self) {
        if let CommitTiming::Waiting(ready) = self.current {
            let now = Instant::now();
            self.record(
                TimingStage::OrderedCommitWait,
                now.saturating_duration_since(ready),
                TimingOutcome::Success,
            );
            self.current = CommitTiming::Committing(now);
        } else if matches!(self.current, CommitTiming::Returned) {
            self.current = CommitTiming::Committing(Instant::now());
        }
    }

    fn finish(&mut self, at: Instant, outcome: TimingOutcome) {
        if let CommitTiming::Committing(started) = self.current {
            let mut sample = self.admission.unwrap_or(StageSample {
                elapsed: Duration::ZERO,
                outcome: TimingOutcome::Skipped,
            });
            sample.elapsed = sample
                .elapsed
                .saturating_add(at.saturating_duration_since(started));
            sample.outcome = sample.outcome.max(outcome);
            self.admission = Some(sample);
            self.current = CommitTiming::Returned;
        }
    }
}

impl Drop for OrderedTiming<'_> {
    fn drop(&mut self) {
        self.finish(Instant::now(), TimingOutcome::Cancelled);
        match self.current {
            CommitTiming::Skipped => {
                self.record(
                    TimingStage::OrderedCommitWait,
                    Duration::ZERO,
                    TimingOutcome::Skipped,
                );
                self.record(
                    TimingStage::AdmitCommit,
                    Duration::ZERO,
                    TimingOutcome::Skipped,
                );
            }
            CommitTiming::Waiting(ready) => {
                self.record(
                    TimingStage::OrderedCommitWait,
                    ready.elapsed(),
                    TimingOutcome::Deferred,
                );
                self.record(
                    TimingStage::AdmitCommit,
                    Duration::ZERO,
                    TimingOutcome::Skipped,
                );
            }
            CommitTiming::Returned | CommitTiming::Committing(_) => {
                if let Some(sample) = self.admission {
                    self.record(TimingStage::AdmitCommit, sample.elapsed, sample.outcome);
                }
            }
        }
    }
}

async fn commit_stale_batch(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
    port: &dyn SpaceDerivationPort,
    target: SpaceDerivationTarget,
    ids: &[MemoryId],
    report: &mut SpacePhaseReport,
) -> Result<(), SpaceDerivationPortError> {
    report.batches += 1;
    let outcomes = port.commit_stale(target, ids.to_vec()).await?;
    report.deferred += ids.len().saturating_sub(outcomes.len());
    let mut refusal = None;
    let mut cleanup = SettledApplyAttempts::default();
    for (&id, outcome) in ids.iter().zip(outcomes) {
        match outcome {
            DerivationMemberOutcome::Committed(committed) => {
                settle_committed(worker, target, id, None, &committed, report);
                cleanup.record(worker, target, id, true);
            }
            DerivationMemberOutcome::Stale => {
                cleanup.record(worker, target, id, true);
                report.deferred += 1;
            }
            DerivationMemberOutcome::Refused(reason) => {
                report.deferred += 1;
                refusal.get_or_insert(reason);
            }
            DerivationMemberOutcome::HeldBack { .. } => report.deferred += 1,
        }
    }
    cleanup.clear(ctx).await;
    refusal.map_or(Ok(()), |reason| {
        Err(SpaceDerivationPortError::Refused(reason))
    })
}

/// Recheck an offer against the owner's current snapshot.
async fn fresh_offer(
    port: &dyn SpaceDerivationPort,
    target: SpaceDerivationTarget,
    settle: &SpaceSettle<'_>,
) -> Option<ActiveDerivationInput> {
    let SpaceDerivationStages::Completed { composed, .. } = settle.member.stages() else {
        return None;
    };
    let input = &settle.input;
    let fresh = match port.load_tracked(target, vec![input.memory_id()]).await {
        Ok(current) => current.into_iter().find_map(|item| match item {
            SpaceDerivationInput::Active(item) if item.memory_id() == input.memory_id() => {
                Some(item)
            }
            _ => None,
        })?,
        Err(error) => {
            debug!(
                target: "brain_workers::extractor",
                namespace = target.namespace().raw(),
                space = %target.space().0,
                %error,
                "exact-space offer check read failed",
            );
            return None;
        }
    };
    let original = input.attempt();
    let current = fresh.attempt();
    if (
        original.key(),
        original.source_revision(),
        original.schema_generation_id(),
    ) != (
        current.key(),
        current.source_revision(),
        current.schema_generation_id(),
    ) {
        return None;
    }
    let offered = settle.member.attempt().known_properties();
    let words = memory_words(input, &settle.member);
    let restated = uncited_restatements(offered, composed, words);
    if !restated.is_empty() {
        return Some(offering_restated(fresh, &restated));
    }
    offer_is_stale(offered, fresh.attempt().known_properties(), composed, words).then_some(fresh)
}

/// The member's words, findings and its creator's declared name, as the
/// offer check reads its composition.
fn memory_words<'a>(
    input: &'a ActiveDerivationInput,
    member: &'a SpaceDerivationMember,
) -> MemoryWords<'a> {
    let creator = input
        .attempt()
        .source_context()
        .and_then(|source| source.creator())
        .map(|creator| creator.name());
    let findings = match member.stages() {
        SpaceDerivationStages::Completed { findings, .. } => Some(findings),
        SpaceDerivationStages::Failed(_) | SpaceDerivationStages::DetectionCatchUp(_) => None,
    };
    MemoryWords::new(input.text(), findings, creator)
}

/// `fresh` offering its current cells with each of `restated` marked
/// restated, so its next composition is told which value it left uncited.
fn offering_restated(
    fresh: ActiveDerivationInput,
    restated: &[&brain_core::nodes::KnownProperty],
) -> ActiveDerivationInput {
    let known = mark_restated(fresh.attempt().known_properties().clone(), restated);
    let input = ActiveDerivationInput::new(
        fresh.attempt().clone().with_known_properties(known),
        Arc::clone(fresh.text()),
        fresh.namespace_name().to_owned(),
        fresh.session_id(),
        fresh.kind(),
        fresh.subject(),
    );
    match fresh.enqueued_at_unix_nanos() {
        Some(enqueued) => input.enqueued_at(enqueued),
        None => input,
    }
}

type RefreshResult = (Rc<ActiveDerivationInput>, Option<SpaceVerdict>);

/// A validated first composition and its optional replacement in flight.
struct PendingRefresh<'a> {
    original: SpaceSettle<'a>,
    running: LocalBoxFuture<'a, RefreshResult>,
}

impl<'a> PendingRefresh<'a> {
    fn new(
        cycle: &'a SpaceCycle<'_, impl Fn() -> u64>,
        target: SpaceDerivationTarget,
        original: SpaceSettle<'a>,
        fresh: ActiveDerivationInput,
    ) -> Self {
        let claim = original.claim;
        let deadline = CycleDeadline::new(
            Instant::now(),
            cycle
                .horizon
                .remaining()
                .min(cycle.worker.space_stage_timeouts.compose),
        );
        let running = Box::pin(async move {
            let fresh = Rc::new(fresh);
            let verdict = restate_before_deadline(cycle, claim, target, &fresh, deadline).await;
            (fresh, verdict)
        });
        Self { original, running }
    }

    async fn finish(self) -> SpaceSettle<'a> {
        Self::choose(self.original, self.running.await)
    }

    fn choose(mut original: SpaceSettle<'a>, (fresh, verdict): RefreshResult) -> SpaceSettle<'a> {
        original.refresh = OfferRefresh::Used;
        if let Some(SpaceVerdict::Settle(second)) = verdict {
            if let (
                SpaceDerivationStages::Completed {
                    composed: first, ..
                },
                SpaceDerivationStages::Completed { composed: next, .. },
            ) = (original.member.stages(), second.stages())
            {
                if replaces_first(first, next) {
                    count_uncited_restatement(&fresh, &second, UncitedRestatement::StillUncited);
                    return SpaceSettle {
                        input: fresh,
                        member: *second,
                        ..original
                    };
                }
            }
        }
        count_uncited_restatement(
            &original.input,
            &original.member,
            UncitedRestatement::RetryUnusable,
        );
        original
    }
}

async fn while_refreshing<'a, T>(
    pending: &mut Option<PendingRefresh<'a>>,
    done: &mut Option<SpaceSettle<'a>>,
    work: impl Future<Output = T>,
) -> T {
    let Some(refresh) = pending.as_mut() else {
        return work.await;
    };
    let work = std::pin::pin!(work);
    match futures_util::future::select(refresh.running.as_mut(), work).await {
        futures_util::future::Either::Left((result, work)) => {
            let pending = pending.take().expect("completed offer refresh");
            *done = Some(PendingRefresh::choose(pending.original, result));
            work.await
        }
        futures_util::future::Either::Right((result, _)) => result,
    }
}

/// Refresh admission and execution share one deadline, capped by the run.
async fn restate_before_deadline(
    cycle: &SpaceCycle<'_, impl Fn() -> u64>,
    claim: ClaimRef<'_>,
    target: SpaceDerivationTarget,
    fresh: &ActiveDerivationInput,
    deadline: CycleDeadline,
) -> Option<SpaceVerdict> {
    let remaining = deadline.remaining();
    if !remaining.is_zero() {
        let tenant = cycle.tenant(target, fresh);
        let outcome = async {
            sleep(remaining).await;
            Err(ComposeFailure::Deadline)
        }
        .or(async {
            Ok(cycle
                .permits
                .refresh(
                    &tenant,
                    derive_space_member(cycle, claim, target, fresh, SpaceAttemptKind::Restatement),
                )
                .await)
        })
        .await;
        if let Ok(outcome) = outcome {
            return outcome;
        }
    }
    cycle.port.observe_stage(
        target,
        fresh.memory_id(),
        fresh.attempt().source_revision(),
        TimingStage::Compose,
        StageSample {
            elapsed: remaining,
            outcome: TimingOutcome::Deadline,
        },
    );
    None
}

/// Counts `member` as `outcome` when the composition it commits still states
/// an offered cell's value outside the cell.
fn count_uncited_restatement(
    input: &ActiveDerivationInput,
    member: &SpaceDerivationMember,
    outcome: UncitedRestatement,
) {
    let SpaceDerivationStages::Completed { composed, .. } = member.stages() else {
        return;
    };
    let offered = member.attempt().known_properties();
    let restated = uncited_restatements(offered, composed, memory_words(input, member)).len();
    if restated == 0 {
        return;
    }
    derivation_timing::uncited_restatement(outcome);
    debug!(
        target: "brain_workers::extractor",
        memory_id = %format_args!("{:032x}", u128::from(input.memory_id())),
        restated,
        outcome = outcome.label(),
        "exact-space member commits an offered cell's value outside the cell",
    );
}

/// Commit one round in input order behind `gate`. A member the owner holds
/// back is handed to `held`; a refused attempt settled as failed commits
/// again in the next batch of the round. The owner answers a prefix of a
/// batch; stale and unanswered attempts stay queued.
async fn commit_space_round<'a>(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
    port: &dyn SpaceDerivationPort,
    target: SpaceDerivationTarget,
    round: Round<'_, 'a>,
    now: &impl Fn() -> u64,
    report: &mut SpacePhaseReport,
) -> Result<SpaceProgress, SpaceDerivationPortError> {
    let Round {
        members: mut round,
        gate,
        held,
    } = round;
    let mut answered_all = true;
    while !round.is_empty() {
        if ctx.is_shutdown() {
            report.deferred += round.len();
            for settle in round {
                keep_member(worker, target, &settle.input, settle.member);
            }
            return Ok(SpaceProgress::Blocked);
        }
        let mut pending = Vec::with_capacity(round.len());
        let mut members = Vec::with_capacity(round.len());
        for SpaceSettle {
            input,
            member,
            mut timing,
            refresh,
            claim,
        } in round
        {
            timing.start_commit();
            let receipt = match member.stages() {
                SpaceDerivationStages::Completed { findings, composed } => {
                    let receipt = rolled_back_attempt(findings, composed).inspect_err(|_| {
                        timing.finish(Instant::now(), TimingOutcome::Failed);
                    })?;
                    CommitReceipt::Rollback(receipt)
                }
                SpaceDerivationStages::Failed(receipt) => {
                    CommitReceipt::Failed(failed_attempt_reason(receipt))
                }
                SpaceDerivationStages::DetectionCatchUp(receipt) => {
                    CommitReceipt::DetectionCatchUp(receipt.clone())
                }
            };
            pending.push((input, receipt, timing, refresh, claim));
            members.push(member);
        }
        report.batches += 1;
        let outcomes = match port.commit_batch(target, members, gate.clone()).await {
            Ok(outcomes) => outcomes,
            Err(refusal) => {
                let (error, untaken) = refusal.into_parts();
                // The members the owner hands back untaken keep their finished
                // stage results for their next attempt, whatever the refusal.
                for member in untaken {
                    if let Some((input, _, _, _, _)) = pending
                        .iter()
                        .find(|(input, _, _, _, _)| input.memory_id() == member.memory_id())
                    {
                        keep_member(worker, target, input, member);
                    }
                }
                let unanswered = UnansweredCommit::of(&error);
                let outcome = match (&error, unanswered) {
                    (SpaceDerivationPortError::QueueFull { .. }, _)
                    | (SpaceDerivationPortError::OwnerClosing, _)
                    | (_, UnansweredCommit::Stopped) => TimingOutcome::Deferred,
                    _ => TimingOutcome::Failed,
                };
                let at = Instant::now();
                for (_, _, timing, _, _) in &mut pending {
                    timing.finish(at, outcome);
                }
                if unanswered == UnansweredCommit::Pace {
                    let now = now();
                    let backoff = worker.retry_policy.backoff;
                    report.backing_off += pending.len();
                    for (input, receipt, _, _, claim) in pending.drain(..) {
                        let id = input.memory_id();
                        match receipt {
                            CommitReceipt::Failed(_) => resubmit_failed(claim, id, now, backoff),
                            CommitReceipt::Rollback(_) | CommitReceipt::DetectionCatchUp(_) => {
                                if claim.defer(&input, 1, now, backoff).is_err() {
                                    log_released(id);
                                }
                            }
                        }
                    }
                }
                if unanswered == UnansweredCommit::Charge {
                    let now = now();
                    let max = worker.retry_policy.max_apply_attempts_per_memory;
                    report.backing_off += pending.len();
                    for (input, receipt, _, _, claim) in pending {
                        match receipt {
                            CommitReceipt::Failed(_) => {
                                resubmit_failed(
                                    claim,
                                    input.memory_id(),
                                    now,
                                    worker.retry_policy.backoff,
                                );
                            }
                            CommitReceipt::Rollback(receipt)
                            | CommitReceipt::DetectionCatchUp(receipt) => {
                                let scope = ApplyAttemptScope::new(
                                    target.namespace(),
                                    target.space(),
                                    input.attempt(),
                                );
                                let (receipt, attempts, abandon) =
                                    persist_apply_failure(ctx, scope, receipt, now, max, false)
                                        .await?;
                                let backoff = worker.retry_policy.backoff;
                                let id = input.memory_id();
                                if abandon {
                                    match plan_abandonment(claim, &input, receipt, now) {
                                        Ok(_) => resubmit_failed(claim, id, now, backoff),
                                        Err(AbandonmentError::Released(Released)) => {
                                            log_released(id);
                                        }
                                        Err(AbandonmentError::Port(error)) => return Err(error),
                                    }
                                } else if claim.defer(&input, attempts, now, backoff).is_err() {
                                    log_released(id);
                                }
                            }
                        }
                    }
                }
                return Err(error);
            }
        };
        let unanswered = pending.len().saturating_sub(outcomes.len());
        answered_all &= unanswered == 0;
        report.deferred += unanswered;
        round = Vec::new();
        let at = Instant::now();
        for (index, (input, _, timing, _, _)) in pending.iter_mut().enumerate() {
            port.collect_post_timings(
                target,
                input.memory_id(),
                input.attempt().source_revision(),
                timing.cycle,
            );
            let outcome = match outcomes.get(index) {
                Some(DerivationMemberOutcome::Committed(_)) => TimingOutcome::Success,
                Some(DerivationMemberOutcome::Refused(_)) => TimingOutcome::Failed,
                Some(DerivationMemberOutcome::Stale | DerivationMemberOutcome::HeldBack { .. })
                | None => TimingOutcome::Deferred,
            };
            timing.finish(at, outcome);
        }
        let mut cleanup = SettledApplyAttempts::default();
        for ((input, receipt, _, _, _), outcome) in pending.iter().zip(&outcomes) {
            if matches!(outcome, DerivationMemberOutcome::Stale)
                || (matches!(outcome, DerivationMemberOutcome::Committed(_))
                    && !matches!(receipt, CommitReceipt::DetectionCatchUp(_)))
            {
                cleanup.record(worker, target, input.memory_id(), false);
            }
        }
        cleanup.clear(ctx).await;
        for ((input, receipt, timing, refresh, claim), outcome) in pending.into_iter().zip(outcomes)
        {
            let id = input.memory_id();
            match outcome {
                DerivationMemberOutcome::Committed(committed) => {
                    if matches!(receipt, CommitReceipt::DetectionCatchUp(_)) {
                        match claim.defer(&input, 1, now(), worker.retry_policy.backoff) {
                            Ok(_) => report.backing_off += 1,
                            Err(Released) => log_released(id),
                        }
                        continue;
                    }
                    settle_committed(
                        worker,
                        target,
                        id,
                        receipt.failed_reason(),
                        &committed,
                        report,
                    );
                }
                DerivationMemberOutcome::Stale => {
                    debug!(
                        target: "brain_workers::extractor",
                        memory_id = %format_args!("{:032x}", u128::from(id)),
                        space = %target.space().0,
                        "exact-space derivation member is stale; it reloads next cycle",
                    );
                    report.deferred += 1;
                    report.stale += 1;
                }
                DerivationMemberOutcome::HeldBack {
                    cause,
                    keys,
                    member,
                } => {
                    held.push((
                        SpaceSettle {
                            input,
                            member: *member,
                            timing,
                            refresh,
                            claim,
                        },
                        cause,
                        keys,
                    ));
                }
                DerivationMemberOutcome::Refused(reason) => {
                    warn!(
                        target: "brain_workers::extractor",
                        memory_id = %format_args!("{:032x}", u128::from(id)),
                        space = %target.space().0,
                        %reason,
                        "exact-space derivation commit refused",
                    );
                    let now = now();
                    let scope =
                        ApplyAttemptScope::new(target.namespace(), target.space(), input.attempt());
                    let max = worker.retry_policy.max_apply_attempts_per_memory;
                    match receipt {
                        CommitReceipt::Failed(_) => {
                            resubmit_failed(claim, id, now, worker.retry_policy.backoff);
                            report.backing_off += 1;
                        }
                        CommitReceipt::Rollback(receipt) => {
                            let (receipt, _, _) =
                                persist_apply_failure(ctx, scope, receipt, now, max, true).await?;
                            let failed = match plan_abandonment(claim, &input, receipt, now) {
                                Ok(failed) => failed,
                                Err(AbandonmentError::Released(Released)) => {
                                    log_released(id);
                                    continue;
                                }
                                Err(AbandonmentError::Port(error)) => return Err(error),
                            };
                            round.push(SpaceSettle {
                                input,
                                member: failed,
                                timing,
                                refresh,
                                claim,
                            });
                        }
                        CommitReceipt::DetectionCatchUp(receipt) => {
                            let (receipt, attempts, abandon) =
                                persist_apply_failure(ctx, scope, receipt, now, max, false).await?;
                            if !abandon {
                                match claim.defer(
                                    &input,
                                    attempts,
                                    now,
                                    worker.retry_policy.backoff,
                                ) {
                                    Ok(_) => report.backing_off += 1,
                                    Err(Released) => log_released(id),
                                }
                                continue;
                            }
                            let failed = match plan_abandonment(claim, &input, receipt, now) {
                                Ok(failed) => failed,
                                Err(AbandonmentError::Released(Released)) => {
                                    log_released(id);
                                    continue;
                                }
                                Err(AbandonmentError::Port(error)) => return Err(error),
                            };
                            round.push(SpaceSettle {
                                input,
                                member: failed,
                                timing,
                                refresh,
                                claim,
                            });
                        }
                    }
                }
            }
        }
    }
    Ok(if answered_all {
        SpaceProgress::Advanced
    } else {
        SpaceProgress::Blocked
    })
}

enum CommitReceipt {
    Rollback(DerivationReceipt),
    Failed(&'static str),
    DetectionCatchUp(DerivationReceipt),
}

impl CommitReceipt {
    fn failed_reason(&self) -> Option<&'static str> {
        match self {
            Self::Rollback(_) | Self::DetectionCatchUp(_) => None,
            Self::Failed(reason) => Some(reason),
        }
    }
}

fn failed_attempt_reason(receipt: &DerivationReceipt) -> &'static str {
    if matches!(receipt.compose(), StageState::Failed(_)) {
        "assertion composition failed"
    } else if matches!(receipt.detect(), StageState::Failed(_)) {
        "assertion detection failed"
    } else {
        "assertion admission failed"
    }
}

#[derive(Default)]
struct SettledApplyAttempts {
    known: Vec<ApplyAttemptKey>,
    unprobed: Vec<ApplyAttemptKey>,
}

impl SettledApplyAttempts {
    fn record(
        &mut self,
        worker: &ExtractorWorker,
        target: SpaceDerivationTarget,
        id: MemoryId,
        stale_batch: bool,
    ) {
        let dequeued = worker.members.lock().dequeue(target, id);
        let key = || ApplyAttemptKey::new(target.namespace(), target.space(), id);
        if dequeued == Dequeued::Attempted {
            self.known.push(key());
        } else if stale_batch {
            // A stale-only input has no attempt context to probe during derivation.
            self.unprobed.push(key());
        }
    }

    async fn clear(self, ctx: &WorkerContext) {
        let Self {
            mut known,
            unprobed,
        } = self;
        let count = known.len() + unprobed.len();
        if count == 0 {
            return;
        }
        let store = Arc::clone(ctx.ops.executor.stores.shared());
        let span = tracing::Span::current();
        let result = brain_blocking::spawn(move || {
            span.in_scope(|| {
                if !unprobed.is_empty() {
                    let txn = store.read_txn().map_err(apply_audit_unavailable)?;
                    for key in unprobed {
                        if apply_attempts(&txn, key)
                            .map_err(apply_audit_unavailable)?
                            .is_some()
                        {
                            known.push(key);
                        }
                    }
                }
                if known.is_empty() {
                    return Ok(());
                }
                let mut txn = store.write_txn().map_err(apply_audit_unavailable)?;
                txn.set_durability(redb::Durability::Immediate)
                    .map_err(apply_audit_unavailable)?;
                clear_apply_attempts(&txn, known).map_err(apply_audit_unavailable)?;
                txn.commit().map_err(apply_audit_unavailable)
            })
        })
        .await;
        if let Err(error) = result {
            // Settlement remains effective. A later fence can replace the row or a later
            // settlement can remove it.
            warn!(count, %error, "settled extractor apply attempts could not be cleared");
        }
    }
}

fn settle_committed(
    worker: &ExtractorWorker,
    target: SpaceDerivationTarget,
    memory_id: MemoryId,
    abandoning: Option<&str>,
    committed: &SpaceDerivationCommitted,
    report: &mut SpacePhaseReport,
) {
    let counts = committed.counts();
    space_metrics::record_committed(&worker.metrics, counts, committed.objects().objects());
    report.settled += 1;
    report.statements = report.statements.saturating_add(counts.statements);
    if abandoning.is_some() {
        report.abandoned += 1;
    }
    debug!(
        target: "brain_workers::extractor",
        memory_id = %format_args!("{:032x}", u128::from(memory_id)),
        space = %target.space().0,
        entities = counts.entities,
        statements = counts.statements,
        relations = counts.relations,
        abandoned = abandoning.unwrap_or_default(),
        "exact-space extraction settled",
    );
}

/// Run one micro-batch end to end: resolve each queued id to its text, put the
/// survivors through the extraction pipeline, and settle every memory's
/// durable queue row and stage announcement.
///
/// Stale and unreadable rows count as drained. Rows deferred by the
/// classifier budget remain pending and are counted separately.
async fn process_chunk(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
    store: &MetadataStore,
    pending: &[MemoryId],
    deadline: CycleDeadline,
) -> ChunkReport {
    let mut report = ChunkReport::default();

    // Resolve each pending id to its text from TEXTS_TABLE. A
    // missing text means the memory was forgotten before extraction
    // ran — remove the stale queue row and skip it.
    let mut micro: Vec<ExtractorEnqueue> = Vec::with_capacity(pending.len());
    let text_load_started = std::time::Instant::now();
    for &memory_id in pending {
        match load_memory_text(store, memory_id) {
            Ok(Some(text)) => micro.push((memory_id, text)),
            Ok(None) => {
                trace!(
                    memory_id = ?memory_id,
                    "queued memory has no text (forgotten?); removing stale queue row",
                );
                if let Err(e) = remove_queue_row(store, memory_id) {
                    warn!(memory_id = ?memory_id, error = %e, "queue row remove failed");
                }
                worker
                    .classifier_progress
                    .lock()
                    .complete(ClassifierProgressScope::for_row_scope(
                        memory_scope_and_session(store, memory_id).0,
                        memory_id,
                    ));
                report.drained += 1;
            }
            Err(e) => {
                warn!(memory_id = ?memory_id, error = %e, "text load failed; leaving in queue");
                report.drained += 1;
            }
        }
    }
    crate::derivation_probe::record(
        crate::derivation_probe::Stage::TextLoad,
        text_load_started.elapsed().as_nanos() as u64,
    );
    if micro.is_empty() {
        // Every id in this batch resolved to a stale or erroring row, so there
        // is nothing to extract. The rows are already accounted for; the rest
        // of the queue is other batches' work.
        return report;
    }

    let mut admitted = Vec::with_capacity(micro.len());
    let mut blocked = 0usize;
    let mut reserved = Vec::new();
    {
        let mut progress = worker.classifier_progress.lock();
        for item in micro.drain(..) {
            let scope = ClassifierProgressScope::for_row_scope(
                memory_scope_and_session(store, item.0).0,
                item.0,
            );
            if progress.admit(scope) {
                if progress.reserved.contains(&scope) {
                    reserved.push(scope);
                }
                admitted.push(item);
            } else {
                blocked += 1;
            }
        }
    }
    report.deferred += blocked;
    let _progress_permit = ClassifierProgressPermit {
        state: &worker.classifier_progress,
        reserved,
    };
    micro = admitted;
    if micro.is_empty() {
        report.partial = usize::from(report.deferred > 0);
        return report;
    }

    // Each stage reports one outcome per memory in input order.
    let decisions = crate::derivation_probe::timed(
        crate::derivation_probe::Stage::DrainBatch,
        drain_batch_in_store(worker, ctx, store, &micro, deadline),
    )
    .await;
    for ((memory_id, _), decision) in micro.iter().zip(decisions) {
        if matches!(decision, StageDecision::ClassifierDeferred) {
            report.deferred += 1;
            continue;
        }
        if matches!(decision, StageDecision::Deferred) {
            continue;
        }
        report.drained += 1;
        // GateFailed, AppliedFailed, and Applied with a pending retry stay queued
        // within the bounded extraction retry budget, using the worker's backoff ladder.
        let extraction_retry_pending = matches!(
            decision,
            StageDecision::GateFailed { .. }
                | StageDecision::AppliedFailed { .. }
                | StageDecision::Applied {
                    retry_pending: true,
                    ..
                }
        );
        let (counts, status_byte, reason) = match decision {
            StageDecision::Deferred | StageDecision::ClassifierDeferred => {
                unreachable!("deferred work is left queued")
            }
            StageDecision::Applied {
                counts,
                status_byte,
                reason,
                ..
            } => (counts, status_byte, reason),
            StageDecision::AppliedFailed { reason, .. }
            | StageDecision::GateFailed { reason }
            | StageDecision::Abandoned { reason } => (
                ExtractorItemCounts::zero(),
                pipeline_status::FAILURE,
                reason,
            ),
            StageDecision::AlreadyExtracted => (
                ExtractorItemCounts::zero(),
                pipeline_status::SKIPPED,
                String::new(),
            ),
        };
        let produced_statements = counts.statements > 0;
        debug!(
            target: "brain_workers::extractor",
            memory_id = %format_args!("{:032x}", u128::from(*memory_id)),
            status = status_byte,
            entities = counts.entities,
            statements = counts.statements,
            relations = counts.relations,
            dropped = counts.dropped,
            reason = %reason,
            "extraction settled",
        );
        // Event-shaped statements make the memory Episodic. Timeless
        // facts and preferences make it Semantic.
        if !extraction_retry_pending && produced_statements {
            writeback_memory_kind(store, *memory_id);
        }
        if !extraction_retry_pending {
            if let Err(e) = remove_queue_row(store, *memory_id) {
                warn!(memory_id = ?memory_id, error = %e, "queue row remove failed");
            }
            worker
                .classifier_progress
                .lock()
                .complete(ClassifierProgressScope::for_row_scope(
                    memory_scope_and_session(store, *memory_id).0,
                    *memory_id,
                ));
        }
    }
    report.partial = usize::from(report.deferred > 0);

    // Cooperative yield after every micro-batch so the scheduler
    // stays responsive even when a batch lands in one tick.
    glommio::executor().yield_if_needed().await;
    report
}

/// Drive `tasks` with at most `max_in_flight` of them live at once, summing
/// what each one reports.
///
/// Tasks are pulled lazily, so a task that is never launched is never even
/// built — which is what lets the caller's preparation work stay inside the
/// task rather than ahead of the window.
///
/// `should_stop` gates LAUNCHING, never completion: a task already in flight
/// always runs to the end. This is for work whose side effects — a durable row
/// removed, an event published — must not be left half-done when a deadline or
/// a shutdown arrives.
async fn run_bounded_concurrently<I, Fut, S, T>(tasks: I, max_in_flight: usize, should_stop: S) -> T
where
    I: IntoIterator<Item = Fut>,
    Fut: Future<Output = T>,
    T: Default + std::ops::AddAssign,
    S: Fn() -> bool,
{
    use futures_util::stream::StreamExt;

    // A zero-width window would launch nothing and silently drain no work, so
    // the floor is one task at a time — exactly the strictly-ordered behaviour.
    let window = max_in_flight.max(1);
    let mut queued = tasks.into_iter();
    let mut in_flight = futures_util::stream::FuturesUnordered::new();
    let mut total = T::default();

    loop {
        while in_flight.len() < window && !should_stop() {
            match queued.next() {
                Some(task) => in_flight.push(task),
                None => break,
            }
        }
        match in_flight.next().await {
            Some(done) => total += done,
            None => return total,
        }
    }
}

/// Rebuild the extractor registry from the live `EXTRACTORS_TABLE` when
/// a `SCHEMA_UPLOAD` flagged it dirty, then swap the fresh registry in.
///
/// This is what makes a user-declared extractor fire without a shard
/// restart: the boot-time registry is built once, and this is the only
/// path that refreshes it. Runs at the top of the extractor cycle so the
/// same cycle's extraction already sees the new extractors, and off the
/// request path so the heavy build dependencies (classifier model, LLM
/// router) stay out of the `SCHEMA_UPLOAD` handler.
///
/// Failure-safe: a build that yields materialisation errors (a corrupt
/// or unknown-kind row) leaves the prior working registry untouched
/// rather than swapping in a partial one — the shard never ends up with
/// missing extractors. The dirty flag is cleared once the signal is
/// consumed (success or a deterministic build failure) so a single bad
/// row doesn't rebuild every cycle; a fresh upload re-flips it.
///
/// No lock is held across an `.await`: the whole rebuild is synchronous
/// (redb reads + `build_registry_from_definitions`), and the write-lock swap is
/// a single move. Single-writer-per-shard means the handler that sets
/// the flag and this consumer never run concurrently.
fn maybe_rebuild_registry(worker: &ExtractorWorker, ctx: &WorkerContext) {
    use std::sync::atomic::Ordering;

    let Some(rebuild) = worker.rebuild_deps.as_ref() else {
        return;
    };
    if !ctx.ops.extractors_dirty.load(Ordering::Acquire) {
        return;
    }

    // Read the current definitions + a fresh entity-type snapshot in one
    // read txn so a classifier declared alongside new entity types
    // materialises active rather than degraded.
    let defs = {
        let rtxn = match ctx.ops.executor.stores.shared().read_txn() {
            Ok(r) => r,
            Err(e) => {
                warn!(
                    target: "brain_workers::extractor",
                    error = %e,
                    "registry rebuild: read_txn failed; keeping prior registry, will retry",
                );
                return;
            }
        };
        let defs = match brain_metadata::extractor_list(&rtxn) {
            Ok(d) => d,
            Err(e) => {
                warn!(
                    target: "brain_workers::extractor",
                    error = %e,
                    "registry rebuild: extractor_list failed; keeping prior registry, will retry",
                );
                return;
            }
        };
        defs
    };

    let (reg, errors) = build_registry_from_definitions(&defs, &rebuild.deps);
    if !errors.is_empty() {
        // A genuinely-broken definition (bad JSON blob, unknown kind).
        // Operator LLM misconfigurations register as degraded extractors,
        // not errors, so this only fires on corruption. Don't swap in a
        // partial registry — that could drop the previously-working
        // extractors. Consume the signal (clear dirty) so we don't rebuild
        // this same corrupt state every cycle; a re-upload re-flips it.
        let detail = errors
            .iter()
            .map(|(id, err)| format!("extractor {}: {err}", id.raw()))
            .collect::<Vec<_>>()
            .join("; ");
        warn!(
            target: "brain_workers::extractor",
            errors = %detail,
            "registry rebuild produced materialisation errors; keeping prior registry",
        );
        ctx.ops.extractors_dirty.store(false, Ordering::Release);
        return;
    }

    let new_count = reg.iter_enabled().count();
    *ctx.ops.extractor_registry.write() = reg;
    ctx.ops.extractors_dirty.store(false, Ordering::Release);
    debug!(
        target: "brain_workers::extractor",
        enabled_extractors = new_count,
        "registry rebuilt after SCHEMA_UPLOAD",
    );
}

/// Read up to `limit` pending memory ids from the durable extraction
/// queue. The queue is the source of truth for "needs extraction";
/// draining it each cycle is what makes the worker resumable across
/// restarts.
fn load_pending_batch_in_store(
    worker: &ExtractorWorker,
    store: &MetadataStore,
    limit: usize,
) -> Result<Vec<MemoryId>, String> {
    let rtxn = store
        .read_txn()
        .map_err(|e| format!("extraction queue read_txn: {e}"))?;
    // Over-drain, then drop ids whose transient-failure backoff hasn't
    // elapsed: a memory that just failed transiently stays queued but is
    // skipped until its retry is due, so a provider outage retries on a
    // widening interval instead of every cycle. Terminal (permanent / non-LLM)
    // failures are reported "due" here and handled by the idempotency gate in
    // `drain_batch` (AlreadyExtracted → queue row removed). First-time and
    // succeeded-then-requeued ids are always due.
    //
    // The over-drain is what prevents head-of-line blocking: the queue is
    // keyed by MemoryId, so a full front window of `limit` rows stuck in
    // backoff (e.g. the oldest rows that reliably time out, widening their
    // backoff) would otherwise yield zero due rows and stall every newer
    // due row behind them. We page past the front, scanning up to a bounded
    // multiple of `limit` rows, and return the first `limit` DUE rows found
    // — bounding the total scan per cycle while never starving deeper rows.
    let now = now_unix_nanos();
    if limit == 0 {
        return Ok(Vec::new());
    }
    let scan_cap = limit
        .saturating_mul(EXTRACTION_QUEUE_OVERDRAIN_FACTOR)
        .min(EXTRACTION_QUEUE_MAX_SCAN);
    let pending = brain_metadata::extraction_queue_drain(&rtxn, scan_cap)
        .map_err(|e| format!("extraction_queue_drain: {e}"))?;
    let mut due = Vec::with_capacity(limit.min(pending.len()));
    let members = worker.members.lock();
    let sweeping = members.sweeping();
    let blocked: HashSet<_> = worker
        .classifier_progress
        .lock()
        .entries
        .iter()
        .filter(|(_, entry)| entry.retry.as_ref().is_some_and(|retry| retry.due > now))
        .map(|(scope, _)| scope.memory_id)
        .collect();
    for (id, _) in pending {
        if due.len() >= limit {
            break;
        }
        // A memory whose row cannot be read has no sweep ladder.
        if blocked.contains(&id)
            || (sweeping
                && row_target(&rtxn, id).is_ok_and(|target| members.sweep_waits(target, id, now)))
        {
            continue;
        }
        match brain_metadata::pipeline_extraction_retry_due(
            &rtxn,
            id,
            now,
            worker.retry_policy.transient,
        ) {
            Ok(true) => due.push(id),
            Ok(false) => match brain_metadata::pipeline_audit_entry(&rtxn, id) {
                Ok(Some(entry)) => {
                    let due = entry
                        .extracted_at_unix_nanos
                        .saturating_add(brain_metadata::retry_backoff_nanos(entry.attempts));
                    let deadline =
                        Instant::now().checked_add(Duration::from_nanos(due.saturating_sub(now)));
                    let mut scheduled = worker.next_wake.lock();
                    *scheduled = scheduled.take().into_iter().chain(deadline).min();
                }
                Ok(None) => due.push(id),
                Err(error) => {
                    warn!(%error, "extractor retry deadline unavailable");
                    due.push(id);
                }
            },
            Err(e) => {
                // Probe error shouldn't strand the memory: treat as due so it
                // gets a chance rather than silently stalling forever.
                warn!(memory_id = ?id, error = %e, "retry-due probe failed; treating as due");
                due.push(id);
            }
        }
    }
    Ok(due)
}

/// Forget progress whose durable extraction row was removed by FORGET or
/// another terminal path. The lookup count is bounded by the progress
/// capacity, and no progress lock is held while redb is read.
fn prune_classifier_progress(
    worker: &ExtractorWorker,
    targets: &[(brain_core::NamespaceId, MetadataStore)],
) {
    let pending_scopes: Vec<ClassifierProgressScope> = worker
        .classifier_progress
        .lock()
        .entries
        .keys()
        .copied()
        .collect();
    if pending_scopes.is_empty() {
        return;
    }

    let mut ownership = Vec::new();
    for (namespace_id, store) in targets {
        let scoped: Vec<ClassifierProgressScope> = pending_scopes
            .iter()
            .copied()
            .filter(|scope| scope.namespace_id == *namespace_id)
            .collect();
        if scoped.is_empty() {
            continue;
        }
        let Ok(rtxn) = store.read_txn() else {
            continue;
        };
        let Ok(queue) = rtxn.open_table(EXTRACTION_QUEUE_TABLE) else {
            continue;
        };
        let Ok(memories) = rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) else {
            continue;
        };
        let mut checked = HashSet::new();
        for scope in scoped {
            if !checked.insert(scope.memory_id) {
                continue;
            }
            match queue.get(&scope.memory_id.to_be_bytes()) {
                Ok(Some(_)) => match memories.get(&scope.memory_id.to_be_bytes()) {
                    Ok(Some(row)) => {
                        let owner = ClassifierProgressScope::new(
                            brain_core::NamespaceId::from(row.value().namespace_id),
                            brain_core::SpaceId::from(row.value().space_id_bytes),
                            scope.memory_id,
                        );
                        ownership.push((*namespace_id, scope.memory_id, Some(owner)));
                    }
                    Ok(None) => ownership.push((*namespace_id, scope.memory_id, None)),
                    Err(_) => {}
                },
                Err(_) => {}
                Ok(None) => ownership.push((*namespace_id, scope.memory_id, None)),
            }
        }
    }
    if !ownership.is_empty() {
        let mut progress = worker.classifier_progress.lock();
        for (namespace_id, memory_id, owner) in ownership {
            progress.retain_exact_owner(namespace_id, memory_id, owner);
        }
    }
}

/// Load a memory's text, opened under its own subject's data key.
///
/// `Ok(None)` means the memory row or the text row is absent (the memory was
/// forgotten before extraction ran); the caller removes the stale queue row
/// and skips. A text that exists and does not open is an `Err`: extracting
/// nothing from an erased subject's memory and calling the queue row stale
/// would silently retire the work.
fn load_memory_text(
    store: &MetadataStore,
    memory_id: MemoryId,
) -> Result<Option<Arc<str>>, String> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let rtxn = store
        .read_txn()
        .map_err(|e| format!("text read_txn: {e}"))?;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| format!("open MEMORIES: {e}"))?;
    let Some(row) = memories
        .get(&memory_id.to_be_bytes())
        .map_err(|e| format!("MEMORIES get: {e}"))?
    else {
        return Ok(None);
    };
    let row = row.value();
    let scope = brain_metadata::RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let keys = store.subject_keys(scope);
    let texts =
        brain_metadata::TextReader::open(&rtxn, keys.as_deref().map(|keys| keys as _), scope)
            .map_err(|e| format!("open texts: {e}"))?;
    Ok(texts
        .get_string_of_row(&row)
        .map_err(|e| format!("text unreadable: {e}"))?
        .map(|s| Arc::from(s.as_str())))
}

/// Remove a memory's durable extraction-queue row in its own small
/// write txn. Called when both stages settle or when the row is stale.
/// A missing row is a no-op.
fn remove_queue_row(store: &MetadataStore, memory_id: MemoryId) -> Result<(), String> {
    let wtxn = store
        .write_txn()
        .map_err(|e| format!("queue remove write_txn: {e:?}"))?;
    brain_metadata::extraction_queue_remove(&wtxn, memory_id)
        .map_err(|e| format!("extraction_queue_remove: {e}"))?;
    wtxn.commit()
        .map_err(|e| format!("queue remove commit: {e:?}"))?;
    Ok(())
}

/// Per-memory drain outcome. Settled work leaves the queue, and deferred
/// work remains queued for a later cycle.
enum StageDecision {
    /// The durable queue row remains eligible for a later cycle.
    Deferred,
    /// Classification exhausted its budget before completing this memory.
    ClassifierDeferred,
    /// Pipeline ran and `apply_outcome` committed. `counts` and
    /// `status_byte` come from the apply commit.
    Applied {
        counts: ExtractorItemCounts,
        status_byte: u8,
        /// A retryable LLM-tier failure under the attempt budget: the
        /// audit row is written (advancing the attempt count) but the
        /// queue row is KEPT so the next cycle re-extracts.
        retry_pending: bool,
        /// `decide_status`'s verdict in words — empty on a clean success
        /// or a skip, the failing tier's reason otherwise.
        reason: String,
    },
    /// `apply_outcome` returned an infra error and rolled back without
    /// persisting anything. The durable queue row remains until the bounded
    /// retry is due.
    ///
    /// The terminal record for an abandoned memory is written by the drain
    /// sweep, after the bounded retry budget or deterministic classification.
    AppliedFailed { reason: String, deterministic: bool },
    /// A pre-pipeline gate (read_txn open, audit probe) errored
    /// before any work was attempted.
    GateFailed { reason: String },
    /// The apply or gate path failed and the memory exhausted its infra-failure
    /// attempt budget or failed deterministically. Its durable failure audit
    /// row records that the typed graph has no grounding for this memory.
    Abandoned { reason: String },
    /// `skip_already_extracted` saw an existing audit row for this
    /// memory. No work attempted.
    AlreadyExtracted,
}

/// Retry and attribution policy for the extraction pipeline. These bound work,
/// not hardware: how many times a memory is retried and how recently the
/// provider must have answered for a failure to count against the memory rather
/// than against the provider. No machine property determines any of them, so
/// they are policy with documented defaults rather than constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtractorRetryPolicy {
    /// Total apply/gate failures a memory gets before extraction
    /// is abandoned. The shard keeps making progress on the rest of the queue
    /// while one memory that cannot be applied stops consuming a cycle's worth
    /// of pipeline work — and, on the LLM-bearing path, a provider round-trip —
    /// every single cycle.
    pub max_apply_attempts_per_memory: u32,
    /// How recently an LLM-tier run must have succeeded for a transient failure
    /// to be charged to the memory rather than to the provider.
    ///
    /// Policy. Wide enough that a shard extracting normally keeps the evidence
    /// alive between a backing-off memory's retries, narrow enough that it
    /// expires well inside an outage; nothing in the ladder or the storage
    /// fixes the number.
    pub provider_reachable_window_nanos: u64,
    /// The transient-failure budgets the durable audit row is held to.
    pub transient: TransientRetryBudget,
    /// The delay the in-memory retry ladders wait between attempts. The
    /// durable audit-row ladder waits `brain_metadata::retry_backoff_nanos`.
    pub backoff: RetryBackoff,
}

impl Default for ExtractorRetryPolicy {
    fn default() -> Self {
        Self {
            // The backfill worker abandons a stuck item at its own per-item cap.
            // Sharing that number is what makes the two paths give up together,
            // so an operator reasoning about one is reasoning about both.
            max_apply_attempts_per_memory: crate::workers::backfill::MAX_ATTEMPTS_PER_ITEM,
            provider_reachable_window_nanos: 900 * 1_000_000_000,
            transient: TransientRetryBudget::default(),
            backoff: RetryBackoff::default(),
        }
    }
}

/// Why the space a queued memory belongs to is unknown.
#[derive(Debug, thiserror::Error)]
enum RowScopeError {
    #[error("memory table unavailable: {0}")]
    Table(redb::TableError),
    #[error("memory row unreadable: {0}")]
    Read(redb::StorageError),
    #[error("memory row missing")]
    Missing,
}

/// The space a queued memory's row belongs to.
fn row_target(
    rtxn: &redb::ReadTransaction,
    memory_id: MemoryId,
) -> Result<SpaceDerivationTarget, RowScopeError> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(RowScopeError::Table)?;
    let row = table
        .get(&memory_id.to_be_bytes())
        .map_err(RowScopeError::Read)?
        .ok_or(RowScopeError::Missing)?;
    let row = row.value();
    Ok(SpaceDerivationTarget::new(
        brain_core::NamespaceId::from(row.namespace_id),
        SpaceId::from(row.space_id_bytes),
    ))
}

/// What the sweep's ladder did with one memory's decision.
#[derive(Debug, PartialEq, Eq)]
enum SweepFiling {
    /// The decision neither failed nor settled the memory.
    Untouched,
    /// The memory settled; its ladder restarts.
    Settled,
    /// The failure was filed on the ladder of the memory's space.
    Filed(SweepVerdict),
    /// The memory failed but its space is unknown, so no ladder was
    /// touched.
    Unfiled,
}

/// Files one decision of the namespace sweep on the ladder of the memory's
/// space. A memory whose space is unknown touches no ladder.
fn file_sweep_decision(
    members: &Mutex<MemberLifecycle>,
    scope: Result<SpaceDerivationTarget, &RowScopeError>,
    memory_id: MemoryId,
    decision: &StageDecision,
    now: u64,
    policy: &ExtractorRetryPolicy,
) -> SweepFiling {
    let deterministic = match decision {
        StageDecision::AppliedFailed { deterministic, .. } => *deterministic,
        StageDecision::GateFailed { .. } => false,
        StageDecision::Applied { .. } | StageDecision::AlreadyExtracted => {
            // A memory whose row cannot be read holds no ladder to restart.
            if let Ok(target) = scope {
                members.lock().sweep_settled(target, memory_id);
                return SweepFiling::Settled;
            }
            return SweepFiling::Untouched;
        }
        _ => return SweepFiling::Untouched,
    };
    let Ok(target) = scope else {
        return SweepFiling::Unfiled;
    };
    SweepFiling::Filed(members.lock().sweep_failed(
        (target, memory_id),
        now,
        deterministic,
        policy.max_apply_attempts_per_memory,
        policy.backoff,
    ))
}

/// A store the sweep drained could not be read to file its ladders: the
/// sweep is a fault and waits the base fault delay before it runs again.
fn sweep_read_failed(worker: &ExtractorWorker, error: &dyn std::fmt::Display, now: u64) {
    worker
        .sweep_backoff
        .lock()
        .defer_phase(now, FAULT_BACKOFF_BASE_MS);
    warn!(
        target: "brain_workers::extractor",
        %error,
        delay_ms = FAULT_BACKOFF_BASE_MS,
        "extractor sweep store unreadable; the sweep backs off",
    );
}

/// Drain a micro-batch of `(memory_id, text)` pairs through the
/// idempotency gate, pipeline (batched at the classifier tier),
/// apply, and failure-audit paths. Returns one `StageDecision` per
/// input in input order; the caller settles every memory regardless of
/// outcome.
///
/// The classifier tier sees ALL non-skipped memories in one
/// `run_batch` call (amortising the model forward pass). Pattern +
/// LLM tiers run per-memory because pattern is fast and LLM cost is
/// accounted per memory.
/// Row-derived facts about one queued memory, read once per micro-batch.
///
/// Carries the source context and ingest audit stamp, the owning namespace
/// and space (so the LLM tier scopes extractor selection AND keys its
/// response cache by the memory's real space), the session, and the real
/// stored kind (so a trigger `where memory.kind = ...` evaluates against
/// the stored kind). A row miss omits the id; callers fall back to
/// anonymous defaults — never a drop.
struct RowFacts {
    ingested_at: IngestedAt,
    source: Option<SourceContext>,
    namespace_id: u32,
    space: SpaceId,
    /// Context retrieval reads under the extracted row's namespace and space.
    scope: brain_metadata::RowScope,
    session_id: SessionId,
    kind: MemoryKind,
    /// What the LLM response cache is keyed by for this memory. `None` for a
    /// row naming no subject: such a memory is not cached.
    cache_keying: Option<brain_metadata::LlmCacheKeying>,
}

/// Read each live memory's [`RowFacts`] in a single read txn. Ids whose
/// row is absent (forgotten before extraction ran) are omitted.
/// Resolve each memory's owning namespace NAME, de-duplicating the lookup per
/// namespace id against one read transaction.
///
/// The namespace id comes off the memory's own row, in the tenant's store. The
/// name comes from the shard-level registry: a namespace's own store carries
/// only the seeded `brain` row, so a name read taken there answers `brain` for
/// every tenant on the shard.
///
/// The one place a derivation learns which tenant a memory belongs to. The
/// extraction pass and the apply all take their name from here
/// and from nowhere else: each bills the owning tenant's credential under BYOK
/// and attributes vocabulary, audit rows and the cost ledger to that name, so
/// a second answer anywhere would bill two tenants for one write.
/// `None` names a memory whose owning namespace carries no registry row; every
/// caller refuses that memory's derivation instead of running it under the
/// system namespace.
fn resolve_namespace_names(
    stores: &NamespaceStores,
    memory_ids: impl Iterator<Item = MemoryId>,
    row_facts: &HashMap<MemoryId, RowFacts>,
) -> Vec<Option<String>> {
    let rtxn = stores.shared().read_txn().ok();
    let mut cache: HashMap<u32, Option<String>> = HashMap::new();
    memory_ids
        .map(|mid| -> Option<String> {
            let ns_id = row_facts.get(&mid).map(|f| f.namespace_id)?;
            if let Some(name) = cache.get(&ns_id) {
                return name.clone();
            }
            let name = rtxn.as_ref().and_then(|r| {
                brain_metadata::namespace::namespace_name(r, brain_core::NamespaceId::from(ns_id))
                    .ok()
                    .flatten()
            });
            cache.insert(ns_id, name.clone());
            name
        })
        .collect()
}

fn load_row_facts_in_store(
    store: &MetadataStore,
    live: &[(usize, MemoryId, Arc<str>)],
) -> HashMap<MemoryId, RowFacts> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let mut m = HashMap::with_capacity(live.len());
    if let Ok(rtxn) = store.read_txn() {
        if let Ok(t) = rtxn.open_table(MEMORIES_TABLE) {
            for (_, mid, text) in live {
                if let Ok(Some(g)) = t.get(&mid.to_be_bytes()) {
                    let row = g.value();
                    m.insert(
                        *mid,
                        RowFacts {
                            ingested_at: IngestedAt::from_commit_clock(row.ingested_at),
                            source: row
                                .open_source_context(
                                    store
                                        .subject_keys(brain_metadata::RowScope::from_bytes(
                                            row.namespace_id,
                                            row.space_id_bytes,
                                        ))
                                        .as_deref()
                                        .map(|keys| keys as _),
                                    text,
                                )
                                .ok()
                                .flatten(),
                            namespace_id: row.namespace_id,
                            space: row.space_id(),
                            scope: brain_metadata::RowScope::from_bytes(
                                row.namespace_id,
                                row.space_id_bytes,
                            ),
                            session_id: SessionId::from(row.session_id),
                            kind: row.kind().unwrap_or(MemoryKind::Episodic),
                            cache_keying: brain_metadata::LlmCacheKeying::of_row_unscoped(&row)
                                .ok(),
                        },
                    );
                }
            }
        }
    }
    m
}

/// Build the [`CoreMemory`] the extraction tiers see for each live row.
///
/// Threads each memory's REAL `(space, session)` from its row facts so
/// the LLM tier's response-cache key is stable across cycles for the same
/// `(text, space)`. Minting a fresh space per call would make the key
/// change every cycle, so the per-shard LLM cache would never hit and the
/// always-on tier's cost/latency control would be defeated. A row miss
/// falls back to the anonymous defaults, never a drop.
fn build_extraction_core_memories(
    live: &[(usize, MemoryId, Arc<str>)],
    row_facts: &HashMap<MemoryId, RowFacts>,
) -> Vec<CoreMemory> {
    live.iter()
        .map(|(_, mid, text)| {
            let (ingested_at, source_context, space, session_id, kind) = row_facts
                .get(mid)
                .map(|f| {
                    (
                        f.ingested_at,
                        f.source.clone(),
                        f.space,
                        f.session_id,
                        f.kind,
                    )
                })
                .unwrap_or((
                    IngestedAt::from_commit_clock(0),
                    None,
                    SpaceId::NIL,
                    SessionId(0),
                    MemoryKind::Episodic,
                ));
            CoreMemory {
                source_context,
                id: *mid,
                space,
                session_id,
                kind,
                salience: Salience::default(),
                text: Some(text.to_string()),
                ingested_at,
                last_accessed_at_unix_ms: 0,
            }
        })
        .collect()
}

async fn drain_batch_in_store(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
    store: &MetadataStore,
    items: &[ExtractorEnqueue],
    deadline: CycleDeadline,
) -> Vec<StageDecision> {
    let defer_batch = || (0..items.len()).map(|_| StageDecision::Deferred).collect();
    // Pre-allocate the output with a placeholder; we overwrite as
    // each row resolves. The placeholder names itself: a slot still
    // holding it at publish time means no path claimed that memory —
    // today that needs `run_pipeline_per_namespace` to hand back fewer
    // outcomes than it was given live memories, which the `zip` below
    // would truncate silently. Giving it a distinct reason makes that
    // bug legible in the stage record instead of indistinguishable from
    // a gate probe that failed with nothing to say.
    let mut decisions: Vec<StageDecision> = (0..items.len())
        .map(|_| StageDecision::GateFailed {
            reason: "extractor produced no decision for this memory".to_string(),
        })
        .collect();

    // Idempotency probe each row. Failures and AlreadyExtracted slots
    // are written into `decisions` immediately; `live` collects the
    // (input_index, memory_id, text) we still want to process.
    type LiveRow<'a> = (usize, MemoryId, Arc<str>);
    let mut live: Vec<LiveRow<'_>> = Vec::with_capacity(items.len());
    let gate_started = std::time::Instant::now();
    for (idx, (memory_id, text)) in items.iter().enumerate() {
        if worker.knobs.skip_already_extracted {
            let probe = {
                match store.read_txn() {
                    Ok(rtxn) => {
                        pipeline_has_extracted(&rtxn, *memory_id, worker.retry_policy.transient)
                            .map_err(|e| format!("pipeline_has_extracted: {e}"))
                    }
                    Err(e) => Err(format!("extractor read_txn: {e}")),
                }
            };
            match probe {
                Ok(true) => {
                    decisions[idx] = StageDecision::AlreadyExtracted;
                    worker.classifier_progress.lock().complete(
                        ClassifierProgressScope::for_row_scope(
                            memory_scope_and_session(store, *memory_id).0,
                            *memory_id,
                        ),
                    );
                    continue;
                }
                Ok(false) => {}
                Err(e) => {
                    warn!(
                        memory_id = ?memory_id,
                        error = %e,
                        "extractor gate probe failed; publishing Failed so wait-for-extraction unblocks",
                    );
                    decisions[idx] = StageDecision::GateFailed {
                        reason: format!("extractor gate probe failed: {e}"),
                    };
                    continue;
                }
            }
        }
        live.push((idx, *memory_id, text.clone()));
    }
    crate::derivation_probe::record(
        crate::derivation_probe::Stage::GateProbe,
        gate_started.elapsed().as_nanos() as u64,
    );

    // gate skips, and uses the graph facts available when it builds its prompt.
    if live.is_empty() {
        classify_apply_failures(worker, ctx, store, items, &mut decisions);
        return decisions;
    }

    // Snapshot the registry under a read lock — tier execution
    // doesn't need the lock held.
    let extractors: Vec<Arc<dyn Extractor>> = {
        let reg = ctx.ops.extractor_registry.read();
        reg.iter_enabled().cloned().collect()
    };

    // Relative times anchor on source provenance. The owning namespace and
    // stored memory kind scope extractor selection and trigger evaluation.
    // Reserve this micro-batch's preparation memory against the machine
    // budget before any of it is fetched, and hold the reservation for the
    // rest of this function.
    //
    // Prep is what derivation holds that nothing else bounds: each memory's
    // own text, the full text of every neighbour fetched for its context,
    // the candidate-predicate embeddings, and the per-namespace vocabulary
    // blocks. All of it stays resident while the LLM tier reads from it, so
    // the payload admitted at the provider seam sits ON TOP of this rather
    // than instead of it — which is why both draw on one budget.
    //
    // The estimate is deliberately biased high. Under-pricing lets the
    // machine overcommit, which kills the process; over-pricing only makes
    // derivation run narrower.
    let prep_reservation = {
        let text_bytes: u64 = live
            .iter()
            .map(|(_, _, text)| text.len() as u64)
            .sum::<u64>()
            .checked_div(live.len() as u64)
            .unwrap_or(0);
        let workload = brain_llm::prep::PrepWorkload {
            memories: live.len(),
            memory_text_bytes: text_bytes,
            neighbours_per_memory: DEFAULT_EXTRACTOR_CONTEXT_TOP_M,
            // Neighbours are memories drawn from this same corpus, so the
            // batch's own mean is the best prior available before the fetch
            // that would measure them.
            neighbour_text_bytes: text_bytes,
            // A rolling summary condenses a session; budget it at twice a
            // single memory rather than pricing it at zero.
            summary_bytes: text_bytes.saturating_mul(2),
            predicate_candidates: CANDIDATE_PREDICATE_K,
            embedding_dimensions: brain_embed::VECTOR_DIM,
            // The namespace split is not resolved until `row_facts` lands
            // below. One namespace per memory is the worst case and the safe
            // direction to be wrong in.
            namespaces: live.len(),
            vocabulary_bytes_per_namespace: VOCABULARY_BYTES_PER_NAMESPACE_ESTIMATE,
        };
        let Some(reservation) = ctx
            .until_shutdown(crate::derivation_probe::timed(
                crate::derivation_probe::Stage::PrepAdmit,
                brain_llm::admission::reserve_prep(&workload),
            ))
            .await
        else {
            return defer_batch();
        };
        reservation
    };

    let row_facts =
        crate::derivation_probe::timed_sync(crate::derivation_probe::Stage::RowFacts, || {
            load_row_facts_in_store(store, &live)
        });

    // The LLM tier scopes extractor selection, entity vocabulary and declared
    // kinds by namespace name, and bills its provider call to that namespace.
    // A memory whose owning namespace cannot be named is refused here: the
    // system namespace's extractor selection and the system namespace's
    // provider credential never run over a tenant's text.
    let resolved_namespaces = crate::derivation_probe::timed_sync(
        crate::derivation_probe::Stage::NamespaceResolve,
        || {
            resolve_namespace_names(
                &ctx.ops.executor.stores,
                live.iter().map(|(_, mid, _)| *mid),
                &row_facts,
            )
        },
    );
    let mut mem_namespaces: Vec<String> = Vec::with_capacity(live.len());
    let mut named_live: Vec<LiveRow<'_>> = Vec::with_capacity(live.len());
    for ((idx, memory_id, text), namespace) in live.into_iter().zip(resolved_namespaces) {
        match namespace {
            Some(name) => {
                mem_namespaces.push(name);
                named_live.push((idx, memory_id, text));
            }
            None => {
                warn!(
                    target: "brain_workers::extractor",
                    memory_id = ?memory_id,
                    "memory's owning namespace carries no registry row; extraction refused",
                );
                decisions[idx] = StageDecision::GateFailed {
                    reason: "owning namespace carries no registry row; derivation refuses \
                             rather than running under the system namespace"
                        .to_string(),
                };
            }
        }
    }
    let live = named_live;
    if live.is_empty() {
        classify_apply_failures(worker, ctx, store, items, &mut decisions);
        return decisions;
    }
    let live_mems: Vec<CoreMemory> = build_extraction_core_memories(&live, &row_facts);

    // Fetch bounded LLM context (top-m similar memories + optional
    // rolling summary) per memory before running tiers. The fetch
    // happens once for the whole micro-batch so the per-memory cost
    // amortises against the LLM call that follows. Skipped when no
    // LLM-tier extractors are registered — there's nothing to feed.
    let extractor_context_map = if llm_exts_count(&extractors) == 0 {
        None
    } else {
        let Some(context) = ctx
            .until_shutdown(crate::derivation_probe::timed(
                crate::derivation_probe::Stage::ContextFetch,
                fetch_extractor_context_for_batch(
                    ctx,
                    store,
                    &live_mems,
                    &row_facts,
                    &worker.metrics,
                ),
            ))
            .await
        else {
            return defer_batch();
        };
        Some(context)
    };

    // Per-memory neighbor-count + approximate token observation. We
    // observe pre-LLM-call so the histograms cover every dispatch
    // (success or failure). Token estimate uses the same `chars / 4`
    // heuristic LlmRequest::approx_input_tokens applies, computed
    // from the cue text + sum of neighbor texts + a small overhead
    // for the section scaffolding.
    if let Some(map) = extractor_context_map.as_ref() {
        for m in &live_mems {
            let Some(ec) = map.get(&m.id) else {
                continue;
            };
            worker
                .metrics
                .observe_llm_neighbors_included(ec.neighbors.len());
            let cue_chars = m.text.as_deref().map(|t| t.chars().count()).unwrap_or(0);
            let neighbor_chars: usize = ec.neighbors.iter().map(|n| n.text.chars().count()).sum();
            let summary_chars = ec
                .summary
                .as_deref()
                .map(|s| s.chars().count())
                .unwrap_or(0);
            // Add a 300-char overhead for the prompt scaffolding
            // (section headers, instruction blurbs, role text). It's
            // a coarse upper bound but tracks the real cost closely.
            let total_chars = cue_chars + neighbor_chars + summary_chars + 300;
            worker
                .metrics
                .observe_llm_tokens_per_query((total_chars / 4) as u64);
        }
    }

    // Snapshot the active schema's entity types + kind taxonomy as the
    // prompt blocks for the LLM tier. Read per cycle from ONE read txn so
    // both reflect a single consistent schema view; a user's SCHEMA_UPLOAD
    // takes effect on the next batch without a restart. A read error yields
    // no vocabulary, degrading to an unconstrained prompt rather than
    // failing extraction.
    //
    // Both the kind taxonomy and the entity-type vocabulary are PER MEMORY
    // NAMESPACE: Brain's built-in vocabulary plus that namespace's own
    // declared types and kinds (+ unclaimed entity types), never another
    // tenant's schema vocabulary. Each prompt is billed to the owning
    // tenant's credentials, so a block it did not declare is both that
    // tenant's private schema leaving its boundary and a cost charged to
    // whoever happens to share the batch. The pipeline runs once per
    // namespace group so every LLM/classifier call carries only its own
    // tenant's vocabulary, and the same per-namespace label set feeds the
    // classifier tier, so a `SCHEMA_UPLOAD` that adds entity types
    // reaches it on the next batch without a shard restart.
    let (entity_vocab, declared_kinds): (
        HashMap<String, NamespaceEntityVocab>,
        HashMap<String, String>,
    ) = crate::derivation_probe::timed_sync(crate::derivation_probe::Stage::Vocabulary, || {
        match store.read_txn() {
            Ok(rtxn) => (
                entity_vocab_by_namespace(&rtxn, &mem_namespaces),
                declared_kinds_blocks(&rtxn, &mem_namespaces),
            ),
            Err(_) => (HashMap::new(), HashMap::new()),
        }
    });

    // Per-memory candidate predicates: for each memory, the top-K existing
    // `brain:` predicates nearest its text, so the LLM reuses this DB's real
    // relation vocabulary instead of coining a near-duplicate (the embedding
    // recalls the neighborhood; the LLM picks the exact synonym / converse).
    // Best-effort: computed only when an embedder is wired and an LLM tier
    // will consume it. Credential admission backpressure defers the batch.
    let candidate_predicates_started = std::time::Instant::now();
    let mut candidate_predicate_map: Option<HashMap<MemoryId, String>> =
        match worker.embed_deps.as_ref() {
            Some(_) if llm_exts_count(&extractors) > 0 => {
                let Some(Ok(predicates)) = ctx
                    .until_shutdown(build_candidate_predicate_map_in_store(
                        store,
                        ctx,
                        &live_mems,
                        &mem_namespaces,
                    ))
                    .await
                else {
                    return defer_batch();
                };
                Some(predicates)
            }
            _ => None,
        };

    // Per-namespace declared vocabulary: a memory owned by a namespace whose
    // ACTIVE user schema declares predicates / relation types sees THAT
    // namespace's vocabulary (qname, kind, object type, from -> to,
    // cardinality) appended to its candidate block, so the LLM emits
    // `mirror:clones` instead of coining `built_clone_of`. Strictly
    // per-namespace — a memory never sees another namespace's vocabulary —
    // and independent of the embedder (the declared list is exact, not a
    // nearest-neighbor recall). Best-effort: a read error adds nothing.
    if llm_exts_count(&extractors) > 0 {
        if let Ok(rtxn) = store.read_txn() {
            let blocks = declared_vocab_blocks(&rtxn, &mem_namespaces);
            if !blocks.is_empty() {
                let map = candidate_predicate_map.get_or_insert_with(HashMap::new);
                merge_declared_vocab_blocks(map, &live_mems, &mem_namespaces, &blocks);
            }
        }
    }
    crate::derivation_probe::record(
        crate::derivation_probe::Stage::CandidatePredicates,
        candidate_predicates_started.elapsed().as_nanos() as u64,
    );

    // The LLM tier caches a provider response sealed under the memory's own
    // subject key, so it needs each memory's keying off its row and the key
    // source of the store those rows live in. A store with no key source
    // caches nothing, as does a memory whose row names no subject.
    let cache_keying: HashMap<MemoryId, brain_metadata::LlmCacheKeying> = row_facts
        .iter()
        .filter_map(|(id, facts)| facts.cache_keying.map(|keying| (*id, keying)))
        .collect();
    let llm_cache = store.entity_key_source().map(|keys| LlmCacheContext {
        keying: &cache_keying,
        keys: keys.as_ref(),
    });
    let classifier_budget =
        ClassifyBudget::new(Instant::now() + deadline.remaining(), ctx.shutdown.clone());
    let classifier_progress = worker
        .classifier_progress
        .lock()
        .snapshot(live_mems.iter().map(ClassifierProgressScope::for_memory));
    let extract_and_apply = async {
        let Some(mut outcomes) = ctx
            .until_shutdown(crate::derivation_probe::timed(
                crate::derivation_probe::Stage::Pipeline,
                run_pipeline_per_namespace(
                    extractors,
                    &live_mems,
                    &mem_namespaces,
                    extractor_context_map,
                    &entity_vocab,
                    candidate_predicate_map.as_ref(),
                    &declared_kinds,
                    llm_cache.as_ref(),
                    &classifier_progress,
                    &classifier_budget,
                ),
            ))
            .await
        else {
            for (idx, _, _) in live {
                decisions[idx] = StageDecision::Deferred;
            }
            return;
        };

        // Provider spend this batch incurred, plus per-tier-run metrics. The
        // sum is what the tenant is billed for the batch, so it is reported
        // whole even when a memory's own apply later fails.
        let mut total_llm_micro: u64 = 0;
        for outcome in &outcomes {
            total_llm_micro = total_llm_micro.saturating_add(outcome.llm_cost_micro_usd);
            publish_tier_run_metrics(&worker.metrics, outcome);
        }
        // A tier that ran is proof the provider answered this shard, which is
        // what separates a memory failing on its own content from a memory
        // caught in an outage. Recorded before the apply loop so a failure in
        // the same batch as a success is charged to the memory.
        if outcomes
            .iter()
            .any(|o| o.llm == brain_metadata::tier_status::RAN)
        {
            worker
                .last_llm_success_unix_nanos
                .store(now_unix_nanos(), Ordering::Relaxed);
        }
        if total_llm_micro > 0 {
            worker.metrics.add_llm_micro_usd(total_llm_micro);
        }

        {
            let mut progress = worker.classifier_progress.lock();
            for ((_, memory_id, _), (memory, outcome)) in
                live.iter().zip(live_mems.iter().zip(&mut outcomes))
            {
                let scope = ClassifierProgressScope::for_memory(memory);
                debug_assert_eq!(scope.memory_id, *memory_id);
                progress.reconcile(
                    scope,
                    outcome,
                    now_unix_nanos(),
                    worker.retry_policy.backoff,
                );
            }
        }

        // Apply each outcome and fold into the per-memory decision slot.
        let apply_started = std::time::Instant::now();
        // `mem_namespaces` is positional against `live`: both were built from
        // the one registry resolution above, so the name the apply attributes
        // a memory to is the same name its LLM tier was billed under.
        for ((((idx, memory_id, _), outcome), namespace), memory) in live
            .into_iter()
            .zip(outcomes)
            .zip(&mem_namespaces)
            .zip(&live_mems)
        {
            if outcome.classification != ClassifierDisposition::Complete {
                decisions[idx] = StageDecision::ClassifierDeferred;
                continue;
            }
            if ctx.is_shutdown() {
                decisions[idx] = StageDecision::Deferred;
                continue;
            }
            let decision = match apply_outcome_in_store(
                worker,
                ctx,
                store,
                memory,
                namespace,
                &outcome,
                #[cfg(test)]
                None,
            )
            .await
            {
                Ok(applied) => StageDecision::Applied {
                    counts: applied.counts,
                    status_byte: applied.status_byte,
                    retry_pending: applied.retry_pending,
                    reason: applied.reason,
                },
                Err(ApplyError::Deferred) => StageDecision::Deferred,
                Err(e) => {
                    // A per-item data-shape problem is handled inside
                    // `apply_outcome`; a returned Err is an infra failure that
                    // is either deterministic and terminal immediately or
                    // transient with bounded retries and widening backoff.
                    // Retry attempts write no audit row so the idempotency gate
                    // does not mistake an incomplete apply for grounding.
                    let deterministic = apply_failure_is_deterministic(&e);
                    warn!(
                        memory_id = ?memory_id,
                        error = %e,
                        deterministic,
                        "extractor apply failed; classifying for bounded retry",
                    );
                    StageDecision::AppliedFailed {
                        reason: format!("extractor apply failed: {e}"),
                        deterministic,
                    }
                }
            };
            decisions[idx] = decision;
        }
        crate::derivation_probe::record(
            crate::derivation_probe::Stage::Apply,
            apply_started.elapsed().as_nanos() as u64,
        );
    };

    extract_and_apply.await;

    // Everything the reservation priced is out of scope past this point.
    drop(prep_reservation);

    classify_apply_failures(worker, ctx, store, items, &mut decisions);
    decisions
}

/// Scope and session carried by the memory row.
fn memory_scope_and_session(
    store: &MetadataStore,
    memory_id: MemoryId,
) -> (brain_metadata::RowScope, brain_core::SessionId) {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    store
        .read_txn()
        .ok()
        .and_then(|rtxn| {
            rtxn.open_table(MEMORIES_TABLE).ok().and_then(|t| {
                t.get(&memory_id.to_be_bytes()).ok().flatten().map(|g| {
                    let m = g.value();
                    (
                        brain_metadata::RowScope::from_bytes(m.namespace_id, m.space_id_bytes),
                        brain_core::SessionId::from(m.session_id),
                    )
                })
            })
        })
        .unwrap_or_else(|| {
            (
                brain_metadata::RowScope::from_bytes(
                    brain_core::NamespaceId::SYSTEM.raw(),
                    [0u8; 16],
                ),
                brain_core::SessionId::NONE,
            )
        })
}

/// Reclassify a memory's [`MemoryKind`] from the statements extraction produced
/// for it, and write it back. A time-bound `Event` statement makes the memory
/// `Episodic`; a memory whose statements are only timeless `Fact`/`Preference`
/// becomes `Semantic`. The caller invokes this only when extraction produced at
/// least one statement — a memory that yielded none (e.g. a chat ack) keeps the
/// `Episodic` default set at ENCODE.
///
/// Modeled on the decay worker's salience write-back (`workers/decay.rs`): a
/// DERIVED, recomputable metadata update. Written directly to redb with no WAL
/// record — like decayed salience, the kind is re-derivable by re-running
/// extraction, so it is not a WAL-durable acknowledged mutation — and IN PLACE,
/// so the `MemoryId` slot-version is unchanged and no HNSW touch is needed (kind
/// isn't in the vector index). The space's stats index moves the slot between
/// its kind bitmaps in the same transaction, and a stats refusal leaves the
/// row unchanged. No-op guarded: writes only when the kind actually changes.
///
/// Durability note: unlike decay (which re-runs every cycle and self-heals a
/// missed write), this runs once after extraction. A crash in the window between
/// the statement commit and this write-back leaves the memory at the `Episodic`
/// default until a future re-extraction — an acceptable cosmetic gap for a
/// derived classification (kind drives decay half-life and display, not answer
/// correctness).
fn writeback_memory_kind(store: &MetadataStore, memory_id: MemoryId) {
    use brain_metadata::space_stats::{record_transition, StatsBudget, StatsImage};
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::statement::{OpenStatementRows, STATEMENTS_BY_EVIDENCE_TABLE};

    let scope = memory_scope_and_session(store, memory_id).0;
    let metadata = store;
    let mid = memory_id.to_be_bytes();

    // Derive from the statements this memory is evidence for (reverse index),
    // reading each statement's kind. First Event wins → Episodic.
    let had_event = {
        let Ok(rtxn) = metadata.read_txn() else {
            return;
        };
        let (Ok(by_ev), Ok(stmts)) = (
            rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE),
            rtxn.open_statement_rows(),
        ) else {
            return;
        };
        let lo = (scope.namespace_id, scope.space_id_bytes, mid, [0u8; 16]);
        let hi = (scope.namespace_id, scope.space_id_bytes, mid, [0xFFu8; 16]);
        let Ok(range) = by_ev.range(lo..=hi) else {
            return;
        };
        let mut had_event = false;
        for row in range {
            let Ok((key, _)) = row else { continue };
            let (_, _, _, stmt_id) = key.value();
            if let Ok(Some(g)) = stmts.get(&stmt_id) {
                if g.value().kind() == Some(StatementKind::Event) {
                    had_event = true;
                    break;
                }
            }
        }
        had_event
    };

    let new_kind = if had_event {
        MemoryKind::Episodic
    } else {
        MemoryKind::Semantic
    };

    // Write back only when the stored kind actually differs, so an unchanged row
    // never dirties a redb page (the decay-worker no-op guard).
    let Ok(wtxn) = metadata.write_txn() else {
        return;
    };
    let (before, after) = {
        let Ok(mut table) = wtxn.open_table(MEMORIES_TABLE) else {
            return;
        };
        let Some(mut meta) = table.get(&mid).ok().flatten().map(|g| g.value()) else {
            return;
        };
        if meta.kind().ok() == Some(new_kind) {
            return;
        }
        let before = StatsImage::of(&meta);
        meta.kind = new_kind as u8;
        let after = StatsImage::of(&meta);
        if table.insert(&mid, meta).is_err() {
            return;
        }
        (before, after)
    };
    // The space's kind bitmaps move with the row, in its transaction; a
    // refusal leaves both as they were.
    if let Err(error) = record_transition(&wtxn, &StatsBudget::PER_SPACE, Some(before), Some(after))
    {
        tracing::warn!(
            target: "brain_workers::extractor",
            namespace = scope.namespace_id,
            error = %error,
            "memory kind writeback refused by the space stats index",
        );
        return;
    }
    let _ = wtxn.commit();
}

/// Map the pipeline's per-tier outcome bytes onto the metric atomics.
/// Called once per processed memory, before `apply_outcome`.
fn publish_tier_run_metrics(metrics: &ExtractorMetrics, outcome: &PipelineOutcome) {
    let pairs = [
        (MetricTierKind::Pattern, outcome.pattern_run),
        (
            MetricTierKind::Classifier,
            if outcome.classifier_seen.is_empty() && !outcome.completed_tiers.is_empty() {
                tier_status::ABSENT
            } else {
                outcome.classifier
            },
        ),
        (MetricTierKind::Llm, outcome.llm),
    ];
    for (tier, raw) in pairs {
        let status = match raw {
            tier_status::RAN => Some(MetricTierStatus::Ran),
            tier_status::SKIPPED => Some(MetricTierStatus::Skipped),
            tier_status::FAILED => Some(MetricTierStatus::Failed),
            // tier_status::ABSENT — tier wasn't registered; not a run.
            _ => None,
        };
        if let Some(status) = status {
            metrics.inc_tier_run(tier, status);
        }
    }
}

/// True iff `extractors` contains at least one LLM tier — used to
/// skip the bounded-context fetch when only pattern/classifier tiers
/// are registered (the fetch result has no consumer).
fn llm_exts_count(extractors: &[Arc<dyn Extractor>]) -> usize {
    extractors
        .iter()
        .filter(|e| matches!(e.kind(), brain_core::ExtractorKind::Llm))
        .count()
}

/// Per-batch bounded-context fetch. Calls
/// [`fetch_extractor_context`] for each memory using its own text as
/// the cue and its row's scope in the swept store. A failed fetch or missing
/// row scope becomes an empty context, logged and counted via metrics, so the
/// LLM tier still runs. Returns one entry per input memory, keyed by `MemoryId`.
async fn fetch_extractor_context_for_batch(
    ctx: &WorkerContext,
    store: &MetadataStore,
    mems: &[CoreMemory],
    row_facts: &HashMap<MemoryId, RowFacts>,
    metrics: &ExtractorMetrics,
) -> HashMap<MemoryId, ExtractorContext> {
    let cfg = ExtractorContextFetchConfig {
        top_m: DEFAULT_EXTRACTOR_CONTEXT_TOP_M,
        same_session_only: true,
    };
    context_map_from_fetches(mems, metrics, |m| async move {
        let scope = row_facts
            .get(&m.id)
            .ok_or(ExtractorContextError::MemoryNotFound(m.id))?
            .scope;
        fetch_extractor_context(
            &ctx.ops,
            store,
            scope,
            m.id,
            m.text.as_deref().unwrap_or(""),
            cfg,
        )
        .await
    })
    .await
}

/// Fold one `fetch` per memory into the batch's context map.
///
/// Each memory's context is an independent, read-only lookup — a semantic
/// search plus a read txn, nothing written — so the batch issues them as one
/// fan-out and the whole micro-batch costs about one search instead of `N`
/// of them. Every future lives on this single glommio task and interleaves
/// only at await points, so the reads stay serialized against the writer.
///
/// A failed fetch becomes an empty context rather than a dropped memory:
/// extraction without neighbours is still extraction, and dropping the
/// memory would lose its graph. The map is built in input order, so a
/// repeated memory id resolves to its last entry.
///
/// The fetch is a parameter because what this function decides is the
/// concurrency, not the retrieval.
async fn context_map_from_fetches<'a, F, Fut, E>(
    mems: &'a [CoreMemory],
    metrics: &ExtractorMetrics,
    fetch: F,
) -> HashMap<MemoryId, ExtractorContext>
where
    F: Fn(&'a CoreMemory) -> Fut,
    Fut: Future<Output = Result<ExtractorContext, E>>,
    E: std::fmt::Display,
{
    let fetch = &fetch;
    let fetches = mems.iter().map(move |m| async move {
        let started = Instant::now();
        let entry = match fetch(m).await {
            Ok(ec) => ec,
            Err(e) => {
                warn!(
                    target: "brain_workers::extractor",
                    memory_id = ?m.id,
                    error = %e,
                    "context fetch failed; falling back to context-free extraction",
                );
                ExtractorContext::empty()
            }
        };
        metrics.observe_context_fetch_duration(started.elapsed().as_secs_f64());
        (m.id, entry)
    });
    futures_util::future::join_all(fetches)
        .await
        .into_iter()
        .collect()
}

/// Per-call audit facts for one tier of a pipeline run: which extractor
/// produced the tier's recorded outcome, the precise
/// [`extraction_status`] byte, and any non-success reason. Captured
/// alongside the coarse `tier_status` byte so `run_apply_body` can emit
/// one historical [`ExtractionAudit`] row per extractor that actually ran
/// (or was skipped) — `None` means the tier was absent (no extractor
/// present), which produces no audit row.
#[derive(Clone)]
struct TierAudit {
    extractor_id: u32,
    /// One of [`extraction_status`] bytes; == `ExtractionStatus::as_u8()`.
    status: u8,
    /// `result.status_reason`; empty on Success.
    reason: String,
}

#[derive(Clone, Copy, Default, Eq, Ord, PartialEq, PartialOrd)]
enum ClassifierDisposition {
    #[default]
    Complete,
    Deferred,
    Unavailable,
}

/// Aggregate of one pipeline run across all enabled extractors.
struct PipelineOutcome {
    classification: ClassifierDisposition,
    classifier_progress: HashMap<ExtractorId, ClassifyProgress>,
    classifier_seen: HashSet<ExtractorId>,
    classifier_completed: HashSet<ExtractorId>,
    completed_tiers: HashMap<ExtractorId, CompletedTierResult>,
    items: Vec<ExtractedItem>,
    provider: ProviderIntake,
    pattern: u8,
    pattern_run: u8,
    classifier: u8,
    llm: u8,
    /// Per-call audit facts for the extractor whose outcome each tier's
    /// status byte reflects. `None` when the tier was absent.
    pattern_audit: Option<TierAudit>,
    classifier_audit: Option<TierAudit>,
    llm_audit: Option<TierAudit>,
    failure_reason: Option<String>,
    /// Set when the LLM tier failed: whether the failure is transient
    /// (retry with backoff) or permanent (terminate). Drives the worker's
    /// retry decision so a passing provider outage never permanently drops
    /// a memory's grounding while a bad key / no balance fails loudly.
    llm_failure_class: ExtractionFailureClass,
    /// Actual LLM cost in dollar-micro-units for this pipeline run.
    /// Non-LLM tiers always contribute zero.
    llm_cost_micro_usd: u64,
}

#[derive(Default)]
struct ProviderIntake {
    candidates: usize,
    start: Option<usize>,
    next: u32,
    failed: bool,
    overflow: Option<ExtractionOverflow>,
}

fn add_overflow(overflow: ExtractionOverflow, count: u64) -> ExtractionOverflow {
    match (overflow, count) {
        (prior, 0) => prior,
        (ExtractionOverflow::None, count) => ExtractionOverflow::Counted(count),
        (ExtractionOverflow::Counted(prior), count) => {
            ExtractionOverflow::Counted(prior.saturating_add(count))
        }
        (ExtractionOverflow::Uncounted, _) => ExtractionOverflow::Uncounted,
    }
}

fn fold_provider_result(
    slot: &mut PipelineOutcome,
    mut result: ExtractionResult,
    candidates: impl IntoIterator<Item = (u32, Result<ExtractedItem, CandidateRefusal>)>,
    overflow: ExtractionOverflow,
    memory: MemoryId,
    extractor: u32,
) {
    let provider = &mut slot.provider;
    if provider.start.is_none() {
        provider.start = Some(slot.items.len());
        provider.next = slot.items.len().min(MAX_DERIVATION_CANDIDATES) as u32;
    }
    let base = provider.next;
    let failed = result.status == ExtractionStatus::Failure;
    if failed && !provider.failed {
        slot.failure_reason = Some(result.status_reason.clone());
    }
    if failed && result.failure_class == ExtractionFailureClass::Permanent {
        slot.llm_failure_class = ExtractionFailureClass::Permanent;
    }
    provider.failed |= failed;
    let mut skipped = 0u64;
    for (position, candidate) in candidates {
        let Some(position) = base
            .checked_add(position)
            .filter(|&position| position < u32::MAX)
        else {
            skipped += 1;
            continue;
        };
        provider.next = provider.next.max(position + 1);
        if provider.candidates >= MAX_DERIVATION_CANDIDATES {
            skipped += 1;
            continue;
        }
        if let Ok(item) = candidate {
            if !failed {
                result.items.push(item);
            }
        }
        provider.candidates += 1;
    }
    let prior = provider.overflow.unwrap_or(ExtractionOverflow::None);
    provider.overflow = Some(match overflow {
        ExtractionOverflow::Uncounted => ExtractionOverflow::Uncounted,
        ExtractionOverflow::Counted(count) => add_overflow(prior, count.saturating_add(skipped)),
        ExtractionOverflow::None => add_overflow(prior, skipped),
    });
    let permanent = slot.llm_failure_class == ExtractionFailureClass::Permanent;
    fold_tier_result(
        slot,
        result,
        brain_core::ExtractorKind::Llm,
        memory,
        extractor,
    );
    if permanent {
        slot.llm_failure_class = ExtractionFailureClass::Permanent;
    }
}

fn empty_pipeline_outcome() -> PipelineOutcome {
    PipelineOutcome {
        classification: Default::default(),
        pattern_run: tier_status::ABSENT,
        classifier_progress: HashMap::new(),
        classifier_seen: HashSet::new(),
        classifier_completed: HashSet::new(),
        completed_tiers: HashMap::new(),
        provider: Default::default(),
        items: Vec::new(),
        pattern: tier_status::ABSENT,
        classifier: tier_status::ABSENT,
        llm: tier_status::ABSENT,
        pattern_audit: None,
        classifier_audit: None,
        llm_audit: None,
        failure_reason: None,
        llm_failure_class: ExtractionFailureClass::Unclassified,
        llm_cost_micro_usd: 0,
    }
}

/// One namespace's entity-type vocabulary for extraction: the
/// `{DECLARED_ENTITY_TYPES}` prompt block and the classifier label set.
#[derive(Clone, Debug, Default, PartialEq)]
struct NamespaceEntityVocab {
    block: String,
    labels: Vec<String>,
}

/// Per-namespace entity-type vocabulary for every DISTINCT namespace in the
/// batch (see [`brain_metadata::entity_type_labels_for_namespaces`]). On a
/// scoping read error yields no vocabulary rather than a shard-wide one: the
/// whole point of this read is that a tenant sees only its own types, and a
/// fallback that drops that scope is worse than extracting nothing.
fn entity_vocab_by_namespace(
    rtxn: &redb::ReadTransaction,
    mem_namespaces: &[String],
) -> HashMap<String, NamespaceEntityVocab> {
    let mut distinct: Vec<&str> = mem_namespaces.iter().map(String::as_str).collect();
    distinct.sort_unstable();
    distinct.dedup();
    let labels_by_ns = match brain_metadata::entity_type_labels_for_namespaces(rtxn, &distinct) {
        Ok(m) => m,
        Err(e) => {
            warn!(
                target: "brain_workers::extractor",
                error = %e,
                "per-namespace entity-type scoping failed; this cycle extracts with no entity-type vocabulary",
            );
            HashMap::new()
        }
    };
    labels_by_ns
        .into_iter()
        .map(|(ns, labels)| {
            let block = brain_metadata::render_entity_type_labels_block(&labels);
            (ns, NamespaceEntityVocab { block, labels })
        })
        .collect()
}

/// Group batch indices by owning namespace, preserving first-seen order both
/// across groups and within each group (so a single-namespace batch is one
/// group in original order).
fn group_indices_by_namespace(mem_namespaces: &[String]) -> Vec<(&str, Vec<usize>)> {
    let mut groups: Vec<(&str, Vec<usize>)> = Vec::new();
    for (i, ns) in mem_namespaces.iter().enumerate() {
        match groups.iter_mut().find(|(g, _)| *g == ns.as_str()) {
            Some((_, idxs)) => idxs.push(i),
            None => groups.push((ns.as_str(), vec![i])),
        }
    }
    groups
}

/// Run the extraction pipeline once per memory-namespace group, handing each
/// group ITS namespace's entity-type prompt block, declared kind taxonomy and
/// classifier labels, and scatter the outcomes back into batch order. A
/// namespace-B memory therefore never sees namespace A's schema entity types
/// or declared kinds. A single-namespace batch (the common case) runs exactly
/// one pipeline over the original slices.
#[allow(clippy::too_many_arguments)]
async fn run_pipeline_per_namespace(
    extractors: Vec<Arc<dyn Extractor>>,
    mems: &[CoreMemory],
    mem_namespaces: &[String],
    mut extractor_context_map: Option<HashMap<MemoryId, ExtractorContext>>,
    entity_vocab: &HashMap<String, NamespaceEntityVocab>,
    candidate_predicate_map: Option<&HashMap<MemoryId, String>>,
    declared_kinds: &HashMap<String, String>,
    llm_cache: Option<&LlmCacheContext<'_>>,
    classifier_progress: &ClassifierBatchState,
    classifier_budget: &ClassifyBudget,
) -> Vec<PipelineOutcome> {
    const NO_LABELS: &[String] = &[];
    let vocab_for = |ns: &str| -> (Option<&str>, Option<&[String]>) {
        let v = entity_vocab.get(ns);
        // None makes the classifier use labels baked into the shard-wide
        // registry. The namespace set is authoritative even when empty:
        // extracting nothing is the only safe result when this tenant
        // resolves no entity types.
        (
            v.map(|v| v.block.as_str()).filter(|b| !b.is_empty()),
            Some(v.map_or(NO_LABELS, |v| v.labels.as_slice())),
        )
    };
    let kinds_for = |ns: &str| -> Option<&str> {
        declared_kinds
            .get(ns)
            .map(String::as_str)
            .filter(|b| !b.is_empty())
    };
    let groups = group_indices_by_namespace(mem_namespaces);
    if groups.len() <= 1 {
        let ns = groups.first().map_or(SYSTEM_NAMESPACE, |(ns, _)| *ns);
        let (block, labels) = vocab_for(ns);
        let kinds = kinds_for(ns);
        return run_pipeline_batch(
            extractors,
            mems,
            mem_namespaces,
            extractor_context_map,
            block,
            candidate_predicate_map,
            kinds,
            labels,
            llm_cache,
            classifier_progress,
            classifier_budget,
        )
        .await;
    }
    // Namespace groups are independent: each reads only shared immutable
    // inputs and owns a disjoint set of output slots, so they run as one
    // concurrent fan-out and their LLM round-trips overlap on the executor
    // lane instead of queueing behind one another. Memory stays bounded by the
    // LLM client's byte admission controller, which parks excess work at the
    // client seam rather than letting a wider fan-out grow the heap.
    //
    // The per-memory extractor context is partitioned into one owned map per
    // group BEFORE any group starts, because draining the shared map from
    // inside a group would hold a mutable borrow of it across every await. A
    // memory whose id has no context entry simply contributes nothing to its
    // group's map and still runs.
    let mut group_indices: Vec<Vec<usize>> = Vec::with_capacity(groups.len());
    let mut group_runs = Vec::with_capacity(groups.len());
    for (ns, idxs) in groups {
        let group_mems: Vec<CoreMemory> = idxs.iter().map(|&i| mems[i].clone()).collect();
        let group_namespaces: Vec<String> = vec![ns.to_string(); idxs.len()];
        let group_context = extractor_context_map.as_mut().map(|m| {
            group_mems
                .iter()
                .filter_map(|gm| m.remove(&gm.id).map(|c| (gm.id, c)))
                .collect::<HashMap<MemoryId, ExtractorContext>>()
        });
        let (block, labels) = vocab_for(ns);
        let kinds = kinds_for(ns);
        let extractors = extractors.clone();
        group_indices.push(idxs);
        group_runs.push(async move {
            run_pipeline_batch(
                extractors,
                &group_mems,
                &group_namespaces,
                group_context,
                block,
                candidate_predicate_map,
                kinds,
                labels,
                llm_cache,
                classifier_progress,
                classifier_budget,
            )
            .await
        });
    }
    let group_outcomes = futures_util::future::join_all(group_runs).await;

    // Scatter back into batch order: a group's k-th outcome belongs to the
    // k-th original index it carried.
    let mut slots: Vec<Option<PipelineOutcome>> = (0..mems.len()).map(|_| None).collect();
    for (idxs, outs) in group_indices.into_iter().zip(group_outcomes) {
        for (i, o) in idxs.into_iter().zip(outs) {
            slots[i] = Some(o);
        }
    }
    // Every index belongs to exactly one group, so every slot is filled; the
    // fallback is unreachable but keeps this panic-free.
    slots
        .into_iter()
        .map(|o| o.unwrap_or_else(empty_pipeline_outcome))
        .collect()
}

/// Run every enabled extractor over a batch of memories, returning
/// one `PipelineOutcome` per memory in input order. Extractors are
/// invoked in a fixed tier order — Pattern -> Classifier -> LLM —
/// regardless of registration order, so the LLM tier sees the cheap
/// tiers' entity mentions through `ExtractionContext::prior_tier_items`
/// and can reuse canonical names instead of re-extracting them. The
/// classifier tier runs batched inference within the cycle budget.
#[allow(clippy::too_many_arguments)]
async fn run_pipeline_batch(
    extractors: Vec<Arc<dyn Extractor>>,
    mems: &[CoreMemory],
    mem_namespaces: &[String],
    extractor_context_map: Option<HashMap<MemoryId, ExtractorContext>>,
    declared_entity_types: Option<&str>,
    candidate_predicate_map: Option<&HashMap<MemoryId, String>>,
    declared_kinds: Option<&str>,
    entity_type_labels: Option<&[String]>,
    llm_cache: Option<&LlmCacheContext<'_>>,
    classifier_progress: &ClassifierBatchState,
    classifier_budget: &ClassifyBudget,
) -> Vec<PipelineOutcome> {
    use brain_core::ExtractorKind;

    let empty_reg = ExtractorRegistry::new();
    let now = now_unix_nanos();

    // Owning namespace per memory id, for the LLM tier's BYOK credential
    // lookup. Built per memory rather than once per batch because
    // `run_llm_tier_into` already routes per memory: the system-default
    // extractor is effective for every namespace that has not declared its
    // own, so one sub-batch can carry memories from several tenants. A single
    // batch-level namespace would bill them all to whichever tenant came
    // first.
    //
    // `mem_namespaces` is positional against `mems`; zip rather than index so
    // a short slice simply yields fewer entries (absent ids fall back to the
    // system namespace) instead of silently misattributing a memory.
    let memory_namespaces: HashMap<MemoryId, String> = mems
        .iter()
        .zip(mem_namespaces.iter())
        .map(|(m, ns)| (m.id, ns.clone()))
        .collect();

    let mut outcomes: Vec<PipelineOutcome> =
        (0..mems.len()).map(|_| empty_pipeline_outcome()).collect();

    // Bucket extractors by tier so we can run in pipeline order and
    // populate `prior_tier_items` between tiers.
    let mut pattern_exts: Vec<Arc<dyn Extractor>> = Vec::new();
    let mut classifier_exts: Vec<Arc<dyn Extractor>> = Vec::new();
    let mut llm_exts: Vec<Arc<dyn Extractor>> = Vec::new();
    for ext in extractors {
        match ext.kind() {
            ExtractorKind::Pattern => pattern_exts.push(ext),
            ExtractorKind::Classifier => classifier_exts.push(ext),
            ExtractorKind::Llm => llm_exts.push(ext),
        }
    }

    for tier in [&mut pattern_exts, &mut classifier_exts, &mut llm_exts] {
        tier.sort_by_key(|extractor| extractor.id().raw());
    }

    // Accumulates `EntityMention`s (and any other prior-tier items) per
    // memory id across pattern + classifier. The LLM tier reads from
    // this map so its prompt can anchor on canonical names instead of
    // re-extracting the same surface forms.
    let mut prior_items: HashMap<MemoryId, Vec<ExtractedItem>> = HashMap::new();

    // ----- Tier 1: pattern -------------------------------------------
    {
        let ctx = ExtractionContext {
            memory_namespaces: Some(&memory_namespaces),
            schema_version: 1,
            now_unix_nanos: now,
            registry: &empty_reg,
            prior_tier_items: None,
            extractor_context: None,
            declared_entity_types,
            candidate_predicates: None,
            declared_kinds,
            entity_type_labels: None,
            llm_cache: None,
        };
        crate::derivation_probe::timed(
            crate::derivation_probe::Stage::PatternTier,
            run_tier_into(
                &pattern_exts,
                &ctx,
                mems,
                &mut outcomes,
                ExtractorKind::Pattern,
                None,
                Some(classifier_progress),
            ),
        )
        .await;
    }
    accumulate_into_prior(&outcomes, mems, &mut prior_items);

    // ----- Tier 2: classifier ----------------------------------------
    {
        let ctx = ExtractionContext {
            memory_namespaces: Some(&memory_namespaces),
            schema_version: 1,
            now_unix_nanos: now,
            registry: &empty_reg,
            prior_tier_items: Some(&prior_items),
            extractor_context: None,
            declared_entity_types,
            candidate_predicates: None,
            declared_kinds,
            entity_type_labels,
            llm_cache: None,
        };
        crate::derivation_probe::timed(
            crate::derivation_probe::Stage::ClassifierTier,
            run_tier_into(
                &classifier_exts,
                &ctx,
                mems,
                &mut outcomes,
                ExtractorKind::Classifier,
                Some(classifier_budget),
                Some(classifier_progress),
            ),
        )
        .await;
    }
    accumulate_into_prior(&outcomes, mems, &mut prior_items);

    // ----- Tier 3: llm -----------------------------------------------
    {
        // Bounded inferential context per memory: top-10 similar
        // priors + (when wired) a rolling summary. Without this the
        // LLM can only see the memory it's extracting and cannot
        // anchor predicates like "Alice mentioned earlier"; with it
        // the prompt grows by at most a few thousand tokens.
        //
        // Fetch failures degrade gracefully — the LLM still runs,
        // just without the neighbor section.
        let extractor_context_map = extractor_context_map.as_ref();
        let ctx = ExtractionContext {
            memory_namespaces: Some(&memory_namespaces),
            schema_version: 1,
            now_unix_nanos: now,
            registry: &empty_reg,
            prior_tier_items: Some(&prior_items),
            extractor_context: extractor_context_map,
            declared_entity_types,
            candidate_predicates: candidate_predicate_map,
            declared_kinds,
            entity_type_labels: None,
            llm_cache,
        };
        crate::derivation_probe::timed(
            crate::derivation_probe::Stage::LlmTier,
            run_llm_tier_into(&llm_exts, &ctx, mems, mem_namespaces, &mut outcomes),
        )
        .await;
    }

    // Statement kind is owned by the tiers that can judge it correctly and
    // language-neutrally: a declared predicate's `kind_constraint` wins at
    // create time, else the LLM tier's per-statement kind, else the safe
    // `Fact` default. There is deliberately NO cheap keyword post-pass — a
    // surface-string classifier was English-only and, applied memory-wide,
    // mis-typed unrelated statements (e.g. retagging a Fact as a superseding
    // Preference because another sentence in the memory said "I like …").
    outcomes
}

/// Convert a `StatementKind` into the wire byte the pattern uses for
/// `StatementMention.kind`. The wire convention is `1/2/3` (matches
/// `statement_kind_from_byte` and `StatementMention::kind_byte`). Test-only:
/// the production write path decodes the wire byte (`statement_kind_from_byte`)
/// but never re-encodes one — kind is carried as `StatementKind` end-to-end.
#[cfg(test)]
fn statement_kind_to_byte(k: StatementKind) -> u8 {
    // Wire convention is the `brain_core` kind byte + 1 (so `1=Fact …
    // 6=Directive`, `7+ = Custom`); inverse of `statement_kind_from_byte`.
    k.as_u8() + 1
}

/// Execute every extractor in `tier_exts` against the batch, folding
/// each result into the corresponding `outcomes[i]` slot. Captures the
/// per-tier RAN/SKIPPED/FAILED byte on the slot, and appends Success
/// items to `outcomes[i].items` so the next tier sees them via
/// `accumulate_into_prior`.
///
/// Extractors sharing a tier are independent of one another — each reads the
/// same immutable context and produces its own per-memory results, and nothing
/// in the tier feeds anything else in it — so their batches are composed into
/// one concurrent fan-out. Only the boundary BETWEEN tiers is ordered, and
/// that ordering is the caller's: `run_pipeline_batch` awaits this per tier so
/// the LLM tier still observes the cheap tiers' output.
///
/// The fold stays serial and follows registration order. `fold_tier_result`
/// combines the tier byte order-dependently (among two real outcomes the later
/// wins), so folding on completion order would make the recorded outcome
/// depend on which extractor's network round-trip returned first.
async fn run_tier_into(
    tier_exts: &[Arc<dyn Extractor>],
    ctx: &ExtractionContext<'_>,
    mems: &[CoreMemory],
    outcomes: &mut [PipelineOutcome],
    tier_kind: brain_core::ExtractorKind,
    budget: Option<&ClassifyBudget>,
    classifier_progress: Option<&ClassifierBatchState>,
) {
    let mut runs = Vec::with_capacity(tier_exts.len());
    for extractor in tier_exts {
        runs.push(async move {
            if let Some(state) = classifier_progress {
                return run_cached_tier_batch(extractor, ctx, mems, budget, state).await;
            }
            let rows = match budget {
                Some(budget) => extractor.run_batch_within(ctx, mems, budget).await,
                None => extractor
                    .run_batch(ctx, mems)
                    .await
                    .into_iter()
                    .map(BatchRowOutcome::Finished)
                    .collect(),
            };
            rows.into_iter().map(TierRow::Fresh).collect()
        });
    }
    let batches = futures_util::future::join_all(runs).await;

    for (extractor, results) in tier_exts.iter().zip(batches) {
        let ext_id = extractor.id().raw();
        debug_assert_eq!(results.len(), mems.len());
        for (i, row) in results.into_iter().enumerate() {
            let result = match row {
                TierRow::Reused(cached) => {
                    let result = (*cached.result).clone();
                    outcomes[i].completed_tiers.insert(extractor.id(), cached);
                    result
                }
                TierRow::Fresh(row) => match row {
                    BatchRowOutcome::Finished(result) => {
                        if tier_kind == brain_core::ExtractorKind::Pattern {
                            outcomes[i].pattern_run = combine_tier_status(
                                outcomes[i].pattern_run,
                                tier_outcome_for(&result),
                            );
                        }
                        if tier_kind == brain_core::ExtractorKind::Classifier {
                            outcomes[i].classifier_seen.insert(extractor.id());
                            outcomes[i].classifier_completed.insert(extractor.id());
                        }
                        if tier_kind == brain_core::ExtractorKind::Pattern
                            || result.status == ExtractionStatus::Success
                        {
                            outcomes[i].completed_tiers.insert(
                                extractor.id(),
                                CompletedTierResult {
                                    extractor: Arc::downgrade(extractor),
                                    input: CompletedTierResult::input_hash(
                                        &mems[i],
                                        ctx.entity_type_labels,
                                    ),
                                    result: Arc::new(result.clone()),
                                },
                            );
                        }
                        result
                    }
                    BatchRowOutcome::WorkerUnavailable => {
                        outcomes[i].classification = ClassifierDisposition::Unavailable;
                        outcomes[i].classifier_seen.insert(extractor.id());
                        continue;
                    }
                    BatchRowOutcome::Deferred => {
                        outcomes[i].classification = outcomes[i]
                            .classification
                            .max(ClassifierDisposition::Deferred);
                        if tier_kind == brain_core::ExtractorKind::Classifier {
                            outcomes[i].classifier_seen.insert(extractor.id());
                        }
                        continue;
                    }
                    BatchRowOutcome::DeferredWithProgress {
                        extractor_id,
                        progress,
                    } => {
                        debug_assert_eq!(extractor_id, extractor.id());
                        let extractor_id = extractor.id();
                        outcomes[i].classification = outcomes[i]
                            .classification
                            .max(ClassifierDisposition::Deferred);
                        outcomes[i].classifier_seen.insert(extractor_id);
                        outcomes[i]
                            .classifier_progress
                            .insert(extractor_id, progress);
                        continue;
                    }
                },
            };
            fold_tier_result(&mut outcomes[i], result, tier_kind, mems[i].id, ext_id);
        }
    }
}

enum TierRow {
    Fresh(BatchRowOutcome),
    Reused(CompletedTierResult),
}

async fn run_cached_tier_batch(
    extractor: &Arc<dyn Extractor>,
    ctx: &ExtractionContext<'_>,
    mems: &[CoreMemory],
    budget: Option<&ClassifyBudget>,
    state: &ClassifierBatchState,
) -> Vec<TierRow> {
    let key = |memory| ClassifierProgressKey {
        scope: ClassifierProgressScope::for_memory(memory),
        extractor_id: extractor.id(),
    };
    let mut misses = Vec::new();
    let cached: Vec<_> = mems
        .iter()
        .enumerate()
        .map(|(index, memory)| {
            let hit = state
                .completed
                .get(&key(memory))
                .filter(|entry| entry.matches(extractor, memory, ctx.entity_type_labels));
            if hit.is_none() {
                misses.push(index);
            }
            hit
        })
        .collect();
    let progress: Vec<_> = misses
        .iter()
        .map(|&index| state.cursors.get(&key(&mems[index])).cloned())
        .collect();
    let mut fresh = if misses.is_empty() {
        Vec::new()
    } else {
        let pending;
        let inputs = if misses.len() == mems.len() {
            mems
        } else {
            pending = misses
                .iter()
                .map(|&index| mems[index].clone())
                .collect::<Vec<_>>();
            &pending
        };
        match budget {
            Some(budget) => {
                extractor
                    .run_batch_with_progress(ctx, inputs, budget, &progress)
                    .await
            }
            None => extractor
                .run_batch(ctx, inputs)
                .await
                .into_iter()
                .map(BatchRowOutcome::Finished)
                .collect(),
        }
    }
    .into_iter();
    cached
        .into_iter()
        .map(|hit| match hit {
            Some(entry) => TierRow::Reused(entry.clone()),
            None => TierRow::Fresh(
                fresh
                    .next()
                    .expect("classifier results align with batch inputs"),
            ),
        })
        .collect()
}

/// Fold one extractor's per-memory [`ExtractionResult`] into the memory's
/// `PipelineOutcome`: record the tier byte, add the (LLM-only) provider
/// cost, log the per-tier contribution, merge success items, capture the
/// first non-skip failure reason, and stash the LLM failure class. Shared
/// by the full-batch tier runner ([`run_tier_into`]) and the per-memory
/// namespace-scoped LLM runner ([`run_llm_tier_into`]) so both fold
/// identically.
fn fold_tier_result(
    slot: &mut PipelineOutcome,
    result: ExtractionResult,
    tier_kind: brain_core::ExtractorKind,
    memory_id: MemoryId,
    ext_id: u32,
) {
    use brain_core::ExtractorKind;
    let outcome_byte = tier_outcome_for(&result);
    // Two extractors can share one tier. Combine rather than overwrite so a
    // later extractor's SKIP never erases an earlier extractor's real outcome
    // (A=RAN + B=SkippedFilter must record RAN, not SKIPPED). Mirrors the LLM
    // runner's ABSENT→SKIP guard; among two real outcomes the later wins, so
    // RAN-vs-FAILED ordering (and the LLM retry decision it feeds) is
    // unchanged.
    let current = match tier_kind {
        ExtractorKind::Pattern => slot.pattern,
        ExtractorKind::Classifier => slot.classifier,
        ExtractorKind::Llm => slot.llm,
    };
    // Whether the incoming outcome wins the combine — recomputed with the
    // exact predicate `combine_tier_status` uses, so the captured per-call
    // audit always describes the extractor whose byte we record.
    let took_incoming = {
        let cur_real = matches!(current, tier_status::RAN | tier_status::FAILED);
        let inc_real = matches!(outcome_byte, tier_status::RAN | tier_status::FAILED);
        !(cur_real && !inc_real)
    };
    let combined = combine_tier_status(current, outcome_byte);
    match tier_kind {
        ExtractorKind::Pattern => slot.pattern = combined,
        ExtractorKind::Classifier => slot.classifier = combined,
        ExtractorKind::Llm => slot.llm = combined,
    }
    if took_incoming {
        // Precise status byte for the historical audit row: `as_u8()`
        // is byte-equal to `extraction_status::*` (Success=1 … Disabled=6),
        // so a SkippedFilter / SkippedDuplicate keeps its exact reason
        // rather than collapsing to the coarse tier byte.
        let tier_audit = TierAudit {
            extractor_id: ext_id,
            status: result.status.as_u8(),
            reason: result.status_reason.clone(),
        };
        match tier_kind {
            ExtractorKind::Pattern => slot.pattern_audit = Some(tier_audit),
            ExtractorKind::Classifier => slot.classifier_audit = Some(tier_audit),
            ExtractorKind::Llm => slot.llm_audit = Some(tier_audit),
        }
    }
    // Real provider cost flows from the LLM extractor's result into the
    // per-memory outcome, which the caller sums into the cost metric and the
    // per-memory audit row. The add is unconditional on tier status because a
    // call the provider billed is owed whether or not its output validated;
    // non-LLM tiers and cache hits report zero.
    slot.llm_cost_micro_usd = slot
        .llm_cost_micro_usd
        .saturating_add(result.cost_micro_usd);
    // The count covers this tier before its items are merged into the slot.
    match &result.status {
        ExtractionStatus::Success => tracing::debug!(
            target: "brain_debug::extractor",
            tier = tier_kind.as_u8(),
            memory_id = %format_args!("{:032x}", u128::from(memory_id)),
            extracted = result.items.len(),
            "extractor tier output",
        ),
        ExtractionStatus::SkippedDisabled => tracing::debug!(
            target: "brain_debug::extractor",
            tier = tier_kind.as_u8(),
            memory_id = %format_args!("{:032x}", u128::from(memory_id)),
            "extractor tier skipped (disabled)",
        ),
        other => tracing::debug!(
            target: "brain_debug::extractor",
            tier = tier_kind.as_u8(),
            memory_id = %format_args!("{:032x}", u128::from(memory_id)),
            status = other.as_u8(),
            "extractor tier produced nothing (non-success)",
        ),
    }
    if matches!(result.status, ExtractionStatus::Success) {
        slot.items.extend(result.items);
    } else if slot.failure_reason.is_none()
        && !matches!(result.status, ExtractionStatus::SkippedDisabled)
    {
        slot.failure_reason = Some(format!("{:?}: {}", result.status, result.status_reason));
    }
    // Capture the LLM tier's transient/permanent verdict so the worker can
    // keep transient failures reprocessable (backoff retry) and terminate
    // permanent ones. Only the LLM tier sets a meaningful class; other
    // tiers leave it Unclassified.
    if matches!(tier_kind, ExtractorKind::Llm) && matches!(result.status, ExtractionStatus::Failure)
    {
        slot.llm_failure_class = result.failure_class;
    }
}

/// LLM-tier dispatch with per-memory, namespace-scoped extractor
/// selection and ENCODE-trigger honoring.
///
/// A namespace's own enabled LLM extractor REPLACES the seeded system
/// `brain` LLM extractor for that namespace's memories — this kills the
/// double-LLM cost (system + user both running over every memory) and
/// keeps one tenant's extractor from running over another's rows. For a
/// memory owned by namespace `N`:
///   - if any enabled LLM extractor is declared under `N`, only those run;
///   - otherwise the system (`brain`) LLM extractor(s) run as the default.
///
/// A memory whose namespace couldn't be resolved is passed as `brain` by
/// the caller, so it falls through to the system default — never a silent
/// drop. Selection is strictly LLM-only: the cheap, always-on pattern and
/// classifier tiers still run over every memory unchanged.
///
/// Each selected (extractor, memory) pair is then gated by the extractor's
/// ENCODE trigger: an `on encode where <cond>` that doesn't match the
/// memory records a `SkippedFilter`; `on demand` / `periodic` /
/// `on schema_change` never run on this path.
async fn run_llm_tier_into(
    llm_exts: &[Arc<dyn Extractor>],
    ctx: &ExtractionContext<'_>,
    mems: &[CoreMemory],
    mem_namespaces: &[String],
    outcomes: &mut [PipelineOutcome],
) {
    use brain_core::ExtractorKind;
    if llm_exts.is_empty() {
        return;
    }
    // Namespaces that declare at least one enabled LLM extractor of their
    // own. A memory whose namespace is in this set runs ONLY its own
    // extractors; otherwise the system default covers it.
    let owning: std::collections::HashSet<&str> = llm_exts.iter().map(|e| e.namespace()).collect();

    for ext in llm_exts {
        let ext_ns = ext.namespace();
        let ext_id = ext.id().raw();
        // Build this extractor's sub-batch: the memories it is effective
        // for (namespace rule) AND whose ENCODE trigger fires. Running a
        // per-extractor sub-batch preserves the concurrent-fan-out of
        // `LlmExtractor::run_batch` while confining each call set to the
        // right namespace.
        let mut sub_idx: Vec<usize> = Vec::new();
        let mut sub_mems: Vec<CoreMemory> = Vec::new();
        for (i, m) in mems.iter().enumerate() {
            if outcomes[i].classification != ClassifierDisposition::Complete {
                continue;
            }
            let mem_ns = mem_namespaces
                .get(i)
                .map(String::as_str)
                .unwrap_or(SYSTEM_NAMESPACE);
            if !llm_extractor_effective_for(ext_ns, mem_ns, &owning) {
                continue;
            }
            match ext.encode_trigger_decision(m) {
                TriggerDecision::Run => {
                    sub_idx.push(i);
                    sub_mems.push(m.clone());
                }
                TriggerDecision::SkipFilter => {
                    // The `where` clause didn't match this memory. Record a
                    // filter-skip for the pair unless another effective
                    // extractor already ran for this memory (don't clobber
                    // a RAN with a SKIPPED).
                    if outcomes[i].llm == tier_status::ABSENT {
                        outcomes[i].llm = tier_status::SKIPPED;
                        outcomes[i].llm_audit = Some(TierAudit {
                            extractor_id: ext_id,
                            status: extraction_status::SKIPPED_FILTER,
                            reason: "encode trigger where-clause did not match".to_string(),
                        });
                    }
                    tracing::debug!(
                        target: "brain_debug::extractor",
                        tier = ?ExtractorKind::Llm,
                        memory_id = ?m.id,
                        extractor = %ext.name(),
                        "llm extractor skipped by trigger where-clause",
                    );
                }
                TriggerDecision::NotOnEncode => {
                    // Non-encode trigger (`on demand` / `periodic` /
                    // `on schema_change`) — inert on the encode path. Leave
                    // the slot untouched.
                }
            }
        }
        if sub_mems.is_empty() {
            continue;
        }
        let results = ext.run_tracked_batch(ctx, &sub_mems).await;
        debug_assert_eq!(results.len(), sub_mems.len());
        for (k, (result, candidates, overflow)) in results.into_iter().enumerate() {
            let i = sub_idx[k];
            fold_provider_result(
                &mut outcomes[i],
                result,
                candidates,
                overflow,
                mems[i].id,
                ext_id,
            );
        }
    }
}

/// Whether an LLM extractor declared under `ext_ns` is effective for a
/// memory owned by `mem_ns`, given the set of namespaces that declare
/// their own LLM extractor. See [`run_llm_tier_into`] for the policy: a
/// namespace with its own extractor runs only those; every other
/// namespace falls back to the system (`brain`) default.
fn llm_extractor_effective_for(
    ext_ns: &str,
    mem_ns: &str,
    owning: &std::collections::HashSet<&str>,
) -> bool {
    if owning.contains(mem_ns) {
        ext_ns == mem_ns
    } else {
        ext_ns == SYSTEM_NAMESPACE
    }
}

/// Normalize an entity surface form for in-cycle de-duplication. Delegates to
/// the canonical [`brain_metadata::normalize_name`] so the dedup key matches
/// the key the resolver's canonical index uses (Unicode NFC + casefold +
/// whitespace-collapse + determiner-strip). Using the same normalizer keeps
/// two mentions that would resolve to one entity from each minting a separate
/// one — and folds composed/decomposed Unicode ("São Paulo") together.
fn normalize_surface(text: &str) -> String {
    brain_metadata::normalize_name(text)
}

fn entity_mention_is_acceptable(text: &str) -> bool {
    let text = text.trim();
    !text.is_empty() && !has_json_structural_fragment(text) && !is_internal_selector_surface(text)
}

fn classifier_mention_is_cited(mention: &EntityMention, source_text: &str) -> bool {
    mention.text.len() <= brain_metadata::MAX_DERIVED_TEXT_BYTES
        && (0.0..=1.0).contains(&mention.confidence)
        && entity_mention_is_acceptable(&mention.text)
        && source_text.get(mention.start..mention.end) == Some(mention.text.as_str())
}

/// True when an entity surface carries JSON / serialization structure a
/// real-world name never has: any curly brace, a `","` / `":"` key-value
/// seam, unbalanced square brackets or parentheses, or an odd number of
/// double quotes. Catches fragments like `Mirror},{` or `Acme"` that leak
/// from a malformed model emission, while leaving names with balanced
/// punctuation (`AT&T`, `Ben & Jerry's`, `Q3 (draft)`, `"Linear"`) intact.
fn has_json_structural_fragment(t: &str) -> bool {
    if t.contains('{') || t.contains('}') {
        return true;
    }
    if t.contains("\",\"") || t.contains("\":") {
        return true;
    }
    let count = |c: char| t.chars().filter(|&x| x == c).count();
    if count('[') != count(']') || count('(') != count(')') {
        return true;
    }
    count('"') % 2 == 1
}

/// Internal space selectors are reserved identifiers.
fn is_internal_selector_surface(t: &str) -> bool {
    t.strip_prefix("space:")
        .is_some_and(|hex| hex.len() == 32 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn is_classifier_source(
    wtxn: &redb::WriteTransaction,
    extractor_id: u32,
    cache: &mut HashMap<u32, bool>,
) -> bool {
    *cache.entry(extractor_id).or_insert_with(|| {
        wtxn.open_table(brain_metadata::tables::extractor::EXTRACTORS_TABLE)
            .ok()
            .and_then(|table| {
                table
                    .get(&extractor_id)
                    .ok()
                    .flatten()
                    .map(|row| row.value().kind)
            })
            == Some(brain_core::ExtractorKind::Classifier.as_u8())
    })
}

/// Snapshot every memory's currently-accumulated items into
/// `prior_items` so the next tier's `ExtractionContext` can borrow
/// them. Replaces the prior snapshot rather than appending — each tier
/// sees the cumulative output of all prior tiers in source-order
/// stable form.
fn accumulate_into_prior(
    outcomes: &[PipelineOutcome],
    mems: &[CoreMemory],
    prior_items: &mut HashMap<MemoryId, Vec<ExtractedItem>>,
) {
    debug_assert_eq!(outcomes.len(), mems.len());
    for (i, mem) in mems.iter().enumerate() {
        prior_items.insert(mem.id, outcomes[i].items.clone());
    }
}

fn tier_outcome_for(result: &ExtractionResult) -> u8 {
    match result.status {
        ExtractionStatus::Success => tier_status::RAN,
        ExtractionStatus::Failure => tier_status::FAILED,
        ExtractionStatus::SkippedFilter
        | ExtractionStatus::SkippedDuplicate
        | ExtractionStatus::SkippedDisabled => tier_status::SKIPPED,
    }
}

/// Fold a later extractor's tier outcome into the tier's running status byte
/// when two extractors share one tier. A real outcome (`RAN` / `FAILED`) must
/// never be clobbered by a `SKIP` (or the initial `ABSENT`); among two real
/// outcomes the later one wins, preserving the pre-existing RAN-vs-FAILED
/// behavior the LLM retry path depends on.
fn combine_tier_status(current: u8, incoming: u8) -> u8 {
    let current_is_real = matches!(current, tier_status::RAN | tier_status::FAILED);
    let incoming_is_real = matches!(incoming, tier_status::RAN | tier_status::FAILED);
    if current_is_real && !incoming_is_real {
        current
    } else {
        incoming
    }
}

/// Summary of a successful `apply_outcome` commit: how many entities,
/// statements and relations landed.
struct ApplyOutcome {
    counts: ExtractorItemCounts,
    status_byte: u8,
    /// True when this run was a retryable LLM-tier failure under the
    /// attempt budget — the cycle keeps the queue row so the memory is
    /// re-extracted next cycle instead of being abandoned.
    retry_pending: bool,
    /// The failure text `decide_status` paired with `status_byte`. Empty
    /// on a clean success or a skip.
    reason: String,
}

/// What one run of the transactional apply body produces. Returned to the
/// `apply_outcome` orchestrator so the post-commit fan-out (causal-edge
/// enqueue, statement-text indexing) runs against the values from the
/// pass that actually committed — never a rolled-back plan pass.
struct ApplyBody {
    counts: ExtractorItemCounts,
    status_byte: u8,
    retry_pending: bool,
    /// The failure text written onto this pass's audit row.
    reason: String,
    causal_enqueues: Vec<brain_core::StatementId>,
    created_statement_ids: Vec<brain_core::StatementId>,
    lexical_owner: Option<brain_index::LexicalGenerationIdentity>,
    /// Statements an extracted retraction tombstoned in this pass. Drained by
    /// the orchestrator after commit to retire their question points —
    /// post-commit only, because a rolled-back txn must leave a live statement
    /// probeable.
    retracted_statement_ids: Vec<brain_core::StatementId>,
    /// Entity vectors this pass minted, published into the in-RAM entity
    /// HNSW only after the pass commits. The HNSW has no removal, so a
    /// discarded pass MUST drop these rather than insert them — dropping
    /// this `ApplyBody` is exactly that.
    staged_entity_vectors: StagedEntityVectors,
}

/// Whether a retraction from a memory of `retracting` provenance retires a
/// stored claim whose (subject, predicate, object) it matches.
///
/// A retraction denies that the claim's object holds, so it retires only an
/// affirmed claim of what holds: a denial is already what the retraction
/// says, and a commitment or a modal claim is not decided by a denial of the
/// act. A higher tier wins outright, so a retraction never retires a claim of
/// higher provenance than its own memory. Confidence takes no part: the
/// extractor's declared `confidence_threshold` already admitted the
/// retraction, and the stored claim's provenance decides the rest.
fn retraction_retires_claim(
    polarity: brain_core::Polarity,
    modality: brain_core::ClaimModality,
    tier: brain_core::TrustTier,
    retracting: brain_core::TrustTier,
) -> bool {
    polarity == brain_core::Polarity::Affirmed
        && modality == brain_core::ClaimModality::Actual
        && tier <= retracting
}

/// Whether a retraction retires a stored relation it matches: an affirmed
/// relation stating what holds, actually or habitually. A relation carries
/// no tier, so polarity and modality decide.
fn retraction_retires_relation(
    polarity: brain_core::nodes::assertion::Polarity,
    modality: brain_core::nodes::assertion::Modality,
) -> bool {
    use brain_core::nodes::assertion::{Modality, Polarity};
    polarity == Polarity::Affirmed && matches!(modality, Modality::Actual | Modality::Habitual)
}

/// Nanoseconds per day. Resolved temporal dates land at midnight UTC while a
/// memory's anchor carries a wall-clock time-of-day, so the anchor-vs-event
/// comparison is done at whole-day granularity (`nanos / NANOS_PER_DAY`).
const NANOS_PER_DAY: u64 = 86_400_000_000_000;

/// BLAKE3 of the memory's source text, read from `TEXTS_TABLE` inside the
/// open extraction `wtxn`. Feeds `ExtractionAudit::input_hash` so an
/// operator can tell whether a re-extraction ran over edited text. Returns
/// the all-zero hash when the text row is missing (shouldn't happen for a
/// queued memory) rather than failing the audit.
fn memory_text_hash(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn brain_metadata::SubjectDataKeys>,
    memory_id: MemoryId,
) -> [u8; 32] {
    // Hashing the ciphertext would make the audit field useless: a re-seal of
    // unchanged text (a reassignment re-keys the row, §3c) would read as
    // edited text. So the plaintext is opened and hashed, and a text that
    // will not open hashes to all-zero — the same answer a missing row gives,
    // which is honest here because this field answers "did the input change",
    // not "is the input readable". The extraction itself has already refused
    // on the same payload via `load_memory_text`, so an unopenable text never
    // reaches an audit row at all.
    brain_metadata::tables::memory_payload::open_text_in_write(wtxn, keys, memory_id)
        .ok()
        .flatten()
        .map_or([0u8; 32], |b| *blake3::hash(&b).as_bytes())
}

/// Emit one historical [`ExtractionAudit`] row per extractor tier that ran
/// (or was skipped) for `memory_id`, into `EXTRACTOR_AUDIT_TABLE` + its
/// three secondary indexes, inside the caller's extraction `wtxn` so the
/// audit rows and the extracted graph commit atomically. A tier that was
/// absent (no extractor present) yields no row — we never audit a call that
/// didn't happen.
///
/// Best-effort observability: a write error is logged and skipped, never
/// propagated, so a redb hiccup in the audit log can't fail the durable
/// extraction it describes (matching how the post-commit fan-outs treat
/// their own failures).
///
/// `namespace` is the memory's owning tenant, resolved once for the whole
/// derivation against the shard registry. Every audit row and every
/// `llm_spend` entry for one memory carries that one name, so the audit log
/// and the cost ledger cannot attribute one memory's spend to two tenants.
fn emit_per_call_extraction_audit(
    wtxn: &redb::WriteTransaction,
    memory_id: MemoryId,
    namespace: &str,
    outcome: &PipelineOutcome,
    now: u64,
    input_hash: [u8; 32],
) {
    // Only the LLM tier carries provider cost; pattern + classifier are free.
    let tiers = [
        (&outcome.pattern_audit, 0u64),
        (&outcome.classifier_audit, 0u64),
        (&outcome.llm_audit, outcome.llm_cost_micro_usd),
    ];
    for (tier_audit, cost_micro_usd) in tiers {
        let Some(t) = tier_audit else { continue };
        // `schema_version` is 1: the pipeline runs every tier at
        // `ExtractionContext { schema_version: 1, .. }`. `outputs` is left
        // empty — per-tier attribution of committed entity/statement/relation
        // ids is not tracked at this site (the surface-dedup collapses across
        // tiers); the aggregate counts live on the per-memory
        // `extractor_pipeline_audit` state row.
        let mut row = if t.status == extraction_status::SUCCESS {
            ExtractionAudit::success(
                AuditId::new(),
                memory_id,
                t.extractor_id,
                1,
                now,
                now,
                Vec::new(),
                input_hash,
            )
        } else {
            ExtractionAudit::non_success(
                AuditId::new(),
                memory_id,
                t.extractor_id,
                1,
                now,
                now,
                t.status,
                t.reason.clone(),
                input_hash,
            )
        }
        .with_namespace(namespace.to_string());
        row.cost_micro_usd = cost_micro_usd;
        if let Err(e) = audit_write(wtxn, &row) {
            warn!(
                target: "brain_workers::extractor",
                memory_id = ?memory_id,
                extractor_id = t.extractor_id,
                error = %e,
                "per-call extraction audit write failed (best-effort; extraction unaffected)",
            );
        }
    }
}

/// Commit one memory's extraction into its tenant's store.
///
/// `namespace` is the memory's owning tenant as the shard registry names it,
/// resolved once for the whole derivation. It scopes the declared vocabulary
/// the extraction resolves onto, names the tenant the disambiguation call is
/// billed to, and is the namespace on every audit row and `llm_spend` entry
/// this pass writes — one name for all three, so the vocabulary, the audit log
/// and the cost ledger cannot name different tenants for one memory.
async fn apply_outcome_in_store(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
    store: &MetadataStore,
    memory: &CoreMemory,
    namespace: &str,
    outcome: &PipelineOutcome,
    #[cfg(test)] fixture_scope: Option<brain_metadata::RowScope>,
) -> Result<ApplyOutcome, ApplyError> {
    let memory_id = memory.id;
    // One clock for every pass, so a plan pass and its apply pass write
    // byte-identical timestamps.
    let now = now_unix_nanos();
    let tenant_embed_deps = if let Some(deps) = worker.embed_deps.as_ref() {
        let embedder = brain_ops::handlers::embed_credential::embedder_for(
            &ctx.ops,
            namespace,
            memory.space.into(),
            brain_ops::handlers::embed_credential::EmbedUse::Read,
        )
        .await
        .map_err(|_| ApplyError::Deferred)?;
        Some(EmbeddingDeps {
            hnsw: deps.hnsw.clone(),
            embedder,
            embed_threshold: deps.embed_threshold,
        })
    } else {
        None
    };
    let apply = MemoryApply {
        worker,
        store,
        memory_id,
        namespace,
        source_text: memory.text.as_deref().unwrap_or_default(),
        outcome,
        tenant_embed_deps: tenant_embed_deps.as_ref(),
        now,
        #[cfg(test)]
        fixture_scope,
    };
    let db_guard = store;

    // Two-phase entity disambiguation keeps the LLM OFF the shard reactor.
    // When a disambiguator is wired we first run the apply body in
    // `Collect` mode against a plan txn — discovering which ambiguous-band
    // candidates need an LLM verdict — then, if any turned up, roll that
    // txn back, `.await` the verdicts off the reactor, and re-run the body
    // in `Replay` mode against the committing txn. The common case (no
    // ambiguity) commits the plan txn directly: one pass, no LLM, no
    // reactor stall — exactly the pre-disambiguator behaviour.
    //
    // EITHER pass can be the one that commits, so neither may touch
    // non-transactional state while it runs. Both therefore return their
    // entity-HNSW inserts staged in the `ApplyBody`; only the body of the
    // pass that actually committed reaches the flush below, and the
    // discarded plan body is dropped with its staging intact-but-unused.
    let body = if let Some(dis) = worker.entity_disambiguator.as_deref() {
        let mut pending: Vec<PendingVerdict> = Vec::new();
        let plan_txn = db_guard
            .statement_write_txn()
            .map_err(|e| ApplyError::storage("write_txn", &e))?;
        let (plan_txn, plan_body) =
            run_apply_body(apply, plan_txn, &mut Disambiguation::Collect(&mut pending))?;
        if pending.is_empty() {
            // No ambiguous candidate surfaced: the plan pass IS the
            // correct result (Collect == no-disambiguator when it collects
            // nothing), so commit it directly instead of re-running.
            plan_txn
                .commit()
                .map_err(|e| ApplyError::storage("commit", &e))?;
            plan_body
        } else {
            drop(plan_txn); // roll back the plan pass; re-run with verdicts
            let mut verdicts = PrecomputedVerdicts::new();
            let mut disambiguation_micro: u64 = 0;
            for p in pending {
                let Some(outcome) = ctx
                    .until_shutdown(dis.confirm(namespace, &p.view, &p.raw_surface))
                    .await
                else {
                    return Err(ApplyError::Deferred);
                };
                disambiguation_micro = disambiguation_micro.saturating_add(outcome.cost_micro_usd);
                verdicts.insert(p.norm_surface, p.candidate, outcome.verdict);
            }
            if disambiguation_micro > 0 {
                worker.metrics.add_llm_micro_usd(disambiguation_micro);
                // The plan txn is dropped and the replay txn is not opened until
                // after this loop, leaving the only safe window for a short
                // ledger txn without holding redb's single writer across awaits.
                if let Err(e) = (|| -> Result<(), String> {
                    let wtxn = db_guard
                        .write_txn()
                        .map_err(|e| format!("write_txn: {e:?}"))?;
                    llm_spend_add(
                        &wtxn,
                        namespace,
                        llm_spend_stage::ENTITY_DISAMBIGUATION,
                        disambiguation_micro,
                    )
                    .map_err(|e| format!("llm_spend_add: {e}"))?;
                    wtxn.commit().map_err(|e| format!("commit: {e:?}"))
                })() {
                    tracing::warn!(
                        target: "brain_workers::extractor",
                        memory_id = ?memory_id,
                        error = %e,
                        "failed to persist entity disambiguation spend \
                         (best-effort; extraction unaffected)",
                    );
                }
            }
            let wtxn = db_guard
                .statement_write_txn()
                .map_err(|e| ApplyError::storage("write_txn", &e))?;
            let (wtxn, body) = run_apply_body(apply, wtxn, &mut Disambiguation::Replay(&verdicts))?;
            wtxn.commit()
                .map_err(|e| ApplyError::storage("commit", &e))?;
            body
        }
    } else {
        let wtxn = db_guard
            .statement_write_txn()
            .map_err(|e| ApplyError::storage("write_txn", &e))?;
        let (wtxn, body) = run_apply_body(apply, wtxn, &mut Disambiguation::Off)?;
        wtxn.commit()
            .map_err(|e| ApplyError::storage("commit", &e))?;
        body
    };

    let ApplyBody {
        counts,
        status_byte,
        retry_pending,
        reason,
        causal_enqueues,
        created_statement_ids,
        lexical_owner,
        retracted_statement_ids,
        staged_entity_vectors,
    } = body;

    // Publish the committed pass's entity vectors into the in-RAM entity
    // HNSW. Post-commit for the same reason the fan-outs below are: the
    // HNSW cannot un-insert, so a vector must never precede the durable
    // row it describes. This is what keeps tier-3b alive — without it the
    // index stays empty for the whole session and every paraphrase the
    // trigram tiers miss mints a duplicate entity.
    if let Some(deps) = worker.embed_deps.as_ref() {
        let inserted = staged_entity_vectors.flush_into_hnsw(deps);
        if inserted > 0 {
            trace!(
                target: "brain_workers::extractor",
                memory_id = ?memory_id,
                inserted,
                "published new entity vectors into the entity HNSW",
            );
        }
    }

    // Fan out to the CausalEdgeWorker only after the commit succeeds —
    // a rolled-back txn never produces phantom enqueues. The channel is
    // bounded; on `Full` we bump the drop counter and move on (the
    // statement is durable; only its derived edges are deferred).
    if let Some(feed) = worker.causal_edge.as_ref() {
        for sid in causal_enqueues {
            if let Err(err) = feed.sender.try_send(sid) {
                match err {
                    flume::TrySendError::Full(_) => {
                        feed.metrics.inc_drop();
                        warn!(
                            target: "brain_workers::extractor",
                            statement_id = ?sid,
                            "causal_edge channel full; dropping enqueue (statement still durable)",
                        );
                    }
                    flume::TrySendError::Disconnected(_) => {
                        // Worker shut down. Quiet — fires every drain
                        // during graceful shutdown.
                        trace!(
                            target: "brain_workers::extractor",
                            statement_id = ?sid,
                            "causal_edge receiver dropped",
                        );
                    }
                }
            }
        }
    }

    if let Some(identity) = lexical_owner {
        let changes = created_statement_ids
            .iter()
            .chain(&retracted_statement_ids)
            .map(
                |&id| brain_ops::index::text_indexer::LexicalChange::StatementWritten {
                    namespace: memory_id.namespace(),
                    id,
                },
            );
        ctx.ops
            .lexical
            .publish_generation(identity, changes, Some(store.as_ref()))
            .await;
    }

    // Statements this pass retired stop being recall probe targets: the prior
    // current statement each auto-superseding write replaced, and every
    // statement an extracted retraction tombstoned. The replaced statement is
    // named by the committed replacement's `supersedes` field, which is why the
    // read-back runs after the commit. A shard with no question-bridge pool has
    // no probe slots to reclaim and reads nothing back.
    if let Some(bridge) = worker.question_bridge.as_ref() {
        let mut retired = retracted_statement_ids;
        retired.extend(crate::workers::question_bridge::replaced_statement_ids(
            store,
            &created_statement_ids,
        ));
        let retired_count =
            crate::workers::question_bridge::retire_question_points(bridge, &retired);
        if retired_count > 0 {
            trace!(
                target: "brain_workers::extractor",
                memory_id = ?memory_id,
                retired_count,
                "retired question points for statements this extraction replaced or retracted",
            );
        }
    }

    // Merge the freshly-committed typed graph into this memory's durable
    // write-artifact bundle (MEMORY_INSPECT), reading it back through the same
    // enrichment resolver RECALL uses. Post-commit only, so the read sees the
    // rows we just wrote. Best-effort: a failure is logged, never fatal —
    // the durable graph itself already committed.
    //
    // Gated on non-empty extraction so a memory that produced no graph costs
    // no extra transaction; the sync bundle already holds vector + record.
    //
    // The zero-count case is NOT unconditionally skippable, though. On a
    // RE-extraction the bundle already holds the previous run's edges, and
    // "extraction produced nothing" is precisely when those edges are stale
    // and must go: `merge_graph_from_committed` replaces the extractor-owned
    // edges with the committed set, so merging on an empty result is what
    // clears them. Skipping it left a memory serving a stale graph that
    // re-running extraction could never repair — the operator's only
    // remaining move was to delete and re-encode the memory.
    //
    // So: merge when there is something to write, or when there is something
    // stale to clear. The extra read only happens on the zero-count path.
    let extracted_something = counts.entities + counts.statements + counts.relations > 0;
    let has_stale_graph = !extracted_something
        && brain_ops::memory_artifact::artifact_holds_extractor_graph(store, memory_id);
    if extracted_something || has_stale_graph {
        let metadata = store;
        match brain_ops::memory_artifact::merge_graph_from_committed(metadata, memory_id) {
            Ok(0) => {}
            Ok(unresolved) => {
                // Edges whose entity endpoint didn't resolve to a node are
                // skipped, never persisted against the nil id.
                for _ in 0..unresolved {
                    worker
                        .metrics
                        .inc_apply_dropped("artifact_edge_endpoint_unresolved");
                }
                // debug, not warn: a relation another memory wrote to one of
                // this memory's entities routinely has its far endpoint
                // outside this memory's node set.
                debug!(
                    target: "brain_workers::extractor",
                    memory_id = ?memory_id,
                    unresolved,
                    "artifact graph: skipped edges with an unresolved entity endpoint",
                );
            }
            Err(e) => {
                warn!(
                    target: "brain_workers::extractor",
                    memory_id = ?memory_id,
                    error = %e,
                    "artifact graph merge failed (durable graph is committed; bundle graph deferred)",
                );
            }
        }
    }

    Ok(ApplyOutcome {
        counts,
        status_byte,
        retry_pending,
        reason,
    })
}

/// Run the transactional apply body once against `wtxn` and hand the txn
/// back to the caller UNCOMMITTED (so `apply_outcome` can commit it or
/// roll it back). Fully synchronous: the only async work — entity
/// disambiguation — is lifted into the orchestrator via the
/// [`Disambiguation`] mode, so this body never `.await`s and never blocks
/// the shard reactor while the write txn is open.
/// Why an extraction records no entity name.
///
/// A mention is payload under the writing subject's data key (§6b) and a
/// relation row belongs to that subject too (§3c). Attributing either to the
/// wrong subject puts it beyond the erasure that should destroy it and inside
/// one that should not, so the extractor names the subject whose memory
/// supplied the surface form or it writes nothing at all.
const NO_MENTION_SUBJECT: &str =
    "the source memory names no subject, so no entity name can be recorded under one";

/// The subject whose memory this extraction is reading.
///
/// A column on the memory row, read here and never re-derived: the extractor
/// runs after the request that wrote the memory has gone, so the credential
/// that supplied it is no longer reachable. A memory whose write named no
/// end user — a first-party credential bound to none, or an `act_as`
/// selector carrying no subject — answers `None`, which refuses the
/// typed-graph half rather than filing every end user's names under the
/// delegating credential.
fn memory_mention_subject(
    wtxn: &redb::WriteTransaction,
    memory_id: MemoryId,
) -> Option<brain_metadata::tables::entity_mention::SubjectId> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let t = wtxn.open_table(MEMORIES_TABLE).ok()?;
    let row = t.get(&memory_id.to_be_bytes()).ok()??;
    row.value().subject()
}

/// One memory's apply: the memory, the pipeline outcome being applied to it,
/// the store it lives in and the instant the apply is stamped with.
///
/// A disambiguated apply runs the body twice — a plan pass that is rolled
/// back, then the pass that commits — and both are made from one value, so
/// they read the same memory and outcome and stamp the same instant.
#[derive(Clone, Copy)]
struct MemoryApply<'a> {
    worker: &'a ExtractorWorker,
    store: &'a MetadataStore,
    memory_id: MemoryId,
    /// The memory's owning tenant, as the shard registry names it. Scopes the
    /// declared vocabulary the extraction resolves onto and names the tenant
    /// every audit row and cost-ledger entry of this pass is billed to.
    namespace: &'a str,
    source_text: &'a str,
    outcome: &'a PipelineOutcome,
    tenant_embed_deps: Option<&'a EmbeddingDeps>,
    now: u64,
    #[cfg(test)]
    fixture_scope: Option<brain_metadata::RowScope>,
}

fn run_apply_body(
    apply: MemoryApply<'_>,
    wtxn: StatementWriteTransaction,
    disambiguation: &mut Disambiguation<'_>,
) -> Result<(StatementWriteTransaction, ApplyBody), ApplyError> {
    #[cfg(test)]
    if let Some(scope) = apply.fixture_scope {
        let read = apply.store.read_txn().unwrap();
        let prior = brain_metadata::VersionRead::open(&read, scope, None)
            .unwrap()
            .record();
        let lsn = brain_storage::wal::Lsn(prior.map_or(1, |prior| prior.wal_order().0 + 1));
        let body = wtxn.with_graph_versions(
            scope,
            |error| ApplyError::storage("enroll fixture graph writes", &error),
            |wtxn| apply_body(apply, wtxn, disambiguation),
        )?;
        let keys = apply.store.subject_keys(scope);
        wtxn.stage_statement_publication(
            scope,
            lsn,
            0,
            apply.now,
            keys.as_deref().map(|keys| keys as _),
        )
        .map_err(|error| ApplyError::storage("publish fixture graph writes", &error))?;
        return Ok((wtxn, body));
    }
    let body = apply_body(apply, &wtxn, disambiguation)?;
    Ok((wtxn, body))
}

fn apply_body(
    apply: MemoryApply<'_>,
    wtxn: &StatementWriteTransaction,
    disambiguation: &mut Disambiguation<'_>,
) -> Result<ApplyBody, ApplyError> {
    let MemoryApply {
        worker,
        store,
        memory_id,
        namespace,
        source_text,
        outcome,
        tenant_embed_deps,
        now,
        ..
    } = apply;
    let mut counts = ExtractorItemCounts::zero();
    let mut entity_map: HashMap<String, EntityId> = HashMap::new();
    // Drained by the orchestrator after commit to fan out onto the
    // CausalEdgeWorker channel — never before commit, so a rolled-back txn
    // never produces phantom enqueues.
    let mut causal_enqueues: Vec<brain_core::StatementId> = Vec::new();
    // Drained by the orchestrator after commit to feed the statement text
    // indexer. Extractor-created statements would otherwise never reach
    // their space's statement-text index. Post-commit only, same
    // rolled-back-txn reason.
    let mut created_statement_ids: Vec<brain_core::StatementId> = Vec::new();
    // Drained by the orchestrator after commit to retire question points.
    // Post-commit only, same rolled-back-txn reason.
    let mut retracted_statement_ids: Vec<brain_core::StatementId> = Vec::new();
    // Entity vectors minted by the resolver during this pass. The durable
    // half (the `entity_vectors` row) is written inside `wtxn`; the in-RAM
    // HNSW insert waits for the orchestrator's post-commit flush, because
    // an HNSW insert can't be undone if this pass is the one that gets
    // rolled back. Pass-local by construction: a discarded pass drops it.
    let mut staged = StagedEntityVectors::new();

    let db_guard = store;

    // Read this memory's prior audit row so a retryable failure advances both
    // durable retry counters. Single-writer-per-shard means no concurrent
    // writer can change it between this read and the audit write below. An
    // absent row supplies zero counters. Recomputed per pass, but a rolled-back
    // plan pass leaves the row unchanged, so both passes see the same values.
    let (prior_attempts, prior_item_attributable_failures) = match db_guard.read_txn() {
        Ok(rtxn) => brain_metadata::pipeline_audit_entry(&rtxn, memory_id)
            .ok()
            .flatten()
            .map(|entry| (entry.attempts, entry.item_attributable_failures))
            .unwrap_or((0, 0)),
        Err(_) => (0, 0),
    };

    // The source memory's `(namespace, space)` scope. Every typed-graph
    // row this extraction writes — entities, statements, relations — is
    // stamped with the SAME scope as the memory it was extracted from,
    // so an extracted fact can never escape its source tenant. A missing
    // memory row (shouldn't happen for a queued memory) falls back to the
    // system scope, which the apply path treats as the `brain` namespace.
    // Read the scope AND the per-utterance session together: every typed-
    // graph row this extraction writes (statements, relations) is stamped
    // with the SAME session as the memory it came from, so a session-scoped
    // read sees the memory's facts alongside the memory. (Entities carry
    // session only as first-mention provenance; see `entity_put`.)
    let (source_scope, source_session): (brain_metadata::RowScope, brain_core::SessionId) = {
        use brain_metadata::tables::memory::MEMORIES_TABLE;
        wtxn.open_table(MEMORIES_TABLE)
            .ok()
            .and_then(|t| {
                t.get(&memory_id.to_be_bytes()).ok().flatten().map(|g| {
                    let m = g.value();
                    (
                        brain_metadata::RowScope::from_bytes(m.namespace_id, m.space_id_bytes),
                        brain_core::SessionId::from(m.session_id),
                    )
                })
            })
            .unwrap_or_else(|| {
                (
                    brain_metadata::RowScope::from_bytes(
                        brain_core::NamespaceId::SYSTEM.raw(),
                        [0u8; 16],
                    ),
                    brain_core::SessionId::NONE,
                )
            })
    };

    // §3c: the mention and the relation rows this pass would write belong to
    // the subject whose memory asserted them, and both are payload under that
    // subject's data key. Without that subject there is nothing to write them
    // under, and the one thing that must not happen is writing them under a
    // stand-in — one identity on every subject's names takes them all out of
    // reach of any single erasure. So the typed-graph half of the apply is
    // skipped, counted and logged, and the pass reports SKIPPED.
    // A memory in the namespace's reserved KNOWLEDGE SPACE names no end
    // user by construction: what it says is true for the tenant. The names
    // and edges this pass writes there name none either, and seal under the
    // space-level payload key — so the typed-graph half runs, and a later
    // erasure of any one end user leaves it standing.
    let mention_subject = memory_mention_subject(wtxn, memory_id);
    if mention_subject.is_none() && !source_scope.is_knowledge_space() {
        worker.metrics.inc_apply_dropped("no_mention_subject");
        warn!(
            memory_id = ?memory_id,
            reason = NO_MENTION_SUBJECT,
            "extractor apply skipped: no subject to attribute entity names to",
        );
        return Ok(ApplyBody {
            counts,
            status_byte: pipeline_status::SKIPPED,
            retry_pending: false,
            reason: NO_MENTION_SUBJECT.to_string(),
            causal_enqueues: Vec::new(),
            created_statement_ids: Vec::new(),
            lexical_owner: None,
            retracted_statement_ids: Vec::new(),
            staged_entity_vectors: staged,
        });
    }
    let held_entity_keys = store
        .entity_keys(source_scope)
        .map_err(|e| ApplyError::storage_opaque("entity keys", e))?;
    let entity_keys = &*held_entity_keys;
    let mention = brain_extractors::resolver::MentionContext {
        keys: entity_keys,
        subject: mention_subject,
        session: source_session,
        memory_id,
    };

    // The memory's owning namespace NAME, and that namespace's active declared
    // vocabulary. Extracted predicates / relation types whose local name the
    // memory's OWN namespace declares resolve onto that declaration
    // (`mirror:blocked_by`) instead of an open-vocab `brain:` twin. Scoped to
    // exactly this memory's namespace, so namespace A's memory can never
    // resolve onto namespace B's vocabulary.
    //
    // The name is the one the derivation resolved against the shard registry
    // before this pass opened a transaction. It is never re-derived from the
    // tenant's own store: a tenant store carries only the seeded system row,
    // so a name read taken there answers `brain` for every tenant and would
    // land every extracted term on the open-vocab twin. A memory whose
    // namespace the registry does not name never reaches this pass at all.
    let mem_ns: &str = namespace;
    // Entity-type names the system schema and this namespace declare. An
    // extracted entity whose type is in neither was asked for by nobody — the
    // resolver coins and interns such a type rather than discarding the
    // candidate, so nothing else in this pass counts it.
    let declared_entity_types: std::collections::HashSet<String> =
        brain_metadata::declared_entity_type_names_wtxn(wtxn, mem_ns).unwrap_or_default();
    // The vocabulary is read in the MEMORY's own scope: a memory written into
    // a space that declares its own document resolves onto that document's
    // vocabulary, and one written at the namespace base resolves the
    // tenant's. Reading the base for both would make a space's declarations
    // invisible to its own extractions.
    let mem_scope = brain_metadata::DeclScope::space(mem_ns, source_scope.space_id_bytes);
    let declared_vocab: Option<brain_metadata::DeclaredVocabulary> =
        match brain_metadata::declared_vocabulary_wtxn(wtxn, mem_scope) {
            Ok(v) => v,
            Err(e) => {
                warn!(
                    memory_id = ?memory_id,
                    namespace = %mem_ns,
                    error = %e,
                    "declared vocabulary read failed; resolving open-vocab only",
                );
                None
            }
        };
    // A schema is an optional add-on, so the undeclared-entity count only
    // means something when one is declared. Recorded per apply because a
    // namespace can gain or lose a schema between writes.
    counts.had_active_schema = declared_vocab.is_some();
    let declared_vocab = declared_vocab.as_ref();

    // Compare date projections with the source day on the instant axis.
    let anchor_day = wtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .ok()
        .and_then(|table| {
            table
                .get(memory_id.to_be_bytes())
                .ok()
                .flatten()
                .map(|row| row.value())
        })
        .map(|row| row.open_source_context(Some(entity_keys), source_text))
        .transpose()
        .map_err(|error| ApplyError::storage_opaque("source context", error))?
        .flatten()
        .and_then(|source| source.created_at().map(|time| time.value()))
        .and_then(|time| match time {
            brain_core::time::TimePoint::Instant(nanos) => u64::try_from(nanos).ok(),
            brain_core::time::TimePoint::Civil(_) => None,
        })
        .map(|nanos| nanos / NANOS_PER_DAY);

    // Pass 1 — entity mentions, in source order. Resolving early gives
    // statements + relations a populated `entity_map` to look up
    // surface forms against.
    let embed_deps = tenant_embed_deps;
    let mut best_by_surface: HashMap<String, &EntityMention> = HashMap::new();
    let mut surface_order: Vec<String> = Vec::new();
    let mut classifier_sources = HashMap::new();
    let system_entity_types =
        brain_metadata::declared_entity_type_names_wtxn(wtxn, SYSTEM_NAMESPACE).unwrap_or_default();
    for item in &outcome.items {
        let ExtractedItem::EntityMention(em) = item else {
            continue;
        };
        let declared_type = split_qname(&em.entity_type_qname).is_ok_and(|(_, name)| {
            system_entity_types.contains(name)
                || declared_vocab.is_some_and(|v| v.entity_types.iter().any(|ty| ty.name == name))
        });
        if !declared_type
            || !is_classifier_source(wtxn, em.extractor_id, &mut classifier_sources)
            || !classifier_mention_is_cited(em, source_text)
        {
            worker
                .metrics
                .inc_apply_dropped("entity_evidence_unresolved");
            counts.dropped = counts.dropped.saturating_add(1);
            continue;
        }
        let key = normalize_surface(&em.text);
        match best_by_surface.get(key.as_str()) {
            None => {
                best_by_surface.insert(key.clone(), em);
                surface_order.push(key);
            }
            Some(existing) if em.confidence > existing.confidence => {
                best_by_surface.insert(key, em);
            }
            Some(_) => {}
        }
    }
    for key in &surface_order {
        let em = best_by_surface[key];
        let resolved = resolve_or_create_with_deps(
            wtxn,
            &mention,
            source_scope,
            &em.text,
            &em.entity_type_qname,
            em.confidence,
            now,
            embed_deps,
            &mut staged,
            disambiguation,
        )
        .map_err(ApplyError::from)?;
        let (entity_id, tier, confidence) =
            (resolved.entity_id, resolved.tier, resolved.confidence);
        // Log this mention→entity resolution as a derivation. Emitted here,
        // after per-surface dedup, so a surface that several tiers proposed is
        // resolved — and audited — exactly once. The entity_type_id is read
        // back from the resolved row inside the txn so the audit records the
        // referent's actual type (cross-type resolution can differ from the
        // mention's hinted type). Best-effort, append-only; see
        // `emit_resolution_audit`.
        let resolved_type_id = entity_get_inside_wtxn(wtxn, mention.keys, entity_id)
            .ok()
            .flatten()
            .map_or(0, |e| e.entity_type.raw());
        emit_resolution_audit(
            wtxn,
            &mention,
            source_scope,
            &em.text,
            resolved_type_id,
            entity_id,
            tier,
            confidence,
            now,
        );
        // Stage journal (S8 entity resolution). The resolver's own logs
        // never carry `memory_id`, so a resolve verdict couldn't be tied
        // back to the encode that triggered it. Log it here, where
        // `memory_id` is in scope: which entity a mention resolved to
        // via which tier (Created = a genuinely new entity row).
        tracing::debug!(
            target: "brain_debug::stage",
            stage = "S8_resolve",
            memory_id = memory_id.raw(),
            tier = ?tier,
            entity_id = ?entity_id,
            "write stage: entity mention resolved",
        );
        worker
            .metrics
            .inc_resolver_outcome(resolution_tier_to_metric(tier));
        entity_map.insert(em.text.clone(), entity_id);
        write_mention_edge(wtxn, memory_id, entity_id, em.confidence, now)?;
        counts.mention_edges = counts.mention_edges.saturating_add(1);
        worker
            .metrics
            .add_items_written(ExtractorItemKind::Mention, 1);
        counts.entities = counts.entities.saturating_add(1);
        if !entity_type_is_declared(wtxn, resolved_type_id, &declared_entity_types) {
            counts.entities_undeclared = counts.entities_undeclared.saturating_add(1);
        }
        if matches!(tier, ResolutionTier::Created) {
            worker
                .metrics
                .add_items_written(ExtractorItemKind::Entity, 1);
        }
    }
    let normalized_items = normalize_statement_items(&outcome.items, &worker.metrics);

    // Pre-scan (first pass of a two-pass apply): the temporal extractor files
    // each resolved memory date as a memory-subject mention. Such a date belongs
    // on the Event fact it modifies (its reified Time slot), NOT re-materialized
    // as a redundant statement — the message date already lives on the memory
    // record as `occurred_at`. This deterministic date->fact join is the PRIMARY,
    // certain mechanism for filling an Event's Time slot: when the memory has a
    // single genuine EVENT date, the create pass below stamps it on that memory's
    // Event fact(s) FOR SURE — no dependence on the LLM. (The `{ANCHOR_DATE}` LLM
    // prompt is only a complement: it helps the LLM classify actions as Event and
    // catch dates this deterministic extractor missed.) Collect the DISTINCT set
    // of resolved dates here, before any entity statement is created, EXCLUDING
    // the anchor day: a resolved date equal to the memory's message day is not an
    // event time — it is the anchor itself, already on the record, so it must
    // neither be joined nor counted toward ambiguity. Exactly one remaining
    // distinct date → we know which date every Event in this memory happened on →
    // join it. Zero remaining dates → nothing to join (expected: a dateless
    // memory, or a same-day event whose only date equalled the anchor; that Event
    // reads its time back from the memory's own `occurred_at`). Many remaining
    // distinct dates → the one genuinely ambiguous case: we can't deterministically
    // pair each date to a fact (memory-subject mentions carry no per-statement
    // span), so we skip and leave those Time slots to the LLM's own per-statement
    // `event_at`. Read-only: a bad/unparseable date is simply not collected and
    // never aborts extraction.
    let sole_memory_date: Option<u64> = {
        let mut distinct: Vec<u64> = Vec::new();
        for item in &normalized_items {
            if let ExtractedItem::StatementMention(sm) = item {
                if !sm.subject_is_memory {
                    continue;
                }
                // The resolved `event_at_unix_nanos` wins, else the raw
                // unix-nanos object text.
                if let Some(ts) = sm.event_at_unix_nanos.or_else(|| {
                    sm.object_text
                        .as_deref()
                        .and_then(|t| t.parse::<u64>().ok())
                }) {
                    // Anchor exclusion: a date landing on the memory's own
                    // message day is the anchor, not a distinct event time.
                    if let Some(day) = anchor_day {
                        if ts / NANOS_PER_DAY == day {
                            continue;
                        }
                    }
                    if !distinct.contains(&ts) {
                        distinct.push(ts);
                    }
                }
            }
        }
        if distinct.len() == 1 {
            Some(distinct[0])
        } else {
            None
        }
    };

    // Statements and relations bind entity endpoints to cited classifier mentions.
    for item in &normalized_items {
        match item {
            ExtractedItem::EntityMention(_)
            | ExtractedItem::RoleClaim(_)
            | ExtractedItem::AnsweredQuestion { .. }
            | ExtractedItem::HypotheticalQuestion { .. } => {}
            ExtractedItem::StatementMention(sm) if sm.subject_is_memory => {
                // Memory-subject temporal mention (the temporal extractor's
                // resolved date). We DO NOT materialize it as a statement. The
                // three times are distinct first-class keys, and a memory date
                // is already the MESSAGE time on the memory record
                // (`occurred_at`) — re-filing it as a `(memory) --occurred_at-->`
                // row was redundant AND ambiguous: it also re-emitted the same
                // date the anchor already carries, which made the date->fact join
                // see two distinct dates and skip, so no Event ever got its
                // `event_at`. These mentions were only ever consumed by the
                // pre-scan above (to find the memory's sole genuine EVENT date,
                // now with the anchor day excluded); no read, recall, recency, or
                // edge worker reads memory-subject `occurred_at` rows. So the
                // mention has already served its purpose — drop it here without
                // creating a row.
                let _ = sm;
                continue;
            }
            ExtractedItem::StatementMention(sm) => {
                let subject = sm
                    .subject_text
                    .as_deref()
                    .and_then(|text| entity_map.get(text).copied());
                if let Some(subject) = subject {
                    // Open-vocab: the predicate is always interned, never
                    // gated against a whitelist. A clean graph now rests on
                    // canonical entities + a closed KIND taxonomy + embedded
                    // predicates, not a closed predicate vocabulary — so a
                    // free predicate like `donated_bone_marrow_to` persists
                    // instead of being dropped to a review queue. A malformed
                    // qname / predicate name skips THIS triple only (counted),
                    // never aborts the whole memory.
                    let Ok((ns, name)) = split_qname(&sm.predicate_qname) else {
                        worker.metrics.inc_apply_dropped("predicate_invalid");
                        counts.dropped = counts.dropped.saturating_add(1);
                        warn!(
                            memory_id = ?memory_id,
                            predicate = %sm.predicate_qname,
                            "statement: malformed predicate qname; skipping triple",
                        );
                        continue;
                    };
                    // A declared RELATION type links two entities. Emitted with
                    // a literal value object ("defines_task: 20-step") it fits
                    // neither store — interning it would mint an open-vocab
                    // predicate named after the relation in the tenant's own
                    // namespace. Drop the malformed triple before anything is
                    // interned (a name declared as BOTH keeps the predicate).
                    if !sm.object_is_entity
                        && declared_vocab.is_some_and(|v| {
                            v.relation_type(name).is_some() && v.predicate(name).is_none()
                        })
                    {
                        worker.metrics.inc_apply_dropped("relation_value_object");
                        counts.dropped = counts.dropped.saturating_add(1);
                        debug!(
                            memory_id = ?memory_id,
                            predicate = %sm.predicate_qname,
                            "statement: declared relation type used with a value object; skipping triple",
                        );
                        continue;
                    }
                    // Namespace-aware: a predicate the memory's OWN namespace
                    // declares wins over the emitted `brain:` prefix and over
                    // embedding consolidation onto a `brain:` synonym.
                    let declared_pid = declared_predicate_in_namespace(
                        wtxn,
                        declared_vocab,
                        source_scope.space_id_bytes,
                        name,
                    )?;
                    // The relation type this local name resolves to, looked up
                    // before the predicate so we can tell whether a predicate is
                    // needed at all.
                    let declared_rt =
                        declared_relation_type_in_namespace(wtxn, declared_vocab, name)?;
                    // A name the namespace declares ONLY as a relation type,
                    // carrying an entity object, is headed for the relations
                    // table — the routing decision below turns it into a
                    // `StatementKind::Relation` and `continue`s before any
                    // statement is written.
                    //
                    // Interning a predicate for it anyway minted a permanent
                    // `ImplicitFromWrite` row that nothing ever referenced: the
                    // relation store held the fact, and the predicate registry
                    // grew a duplicate of a name the schema had already declared
                    // on the other axis.
                    //
                    // `object_is_entity` is the LLM's per-triple judgment and is
                    // only a PREDICTION of how the object will resolve — a
                    // surface that fails to resolve to an entity falls back to a
                    // text value, which does need a predicate. So this defers the
                    // mint rather than skipping it, and the fallback below mints
                    // on the way past.
                    let predicate_deferred =
                        declared_pid.is_none() && declared_rt.is_some() && sm.object_is_entity;
                    let resolved_predicate = if predicate_deferred {
                        None
                    } else {
                        Some(
                            match resolve_extracted_predicate(
                                wtxn,
                                embed_deps,
                                &worker.metrics,
                                declared_pid,
                                mem_ns,
                                ns,
                                name,
                                now,
                            ) {
                                Ok(resolved) => resolved,
                                Err(e) => {
                                    worker.metrics.inc_apply_dropped("predicate_invalid");
                                    counts.dropped = counts.dropped.saturating_add(1);
                                    warn!(
                                        memory_id = ?memory_id,
                                        predicate = %sm.predicate_qname,
                                        error = %e,
                                        "statement: predicate intern failed; skipping triple",
                                    );
                                    continue;
                                }
                            },
                        )
                    };

                    let Some(object) = resolve_statement_object(
                        wtxn,
                        sm,
                        resolved_predicate.map(|(pid, _)| pid),
                        &entity_map,
                        source_text,
                    )?
                    else {
                        worker.metrics.inc_apply_dropped("object_missing");
                        counts.dropped = counts.dropped.saturating_add(1);
                        warn!(
                            memory_id = ?memory_id,
                            predicate = %sm.predicate_qname,
                            "statement object missing; skipping triple",
                        );
                        continue;
                    };
                    // The deferred mint, settled now that the object is known.
                    //
                    // Predicted-relation and it IS an entity → no predicate is
                    // needed: the routing below writes a relation and `continue`s
                    // before `statement_create`. Predicted-relation but the
                    // surface did not resolve to an entity → this is an ordinary
                    // value statement after all, so mint the predicate here.
                    let routes_to_relation =
                        predicate_deferred && matches!(object, StatementObject::Entity(_));
                    let (pid, pred_ns) = match resolved_predicate {
                        Some(resolved) => resolved,
                        None if routes_to_relation => {
                            // Placeholder: every read of it below degrades to the
                            // same default an un-constrained predicate gives, and
                            // the relation branch `continue`s before any write
                            // that would persist it.
                            (brain_core::PredicateId::from(0), mem_ns)
                        }
                        None => match resolve_extracted_predicate(
                            wtxn,
                            embed_deps,
                            &worker.metrics,
                            declared_pid,
                            mem_ns,
                            ns,
                            name,
                            now,
                        ) {
                            Ok(resolved) => resolved,
                            Err(e) => {
                                worker.metrics.inc_apply_dropped("predicate_invalid");
                                counts.dropped = counts.dropped.saturating_add(1);
                                warn!(
                                    memory_id = ?memory_id,
                                    predicate = %sm.predicate_qname,
                                    error = %e,
                                    "statement: predicate intern failed; skipping triple",
                                );
                                continue;
                            }
                        },
                    };
                    let used_qname = (pred_ns.to_string(), name.to_string());

                    // A declared `Value<number>` / `Value<bool>` predicate stores
                    // a typed value, not the LLM's text rendering of it.
                    let object = if declared_pid.is_some() {
                        match coerce_declared_value(
                            object,
                            declared_vocab.and_then(|v| v.predicate(name)),
                        ) {
                            Some(o) => o,
                            None => {
                                worker
                                    .metrics
                                    .inc_apply_dropped("declared_value_type_mismatch");
                                counts.dropped = counts.dropped.saturating_add(1);
                                debug!(
                                    memory_id = %format_args!("{:032x}", u128::from(memory_id)),
                                    predicate = %sm.predicate_qname,
                                    "statement: object violates the predicate's declared \
                                     value type; skipping triple",
                                );
                                continue;
                            }
                        }
                    } else {
                        object
                    };

                    // RETRACTION: the source text says this fact no longer holds
                    // ("not at Google anymore"). Retire the matching current
                    // fact(s) instead of creating a new row — covering BOTH stores
                    // a fact can live in: the statements table (value/entity-object
                    // facts) and the relations table (entity↔entity links like a
                    // `works_at` edge). We read a committed snapshot: the prior
                    // facts were written in an earlier cycle, so a read txn sees
                    // them; tombstoning happens in the live `wtxn`. A subject/object
                    // freshly minted this cycle simply has no prior row → no-op.
                    if sm.retract {
                        let mut retired = 0u64;
                        // The retracting memory's provenance; an unreadable
                        // tier retires nothing.
                        let retracting = brain_metadata::tables::memory::derived_tier_over_evidence(
                            wtxn,
                            &[memory_id],
                        );
                        if let (Ok(retracting), Ok(snap)) = (retracting, db_guard.read_txn()) {
                            if let Ok(rows) = brain_metadata::statement_list(
                                &snap,
                                source_scope,
                                &brain_metadata::StatementListFilter {
                                    subject: Some(subject),
                                    predicate: Some(pid),
                                    kind: None,
                                    current_only: true,
                                    min_confidence: None,
                                    limit: 0,
                                },
                            ) {
                                for s in rows.into_iter().filter(|s| {
                                    retraction_matches(&s.object, &object)
                                        && retraction_retires_claim(
                                            s.polarity, s.modality, s.tier, retracting,
                                        )
                                }) {
                                    if brain_metadata::statement_tombstone(
                                        wtxn,
                                        s.id,
                                        brain_core::TombstoneReason::ExtractorRetraction,
                                        now,
                                    )
                                    .is_ok()
                                    {
                                        retired += 1;
                                        retracted_statement_ids.push(s.id);
                                    }
                                }
                            }
                            // Entity↔entity links (e.g. `works_at` as a typed edge)
                            // live in the relations table. Only relevant when the
                            // retracted object is an entity. `relation_type_intern_or_get`
                            // may mint the type if absent (harmless throwaway) — then
                            // there's simply nothing to retire.
                            if let StatementObject::Entity(to_id) = &object {
                                if let Ok((rt, _)) = resolve_extracted_relation_type(
                                    wtxn,
                                    declared_rt,
                                    mem_ns,
                                    ns,
                                    name,
                                    now,
                                ) {
                                    if let Ok(rels) = brain_metadata::relation_list_from(
                                        &snap,
                                        source_scope,
                                        subject,
                                        &brain_metadata::RelationListFilter {
                                            relation_type: Some(rt),
                                            current_only: true,
                                            limit: 0,
                                        },
                                    ) {
                                        for r in rels.into_iter().filter(|r| {
                                            r.to_entity == *to_id
                                                && retraction_retires_relation(
                                                    r.polarity, r.modality,
                                                )
                                        }) {
                                            if brain_metadata::relation_tombstone(wtxn, r.id, now)
                                                .is_ok()
                                            {
                                                retired += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        tracing::debug!(
                            target: "brain_ops::write_trace",
                            ?memory_id,
                            subject = ?subject,
                            predicate = %sm.predicate_qname,
                            retired,
                            "write: retraction tombstoned prior fact(s)"
                        );
                        continue;
                    }

                    // Self-loop guard: a triple whose object resolves to the
                    // same entity as its subject ("Tokyo is_capital_of Tokyo")
                    // is almost always an extraction error (object mis-resolved
                    // back to the subject). Skip + count rather than persist a
                    // corrupt reflexive edge. Domain-neutral — applies to any
                    // subject/predicate.
                    if matches!(object, StatementObject::Entity(obj) if obj == subject) {
                        worker.metrics.inc_apply_dropped("self_reference");
                        counts.dropped = counts.dropped.saturating_add(1);
                        warn!(
                            memory_id = ?memory_id,
                            predicate = %sm.predicate_qname,
                            "statement object resolved to its own subject; skipping self-loop",
                        );
                        continue;
                    }

                    // Kind: a seeded/declared predicate's kind_constraint still
                    // wins (e.g. `brain:prefers` is always Preference); else the
                    // LLM's per-statement kind, defaulting to Fact (the catch-all).
                    let declared_kind = predicate_declared_kind_in_write_txn(wtxn, pid)?;
                    let mut kind =
                        declared_kind.unwrap_or_else(|| statement_kind_from_byte(sm.kind));
                    // Reified time slot: when a tier resolved an event date for THIS
                    // entity statement, the fact must OWN its own time — but only an
                    // Event may carry `event_at_unix_nanos` (the data model rejects a
                    // non-Event with a time set). So promote an open-vocab statement
                    // that carries a resolved date to Event, which stamps the time on
                    // the entity fact itself instead of orphaning it to a separate
                    // memory-subject `occurred_at` row. A predicate with a DECLARED
                    // kind keeps its semantics (a `brain:prefers` fact never becomes an
                    // Event just because a date appeared); its resolved date is dropped
                    // rather than violating the declaration.
                    if declared_kind.is_none() && sm.event_at_unix_nanos.is_some() {
                        kind = StatementKind::Event;
                    }
                    // A local name the memory's namespace declares as a
                    // RELATION TYPE (and not as a predicate) is an entity↔entity
                    // link by schema: when the object resolved to an entity,
                    // route it to the typed edge whatever kind the LLM guessed.
                    if routes_to_relation
                        || (declared_pid.is_none()
                            && declared_rt.is_some()
                            && matches!(object, StatementObject::Entity(_)))
                    {
                        kind = StatementKind::Relation;
                    }
                    // Effective Time slot for this fact. An `event_at` the LLM
                    // already resolved for this exact statement wins (never
                    // overridden).
                    let mut effective_event_at = sm.event_at_unix_nanos;
                    // Deterministic date->fact join (PRIMARY Time-slot mechanism):
                    // when this fact IS an Event (so it temporally happened) and the
                    // memory has a resolved date, stamp it so the fact owns its Time
                    // slot instead of the date living only on an orphaned
                    // memory-subject `occurred_at` row. This is certain, not a
                    // fallback — a resolved date is joined FOR SURE. Guards decide
                    // WHICH fact, not whether to run: only Event-kind (a declared
                    // atemporal kind — Preference/Attribute/Directive — never
                    // reaches here because `kind != Event`), only when no
                    // per-statement `event_at` was set (don't override the LLM), and
                    // only when `sole_memory_date` is `Some` (exactly one distinct
                    // date; the multi-date ambiguous case was skipped in the
                    // pre-scan). No date → no stamp, which is the expected, correct
                    // outcome for a dateless memory.
                    if kind == StatementKind::Event && effective_event_at.is_none() {
                        if let Some(d) = sole_memory_date {
                            effective_event_at = Some(d);
                        }
                    }
                    // An action (participated_in, traveled_to, joined) IS an Event
                    // even when no distinct date was resolved: it temporally
                    // happened, and a dateless action must stay an Event so the read
                    // path can answer "when did S P?" from the evidence memory's
                    // `occurred_at` fallback. Downgrading a dateless Event to Fact
                    // would strip the Time slot and make every dateless action
                    // permanently unanswerable to a temporal cue — the exact
                    // coherence gap this write path exists to close. So we do NOT
                    // downgrade: the Event persists with `event_at_unix_nanos = None`
                    // and the reader supplies the memory-time fallback.

                    // Diagnostic: what the tier emitted (raw kind byte) vs the final
                    // stored kind + resolved time. Lets one re-ingest settle whether
                    // actions now land as Events (fix suffices) or still arrive as
                    // Fact from the tier (needs a prompt/classifier change).
                    tracing::debug!(
                        target: "brain_debug::extractor",
                        memory_id = ?memory_id,
                        predicate = %sm.predicate_qname,
                        mention_kind_byte = sm.kind,
                        final_kind = ?kind,
                        event_at = ?effective_event_at,
                        "apply: statement kind/time",
                    );

                    // Axis-faithful entity-object routing per the data model.
                    // `StatementObject::Entity` is a first-class statement object:
                    // `manages`, `is_a`, `met_with`, `traveled_to` are entity-object
                    // *statements*, read from the subject. Only a `kind=Relation`
                    // triple is a typed graph EDGE that belongs in the relations
                    // table (queryable from both endpoints, cardinality-enforced).
                    // A Fact / Event / Preference with an entity object stays a
                    // statement — it falls through to `statement_create` below,
                    // persisted with its `StatementObject::Entity`. The emitted
                    // kind, not the object's shape, decides the axis.
                    let entity_link = match object {
                        StatementObject::Entity(to_id) if kind == StatementKind::Relation => {
                            Some(to_id)
                        }
                        _ => None,
                    };
                    if let Some(to_id) = entity_link {
                        // Defense in depth: never persist a typed edge with a
                        // nil endpoint (a dangling edge no reader can render).
                        if subject.0.is_nil() || to_id.0.is_nil() {
                            worker.metrics.inc_apply_dropped("nil_endpoint");
                            counts.dropped = counts.dropped.saturating_add(1);
                            warn!(
                                memory_id = ?memory_id,
                                predicate = %sm.predicate_qname,
                                "entity link endpoint resolved to the nil entity id; skipping triple",
                            );
                            continue;
                        }
                        let rt = match resolve_extracted_relation_type(
                            wtxn,
                            declared_rt,
                            mem_ns,
                            ns,
                            name,
                            now,
                        ) {
                            Ok((rt, _)) => rt,
                            Err(e) => {
                                worker.metrics.inc_apply_dropped("create_rejected");
                                counts.dropped = counts.dropped.saturating_add(1);
                                warn!(
                                    memory_id = ?memory_id,
                                    predicate = %sm.predicate_qname,
                                    error = %e,
                                    "relation_type intern failed for entity link; skipping triple",
                                );
                                continue;
                            }
                        };
                        embed_relation_type_if_absent(wtxn, embed_deps, rt, name);
                        let payload = RelationCreatePayload {
                            relation_type: rt,
                            from_entity: subject,
                            to_entity: to_id,
                            confidence: sm.confidence.clamp(0.0, 1.0),
                            polarity: brain_core::nodes::assertion::Polarity::Affirmed,
                            modality: brain_core::nodes::assertion::Modality::Actual,
                            evidence_memory_ids: vec![memory_id],
                            extractor_id: ExtractorId::from(sm.extractor_id),
                            is_symmetric: false,
                            extracted_at_unix_nanos: now,
                            session_id: source_session,
                            // The edge belongs to the subject whose memory
                            // asserted it, and its properties seal under that
                            // subject's data key.
                            subject: mention.subject,
                        };
                        match relation_create_internal(
                            wtxn,
                            source_scope,
                            &payload,
                            Some(mention.keys),
                        ) {
                            Ok(_) => {
                                counts.relations = counts.relations.saturating_add(1);
                                worker
                                    .metrics
                                    .add_items_written(ExtractorItemKind::Relation, 1);
                            }
                            Err(e) => {
                                worker.metrics.inc_apply_dropped("create_rejected");
                                counts.dropped = counts.dropped.saturating_add(1);
                                let rule = describe_endpoint_violation(wtxn, &e);
                                warn!(
                                    memory_id = ?memory_id,
                                    predicate = %sm.predicate_qname,
                                    rule = %rule,
                                    error = %e,
                                    "relation_create rejected for entity link; skipping triple",
                                );
                            }
                        }
                        continue;
                    }

                    let event_at = if kind == StatementKind::Event {
                        effective_event_at
                    } else {
                        None
                    };
                    // Denormalized statefulness cache: single-valued kinds
                    // (Attribute, Directive, custom `cardinality: single`)
                    // supersede. The authoritative supersession decision is
                    // re-derived from the kind in `statement_create`.
                    let is_stateful = kind
                        .builtin_behavior()
                        .map(|b| b.cardinality.is_single())
                        .unwrap_or(false);
                    // §12a: a derived row's tier is the `MIN` over the tier
                    // of every piece of its evidence, without exception. A
                    // statement extracted from `REPORTED` text is therefore
                    // `REPORTED`, which is what closes the laundering path —
                    // an extraction cannot raise what it read.
                    //
                    // A member whose row or tier cannot be read refuses the
                    // claim rather than yielding a tier over the remaining
                    // members: the minimum over a set missing its lowest
                    // member is a raise performed by omission.
                    let evidence_memory_ids = vec![memory_id];
                    let derived_tier =
                        match brain_metadata::tables::memory::derived_tier_over_evidence(
                            wtxn,
                            &evidence_memory_ids,
                        ) {
                            Ok(t) => t,
                            Err(e) => {
                                worker.metrics.inc_apply_dropped("evidence_tier_unreadable");
                                counts.dropped = counts.dropped.saturating_add(1);
                                warn!(
                                    memory_id = ?memory_id,
                                    predicate = %sm.predicate_qname,
                                    error = %e,
                                    "statement skipped: the MIN over its evidence tiers is not \
                                     computable, and a substituted tier would raise it",
                                );
                                continue;
                            }
                        };
                    let payload = StatementCreatePayload {
                        kind,
                        subject: SubjectRef::Entity(subject),
                        predicate: pid,
                        object,
                        confidence: sm.confidence.clamp(0.0, 1.0),
                        evidence_memory_ids,
                        extractor_id: ExtractorId::from(sm.extractor_id),
                        schema_version: 0,
                        extracted_at_unix_nanos: now,
                        is_stateful,
                        event_at_unix_nanos: event_at,
                        session_id: source_session,
                        // The channel is key id `0` and NOT the source
                        // write's: a memory row carries no writer column, so
                        // the channel that wrote the memory is not readable
                        // here. Every extracted claim therefore cites its
                        // memory under one identity, so §6's evidence key
                        // cannot tell two end users' extracted citations
                        // apart. Closing it is a writer column on the memory
                        // row, stamped by the write path and read here,
                        // alongside the subject and tier columns.
                        polarity: brain_core::Polarity::Affirmed,
                        // The claim belongs to the subject whose memory
                        // asserted it.
                        asserted_by: mention.subject,
                        tier: derived_tier,
                        writer: brain_core::WriterChannel::first_party(0),
                    };
                    match statement_create_internal(wtxn, source_scope, &payload) {
                        Ok(sid) => {
                            counts.statements = counts.statements.saturating_add(1);
                            created_statement_ids.push(sid);
                            // A contradicting insert returns Ok: coexisting
                            // Facts are legal and the conflict is filed, so
                            // the audit row is the only evidence. It must
                            // name this statement, or an older pair's open
                            // contradiction would be charged to every later
                            // write on the same subject and predicate.
                            match brain_metadata::statement::contest_names(
                                wtxn,
                                source_scope,
                                subject,
                                payload.predicate,
                                sid,
                            ) {
                                Ok(true) => {
                                    counts.contradictions = counts.contradictions.saturating_add(1);
                                }
                                Ok(false) => {}
                                Err(e) => {
                                    // A descriptive counter must not fail a
                                    // write that already committed.
                                    warn!(
                                        memory_id = ?memory_id,
                                        ?sid,
                                        error = %e,
                                        "contradiction audit lookup failed; count omitted",
                                    );
                                }
                            }
                            // Write-path trace: the entity-subject structured
                            // fact this extraction produced — the exact rows the
                            // grounded read matches against. Correlate a read
                            // miss to a missing/odd triple here.
                            tracing::debug!(
                                target: "brain_ops::write_trace",
                                ?sid,
                                ?memory_id,
                                subject = ?subject,
                                predicate = %sm.predicate_qname,
                                "write: entity-subject statement created"
                            );
                            worker
                                .metrics
                                .add_items_written(ExtractorItemKind::Statement, 1);
                            if let Some(feed) = worker.causal_edge.as_ref() {
                                if feed.whitelist_qnames.contains(&used_qname) {
                                    causal_enqueues.push(sid);
                                }
                            }
                        }
                        Err(e) => {
                            worker.metrics.inc_apply_dropped("create_rejected");
                            counts.dropped = counts.dropped.saturating_add(1);
                            let rule = describe_statement_violation(wtxn, &e);
                            warn!(
                                memory_id = ?memory_id,
                                // The predicate was missing entirely, so the
                                // log said a triple was dropped without saying
                                // which one — unactionable on a memory that
                                // produced a dozen.
                                predicate = %sm.predicate_qname,
                                rule = %rule,
                                error = %e,
                                "statement_create rejected; skipping triple",
                            );
                        }
                    }
                } else {
                    worker.metrics.inc_apply_dropped("subject_unresolved");
                    counts.dropped = counts.dropped.saturating_add(1);
                    debug!(
                        memory_id = %format_args!("{:032x}", u128::from(memory_id)),
                        "statement subject unresolved",
                    );
                }
            }
            ExtractedItem::RelationMention(rm) => {
                let from = entity_map.get(rm.subject_text.as_str()).copied();
                let to = entity_map.get(rm.object_text.as_str()).copied();
                let (Some(from), Some(to)) = (from, to) else {
                    worker.metrics.inc_apply_dropped("endpoint_unresolved");
                    counts.dropped = counts.dropped.saturating_add(1);
                    debug!(
                        memory_id = %format_args!("{:032x}", u128::from(memory_id)),
                        relation_type = %rm.relation_type_qname,
                        "relation endpoint unresolved",
                    );
                    continue;
                };
                // Open-vocab: the relation type is always interned, never
                // gated against a whitelist. A malformed qname skips this
                // relation only (counted), never aborts the memory.
                let Ok((ns, name)) = split_qname(&rm.relation_type_qname) else {
                    worker.metrics.inc_apply_dropped("relation_type_invalid");
                    counts.dropped = counts.dropped.saturating_add(1);
                    warn!(
                        memory_id = ?memory_id,
                        relation_type = %rm.relation_type_qname,
                        "relation: malformed relation_type qname; skipping relation",
                    );
                    continue;
                };
                // Defense in depth: a relation row must never reference the
                // nil entity (a dangling edge no reader can render).
                if from.0.is_nil() || to.0.is_nil() {
                    worker.metrics.inc_apply_dropped("nil_endpoint");
                    counts.dropped = counts.dropped.saturating_add(1);
                    warn!(
                        memory_id = ?memory_id,
                        relation_type = %rm.relation_type_qname,
                        "relation endpoint resolved to the nil entity id; skipping relation",
                    );
                    continue;
                }
                // Namespace-aware, like statement predicates: a relation type
                // the memory's OWN namespace declares wins over the emitted
                // prefix; a foreign namespace is never written into.
                let declared_rt = declared_relation_type_in_namespace(wtxn, declared_vocab, name)?;
                let rt =
                    match resolve_extracted_relation_type(wtxn, declared_rt, mem_ns, ns, name, now)
                    {
                        Ok((rt, _)) => rt,
                        Err(e) => {
                            worker.metrics.inc_apply_dropped("relation_type_invalid");
                            counts.dropped = counts.dropped.saturating_add(1);
                            warn!(
                                memory_id = ?memory_id,
                                relation_type = %rm.relation_type_qname,
                                error = %e,
                                "relation: relation_type intern failed; skipping relation",
                            );
                            continue;
                        }
                    };
                embed_relation_type_if_absent(wtxn, embed_deps, rt, name);
                let payload = RelationCreatePayload {
                    relation_type: rt,
                    from_entity: from,
                    to_entity: to,
                    confidence: rm.confidence.clamp(0.0, 1.0),
                    polarity: brain_core::nodes::assertion::Polarity::Affirmed,
                    modality: brain_core::nodes::assertion::Modality::Actual,
                    evidence_memory_ids: vec![memory_id],
                    extractor_id: ExtractorId::from(rm.extractor_id),
                    subject: mention.subject,
                    is_symmetric: false,
                    extracted_at_unix_nanos: now,
                    session_id: source_session,
                };
                match relation_create_internal(wtxn, source_scope, &payload, Some(mention.keys)) {
                    Ok(_) => {
                        counts.relations = counts.relations.saturating_add(1);
                        worker
                            .metrics
                            .add_items_written(ExtractorItemKind::Relation, 1);
                    }
                    Err(e) => {
                        worker.metrics.inc_apply_dropped("create_rejected");
                        counts.dropped = counts.dropped.saturating_add(1);
                        warn!(
                            memory_id = ?memory_id,
                            error = %e,
                            "relation_create rejected; skipping relation",
                        );
                    }
                }
            }
        }
    }

    // Audit the pipeline outcome inside the same txn so the audit
    // row + the writes commit atomically. A crash between commit and
    // audit insert would re-extract on next drain, which the resolver
    // would deduplicate but at the cost of an extra LLM call.
    //
    // The audit row records this pipeline run's LLM cost (so per-row
    // forensics show "this memory cost N µ$"); the shard-wide cost metric
    // is bumped once per batch from the same per-memory figures.
    let (status_byte, reason) = decide_status(outcome, counts);
    let attempts = prior_attempts.saturating_add(1);
    // A retryable failure is specifically the LLM tier failing with a
    // transient cause and retaining both retry budgets. A transient failure
    // (timeout / rate-limit / 5xx) keeps the memory queued while its bounded
    // backoff ladder remains. A PERMANENT failure (bad key, no balance,
    // malformed) is terminal at once: retrying cannot help and only hides the
    // problem.
    //
    // A retry re-runs the whole pipeline, so the already-committed
    // pattern/classifier-tier rows are re-applied. That is safe because
    // relation/statement creation is content-idempotent at the apply layer:
    // `relation_create` / `statement_create` no-op on a byte-identical active
    // tuple rather than minting a duplicate (a user-declared pattern Relation
    // with `Many` cardinality has no cardinality conflict to catch the repeat,
    // so the content-dedup is what prevents the leak). Distinct multi-values
    // still coexist; only exact re-applications collapse.
    let llm_failed = outcome.llm == brain_metadata::tier_status::FAILED;
    let permanent = outcome.llm_failure_class == ExtractionFailureClass::Permanent;
    // A transient failure inside the reachability window landed while the
    // provider was answering other memories, so the memory's own content is
    // what failed and the attempt is charged to it. Outside the window there
    // is no evidence the provider was up, so the attempt is charged to the
    // provider: it still widens the backoff but leaves the per-item budget
    // intact.
    let provider_reachable = now
        .saturating_sub(worker.last_llm_success_unix_nanos.load(Ordering::Relaxed))
        < worker.retry_policy.provider_reachable_window_nanos;
    let attributable = llm_failed && !permanent && provider_reachable;
    let item_attributable_failures =
        prior_item_attributable_failures.saturating_add(u8::from(attributable));
    let exhausted = llm_failed
        && !permanent
        && transient_budget_spent(
            attempts,
            item_attributable_failures,
            worker.retry_policy.transient,
        );
    let retry_pending = llm_failed && !permanent && !exhausted;
    // Terminality rides on the failure class so the status can keep describing
    // what the pattern and classifier tiers committed.
    let failure_class_byte = if exhausted {
        brain_metadata::failure_class::PERMANENT
    } else {
        match outcome.llm_failure_class {
            ExtractionFailureClass::Transient => brain_metadata::failure_class::TRANSIENT,
            ExtractionFailureClass::Permanent => brain_metadata::failure_class::PERMANENT,
            ExtractionFailureClass::Unclassified => brain_metadata::failure_class::UNCLASSIFIED,
        }
    };
    let reason = if exhausted {
        format!(
            "extraction abandoned after {attempts} attempt(s), {item_attributable_failures} attributable to this memory: {reason}"
        )
    } else {
        reason
    };
    if exhausted {
        let label = if item_attributable_failures
            >= worker.retry_policy.transient.max_item_attributable_failures
        {
            "llm_abandoned_item"
        } else {
            "llm_abandoned_provider"
        };
        worker.metrics.inc_apply_dropped(label);
        tracing::error!(
            target: "brain_workers::extractor",
            memory_id = ?memory_id,
            attempts,
            item_attributable_failures,
            reason = %reason,
            "extraction retry budget spent; memory has no LLM-tier grounding, backfill is the recovery path",
        );
    }
    if llm_failed && permanent {
        // Operator-actionable: a permanent extraction failure means this
        // memory's typed-graph grounding will not be created without operator
        // intervention (fix the key / balance, then backfill). Surfaced loudly
        // rather than buried as a generic tier failure.
        warn!(
            target: "brain_workers::extractor",
            memory_id = ?memory_id,
            reason = %outcome.failure_reason.as_deref().unwrap_or("permanent LLM failure"),
            "extraction permanently failed; memory has no typed-graph grounding until backfilled",
        );
    }
    let audit = ExtractorPipelineAuditEntry::new(
        memory_id,
        now,
        status_byte,
        reason.clone(),
        outcome.pattern,
        outcome.classifier,
        outcome.llm,
        counts,
        outcome.llm_cost_micro_usd,
    )
    .with_attempts(attempts)
    .with_failure_class(failure_class_byte)
    .with_item_attributable_failures(item_attributable_failures);
    record_extracted(wtxn, &audit)
        .map_err(|e| ApplyError::Audit(format!("record_extracted: {e}")))?;

    // Per-call historical audit: one `ExtractionAudit` row per tier that
    // ran (or was skipped), written into THIS txn so the audit rows and the
    // extracted graph commit atomically (no extra fsync). Append-only —
    // each row mints a fresh UUIDv7 id, so a re-extraction adds rows rather
    // than overwriting. Best-effort inside the helper: a write error is
    // logged, never propagated, so the audit log can't fail the extraction.
    let input_hash = memory_text_hash(wtxn, Some(entity_keys), memory_id);
    emit_per_call_extraction_audit(wtxn, memory_id, namespace, outcome, now, input_hash);

    let lexical_owner = if created_statement_ids.is_empty() && retracted_statement_ids.is_empty() {
        None
    } else {
        brain_ops::index::text_indexer::LexicalUpdates::generation_owner(wtxn, source_scope.space())
    };

    Ok(ApplyBody {
        counts,
        status_byte,
        retry_pending,
        reason,
        causal_enqueues,
        created_statement_ids,
        lexical_owner,
        retracted_statement_ids,
        staged_entity_vectors: staged,
    })
}

/// Whether `type_id` names an entity type some schema declares.
///
/// `declared` holds the names the system schema and the writing namespace
/// declare. A type outside it was coined by the extractor from one sentence,
/// so an entity carrying it is registry noise rather than a schema match.
///
/// An unreadable registry counts as declared: a descriptive counter must not
/// inflate the junk rate because a lookup failed.
fn entity_type_is_declared(
    wtxn: &redb::WriteTransaction,
    type_id_raw: u32,
    declared: &std::collections::HashSet<String>,
) -> bool {
    if type_id_raw == 0 {
        // The resolver reports `0` when it could not read back the entity's
        // type. Treat it as declared: a descriptive counter must not inflate
        // the junk rate on a lookup it could not make.
        return true;
    }
    let type_id = brain_core::EntityTypeId::from(type_id_raw);
    match brain_metadata::entity_type_name_by_id(wtxn, type_id) {
        Ok(Some(name)) => declared.contains(&name),
        Ok(None) | Err(_) => true,
    }
}

fn decide_status(outcome: &PipelineOutcome, counts: ExtractorItemCounts) -> (u8, String) {
    let any_failed = outcome.pattern == tier_status::FAILED
        || outcome.classifier == tier_status::FAILED
        || outcome.llm == tier_status::FAILED;
    let any_ran = outcome.pattern == tier_status::RAN
        || outcome.classifier == tier_status::RAN
        || outcome.llm == tier_status::RAN;
    if !any_ran && any_failed {
        return (
            pipeline_status::FAILURE,
            outcome
                .failure_reason
                .clone()
                .unwrap_or_else(|| "all tiers failed".into()),
        );
    }
    if any_failed {
        return (
            pipeline_status::PARTIAL_FAILURE,
            outcome
                .failure_reason
                .clone()
                .unwrap_or_else(|| "one or more tiers failed".into()),
        );
    }
    if !any_ran && counts.is_empty() {
        return (pipeline_status::SKIPPED, String::new());
    }
    (pipeline_status::SUCCESS, String::new())
}

fn resolution_tier_to_metric(tier: ResolutionTier) -> ResolverOutcome {
    match tier {
        ResolutionTier::Exact => ResolverOutcome::Exact,
        ResolutionTier::Alias => ResolverOutcome::Alias,
        ResolutionTier::Fuzzy => ResolverOutcome::Fuzzy,
        ResolutionTier::Embedding => ResolverOutcome::Embedding,
        ResolutionTier::Disambiguated => ResolverOutcome::Disambiguated,
        ResolutionTier::Created => ResolverOutcome::Create,
    }
}

/// Map a resolver tier to the durable `resolution_outcome` byte written on a
/// per-mention resolution audit row. `Alias` maps to `TIER_1_EXACT`: an alias
/// hit (including the trigram-fuzzy and coref tiers, which alias the surface
/// onto the matched entity) is an exact match against the alias index, so it
/// belongs with the tier-1 exact-identity bucket. The resolver always resolves
/// or mints an entity at this site, so the `AMBIGUOUS` / `NOT_RESOLVED`
/// outcomes never arise here — they exist for callers that can abstain.
fn resolution_tier_to_outcome(tier: ResolutionTier) -> u8 {
    match tier {
        ResolutionTier::Exact | ResolutionTier::Alias => resolution_outcome::TIER_1_EXACT,
        ResolutionTier::Fuzzy => resolution_outcome::TIER_2_FUZZY,
        ResolutionTier::Embedding => resolution_outcome::TIER_3_EMBEDDING,
        ResolutionTier::Disambiguated => resolution_outcome::TIER_4_LLM,
        ResolutionTier::Created => resolution_outcome::CREATED,
    }
}

/// Append one per-mention resolution audit row inside the extraction write txn
/// (no extra fsync — it rides the existing commit). A mention→entity
/// resolution is a derivation, so the acceptance suite's "all derivations
/// logged" line requires it to be queryable via `GET /v1/audit?by=resolution`.
///
/// Best-effort: a write failure is logged and swallowed, never failing the
/// extraction — matching the extraction-audit emission and the sibling
/// post-commit fan-outs. The row is append-only (a fresh `AuditId` per call),
/// so re-extracting the same memory adds rows rather than overwriting, which
/// preserves the resolution history.
///
/// The surface is sealed under the mentioning subject's data key, as the
/// mention's own spelling is, so erasing that subject leaves no readable copy
/// here. A surface that cannot be sealed is left out of the row rather than
/// stored in the clear; the resolution itself is still logged.
#[allow(clippy::too_many_arguments)]
fn emit_resolution_audit(
    wtxn: &redb::WriteTransaction,
    mention: &brain_extractors::resolver::MentionContext<'_>,
    scope: brain_metadata::RowScope,
    candidate_name: &str,
    entity_type_id: u32,
    resolved: EntityId,
    tier: ResolutionTier,
    confidence: f32,
    now: u64,
) {
    let mut audit = ResolutionAudit::new(
        AuditId::new(),
        entity_type_id,
        resolution_tier_to_outcome(tier),
        confidence,
        now,
    );
    audit.resolved_entity_bytes = Some(resolved.to_bytes());
    // The candidate surface is what ONE end user typed, so it is sealed under
    // that end user's data key and their erasure takes it. A knowledge-space
    // pass has no end user, so the row records the resolution and no surface.
    if let Some(subject) = mention.subject {
        if let Err(e) = audit.seal_candidate(mention.keys, scope, subject, candidate_name) {
            warn!(
                target: "brain_workers::extractor",
                error = %e,
                "resolution audit surface did not seal; the row records no surface",
            );
        }
    }
    if let Err(e) = resolution_audit_write(wtxn, scope, &audit) {
        // No surface in the log line: it is the subject's words, and a log is
        // a copy no erasure reaches.
        warn!(
            target: "brain_workers::extractor",
            error = %e,
            "resolution audit write failed; skipping (extraction unaffected)",
        );
    }
}

/// Link `memory_id --Mentions--> entity_id`. Keyed by `(memory, Mentions,
/// entity)`, so a repeat call for the same pair upserts rather than
/// duplicating.
///
/// The edge carries no annotation. The surface form that produced it is the
/// subject's words, and it already lives in the entity mention sealed under
/// their key; an edge is not sealed, so a copy here would survive their
/// erasure in the clear.
fn write_mention_edge(
    wtxn: &redb::WriteTransaction,
    memory_id: MemoryId,
    entity_id: EntityId,
    confidence: f32,
    now: u64,
) -> Result<(), ApplyError> {
    use brain_core::{EdgeKindRef, NodeRef};
    let mut edges_t = wtxn
        .open_table(EDGES_TABLE)
        .map_err(|e| ApplyError::Edge(format!("open EDGES: {e:?}")))?;
    let mut edges_rev_t = wtxn
        .open_table(EDGES_REVERSE_TABLE)
        .map_err(|e| ApplyError::Edge(format!("open EDGES_REVERSE: {e:?}")))?;
    let data = EdgeData {
        weight: confidence.clamp(0.0, 1.0),
        origin: origin::AUTO_DERIVED,
        derived_by: derived_by::EXTRACTOR_WORKER,
        created_at_unix_nanos: now,
        annotation: None,
    };
    edge::link(
        &mut edges_t,
        &mut edges_rev_t,
        NodeRef::Memory(memory_id),
        EdgeKindRef::Mentions,
        NodeRef::Entity(entity_id),
        zero_disambiguator(),
        &data,
    )
    .map_err(|e| ApplyError::Edge(format!("link: {e:?}")))?;
    Ok(())
}

/// The kind a predicate constrains its statements to (`Fact`/`Preference`/
/// `Event`), or `None` for an unconstrained (open-vocabulary or any-kind)
/// predicate. Lets the worker stamp the schema-declared kind on a
/// statement instead of trusting the extractor's guess.
fn predicate_declared_kind_in_write_txn(
    wtxn: &redb::WriteTransaction,
    pid: brain_core::PredicateId,
) -> Result<Option<StatementKind>, ApplyError> {
    use brain_metadata::tables::predicate::decode_kind_constraint;
    let t = wtxn
        .open_table(PREDICATES_TABLE)
        .map_err(|e| ApplyError::storage("predicates open", &e))?;
    let row = t
        .get(&pid.raw())
        .map_err(|e| ApplyError::storage("predicates get", &e))?;
    Ok(row.and_then(|g| decode_kind_constraint(g.value().kind_constraint)))
}

/// Embed a predicate's human phrase the first time it is interned, so the
/// grounded read can match a paraphrased question against it by cosine (the
/// write half of the two-way relation match). Open-vocab predicates have no
/// declared synonyms, so the embedding is the only way `"where do they
/// work"` finds a stored `works_at`. Idempotent: skips predicates that
/// already carry a vector. No-op when the embedder isn't wired (tests).
fn embed_predicate_if_absent(
    wtxn: &redb::WriteTransaction,
    embed_deps: Option<&EmbeddingDeps>,
    pid: brain_core::PredicateId,
    name: &str,
) {
    let Some(deps) = embed_deps else {
        return;
    };
    let already = wtxn
        .open_table(PREDICATE_EMBEDDINGS_TABLE)
        .ok()
        .and_then(|t| t.get(pid.raw()).ok().flatten().map(|_| ()))
        .is_some();
    if already {
        return;
    }
    // Predicate names are snake_case; the natural phrase ("works at")
    // embeds closer to a question's relation than the raw token.
    let phrase = name.replace('_', " ");
    if let Ok(vec) = block_on(deps.embedder.embed(&phrase)) {
        if let Err(e) = brain_metadata::predicate_embedding_put(wtxn, pid, &vec) {
            trace!(predicate = %name, error = %e, "predicate embedding store failed");
        }
    }
}

/// Cosine floor for embedding-based predicate consolidation.
///
/// Embedding models can place antonyms close in embedding space:
/// `managed_by`↔`manages`, `likes`↔`dislikes`, `parent_of`↔`child_of`.
/// Merging any of those would be a correctness disaster — it
/// makes "who does X report to" and "who does X manage" return the same
/// answer. The floor is therefore deliberately high: it should catch only
/// morphological / near-identical surface variants (`keen_on`/`keen_about`),
/// NOT semantically-adjacent-but-distinct predicates. Do not lower it.
const PREDICATE_CONSOLIDATION_FLOOR: f32 = 0.95;

/// Cosine similarity of two vectors, defensive on degenerate input:
/// mismatched length or a zero-norm operand yields `0.0` (never a NaN or a
/// panic), matching the read-path `grounded.rs` helper. A consolidation
/// hiccup must degrade to "no match / mint fresh", never abort a triple.
fn predicate_cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Pick the canonical predicate a would-be-fresh open-vocab predicate should
/// reuse, or `None` to mint fresh. `query` is the fresh predicate's
/// embedding; `candidates` are `(id, embedding, is_schema_declared)` for
/// same-namespace predicates that already carry a vector.
///
/// Selection rules (all deliberate — see [`PREDICATE_CONSOLIDATION_FLOOR`]):
/// - schema-declared predicates are NEVER merge targets — declared
///   vocabulary is authoritative and must not absorb open-vocab drift;
/// - only candidates at cosine ≥ floor qualify;
/// - highest cosine wins; ties break to the LOWEST (oldest) id so repeated
///   ingests of the same surface form converge on one canonical id.
///
/// Returned as `(id, cosine)` so the caller can log the score.
fn select_consolidation_target(
    query: &[f32],
    candidates: &[(brain_core::PredicateId, Vec<f32>, bool)],
) -> Option<(brain_core::PredicateId, f32)> {
    // Cosines within a whisker of each other count as a tie; the oldest id
    // then breaks it. An epsilon (not float `==`) keeps the tiebreak stable
    // and the lint quiet.
    const TIE_EPS: f32 = 1e-6;
    let mut best: Option<(brain_core::PredicateId, f32)> = None;
    for (id, vec, is_declared) in candidates {
        if *is_declared {
            continue;
        }
        let sim = predicate_cosine(query, vec);
        if sim < PREDICATE_CONSOLIDATION_FLOOR {
            continue;
        }
        let replace = match best {
            None => true,
            // Strictly higher cosine wins; on a tie the oldest (lowest) id
            // wins so repeated ingests converge on one canonical id.
            Some((best_id, best_sim)) => {
                sim > best_sim + TIE_EPS || ((sim - best_sim).abs() <= TIE_EPS && *id < best_id)
            }
        };
        if replace {
            best = Some((*id, sim));
        }
    }
    best
}

/// How many existing predicates to surface as reuse candidates in the LLM
/// prompt. Wide enough to cover the memory's relation neighborhood, tight
/// enough to stay a hint rather than a wall of vocabulary.
const CANDIDATE_PREDICATE_K: usize = 20;

/// Pick the top-K existing predicate NAMES nearest a memory's embedding, so
/// the extractor prompt can invite the LLM to reuse this DB's real relation
/// vocabulary. Pure function over `(query, candidates, k)` for isolated
/// testing; `candidates` are `(id, name, embedding, is_declared)` as returned
/// by [`brain_metadata::schema::predicate::predicate_consolidation_candidates_rtxn`].
///
/// Rules:
/// - only candidates at positive cosine qualify (a zero-norm / mismatched
///   vector scores `0.0` and is dropped);
/// - highest cosine wins; ties break to the LOWEST (oldest) id so the block
///   is deterministic across cycles;
/// - at most `k` names, in ranked order.
///
/// `is_declared` is intentionally ignored: BOTH declared and open-vocab
/// existing predicates are valid reuse targets — the goal is convergence on
/// whatever name already exists, not schema enforcement.
/// Epsilon grid for candidate-cosine ranking. Cosines within one step are
/// treated as tied so float noise doesn't reshuffle the block across cycles.
const CANDIDATE_TIE_EPS: f32 = 1e-6;

/// Total-order comparator for candidate ranking: higher cosine first (quantized
/// to [`CANDIDATE_TIE_EPS`] so sub-epsilon noise collapses to one bucket), ties
/// broken by the older (lower) predicate id.
///
/// This MUST be a total order. The previous form was an epsilon *band*
/// (`|a-b| <= eps ? by-id : by-score`), which is non-transitive — `a ~ b` and
/// `b ~ c` yet `a !~ c` — so `slice::sort_by` panics with "comparison function
/// does not correctly implement a total order" and takes the shard down.
/// Quantizing both scores to the same integer grid restores transitivity.
/// NaN cannot reach here: callers filter to `sim > 0.0` first.
fn candidate_cmp(
    a: (f32, brain_core::PredicateId),
    b: (f32, brain_core::PredicateId),
) -> std::cmp::Ordering {
    let qa = (a.0 / CANDIDATE_TIE_EPS).round() as i64;
    let qb = (b.0 / CANDIDATE_TIE_EPS).round() as i64;
    qb.cmp(&qa).then_with(|| a.1.cmp(&b.1))
}

fn select_candidate_predicates(
    query: &[f32],
    candidates: &[brain_metadata::schema::predicate::PredicateConsolidationCandidate],
    k: usize,
) -> Vec<String> {
    let mut scored: Vec<(f32, brain_core::PredicateId, &str)> = candidates
        .iter()
        .filter_map(|(id, name, emb, _)| {
            let sim = predicate_cosine(query, emb);
            if sim > 0.0 {
                Some((sim, *id, name.as_str()))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| candidate_cmp((a.0, a.1), (b.0, b.1)));
    scored
        .into_iter()
        .take(k)
        .map(|(_, _, name)| name.to_string())
        .collect()
}

/// Build the per-memory candidate-predicate blocks for a batch: for each
/// memory, embed its text and render the top-[`CANDIDATE_PREDICATE_K`]
/// nearest existing `brain:` predicates as `- brain:<name>` bullets.
///
/// The reuse pool is the `brain` namespace: the default extractor emits
/// `brain:<snake_case>` predicates and consolidates them there, so that is
/// where every extracted relation already lives and the only namespace whose
/// names the LLM should reuse. (A future extractor that emits namespaced
/// predicates would union its caller namespace here.)
///
/// Credential admission backpressure defers the batch. A candidate-scan
/// failure yields no blocks, and a provider failure omits that memory's block.
async fn build_candidate_predicate_map_in_store(
    store: &MetadataStore,
    ctx: &WorkerContext,
    mems: &[CoreMemory],
    mem_namespaces: &[String],
) -> Result<HashMap<MemoryId, String>, brain_ops::OpError> {
    let mut out = HashMap::new();
    // The candidate list is owned, so release the read snapshot before the
    // per-memory embedding loop.
    let candidates = {
        let Ok(rtxn) = store.read_txn() else {
            return Ok(out);
        };
        match brain_metadata::schema::predicate::predicate_consolidation_candidates_rtxn(
            &rtxn, "brain",
        ) {
            Ok(c) if !c.is_empty() => c,
            _ => return Ok(out),
        }
    };
    // `mem_namespaces` is positional against `mems`; zip rather than index so
    // a length mismatch drops rows instead of mixing one tenant's embedding
    // bill into another's.
    for (m, ns) in mems.iter().zip(mem_namespaces.iter()) {
        let Some(text) = m.text.as_deref() else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        // Each memory's candidate recall is billed to the namespace that owns
        // that memory, so one batch spanning tenants bills each its own share.
        let embedder = brain_ops::handlers::embed_credential::embedder_for(
            &ctx.ops,
            ns,
            m.space.into(),
            brain_ops::handlers::embed_credential::EmbedUse::Read,
        )
        .await?;
        let Ok(query) = brain_ops::embedding::embed_reactor_safe(&embedder, text).await else {
            continue;
        };
        let names = select_candidate_predicates(&query, &candidates, CANDIDATE_PREDICATE_K);
        if names.is_empty() {
            continue;
        }
        let mut block = String::new();
        for name in names {
            block.push_str("- brain:");
            block.push_str(&name);
            block.push('\n');
        }
        out.insert(m.id, block);
    }
    Ok(out)
}

/// Render each DISTINCT memory namespace's declared-vocabulary prompt block
/// once per batch (see [`brain_metadata::DeclaredVocabulary::render_prompt_block`]).
/// Namespaces without an active user schema — and the system `brain`
/// namespace — have no entry. Best-effort: a per-namespace read error simply
/// omits that namespace.
fn declared_vocab_blocks(
    rtxn: &redb::ReadTransaction,
    mem_namespaces: &[String],
) -> HashMap<String, String> {
    let mut out: HashMap<String, String> = HashMap::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for ns in mem_namespaces {
        if !seen.insert(ns.as_str()) {
            continue;
        }
        if let Ok(Some(vocab)) =
            brain_metadata::declared_vocabulary(rtxn, brain_metadata::DeclScope::base(ns))
        {
            let block = vocab.render_prompt_block();
            if !block.is_empty() {
                out.insert(ns.clone(), block);
            }
        }
    }
    out
}

/// Each namespace's memories are extracted with that namespace's own kind
/// taxonomy, so one tenant's declared kinds and hint text can never reach a
/// prompt billed to another tenant. A read error contributes nothing for that
/// namespace rather than failing extraction.
fn declared_kinds_blocks(
    rtxn: &redb::ReadTransaction,
    mem_namespaces: &[String],
) -> HashMap<String, String> {
    let mut out: HashMap<String, String> = HashMap::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for ns in mem_namespaces {
        if !seen.insert(ns.as_str()) {
            continue;
        }
        if let Ok(block) = brain_metadata::render_declared_kinds_block(rtxn, ns) {
            if !block.is_empty() {
                out.insert(ns.clone(), block);
            }
        }
    }
    out
}

/// Append each memory's OWNING namespace's declared-vocabulary block (from
/// [`declared_vocab_blocks`]) to its per-memory candidate block. `mems` and
/// `mem_namespaces` are index-aligned (both built from the same live batch).
/// A memory only ever receives the block keyed by its own namespace, so
/// namespace A's vocabulary can never reach a namespace-B memory's prompt.
fn merge_declared_vocab_blocks(
    map: &mut HashMap<MemoryId, String>,
    mems: &[CoreMemory],
    mem_namespaces: &[String],
    blocks: &HashMap<String, String>,
) {
    for (m, ns) in mems.iter().zip(mem_namespaces.iter()) {
        let Some(block) = blocks.get(ns) else {
            continue;
        };
        let entry = map.entry(m.id).or_default();
        if !entry.is_empty() {
            if !entry.ends_with('\n') {
                entry.push('\n');
            }
            entry.push('\n');
        }
        entry.push_str(block);
    }
}

/// Embed the bare predicate name and scan same-namespace open-vocab
/// predicates for a near-synonym to reuse. Returns `(canonical id,
/// canonical name, cosine)` on a clear hit, else `None` (mint fresh).
///
/// Best-effort throughout: an embed failure or a candidate-scan error
/// returns `None` so the caller degrades to a normal fresh intern — a
/// consolidation hiccup must never lose the triple.
fn try_consolidate_predicate(
    wtxn: &redb::WriteTransaction,
    deps: &EmbeddingDeps,
    ns: &str,
    name: &str,
) -> Option<(brain_core::PredicateId, String, f32)> {
    // Embed the same natural phrase `embed_predicate_if_absent` stores, so
    // the query and the candidate vectors live in one space.
    let phrase = name.replace('_', " ");
    let query = block_on(deps.embedder.embed(&phrase)).ok()?;
    let candidates =
        brain_metadata::schema::predicate::predicate_consolidation_candidates(wtxn, ns).ok()?;
    if candidates.is_empty() {
        return None;
    }
    let name_by_id: HashMap<brain_core::PredicateId, String> = candidates
        .iter()
        .map(|(id, n, _, _)| (*id, n.clone()))
        .collect();
    let reduced: Vec<(brain_core::PredicateId, Vec<f32>, bool)> = candidates
        .into_iter()
        .map(|(id, _, vec, declared)| (id, vec, declared))
        .collect();
    let (id, cosine) = select_consolidation_target(&query, &reduced)?;
    let into = name_by_id.get(&id).cloned().unwrap_or_default();
    Some((id, into, cosine))
}

/// Intern a predicate for the apply path, consolidating near-synonym open-
/// vocab surface forms onto an existing predicate id when their embeddings
/// are near-identical (cosine ≥ [`PREDICATE_CONSOLIDATION_FLOOR`]).
///
/// The LLM extractor emits a free vocabulary, so the same relation is coined
/// under many surface forms across ingests (`keen_on`, `keen_about`,
/// `interested_in`). Minting a distinct predicate per form fragments the
/// typed graph, scattering what the grounded read lane and `STATEMENT_LIST`
/// see. This folds the morphological variants onto one canonical id.
///
/// Fast path is unchanged: an exact qname repeat returns its id directly and
/// embeds-if-absent as before. A would-be-fresh predicate is embedded and
/// matched against existing same-namespace OPEN-VOCAB predicates; a clear hit
/// aliases the new surface form onto that id (so future exact lookups
/// converge) and returns it, otherwise the predicate is minted fresh exactly
/// as before. Schema-declared predicates (e.g. seeded `brain:occurred_at`)
/// are never merge targets, so the memory-subject Event path is a no-op here.
///
/// Any failure in the consolidation lookup DEGRADES to a normal fresh
/// intern — a scan hiccup must never lose the triple.
fn resolve_or_intern_predicate(
    wtxn: &redb::WriteTransaction,
    embed_deps: Option<&EmbeddingDeps>,
    metrics: &ExtractorMetrics,
    ns: &str,
    name: &str,
    now: u64,
) -> Result<brain_core::PredicateId, brain_metadata::schema::predicate::PredicateOpError> {
    // Exact repeat mention — unchanged fast path, no scan.
    if let Some(pid) = brain_metadata::schema::predicate::predicate_id_by_qname(
        wtxn,
        brain_metadata::DeclScope::base(ns),
        name,
    )? {
        embed_predicate_if_absent(wtxn, embed_deps, pid, name);
        return Ok(pid);
    }

    // Would-be-fresh. Attempt embedding-based consolidation when an embedder
    // is wired. Best-effort: any hiccup falls through to the fresh mint.
    if let Some(deps) = embed_deps {
        if let Some((canonical, into_name, cosine)) =
            try_consolidate_predicate(wtxn, deps, ns, name)
        {
            match brain_metadata::schema::predicate::predicate_alias_qname(
                wtxn, ns, name, canonical,
            ) {
                Ok(()) => {
                    metrics.inc_predicate_consolidated();
                    debug!(
                        target: "brain_workers::extractor",
                        from = %name,
                        into = %into_name,
                        cosine,
                        "predicate consolidated onto near-synonym",
                    );
                    return Ok(canonical);
                }
                Err(e) => {
                    // Alias refused (target vanished / became declared) → mint.
                    trace!(predicate = %name, error = %e, "predicate alias failed; minting fresh");
                }
            }
        }
    }

    // Fresh mint — unchanged path (intern + embed-if-absent).
    let pid = predicate_intern_or_get(wtxn, brain_metadata::DeclScope::base(ns), name, 0, now)?;
    embed_predicate_if_absent(wtxn, embed_deps, pid, name);
    Ok(pid)
}

// ---------------------------------------------------------------------------
// Namespace-aware resolution of schema-declared vocabulary.
//
// The default extractor coins every predicate / relation type under `brain:`.
// A memory owned by a namespace whose ACTIVE user schema declares a predicate
// (or relation type) with the same LOCAL name must land on that declaration
// (`mirror:blocked_by`), not on an open-vocab `brain:blocked_by` twin — only
// the declared row carries the schema's kind, object type and retention.
// ---------------------------------------------------------------------------

/// The namespace an extracted predicate / relation-type local name resolves
/// under, given the namespace the extractor emitted (`emitted_ns`), the
/// namespace that OWNS the source memory (`mem_ns`), and whether `mem_ns`'s
/// active schema declares that local name.
///
/// - Declared in the memory's own namespace → `mem_ns`. This beats both the
///   emitted `brain:` prefix and any embedding consolidation onto a `brain:`
///   synonym.
/// - Otherwise the emitted namespace is kept when it is the system namespace
///   or the memory's own namespace — exactly today's behavior.
/// - Any OTHER namespace is coerced to the system namespace: an extraction
///   for a memory in namespace A must never write into (or resolve onto)
///   namespace B's vocabulary, whatever the model emitted.
fn vocab_target_namespace<'a>(
    emitted_ns: &'a str,
    mem_ns: &'a str,
    declared_in_mem_ns: bool,
) -> &'a str {
    if declared_in_mem_ns {
        mem_ns
    } else if emitted_ns == SYSTEM_NAMESPACE || emitted_ns == mem_ns {
        emitted_ns
    } else {
        SYSTEM_NAMESPACE
    }
}

/// The predicate id `vocab.namespace:name` when the memory namespace's active
/// schema declares `name` AND its registry row is a schema-declared row of
/// that namespace. `None` otherwise (including when the schema AST and the
/// registry disagree, e.g. mid-`SCHEMA_DROP`) — the caller then takes the
/// ordinary open-vocab path, so a mismatch degrades to today's behavior
/// rather than dropping the triple.
fn declared_predicate_in_namespace(
    wtxn: &redb::WriteTransaction,
    vocab: Option<&brain_metadata::DeclaredVocabulary>,
    space: [u8; 16],
    name: &str,
) -> Result<Option<brain_core::PredicateId>, ApplyError> {
    let Some(v) = vocab else {
        return Ok(None);
    };
    if v.predicate(name).is_none() {
        return Ok(None);
    }
    // Resolved from the WRITING space, so a space that declared its own
    // meaning for this predicate gets that row rather than the tenant's.
    let Ok(Some(pid)) = brain_metadata::schema::predicate::predicate_id_by_qname(
        wtxn,
        brain_metadata::DeclScope::space(&v.namespace, space),
        name,
    ) else {
        return Ok(None);
    };
    let t = wtxn
        .open_table(PREDICATES_TABLE)
        .map_err(|e| ApplyError::storage("predicates open", &e))?;
    let row = t
        .get(&pid.raw())
        .map_err(|e| ApplyError::storage("predicates get", &e))?
        .map(|g| g.value());
    Ok(row
        .filter(|r| r.namespace == v.namespace && r.origin().is_schema_declared())
        .map(|_| pid))
}

/// Relation-type counterpart to [`declared_predicate_in_namespace`].
fn declared_relation_type_in_namespace(
    wtxn: &redb::WriteTransaction,
    vocab: Option<&brain_metadata::DeclaredVocabulary>,
    name: &str,
) -> Result<Option<brain_core::RelationTypeId>, ApplyError> {
    use brain_metadata::tables::relation_type::RELATION_TYPES_TABLE;
    let Some(v) = vocab else {
        return Ok(None);
    };
    if v.relation_type(name).is_none() {
        return Ok(None);
    }
    let Ok(Some(rt)) = brain_metadata::relation::types::relation_type_id_by_qname(
        wtxn,
        brain_metadata::DeclScope::base(&v.namespace),
        name,
    ) else {
        return Ok(None);
    };
    let t = wtxn
        .open_table(RELATION_TYPES_TABLE)
        .map_err(|e| ApplyError::storage("relation_types open", &e))?;
    let row = t
        .get(&rt.raw())
        .map_err(|e| ApplyError::storage("relation_types get", &e))?
        .map(|g| g.value());
    Ok(row
        .filter(|r| r.namespace == v.namespace && r.origin().is_schema_declared())
        .map(|_| rt))
}

/// Resolve an extracted predicate for a memory owned by `mem_ns`. `declared`
/// is [`declared_predicate_in_namespace`]'s answer for this local name: a
/// declaration in the memory's own namespace wins outright (no consolidation
/// scan — declared vocabulary is authoritative); otherwise the ordinary
/// open-vocab path runs under [`vocab_target_namespace`]. Returns the id and
/// the namespace it landed in.
#[allow(clippy::too_many_arguments)]
fn resolve_extracted_predicate<'a>(
    wtxn: &redb::WriteTransaction,
    embed_deps: Option<&EmbeddingDeps>,
    metrics: &ExtractorMetrics,
    declared: Option<brain_core::PredicateId>,
    mem_ns: &'a str,
    emitted_ns: &'a str,
    name: &str,
    now: u64,
) -> Result<(brain_core::PredicateId, &'a str), brain_metadata::schema::predicate::PredicateOpError>
{
    if let Some(pid) = declared {
        embed_predicate_if_absent(wtxn, embed_deps, pid, name);
        return Ok((pid, mem_ns));
    }
    let ns = vocab_target_namespace(emitted_ns, mem_ns, false);
    let pid = resolve_or_intern_predicate(wtxn, embed_deps, metrics, ns, name, now)?;
    Ok((pid, ns))
}

/// Resolve an extracted relation type for a memory owned by `mem_ns`; the
/// relation-type mirror of [`resolve_extracted_predicate`]. `declared` is
/// [`declared_relation_type_in_namespace`]'s answer for this local name.
fn resolve_extracted_relation_type<'a>(
    wtxn: &redb::WriteTransaction,
    declared: Option<brain_core::RelationTypeId>,
    mem_ns: &'a str,
    emitted_ns: &'a str,
    name: &str,
    now: u64,
) -> Result<(brain_core::RelationTypeId, &'a str), brain_metadata::RelationTypeOpError> {
    if let Some(rt) = declared {
        return Ok((rt, mem_ns));
    }
    let ns = vocab_target_namespace(emitted_ns, mem_ns, false);
    let rt = relation_type_intern_or_get(wtxn, brain_metadata::DeclScope::base(ns), name, 0, now)?;
    Ok((rt, ns))
}

/// Coerce a literal statement object to the value sub-type its DECLARED
/// predicate specifies. The predicate registry row only records "Value", so
/// the sub-type is read from the active schema AST: `Value<number>` turns a
/// parseable `"0.74"` into `Float(0.74)`, and `Value<bool>` reads only the
/// JSON boolean literals `"true"` and `"false"`: no word of any language is
/// read as a truth value. A value that does not parse as the declared type
/// is refused.
fn coerce_declared_value(
    object: StatementObject,
    declared: Option<&brain_protocol::schema::PredicateDef>,
) -> Option<StatementObject> {
    use brain_protocol::schema::{AttrType, ObjectTypeDecl};
    let Some(ObjectTypeDecl::Value { value_type }) = declared.map(|p| &p.object) else {
        return Some(object);
    };
    let StatementObject::Value(StatementValue::Text(text)) = &object else {
        return Some(object);
    };
    let t = text.trim();
    match value_type {
        AttrType::Number => match t.parse::<f64>() {
            Ok(f) if f.is_finite() => Some(StatementObject::Value(StatementValue::Float(f))),
            // Declared `Value<number>`, and the tier produced something that
            // is not a number. Returning the text unchanged stored a row that
            // contradicts the schema the operator wrote: a numeric filter over
            // the predicate then silently skips it, and `episode_budget =
            // "medium"` reads as a fact when it is a misparse. `None` = reject.
            _ => None,
        },
        AttrType::Bool => t
            .parse::<bool>()
            .ok()
            .map(|flag| StatementObject::Value(StatementValue::Bool(flag))),
        // A declared variant set is a closed vocabulary — the whole point of
        // writing `enum [draft, building, ready, failed, archived]` instead
        // of `text`. Letting anything through made the declaration
        // decorative: a tier that answered `clone_status = "slack-clone-v1"`
        // (the environment's own name, not a status) stored it as a fact,
        // and a reader filtering on `ready` silently skipped the row.
        //
        // Matching is case-insensitive and normalises to the DECLARED
        // spelling, so "Ready" stores as "ready": the model's casing is not a
        // semantic difference, but two spellings of one status would split
        // every aggregate over it.
        AttrType::Enum { variants } => variants
            .iter()
            .find(|v| v.eq_ignore_ascii_case(t))
            .map(|v| StatementObject::Value(StatementValue::Text(v.clone()))),
        // Text / date / ref: no closed vocabulary to violate.
        _ => Some(object),
    }
}

/// Render an entity type id as its declared name, falling back to the raw
/// id when the row is missing. Never fails the caller: this is log text.
fn type_name(wtxn: &redb::WriteTransaction, id: brain_core::EntityTypeId) -> String {
    match brain_metadata::entity_type_name_by_id(wtxn, id) {
        Ok(Some(name)) => name,
        _ => format!("EntityTypeId({})", id.raw()),
    }
}

/// Restate a relation endpoint violation as the schema rule it broke.
///
/// The underlying error is precise but unreadable — `requires
/// EntityTypeId(9) but entity ... is EntityTypeId(8)` makes an operator go
/// look up two ids to learn that `to:` wanted a CloneEnv and got a
/// TargetApp. Empty string for any other error, so the caller's `error`
/// field stays the sole detail in cases this does not improve.
fn describe_endpoint_violation(
    wtxn: &redb::WriteTransaction,
    e: &brain_metadata::relation::ops::RelationOpError,
) -> String {
    use brain_metadata::relation::ops::RelationOpError as E;
    match e {
        E::EndpointTypeViolation {
            side,
            expected,
            actual,
            ..
        } => format!(
            "{side} must be {} but got {}",
            type_name(wtxn, *expected),
            type_name(wtxn, *actual)
        ),
        _ => String::new(),
    }
}

/// The statement-side counterpart: restate a declared subject/object domain
/// violation in type names rather than ids.
fn describe_statement_violation(
    wtxn: &redb::WriteTransaction,
    e: &brain_metadata::statement::StatementOpError,
) -> String {
    use brain_metadata::statement::StatementOpError as E;
    match e {
        E::SubjectEntityTypeMismatch {
            expected, actual, ..
        } => format!(
            "subject must be {} but got {}",
            type_name(wtxn, *expected),
            type_name(wtxn, *actual)
        ),
        E::ObjectEntityTypeMismatch {
            expected, actual, ..
        } => format!(
            "object must be {} but got {}",
            type_name(wtxn, *expected),
            type_name(wtxn, *actual)
        ),
        _ => String::new(),
    }
}

/// Embed a relation type's human phrase the first time it is interned, the
/// edge-graph mirror of `embed_predicate_if_absent`. Open-vocab relation
/// types carry no declared synonyms, so the embedding is the only way a
/// paraphrased question's relation matches a stored edge by cosine.
/// Idempotent: skips relation types that already carry a vector. No-op when
/// the embedder isn't wired (tests).
fn embed_relation_type_if_absent(
    wtxn: &redb::WriteTransaction,
    embed_deps: Option<&EmbeddingDeps>,
    rt: brain_core::RelationTypeId,
    name: &str,
) {
    let Some(deps) = embed_deps else {
        return;
    };
    let already = wtxn
        .open_table(RELATION_TYPE_EMBEDDINGS_TABLE)
        .ok()
        .and_then(|t| t.get(rt.raw()).ok().flatten().map(|_| ()))
        .is_some();
    if already {
        return;
    }
    // Relation-type names are snake_case; the natural phrase ("works at")
    // embeds closer to a question's relation than the raw token.
    let phrase = name.replace('_', " ");
    if let Ok(vec) = block_on(deps.embedder.embed(&phrase)) {
        if let Err(e) = brain_metadata::relation_type_embedding_put(wtxn, rt, &vec) {
            trace!(relation_type = %name, error = %e, "relation type embedding store failed");
        }
    }
}

/// Raw `object_type_constraint_byte` a predicate declares (`1=Entity`,
/// `2=Value`, …), or `None` for an unconstrained (open / any) predicate.
/// Lets the apply pass honor a schema-declared object axis over the LLM's
/// guess. Mirrors `predicate_declared_kind_in_write_txn`.
fn predicate_declared_object_constraint_in_write_txn(
    wtxn: &redb::WriteTransaction,
    pid: brain_core::PredicateId,
) -> Result<Option<u8>, ApplyError> {
    let t = wtxn
        .open_table(PREDICATES_TABLE)
        .map_err(|e| ApplyError::storage("predicates open", &e))?;
    let row = t
        .get(&pid.raw())
        .map_err(|e| ApplyError::storage("predicates get", &e))?;
    Ok(row.and_then(|g| {
        let b = g.value().object_type_constraint_byte;
        if b == 0 {
            None
        } else {
            Some(b)
        }
    }))
}

/// Resolve a statement's object to an `Entity` ref or a literal `Value`.
/// Entity objects require a bound mention. An unbound proposal can retain cited text.
fn resolve_statement_object(
    wtxn: &redb::WriteTransaction,
    sm: &StatementMention,
    pid: Option<brain_core::PredicateId>,
    entity_map: &HashMap<String, EntityId>,
    source_text: &str,
) -> Result<Option<StatementObject>, ApplyError> {
    let Some(text) = sm
        .object_text
        .as_deref()
        .filter(|text| !text.trim().is_empty())
    else {
        return Ok(None);
    };
    let declared_object_constraint = match pid {
        Some(pid) => predicate_declared_object_constraint_in_write_txn(wtxn, pid)?,
        None => None,
    };
    let want_entity = match declared_object_constraint {
        Some(1) => true,
        Some(2) => false,
        _ => sm.object_is_entity,
    };
    if want_entity {
        if let Some(id) = entity_map.get(text).copied() {
            return Ok(Some(StatementObject::Entity(id)));
        }
        if brain_metadata::SourceSpan::locate(source_text, text).is_err() {
            return Ok(None);
        }
    }
    Ok(Some(StatementObject::Value(StatementValue::Text(
        text.to_owned(),
    ))))
}

/// A statement is applied when its confidence is positive and at most one: a
/// claim held with no confidence asserts nothing, and a value outside `[0, 1]`
/// is malformed. Retention above that is the extractor's declared
/// `confidence_threshold`, applied where the extractor admits the item, and
/// stored confidence ranks what is kept. Temporal mentions and retractions
/// have separate rules.
fn normalize_statement_items<'a>(
    items: &'a [ExtractedItem],
    metrics: &ExtractorMetrics,
) -> Vec<&'a ExtractedItem> {
    items
        .iter()
        .filter(|item| {
            if let ExtractedItem::StatementMention(sm) = item {
                if !sm.subject_is_memory
                    && !sm.retract
                    && !(sm.confidence > 0.0 && sm.confidence <= 1.0)
                {
                    metrics.inc_apply_dropped("statement_confidence_out_of_range");
                    return false;
                }
            }
            true
        })
        .collect()
}

#[cfg(test)]
mod object_normalize_tests {
    use super::*;

    fn stmt(object: &str, object_is_entity: bool, confidence: f32) -> ExtractedItem {
        ExtractedItem::StatementMention(StatementMention {
            kind: 1,
            subject_text: Some("Coravine".into()),
            predicate_qname: "brain:keen_on".into(),
            object_text: Some(object.into()),
            confidence,
            extractor_id: 7,
            is_stateful: false,
            subject_is_memory: false,
            object_is_entity,
            event_at_unix_nanos: None,
            subject_is_self: false,
            retract: false,
        })
    }

    #[test]
    fn clean_atomic_value_passes_through_unchanged() {
        let metrics = ExtractorMetrics::new();
        let items = vec![stmt("Senior Engineer", false, 0.9)];
        let out = normalize_statement_items(&items, &metrics);
        assert_eq!(out, items.iter().collect::<Vec<_>>());
    }

    #[test]
    fn statements_are_applied_exactly_when_confidence_is_positive_and_at_most_one() {
        let metrics = ExtractorMetrics::new();
        for step in -4..=44 {
            let confidence = step as f32 / 40.0;
            let items = vec![stmt("counseling", false, confidence)];
            let applied = !normalize_statement_items(&items, &metrics).is_empty();
            assert_eq!(
                applied,
                confidence > 0.0 && confidence <= 1.0,
                "{confidence}"
            );
        }
        for confidence in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let items = vec![stmt("counseling", false, confidence)];
            assert!(normalize_statement_items(&items, &metrics).is_empty());
        }
    }

    #[test]
    fn retraction_retires_only_affirmed_actual_claims_of_no_higher_tier() {
        use brain_core::{ClaimModality, Polarity, TrustTier};
        let tiers = [
            TrustTier::Reported,
            TrustTier::Observed,
            TrustTier::Asserted,
            TrustTier::Curated,
        ];
        let modalities = [
            ClaimModality::Actual,
            ClaimModality::Intended,
            ClaimModality::Scheduled,
            ClaimModality::Required,
            ClaimModality::Permitted,
            ClaimModality::Possible,
            ClaimModality::Expected,
            ClaimModality::Desired,
            ClaimModality::Counterfactual,
            ClaimModality::Recommended,
        ];
        for polarity in [Polarity::Affirmed, Polarity::Denied] {
            for modality in modalities {
                for tier in tiers {
                    for retracting in tiers {
                        assert_eq!(
                            retraction_retires_claim(polarity, modality, tier, retracting),
                            polarity == Polarity::Affirmed
                                && modality == ClaimModality::Actual
                                && tier <= retracting,
                            "{polarity:?} {modality:?} {tier:?} by {retracting:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn retraction_retires_only_affirmed_relations_that_hold() {
        use brain_core::nodes::assertion::{Modality, Polarity};
        let modalities = [
            Modality::Actual,
            Modality::Habitual,
            Modality::Planned,
            Modality::Scheduled,
            Modality::Hypothetical,
            Modality::Permitted,
            Modality::Desired,
            Modality::Possible,
            Modality::Expected,
            Modality::Required,
            Modality::Counterfactual,
            Modality::Recommended,
        ];
        for polarity in [Polarity::Affirmed, Polarity::Denied] {
            for modality in modalities {
                assert_eq!(
                    retraction_retires_relation(polarity, modality),
                    polarity == Polarity::Affirmed
                        && matches!(modality, Modality::Actual | Modality::Habitual),
                );
            }
        }
    }

    #[test]
    fn retraction_and_temporal_objects_pass_through_untouched() {
        let metrics = ExtractorMetrics::new();
        let ExtractedItem::StatementMention(mut retract) = stmt("a and b", false, 0.9) else {
            unreachable!()
        };
        retract.retract = true;
        let ExtractedItem::StatementMention(mut temporal) = stmt("a and b", false, 0.9) else {
            unreachable!()
        };
        temporal.subject_is_memory = true;
        let items = vec![
            ExtractedItem::StatementMention(retract),
            ExtractedItem::StatementMention(temporal),
        ];
        let out = normalize_statement_items(&items, &metrics);
        assert_eq!(out, items.iter().collect::<Vec<_>>());
    }

    #[test]
    fn non_statement_items_pass_through() {
        let metrics = ExtractorMetrics::new();
        let items = vec![ExtractedItem::EntityMention(EntityMention {
            entity_type_qname: "fixture:Person".into(),
            text: "Coravine".into(),
            start: 0,
            end: 8,
            confidence: 0.9,
            extractor_id: 7,
        })];
        let out = normalize_statement_items(&items, &metrics);
        assert_eq!(out, items.iter().collect::<Vec<_>>());
    }

    #[test]
    fn retraction_matches_restated_values_but_not_other_ones() {
        use brain_core::StatementValue;
        let v = |t: &str| StatementObject::Value(StatementValue::Text(t.into()));
        assert!(retraction_matches(
            &v("the OAuth login flow"),
            &v("OAuth login flow")
        ));
        assert!(retraction_matches(
            &v("OAuth login flow"),
            &v("the OAuth Login Flow.")
        ));
        assert!(!retraction_matches(
            &v("OAuth login flow"),
            &v("SAML redirect")
        ));
        assert!(!retraction_matches(&v("Gymnasium"), &v("Playwright")));
    }
}

/// Validates the spelling of a derived payload name.
pub fn statement_subject_mintable(text: &str) -> bool {
    entity_mention_is_acceptable(text)
}

fn split_qname(q: &str) -> Result<(&str, &str), String> {
    q.split_once(':')
        .ok_or_else(|| format!("qname missing ':' separator: {q}"))
}

fn statement_kind_from_byte(b: u8) -> StatementKind {
    // Inverse of `statement_kind_to_byte`: wire byte is `core_byte + 1`,
    // so `1=Fact`. A `0` (shouldn't occur on this path) clamps to Fact.
    StatementKind::from_u8(b.saturating_sub(1))
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Internal error type. The cycle converts these into either an audit
// row (on per-memory failures) or a `WorkerError` (on infra failures).
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug)]
enum ApplyError {
    #[error("extraction deferred by shutdown")]
    Deferred,
    #[error("resolver: {0}")]
    Resolver(#[from] ResolverError),
    #[error("mention edge: {0}")]
    Edge(String),
    #[error("audit: {0}")]
    Audit(String),
    #[error("storage {fault}: {detail}")]
    Storage { fault: StorageFault, detail: String },
}

impl ApplyError {
    /// Wrap a redb failure with the operation that produced it, keeping the
    /// retry classification alongside the text an operator reads. `context`
    /// names the table and the operation; the redb value renders with `Debug`
    /// so its constructor and payload both reach the log.
    fn storage<E: RedbFault + std::fmt::Debug>(context: &str, e: &E) -> Self {
        Self::Storage {
            fault: e.storage_fault(),
            detail: format!("{context}: {e:?}"),
        }
    }

    /// Wrap a storage failure whose redb value was already flattened by a
    /// lower layer. Classified `Transient` because that is the fallback that
    /// costs a retry instead of abandoning work on a guess.
    fn storage_opaque(context: &str, e: impl std::fmt::Display) -> Self {
        Self::Storage {
            fault: StorageFault::Transient,
            detail: format!("{context}: {e}"),
        }
    }
}

/// Whether an apply-path failure will fail identically on every retry.
///
/// The redb kind travels on the error value, so this reads it directly.
/// Only a transient storage fault is retryable, which leaves every
/// unclassified failure retryable: a misclassification costs retries,
/// never grounding.
fn apply_failure_is_deterministic(err: &ApplyError) -> bool {
    match err {
        ApplyError::Deferred => false,
        ApplyError::Storage { fault, .. } => fault.is_deterministic(),
        ApplyError::Resolver(_) | ApplyError::Edge(_) | ApplyError::Audit(_) => false,
    }
}

/// Commit the terminal record for a memory whose extraction is abandoned.
///
/// `FAILURE` + `failure_class::PERMANENT` is what makes the idempotency gate
/// report the memory terminal, so the queue row can be dropped without the
/// next cycle re-queueing it. All three tier bytes are `SKIPPED`: the apply
/// txn rolled back, or the gate errored before a tier was reached, so no
/// tier's output survives to describe. Item counts and spend are zero here —
/// the batch reports its provider spend whole from `drain_batch`, and
/// double-counting it on the memory's own row would misattribute it.
///
/// Written in its own small write txn rather than alongside the queue-row
/// removal, so the two cannot be made atomic. That is safe in the order used:
/// a crash after this commit and before the removal leaves a stale queue row
/// that the next cycle's gate folds into `AlreadyExtracted` and removes.
///
/// Best-effort. A failure to write the record must not fail the cycle, since
/// the cycle is what makes progress on every other memory in the batch.
fn record_abandoned_audit(
    ctx: &WorkerContext,
    memory_id: MemoryId,
    reason: &str,
    attempts: u32,
    now_unix_nanos: u64,
) {
    let result = (|| {
        let wtxn = ctx
            .ops
            .executor
            .stores
            .shared()
            .write_txn()
            .map_err(|e| format!("write_txn: {e:?}"))?;
        let audit = ExtractorPipelineAuditEntry::new(
            memory_id,
            now_unix_nanos,
            pipeline_status::FAILURE,
            format!("extraction abandoned after {attempts} attempt(s): {reason}"),
            tier_status::SKIPPED,
            tier_status::SKIPPED,
            tier_status::SKIPPED,
            ExtractorItemCounts::zero(),
            0,
        )
        .with_attempts(attempts.min(u8::MAX as u32) as u8)
        .with_failure_class(brain_metadata::failure_class::PERMANENT);
        record_extracted(&wtxn, &audit).map_err(|e| format!("record_extracted: {e}"))?;
        wtxn.commit().map_err(|e| format!("commit: {e:?}"))
    })();
    if let Err(error) = result {
        warn!(
            target: "brain_workers::extractor",
            memory_id = ?memory_id,
            error = %error,
            "abandoned extraction audit write failed",
        );
    }
}

/// Spend at most one retry attempt per memory in a drained batch.
fn classify_apply_failures(
    worker: &ExtractorWorker,
    ctx: &WorkerContext,
    store: &MetadataStore,
    items: &[ExtractorEnqueue],
    decisions: &mut [StageDecision],
) {
    let now = now_unix_nanos();
    let scopes: Vec<_> = match store.read_txn() {
        Ok(rtxn) => items.iter().map(|(id, _)| row_target(&rtxn, *id)).collect(),
        Err(error) => {
            sweep_read_failed(worker, &error, now);
            return;
        }
    };
    let mut unfiled = Vec::new();
    for (((memory_id, _), decision), scope) in items.iter().zip(decisions).zip(&scopes) {
        let memory_id = *memory_id;
        let filing = file_sweep_decision(
            &worker.members,
            scope.as_ref().copied(),
            memory_id,
            decision,
            now,
            &worker.retry_policy,
        );
        let verdict = match filing {
            SweepFiling::Untouched | SweepFiling::Settled => continue,
            SweepFiling::Unfiled => {
                if let Err(error) = scope {
                    unfiled.push((memory_id, error));
                }
                continue;
            }
            SweepFiling::Filed(verdict) => verdict,
        };
        let (label, reason) = match &*decision {
            StageDecision::AppliedFailed {
                reason,
                deterministic: true,
            } => ("apply_abandoned_deterministic", reason.as_str()),
            StageDecision::AppliedFailed { reason, .. } => {
                ("apply_abandoned_exhausted", reason.as_str())
            }
            StageDecision::GateFailed { reason } => ("gate_abandoned", reason.as_str()),
            _ => continue,
        };
        match verdict {
            SweepVerdict::Retry {
                attempts,
                retry_at: due_at_unix_nanos,
            } => {
                trace!(
                    target: "brain_workers::extractor",
                    memory_id = %format_args!("{:032x}", memory_id.raw()),
                    attempts,
                    due_at_unix_nanos,
                    "extractor infra failure queued for bounded retry",
                );
            }
            SweepVerdict::Abandon { attempts } => {
                worker.metrics.inc_apply_dropped(label);
                tracing::error!(
                    target: "brain_workers::extractor",
                    memory_id = %format_args!("{:032x}", memory_id.raw()),
                    attempts,
                    reason,
                    "extractor work abandoned; backfill is the recovery path",
                );
                if matches!(
                    &*decision,
                    StageDecision::AppliedFailed { .. }
                        | StageDecision::GateFailed { .. }
                        | StageDecision::Deferred
                ) {
                    record_abandoned_audit(ctx, memory_id, reason, attempts, now);
                    *decision = StageDecision::Abandoned {
                        reason: reason.to_owned(),
                    };
                }
            }
        }
    }
    if let Some((memory_id, error)) = unfiled.first() {
        warn!(
            target: "brain_workers::extractor",
            count = unfiled.len(),
            memory_id = %format_args!("{:032x}", memory_id.raw()),
            %error,
            "extractor sweep could not read the rows of failed memories; no retry ladder filed",
        );
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::time::Duration;

    /// The kind writeback moves the memory's slot from its old kind bitmap to
    /// its new one in the row's own transaction, so the space's stats equal a
    /// recount of its rows afterwards.
    #[test]
    fn kind_writeback_moves_the_slot_between_kind_bitmaps() {
        use brain_metadata::space_stats::{
            reconcile_space_stats, record_transition, RedbSpaceStats, SpaceStatsHeader,
            StatsAnswer, StatsBudget, StatsDimension, StatsImage, StatsProvider, StatsReconcile,
            SPACE_STATS_TABLE,
        };
        use brain_metadata::tables::memory::{
            memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE,
        };
        let dir = tempfile::tempdir().unwrap();
        let db = brain_metadata::MetadataDb::open(dir.path().join("m.redb")).unwrap();
        let scope = brain_metadata::RowScope::from_bytes(3, [5; 16]);
        let id = brain_core::MemoryId::pack(3, 11, 1);
        let row = MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::from(3),
            brain_core::SpaceId::from([5; 16]),
            brain_core::SessionId(4),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            5,
            1_000,
        );
        {
            let wtxn = db.write_txn().unwrap();
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(&id.to_be_bytes(), &row)
                .unwrap();
            memory_scope_index_put(&wtxn, 3, [5; 16], id.to_be_bytes()).unwrap();
            let key = (scope.namespace_id, scope.space_id_bytes, 0xff, 0, 0);
            let ready = SpaceStatsHeader::ready(Default::default());
            wtxn.open_table(SPACE_STATS_TABLE)
                .unwrap()
                .insert(key, ready.encode_for(&key).as_slice())
                .unwrap();
            record_transition(
                &wtxn,
                &StatsBudget::PER_SPACE,
                None,
                Some(StatsImage::of(&row)),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let store: super::MetadataStore = std::sync::Arc::new(db);

        let kind_members = |kind: u8| {
            let rtxn = store.read_txn().unwrap();
            RedbSpaceStats::new(&rtxn, scope)
                .cardinality(StatsDimension::Kind(kind))
                .unwrap()
        };
        let kind_slots = |kind: u8| {
            let rtxn = store.read_txn().unwrap();
            RedbSpaceStats::new(&rtxn, scope)
                .members(StatsDimension::Kind(kind))
                .unwrap()
        };
        let slot = [id.slot()].into_iter().collect();
        assert_eq!(kind_slots(0), StatsAnswer::Exact(slot));

        // With no Event statements naming the memory as evidence, writeback
        // reclassifies it from Episodic to Semantic.
        super::writeback_memory_kind(&store, id);

        assert_eq!(kind_slots(0), StatsAnswer::Exact(Default::default()));
        assert_eq!(
            kind_slots(1),
            StatsAnswer::Exact([id.slot()].into_iter().collect())
        );
        assert_eq!(kind_members(0), StatsAnswer::Exact(0));
        assert_eq!(kind_members(1), StatsAnswer::Exact(1));
        let wtxn = store.write_txn().unwrap();
        let memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let stored = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(stored.kind().unwrap(), brain_core::MemoryKind::Semantic);
        drop(memories);
        assert_eq!(
            reconcile_space_stats(&wtxn, &StatsBudget::PER_SPACE, scope).unwrap(),
            StatsReconcile::Exact,
            "kind writeback keeps the stats bank ready"
        );
        wtxn.abort().unwrap();
    }

    /// The fail-open audit, extractor.
    ///
    /// `load_memory_text` read the bytes with `String::from_utf8_lossy` and
    /// answered `Ok(None)` for a missing row. With the text sealed, lossy
    /// decoding would have handed the extractor a mojibake rendering of a
    /// ciphertext, and the caller's `Ok(None)` branch retires the queue row as
    /// stale — so an erased subject's memory would have been extracted from
    /// garbage or silently dropped from the queue.
    #[test]
    fn a_memory_text_that_does_not_open_refuses_instead_of_retiring_the_queue_row() {
        use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
        let dir = tempfile::tempdir().unwrap();
        let subject = brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
        let id = brain_core::MemoryId::from_raw(0xE11A);

        let mut db = brain_metadata::MetadataDb::open(dir.path().join("m.redb"))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        {
            let wtxn = db.write_txn().unwrap();
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(
                    &id.to_be_bytes(),
                    MemoryMetadata::new_active(
                        id,
                        brain_core::NamespaceId::SYSTEM,
                        brain_core::SpaceId::from([0u8; 16]),
                        brain_core::SessionId::NONE,
                        id.slot(),
                        id.version(),
                        Some(MemorySubject::new(subject).unwrap()),
                        brain_core::TrustTier::Observed,
                        brain_core::MemoryKind::Episodic,
                        [0u8; 16],
                        0.5,
                        5,
                        1_000,
                    ),
                )
                .unwrap();
            brain_metadata::tables::memory_payload::put_text_self_scoped(
                &wtxn,
                Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
                id,
                b"hello",
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let store: super::MetadataStore = std::sync::Arc::new(db);
        assert_eq!(
            super::load_memory_text(&store, id)
                .unwrap()
                .map(|t| t.to_string()),
            Some("hello".to_string()),
            "a live key extracts from the real text"
        );
        // A memory with no row at all is still `Ok(None)` — a forgotten
        // memory retires its queue row, and that path must not change.
        assert_eq!(
            super::load_memory_text(&store, brain_core::MemoryId::from_raw(0xDEAD)).unwrap(),
            None,
        );

        let mut erased = brain_metadata::tables::entity_mention::fixture_entity_keys();
        erased.destroy_subject(subject);
        db = std::sync::Arc::try_unwrap(store).ok().unwrap();
        db.set_entity_keys(std::sync::Arc::new(erased));
        let store: super::MetadataStore = std::sync::Arc::new(db);

        let err = super::load_memory_text(&store, id)
            .expect_err("an unreadable text must refuse, not read as a stale queue row");
        assert!(
            err.contains("text unreadable"),
            "the refusal names the payload rather than a missing row: {err}"
        );
    }

    type RecordingSeen =
        std::sync::Arc<std::sync::Mutex<Vec<(u128, Option<String>, Option<Vec<String>>)>>>;

    /// Stands in for a tier extractor and records the per-dispatch schema
    /// vocabulary it was handed, so a test can assert which tenant's
    /// vocabulary reached the call.
    struct RecordingLabels {
        id: brain_core::ExtractorId,
        kind: brain_core::ExtractorKind,
        name: String,
        seen: RecordingSeen,
    }

    impl brain_extractors::Extractor for RecordingLabels {
        fn id(&self) -> brain_core::ExtractorId {
            self.id
        }

        fn kind(&self) -> brain_core::ExtractorKind {
            self.kind
        }

        fn name(&self) -> &str {
            &self.name
        }

        fn run<'a>(
            &'a self,
            ctx: &'a super::ExtractionContext<'a>,
            mem: &'a super::CoreMemory,
        ) -> brain_extractors::ExtractionFuture<'a> {
            let seen = self.seen.clone();
            let rec = (
                mem.id.raw(),
                ctx.declared_entity_types.map(str::to_string),
                ctx.entity_type_labels.map(<[String]>::to_vec),
            );
            let item = super::ExtractedItem::EntityMention(super::EntityMention {
                entity_type_qname: "fixture:Person".into(),
                text: format!("m{}", mem.id.raw()),
                start: 0,
                end: 0,
                confidence: 0.9,
                extractor_id: self.id.raw(),
            });
            Box::pin(async move {
                seen.lock().unwrap().push(rec);
                super::ExtractionResult::success(vec![item], 0, 0)
            })
        }
    }

    fn glommio_run<F, Fut, T>(f: F) -> T
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = T> + 'static,
        T: Send + 'static,
    {
        glommio::LocalExecutorBuilder::default()
            .name("extractor-test")
            .spawn(move || async move { f().await })
            .expect("spawn glommio test executor")
            .join()
            .expect("test executor join")
    }

    /// `candidate_cmp` must be a TOTAL order: `slice::sort_by` panics on any
    /// comparator that isn't ("comparison function does not correctly implement
    /// a total order"), and that panic takes the whole shard down. An
    /// epsilon-*band* comparator is non-transitive, so an epsilon-chain of
    /// scores (each neighbour within TIE_EPS, endpoints far apart) trips it.
    /// This builds such a chain, shuffles it, and sorts — it must not panic and
    /// must come out consistently ordered.
    #[test]
    fn candidate_cmp_is_a_total_order_on_an_epsilon_chain() {
        // 200 scores stepping by 0.6 * TIE_EPS: each adjacent pair is within
        // one epsilon (a "tie"), but far-apart pairs are many epsilons apart.
        let step = super::CANDIDATE_TIE_EPS * 0.6;
        let mut v: Vec<(f32, PredicateId)> = (0..200u32)
            .map(|i| (0.5 + i as f32 * step, PredicateId::from(200 - i)))
            .collect();
        // Interleave so the input isn't already sorted (forces real comparisons).
        v.rotate_left(97);
        for i in (0..v.len()).step_by(3) {
            if i + 1 < v.len() {
                v.swap(i, i + 1);
            }
        }
        // Under the old band comparator this panics; with the quantized total
        // order it sorts cleanly.
        v.sort_by(|a, b| super::candidate_cmp(*a, *b));

        // Sanity: non-increasing on the quantized score, ties by ascending id.
        for w in v.windows(2) {
            let qa = (w[0].0 / super::CANDIDATE_TIE_EPS).round() as i64;
            let qb = (w[1].0 / super::CANDIDATE_TIE_EPS).round() as i64;
            assert!(qa >= qb, "quantized score must be non-increasing");
            if qa == qb {
                assert!(w[0].1 <= w[1].1, "within a bucket, id must ascend");
            }
        }
    }

    #[test]
    fn candidate_predicate_embed_allows_sibling_progress() {
        use brain_embed::{Dispatcher, VECTOR_DIM};
        use std::sync::atomic::{AtomicBool, Ordering};

        glommio_run(|| async {
            struct SlowDispatcher {
                started: Arc<AtomicBool>,
                finished: Arc<AtomicBool>,
            }

            impl Dispatcher for SlowDispatcher {
                fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
                    Box::pin(async move {
                        self.started.store(true, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        self.finished.store(true, Ordering::SeqCst);
                        Ok([1.0; VECTOR_DIM])
                    })
                }

                fn embed_batch<'a>(
                    &'a self,
                    texts: &'a [&'a str],
                ) -> brain_embed::EmbedBatchFuture<'a> {
                    Box::pin(async move {
                        let mut out = Vec::with_capacity(texts.len());
                        for t in texts {
                            out.push(self.embed(t).await?);
                        }
                        Ok(out)
                    })
                }

                fn query_prefix(&self) -> &str {
                    ""
                }
                fn fingerprint(&self) -> [u8; 16] {
                    [0xAF; 16]
                }
            }

            let dir = tempfile::tempdir().unwrap();
            let started = Arc::new(AtomicBool::new(false));
            let finished = Arc::new(AtomicBool::new(false));
            let embedder: Arc<dyn Dispatcher> = Arc::new(SlowDispatcher {
                started: started.clone(),
                finished: finished.clone(),
            });
            let fx = crate::test_support::shard_fixture(dir.path(), embedder);
            // The store the candidate-predicate lookup reaches, which is the
            // caller's own and not the shard store.
            let metadata = fx.tenant.clone();
            {
                let wtxn = metadata.write_txn().unwrap();
                let predicate = predicate_intern_or_get(
                    &wtxn,
                    brain_metadata::DeclScope::base("brain"),
                    "candidate_predicate",
                    0,
                    1,
                )
                .unwrap();
                brain_metadata::predicate_embedding_put(&wtxn, predicate, &[1.0; VECTOR_DIM])
                    .unwrap();
                wtxn.commit().unwrap();
            }
            let executor = fx.executor;
            let ops =
                Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
            let ctx = crate::context::WorkerContext {
                ops,
                shutdown: Arc::new(AtomicBool::new(false)),
            };
            let mems = vec![make_mem(1, "memory")];
            let mem_namespaces = vec!["brain".to_string()];
            let embed = build_candidate_predicate_map(&ctx, &mems, &mem_namespaces);
            // Bounded: an embed that never starts never sets `started`, and an
            // unbounded probe then waits for an event that cannot arrive —
            // which hangs the whole suite instead of failing one test.
            let probe = async {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while !started.load(Ordering::SeqCst) {
                    if std::time::Instant::now() >= deadline {
                        return None;
                    }
                    glommio::timer::sleep(std::time::Duration::from_millis(1)).await;
                }
                Some(!finished.load(Ordering::SeqCst))
            };
            let (map, progressed) = futures_lite::future::zip(embed, probe).await;
            assert!(!map.is_empty(), "the candidate predicate must be found");
            assert_eq!(
                progressed,
                Some(true),
                "the embed must start and a sibling must progress while it runs",
            );
        });
    }

    #[test]
    fn candidate_predicates_bill_each_memory_to_its_own_namespace() {
        candidate_predicate_credentials(false);
    }

    #[test]
    fn credential_overload_defers_candidate_predicates() {
        candidate_predicate_credentials(true);
    }

    fn candidate_predicate_credentials(overload_first: bool) {
        use brain_embed::{Dispatcher, VECTOR_DIM};
        use std::sync::atomic::AtomicBool;

        /// Counts the embeds it served, so a test can tell which key paid.
        struct CountingEmbedder {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }

        impl Dispatcher for CountingEmbedder {
            fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move {
                    self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok([1.0; VECTOR_DIM])
                })
            }

            fn embed_batch<'a>(
                &'a self,
                texts: &'a [&'a str],
            ) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move {
                    let mut out = Vec::with_capacity(texts.len());
                    for t in texts {
                        out.push(self.embed(t).await?);
                    }
                    Ok(out)
                })
            }

            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xB2; 16]
            }
        }

        /// Serves one tagged embedder to exactly one namespace, and records
        /// every scope it was asked about.
        struct TenantEmbedderDouble {
            busy: AtomicBool,
            serves: String,
            embedder: Arc<dyn Dispatcher>,
            asked: std::sync::Mutex<Vec<(String, [u8; 16])>>,
        }

        impl std::fmt::Debug for TenantEmbedderDouble {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("TenantEmbedderDouble")
                    .finish_non_exhaustive()
            }
        }

        impl brain_ops::embed_credential::TenantEmbedderResolver for TenantEmbedderDouble {
            fn embedder_for(
                &self,
                namespace: &str,
                space: [u8; 16],
            ) -> Result<
                Option<Arc<dyn Dispatcher>>,
                brain_ops::embed_credential::TenantEmbedderResolutionError,
            > {
                if self.busy.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(brain_ops::embed_credential::TenantEmbedderResolutionError::CredentialLookup(
                        brain_metadata::llm_credential::LlmCredentialError::StoresBusy,
                    ));
                }
                self.asked
                    .lock()
                    .expect("asked log")
                    .push((namespace.to_string(), space));
                Ok((namespace == self.serves).then(|| self.embedder.clone()))
            }
        }

        brain_ops::test_support::run_in_glommio(move || async move {
            let dir = tempfile::tempdir().unwrap();
            let operator_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let tenant_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let resolver = Arc::new(TenantEmbedderDouble {
                busy: AtomicBool::new(overload_first),
                serves: "acme".to_string(),
                embedder: Arc::new(CountingEmbedder {
                    calls: tenant_calls.clone(),
                }),
                asked: std::sync::Mutex::new(Vec::new()),
            });

            let fx = crate::test_support::shard_fixture(
                dir.path(),
                Arc::new(CountingEmbedder {
                    calls: operator_calls.clone(),
                }) as Arc<dyn Dispatcher>,
            );
            // The store the candidate-predicate lookup reaches, which is the
            // caller's own and not the shard store.
            let metadata = fx.tenant.clone();
            {
                let wtxn = metadata.write_txn().unwrap();
                let predicate = predicate_intern_or_get(
                    &wtxn,
                    brain_metadata::DeclScope::base("brain"),
                    "candidate_predicate",
                    0,
                    1,
                )
                .unwrap();
                brain_metadata::predicate_embedding_put(&wtxn, predicate, &[1.0; VECTOR_DIM])
                    .unwrap();
                wtxn.commit().unwrap();
            }
            let executor = fx.executor;
            let ops = Rc::new(
                brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)
                    .with_tenant_embedder_resolver(Some(resolver.clone())),
            );
            let ctx = crate::context::WorkerContext {
                ops,
                shutdown: Arc::new(AtomicBool::new(false)),
            };

            let mems = vec![make_mem(1, "acme memory"), make_mem(2, "globex memory")];
            let mem_namespaces = vec!["acme".to_string(), "globex".to_string()];
            if overload_first {
                let blocked =
                    build_candidate_predicate_map_in_store(&metadata, &ctx, &mems, &mem_namespaces)
                        .await;
                assert!(
                    matches!(blocked, Err(brain_ops::OpError::Overloaded(_))),
                    "credential overload must defer candidate predicate extraction"
                );
                assert_eq!(operator_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
                assert_eq!(tenant_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
                resolver
                    .busy
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
            let map = build_candidate_predicate_map(&ctx, &mems, &mem_namespaces).await;
            assert_eq!(map.len(), 2);

            assert_eq!(
                tenant_calls.load(std::sync::atomic::Ordering::SeqCst),
                1,
                "only the memory owned by the namespace that brought a key bills to it"
            );
            assert_eq!(
                operator_calls.load(std::sync::atomic::Ordering::SeqCst),
                1,
                "the memory whose namespace brought none bills to the operator"
            );
            assert_eq!(
                resolver.asked.lock().expect("asked log").as_slice(),
                &[
                    ("acme".to_string(), mems[0].space.into()),
                    ("globex".to_string(), mems[1].space.into()),
                ],
                "each memory must be resolved under its own namespace and space"
            );
        });
    }

    fn __ts() -> brain_metadata::RowScope {
        brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
    }

    /// Seed a `MEMORIES_TABLE` row for `memory_id` owned by `scope`, so the
    /// apply pass derives the same `(namespace, space)` it was extracted under
    /// (real ENCODE always has the row; a synthetic id needs it planted, else
    /// apply hits the degenerate missing-row fallback and stamps a different
    /// space than the test reads back with).
    fn __seed_memory_row(
        metadata: &brain_metadata::MetadataDb,
        memory_id: brain_core::MemoryId,
        scope: brain_metadata::RowScope,
    ) {
        __seed_memory_row_as(
            metadata,
            memory_id,
            scope,
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
            brain_core::TrustTier::Observed,
        );
    }

    /// Seed a memory row naming `subject` and written at `tier`.
    ///
    /// A real ENCODE stamps both from the credential, so a fixture that wants
    /// the typed-graph half of an extraction to run has to name a subject the
    /// store's key source admits — the extractor seals every spelling under
    /// that subject's data key and writes nothing without one.
    fn __seed_memory_row_as(
        metadata: &brain_metadata::MetadataDb,
        memory_id: brain_core::MemoryId,
        scope: brain_metadata::RowScope,
        subject: brain_metadata::tables::entity_mention::SubjectId,
        tier: brain_core::TrustTier,
    ) {
        use brain_core::{MemoryKind, SessionId};
        use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
        let row = MemoryMetadata::new_active(
            memory_id,
            scope.namespace(),
            scope.space(),
            SessionId(0),
            0,
            0,
            Some(MemorySubject::new(subject).expect("fixture subject is not the knowledge base")),
            tier,
            MemoryKind::Episodic,
            [0u8; 16],
            1.0,
            0,
            0,
        );
        let wtxn = metadata.write_txn().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            t.insert(&memory_id.to_be_bytes(), &row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// Seed a source creation day for the apply pass to exclude from date projections.
    fn __seed_memory_row_created_at(
        metadata: &brain_metadata::MetadataDb,
        memory_id: brain_core::MemoryId,
        scope: brain_metadata::RowScope,
        created_at_nanos: u64,
        text: &str,
    ) {
        use brain_core::{MemoryKind, SessionId};
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        let row = MemoryMetadata::new_active(
            memory_id,
            scope.namespace(),
            scope.space(),
            SessionId(0),
            0,
            0,
            Some(
                brain_metadata::tables::memory::MemorySubject::new(
                    brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                )
                .expect("fixture subject is not the knowledge base"),
            ),
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            1.0,
            0,
            0,
        );
        use brain_core::nodes::{CreatedAt, SourceContextParts, Zone};
        use brain_core::time::{TimePoint, TimePrecision, ZoneOffset};

        let created_at = CreatedAt::new(
            TimePoint::Instant(i128::from(created_at_nanos)),
            TimePrecision::Nanos,
            Some(Zone::Offset(ZoneOffset::UTC)),
        )
        .unwrap();
        let source = SourceContext::new(
            SourceContextParts {
                created_at: Some(created_at),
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
        .unwrap();
        let sealed = brain_metadata::recovery::memory::seal_encode_source_context(
            metadata
                .subject_keys(scope)
                .as_deref()
                .map(|keys| keys as _),
            scope,
            memory_id,
            Some(
                brain_metadata::tables::memory::MemorySubject::new(
                    brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                )
                .unwrap(),
            ),
            Some(&source),
        )
        .unwrap();
        let mut row = row.with_sealed_source_context(sealed);
        row.text_size = u32::try_from(text.len()).expect("fixture text fits a memory");
        let wtxn = metadata.write_txn().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            t.insert(&memory_id.to_be_bytes(), &row).unwrap();
        }
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            metadata
                .subject_keys(scope)
                .as_deref()
                .map(|keys| keys as _),
            memory_id,
            text.as_bytes(),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    use super::*;

    /// The store the test-only wrappers below pass to their `*_in_store`
    /// function: the caller's own tenant store, which is where a test seeds and
    /// one of the stores production reaches through `sweep_namespaces()`. Never
    /// `stores.shared()` — a tenant row never lives there.
    fn wrapper_store(ctx: &WorkerContext) -> MetadataStore {
        ctx.ops
            .executor
            .tenant_store()
            .expect("caller namespace store must open")
    }

    fn load_pending_batch(
        worker: &ExtractorWorker,
        ctx: &WorkerContext,
        limit: usize,
    ) -> Result<Vec<MemoryId>, String> {
        load_pending_batch_in_store(worker, &wrapper_store(ctx), limit)
    }

    fn load_row_facts(
        ctx: &WorkerContext,
        live: &[(usize, MemoryId, Arc<str>)],
    ) -> HashMap<MemoryId, RowFacts> {
        load_row_facts_in_store(&wrapper_store(ctx), live)
    }

    async fn drain_batch(
        worker: &ExtractorWorker,
        ctx: &WorkerContext,
        items: &[ExtractorEnqueue],
    ) -> Vec<StageDecision> {
        drain_batch_in_store(
            worker,
            ctx,
            &wrapper_store(ctx),
            items,
            CycleDeadline::new(Instant::now(), worker.config.max_runtime),
        )
        .await
    }

    fn fixture_classifier_id(store: &MetadataStore) -> u32 {
        let rtxn = store.read_txn().unwrap();
        brain_metadata::extractor_list(&rtxn)
            .unwrap()
            .into_iter()
            .find(|row| row.kind == brain_core::ExtractorKind::Classifier.as_u8())
            .expect("system classifier is registered")
            .extractor_id
    }

    fn set_cited_text(store: &MetadataStore, id: MemoryId, text: &str) {
        let wtxn = store.write_txn().unwrap();
        let scope = brain_metadata::tables::memory_payload::keying_of_row_in_write(&wtxn, id)
            .unwrap()
            .scope();
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            store.subject_keys(scope).as_deref().map(|keys| keys as _),
            id,
            text.as_bytes(),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    /// Resolves the memory's owning namespace exactly as the derivation pass
    /// does — against the shard registry — so a test applies under the name
    /// production would use and a memory with no registry row fails the test
    /// rather than being applied under the system namespace.
    async fn apply_outcome(
        worker: &ExtractorWorker,
        ctx: &WorkerContext,
        memory_id: MemoryId,
        outcome: &PipelineOutcome,
    ) -> Result<ApplyOutcome, ApplyError> {
        let store = wrapper_store(ctx);
        let text = load_memory_text(&store, memory_id)
            .unwrap()
            .unwrap_or_default();
        let live = [(0, memory_id, text)];
        let row_facts = load_row_facts_in_store(&store, &live);
        let namespace = resolve_namespace_names(
            &ctx.ops.executor.stores,
            std::iter::once(memory_id),
            &row_facts,
        )
        .pop()
        .flatten()
        .expect("memory's owning namespace must carry a registry row");
        let memories = build_extraction_core_memories(&live, &row_facts);
        apply_outcome_in_store(
            worker,
            ctx,
            &store,
            &memories[0],
            &namespace,
            outcome,
            Some(row_facts[&memory_id].scope),
        )
        .await
    }

    async fn build_candidate_predicate_map(
        ctx: &WorkerContext,
        mems: &[CoreMemory],
        mem_namespaces: &[String],
    ) -> HashMap<MemoryId, String> {
        build_candidate_predicate_map_in_store(&wrapper_store(ctx), ctx, mems, mem_namespaces)
            .await
            .expect("candidate predicates admitted")
    }

    // ----- Predicate consolidation selection (pure logic). -----

    use brain_core::PredicateId;

    /// A unit vector at angle `theta` (radians) in the x/y plane, padded with
    /// zeros — a compact way to hand-set an exact cosine between two vectors
    /// (cos of the angle between them) without calling the embedding endpoint.
    fn unit_at(theta: f32) -> Vec<f32> {
        vec![theta.cos(), theta.sin(), 0.0]
    }

    #[test]
    fn consolidation_merges_morphological_variant_above_floor() {
        // Two surfaces ~4.4° apart → cosine ≈ 0.997, well over the 0.95 floor.
        let existing = unit_at(0.0);
        let query = unit_at(0.077);
        let cands = vec![(PredicateId::from(1), existing, false)];
        let (id, cos) = select_consolidation_target(&query, &cands).expect("should merge");
        assert_eq!(id, PredicateId::from(1));
        assert!(cos >= PREDICATE_CONSOLIDATION_FLOOR, "cos {cos}");
    }

    #[test]
    fn consolidation_keeps_antonym_like_pair_separate() {
        // ~31° apart → cosine ≈ 0.857, the antonym danger band. Must NOT merge.
        let existing = unit_at(0.0);
        let query = unit_at(0.541);
        let cands = vec![(PredicateId::from(1), existing, false)];
        assert!(
            select_consolidation_target(&query, &cands).is_none(),
            "antonym-band pair must stay separate",
        );
    }

    #[test]
    fn consolidation_never_targets_schema_declared() {
        // An identical vector, but the only candidate is schema-declared — the
        // incoming free predicate must still mint fresh (never fold onto a
        // declared predicate like seeded `occurred_at`).
        let query = unit_at(0.0);
        let cands = vec![(PredicateId::from(7), unit_at(0.0), true)];
        assert!(
            select_consolidation_target(&query, &cands).is_none(),
            "declared predicate must never be a merge target",
        );
    }

    #[test]
    fn consolidation_ties_break_to_oldest_id() {
        // Two candidates at the SAME cosine (both identical to the query):
        // the lowest (oldest) id wins so re-ingests converge deterministically.
        let query = unit_at(0.0);
        let cands = vec![
            (PredicateId::from(5), unit_at(0.0), false),
            (PredicateId::from(2), unit_at(0.0), false),
            (PredicateId::from(9), unit_at(0.0), false),
        ];
        let (id, _) = select_consolidation_target(&query, &cands).expect("should merge");
        assert_eq!(id, PredicateId::from(2), "oldest id wins the tie");
    }

    #[test]
    fn consolidation_picks_highest_cosine_over_lower() {
        // A closer variant outranks a barely-qualifying one even if the latter
        // has a lower id — cosine dominates, id only breaks exact ties.
        let query = unit_at(0.0);
        let cands = vec![
            (PredicateId::from(1), unit_at(0.30), false), // cos ≈ 0.955
            (PredicateId::from(2), unit_at(0.05), false), // cos ≈ 0.9988
        ];
        let (id, _) = select_consolidation_target(&query, &cands).expect("should merge");
        assert_eq!(id, PredicateId::from(2), "closest cosine wins");
    }

    #[test]
    fn consolidation_cosine_defensive_on_degenerate_input() {
        assert_eq!(predicate_cosine(&[1.0, 0.0], &[1.0, 0.0, 0.0]), 0.0);
        assert_eq!(predicate_cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    fn cand(
        id: u32,
        name: &str,
        vec: Vec<f32>,
        declared: bool,
    ) -> brain_metadata::schema::predicate::PredicateConsolidationCandidate {
        (PredicateId::from(id), name.to_string(), vec, declared)
    }

    #[test]
    fn candidate_predicates_orders_by_cosine() {
        // Query points along theta=0; the closest candidate must lead.
        let query = unit_at(0.0);
        let cands = vec![
            cand(1, "far", unit_at(1.2), false),   // low cosine
            cand(2, "near", unit_at(0.05), false), // high cosine
            cand(3, "mid", unit_at(0.6), false),   // middling
        ];
        let names = select_candidate_predicates(&query, &cands, 20);
        assert_eq!(names, vec!["near", "mid", "far"], "ranked by cosine desc");
    }

    #[test]
    fn candidate_predicates_caps_at_k() {
        let query = unit_at(0.0);
        // Ten qualifying candidates, all positive cosine.
        let cands: Vec<_> = (0..10)
            .map(|i| cand(i, &format!("p{i}"), unit_at(0.01 * i as f32), false))
            .collect();
        let names = select_candidate_predicates(&query, &cands, 3);
        assert_eq!(names.len(), 3, "K cap applied");
        // The three smallest angles (closest) are p0, p1, p2.
        assert_eq!(names, vec!["p0", "p1", "p2"]);
    }

    #[test]
    fn candidate_predicates_includes_declared_and_open_vocab() {
        // Both a schema-declared and an open-vocab predicate are valid reuse
        // targets — is_declared must NOT filter here (unlike consolidation).
        let query = unit_at(0.0);
        let cands = vec![
            cand(1, "behavior_format", unit_at(0.02), true),
            cand(2, "open_pred", unit_at(0.05), false),
        ];
        let names = select_candidate_predicates(&query, &cands, 20);
        assert_eq!(names, vec!["behavior_format", "open_pred"]);
    }

    #[test]
    fn candidate_predicates_empty_on_no_candidates() {
        let query = unit_at(0.0);
        assert!(select_candidate_predicates(&query, &[], 20).is_empty());
    }

    #[test]
    fn candidate_predicates_drops_degenerate_cosine() {
        // A zero-norm candidate scores 0.0 and is dropped, not ranked.
        let query = unit_at(0.0);
        let cands = vec![
            cand(1, "zero", vec![0.0, 0.0, 0.0], false),
            cand(2, "real", unit_at(0.1), false),
        ];
        let names = select_candidate_predicates(&query, &cands, 20);
        assert_eq!(names, vec!["real"]);
    }

    fn outcome(pattern: u8, classifier: u8, llm: u8) -> PipelineOutcome {
        PipelineOutcome {
            classification: Default::default(),
            pattern_run: tier_status::ABSENT,
            classifier_progress: HashMap::new(),
            classifier_seen: HashSet::new(),
            classifier_completed: HashSet::new(),
            completed_tiers: HashMap::new(),
            provider: Default::default(),
            items: Vec::new(),
            pattern,
            classifier,
            llm,
            pattern_audit: None,
            classifier_audit: None,
            llm_audit: None,
            failure_reason: None,
            llm_failure_class: ExtractionFailureClass::Unclassified,
            llm_cost_micro_usd: 0,
        }
    }

    /// Two extractors in one tier: the first succeeds (and yields an item),
    /// the second skips on its where-clause. The tier byte must record the
    /// real outcome (RAN), not be clobbered to SKIPPED by the later extractor,
    /// and the successful extractor's items must be merged (not lost).
    #[test]
    fn fold_two_extractors_one_tier_success_then_skip_keeps_success() {
        use brain_core::ExtractorKind;
        let mem_id = MemoryId::pack(0, 1, 0);
        let mut slot = outcome(
            tier_status::ABSENT,
            tier_status::ABSENT,
            tier_status::ABSENT,
        );

        let item = ExtractedItem::EntityMention(EntityMention {
            entity_type_qname: "fixture:Person".into(),
            text: "Alice".into(),
            start: 0,
            end: 5,
            confidence: 0.9,
            extractor_id: 1,
        });
        // Extractor A: success with one item.
        fold_tier_result(
            &mut slot,
            ExtractionResult::success(vec![item], 0, 0),
            ExtractorKind::Pattern,
            mem_id,
            1,
        );
        assert_eq!(slot.pattern, tier_status::RAN);

        // Extractor B in the SAME tier: filtered out by its where-clause.
        fold_tier_result(
            &mut slot,
            ExtractionResult::skipped(ExtractionStatus::SkippedFilter, "where-clause", 0),
            ExtractorKind::Pattern,
            mem_id,
            1,
        );

        assert_eq!(
            slot.pattern,
            tier_status::RAN,
            "a later SKIP must not clobber an earlier real outcome"
        );
        assert_eq!(
            slot.items.len(),
            1,
            "the successful extractor's item is preserved"
        );
    }

    /// The reverse order (skip first, success second) must also land on RAN.
    #[test]
    fn fold_two_extractors_one_tier_skip_then_success_keeps_success() {
        use brain_core::ExtractorKind;
        let mem_id = MemoryId::pack(0, 1, 0);
        let mut slot = outcome(
            tier_status::ABSENT,
            tier_status::ABSENT,
            tier_status::ABSENT,
        );

        fold_tier_result(
            &mut slot,
            ExtractionResult::skipped(ExtractionStatus::SkippedFilter, "where-clause", 0),
            ExtractorKind::Classifier,
            mem_id,
            1,
        );
        assert_eq!(slot.classifier, tier_status::SKIPPED);

        fold_tier_result(
            &mut slot,
            ExtractionResult::success(Vec::new(), 0, 0),
            ExtractorKind::Classifier,
            mem_id,
            1,
        );
        assert_eq!(
            slot.classifier,
            tier_status::RAN,
            "a real outcome upgrades a prior SKIP"
        );
    }

    /// Reproduces the user-visible regression: pattern produces 1
    /// entity, classifier is unconfigured (now SKIPPED, not FAILED),
    /// llm absent. The whole memory must classify as SUCCESS — a
    /// "partially applied" badge here would be a lie because nothing
    /// was dropped.
    #[test]
    fn pattern_succeeds_plus_classifier_skipped_classifies_as_success() {
        let o = outcome(tier_status::RAN, tier_status::SKIPPED, tier_status::ABSENT);
        let counts = ExtractorItemCounts {
            entities: 1,
            statements: 0,
            relations: 0,
            mention_edges: 1,
            dropped: 0,
            contradictions: 0,
            entities_undeclared: 0,
            had_active_schema: false,
        };
        let (status, reason) = decide_status(&o, counts);
        assert_eq!(
            status,
            pipeline_status::SUCCESS,
            "skipped tiers must not turn a clean run into PARTIAL_FAILURE",
        );
        assert!(reason.is_empty());
    }

    /// A real tier-level error (not "not configured") still classifies
    /// as PARTIAL_FAILURE — admission semantics are unchanged for that
    /// case.
    #[test]
    fn pattern_succeeds_plus_classifier_errors_still_partial_failure() {
        let mut o = outcome(tier_status::RAN, tier_status::FAILED, tier_status::ABSENT);
        o.failure_reason = Some("Failure: classifier inference crashed".into());
        let counts = ExtractorItemCounts {
            entities: 1,
            statements: 0,
            relations: 0,
            mention_edges: 1,
            dropped: 0,
            contradictions: 0,
            entities_undeclared: 0,
            had_active_schema: false,
        };
        let (status, reason) = decide_status(&o, counts);
        assert_eq!(status, pipeline_status::PARTIAL_FAILURE);
        assert!(reason.contains("classifier inference crashed"));
    }

    /// All tiers either absent or skipped, nothing produced → the
    /// memory's audit row reads as SKIPPED. Prevents a misleading
    /// SUCCESS audit when no work actually happened.
    #[test]
    fn all_tiers_skipped_or_absent_classifies_as_skipped() {
        let o = outcome(
            tier_status::SKIPPED,
            tier_status::SKIPPED,
            tier_status::ABSENT,
        );
        let (status, _) = decide_status(&o, ExtractorItemCounts::zero());
        assert_eq!(status, pipeline_status::SKIPPED);
    }

    /// The reported bug: classifier produces N entities cleanly,
    /// LLM tier is unconfigured (registered as `SkippedDisabled`,
    /// surfacing as `tier_status::SKIPPED`). The whole memory must
    /// classify as SUCCESS — the unconfigured tier never ran, so
    /// nothing was partially applied.
    #[test]
    fn classifier_succeeds_and_llm_unconfigured_audits_as_succeeded() {
        let o = outcome(tier_status::ABSENT, tier_status::RAN, tier_status::SKIPPED);
        let counts = ExtractorItemCounts {
            entities: 5,
            statements: 0,
            relations: 0,
            mention_edges: 5,
            dropped: 0,
            contradictions: 0,
            entities_undeclared: 0,
            had_active_schema: false,
        };
        let (status, reason) = decide_status(&o, counts);
        assert_eq!(
            status,
            pipeline_status::SUCCESS,
            "unconfigured LLM tier must not flip a clean classifier run to PARTIAL_FAILURE",
        );
        assert!(reason.is_empty());
    }

    /// Classifier runs cleanly, LLM tier genuinely errored (network
    /// blew up, schema validation failed twice, …). That IS partial
    /// application — entities landed but the LLM-derived statements
    /// did not. PARTIAL_FAILURE is correct here.
    #[test]
    fn classifier_succeeds_and_llm_errored_audits_as_partially_applied() {
        let mut o = outcome(tier_status::ABSENT, tier_status::RAN, tier_status::FAILED);
        o.failure_reason = Some("Failure: llm rate-limited".into());
        let counts = ExtractorItemCounts {
            entities: 5,
            statements: 0,
            relations: 0,
            mention_edges: 5,
            dropped: 0,
            contradictions: 0,
            entities_undeclared: 0,
            had_active_schema: false,
        };
        let (status, reason) = decide_status(&o, counts);
        assert_eq!(status, pipeline_status::PARTIAL_FAILURE);
        assert!(reason.contains("llm rate-limited"));
    }

    // ---------------------------------------------------------------
    // Batched classifier wiring: `run_pipeline_batch` must call the
    // classifier extractor's batched path exactly once per cycle,
    // regardless of how many memories were drained — that's the whole
    // point of restructuring the cycle to drain a micro-batch first.
    // ---------------------------------------------------------------

    use brain_core::{
        MemoryId as TestMemoryId, MemoryKind, Salience, SessionId as TestSessionId,
        SpaceId as TestSpaceId,
    };
    use std::sync::Arc;

    #[test]
    fn classifier_progress_respects_queue_capacity_without_eviction() {
        let scope = |sequence| {
            ClassifierProgressScope::new(
                brain_core::NamespaceId::SYSTEM,
                TestSpaceId::from([1; 16]),
                TestMemoryId::pack(0, sequence, 0),
            )
        };
        let first = scope(101);
        let second = scope(102);
        let third = scope(103);
        let mut state = ClassifierProgressState::new(2);

        assert!(state.admit(first));
        assert!(state.admit(second));
        assert!(
            !state.admit(third),
            "new work must wait when progress slots are full"
        );
        assert!(state.reserved.contains(&first));
        assert!(state.reserved.contains(&second));

        state.release_reservation(first);
        assert!(
            state.admit(third),
            "released/removed work frees exactly one slot"
        );
        assert!(
            state.reserved.contains(&second),
            "sibling work remains admitted"
        );
        assert!(!state.admit(first), "the capacity remains bounded");

        state.complete(third);
        assert!(state.admit(first));
        assert_eq!(state.entries.len() + state.reserved.len(), 2);
    }

    #[test]
    fn classifier_progress_keeps_space_and_extractor_cursors_independent() {
        let memory_id = TestMemoryId::pack(0, 201, 0);
        let first_space = ClassifierProgressScope::new(
            brain_core::NamespaceId::SYSTEM,
            TestSpaceId::from([1; 16]),
            memory_id,
        );
        let second_space = ClassifierProgressScope::new(
            brain_core::NamespaceId::SYSTEM,
            TestSpaceId::from([2; 16]),
            memory_id,
        );
        let classifier_a = ExtractorId::from(31);
        let classifier_b = ExtractorId::from(32);
        let mut state = ClassifierProgressState::new(2);
        assert!(state.admit(first_space));
        assert!(state.admit(second_space));

        let cursor = |window| {
            ClassifyProgress::new(
                "shared memory",
                &["Person"],
                "test-model",
                0,
                window,
                Vec::new(),
                false,
            )
        };
        let seen = [classifier_a, classifier_b].into_iter().collect();
        let mut first_cursors = HashMap::new();
        first_cursors.insert(classifier_a, cursor(1));
        first_cursors.insert(classifier_b, cursor(2));
        let mut outcome = empty_pipeline_outcome();
        outcome.classifier_seen = seen;
        outcome.classifier_progress = first_cursors;
        state.reconcile(
            first_space,
            &mut outcome,
            0,
            crate::workers::extractor::RetryBackoff::default(),
        );

        let mut sibling_cursor = HashMap::new();
        sibling_cursor.insert(classifier_a, cursor(7));
        let mut sibling = empty_pipeline_outcome();
        sibling.classifier_seen.insert(classifier_a);
        sibling.classifier_progress = sibling_cursor;
        state.reconcile(
            second_space,
            &mut sibling,
            0,
            crate::workers::extractor::RetryBackoff::default(),
        );

        let snapshot = state
            .snapshot([first_space, second_space].into_iter())
            .cursors;
        assert_eq!(snapshot.len(), 3);
        assert_eq!(
            snapshot[&ClassifierProgressKey {
                scope: first_space,
                extractor_id: classifier_a
            }]
                .next_window(),
            1
        );
        assert_eq!(
            snapshot[&ClassifierProgressKey {
                scope: first_space,
                extractor_id: classifier_b
            }]
                .next_window(),
            2
        );
        assert_eq!(
            snapshot[&ClassifierProgressKey {
                scope: second_space,
                extractor_id: classifier_a
            }]
                .next_window(),
            7
        );

        outcome.classifier_completed.insert(classifier_a);
        state.reconcile(
            first_space,
            &mut outcome,
            0,
            crate::workers::extractor::RetryBackoff::default(),
        );
        let snapshot = state
            .snapshot([first_space, second_space].into_iter())
            .cursors;
        assert_eq!(snapshot.len(), 2);
        assert!(!snapshot.contains_key(&ClassifierProgressKey {
            scope: first_space,
            extractor_id: classifier_a
        }));
        assert!(snapshot.contains_key(&ClassifierProgressKey {
            scope: first_space,
            extractor_id: classifier_b
        }));
        assert!(snapshot.contains_key(&ClassifierProgressKey {
            scope: second_space,
            extractor_id: classifier_a
        }));
    }

    #[test]
    fn classifier_progress_prune_keeps_only_the_queued_space_owner() {
        let memory_id = TestMemoryId::pack(0, 202, 0);
        let first_space = ClassifierProgressScope::new(
            brain_core::NamespaceId::SYSTEM,
            TestSpaceId::from([3; 16]),
            memory_id,
        );
        let queued_owner = ClassifierProgressScope::new(
            brain_core::NamespaceId::SYSTEM,
            TestSpaceId::from([4; 16]),
            memory_id,
        );
        let classifier = ExtractorId::from(41);
        let mut state = ClassifierProgressState::new(2);
        let cursor = ClassifyProgress::new(
            "same id, separate space",
            &["Person"],
            "test-model",
            0,
            1,
            Vec::new(),
            false,
        );
        for scope in [first_space, queued_owner] {
            assert!(state.admit(scope));
            let mut outcome = empty_pipeline_outcome();
            outcome.classifier_seen.insert(classifier);
            outcome
                .classifier_progress
                .insert(classifier, cursor.clone());
            state.reconcile(
                scope,
                &mut outcome,
                0,
                crate::workers::extractor::RetryBackoff::default(),
            );
        }

        // This is the owner read from the queued memory's MEMORIES_TABLE row.
        state.retain_exact_owner(
            brain_core::NamespaceId::SYSTEM,
            memory_id,
            Some(queued_owner),
        );

        let snapshot = state
            .snapshot([first_space, queued_owner].into_iter())
            .cursors;
        assert_eq!(snapshot.len(), 1);
        assert!(!snapshot.contains_key(&ClassifierProgressKey {
            scope: first_space,
            extractor_id: classifier,
        }));
        assert!(snapshot.contains_key(&ClassifierProgressKey {
            scope: queued_owner,
            extractor_id: classifier,
        }));
    }

    fn test_classifier_budget() -> ClassifyBudget {
        ClassifyBudget::new(Instant::now() + Duration::from_secs(30), Arc::default())
    }

    fn make_mem(id_seq: u64, text: &str) -> CoreMemory {
        CoreMemory {
            source_context: None,
            id: TestMemoryId::pack(0, id_seq, 0),
            space: TestSpaceId::new(),
            session_id: TestSessionId(0),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            text: Some(text.into()),
            ingested_at: IngestedAt::from_commit_clock(0),
            last_accessed_at_unix_ms: 0,
        }
    }

    /// `run_pipeline_batch` must invoke the LLM tier with a populated
    /// `prior_tier_items` map after the classifier tier has produced
    /// entity mentions. This is the user-visible contract that lets
    /// the LLM anchor its prompt on canonical names — if the map is
    /// empty here, the LLM will re-extract or hallucinate.
    #[test]
    fn cycle_passes_classifier_entities_to_llm_extractor() {
        use brain_core::ExtractorKind;
        use brain_core::{ExtractorId as TestExtractorId, MemoryId};
        use brain_extractors::{
            EntityMention as TestEntityMention, ExtractedItem as TestExtractedItem,
            ExtractionFuture, ExtractionResult, Extractor as TestExtractor,
        };
        use std::collections::HashMap as TestHashMap;
        use std::sync::Mutex as StdMutex;

        // Classifier double that returns a fixed pair of entity mentions
        // so the LLM tier sees a known input.
        struct StubClassifier {
            id: TestExtractorId,
            name: String,
        }
        impl TestExtractor for StubClassifier {
            fn id(&self) -> TestExtractorId {
                self.id
            }
            fn kind(&self) -> ExtractorKind {
                ExtractorKind::Classifier
            }
            fn name(&self) -> &str {
                &self.name
            }
            fn run<'a>(
                &'a self,
                _ctx: &'a ExtractionContext<'a>,
                _mem: &'a CoreMemory,
            ) -> ExtractionFuture<'a> {
                Box::pin(async move {
                    let items = vec![
                        TestExtractedItem::EntityMention(TestEntityMention {
                            entity_type_qname: "fixture:Person".into(),
                            text: "Alice Wong".into(),
                            start: 0,
                            end: 10,
                            confidence: 0.95,
                            extractor_id: 7,
                        }),
                        TestExtractedItem::EntityMention(TestEntityMention {
                            entity_type_qname: "fixture:Organization".into(),
                            text: "Acme Corp".into(),
                            start: 20,
                            end: 29,
                            confidence: 0.93,
                            extractor_id: 7,
                        }),
                    ];
                    ExtractionResult::success(items, 0, 0)
                })
            }
        }

        // LLM double that snapshots `ctx.prior_tier_items` so the test
        // can assert exactly what the LLM tier observed.
        type SeenPriors = Arc<StdMutex<Option<TestHashMap<MemoryId, Vec<TestExtractedItem>>>>>;
        struct RecordingLlm {
            id: TestExtractorId,
            name: String,
            seen_priors: SeenPriors,
        }
        impl TestExtractor for RecordingLlm {
            fn id(&self) -> TestExtractorId {
                self.id
            }
            fn kind(&self) -> ExtractorKind {
                ExtractorKind::Llm
            }
            fn name(&self) -> &str {
                &self.name
            }
            fn run<'a>(
                &'a self,
                ctx: &'a ExtractionContext<'a>,
                _mem: &'a CoreMemory,
            ) -> ExtractionFuture<'a> {
                let snap = ctx
                    .prior_tier_items
                    .map(|m| m.iter().map(|(k, v)| (*k, v.clone())).collect());
                let store = self.seen_priors.clone();
                Box::pin(async move {
                    *store.lock().unwrap() = snap;
                    ExtractionResult::success(Vec::new(), 0, 0)
                })
            }
        }

        let seen = Arc::new(StdMutex::new(None));
        let classifier: Arc<dyn TestExtractor> = Arc::new(StubClassifier {
            id: TestExtractorId::from(101),
            name: "stub:classifier".into(),
        });
        let llm: Arc<dyn TestExtractor> = Arc::new(RecordingLlm {
            id: TestExtractorId::from(102),
            name: "stub:llm".into(),
            seen_priors: seen.clone(),
        });

        let mems = vec![make_mem(1, "Alice Wong works at Acme Corp.")];
        // The LLM double is declared under namespace `stub` (its qname is
        // `stub:llm`); the memory must be owned by `stub` for the
        // namespace-scoped selection to route to it.
        let mem_namespaces = vec!["stub".to_string(); mems.len()];

        let _ = futures_lite::future::block_on(run_pipeline_batch(
            vec![llm, classifier], // intentional reverse order — pipeline must reorder.
            &mems,
            &mem_namespaces,
            None,
            None,
            None,
            None,
            None,
            None,
            &ClassifierBatchState::default(),
            &test_classifier_budget(),
        ));

        let observed = seen.lock().unwrap().clone().expect(
            "LLM tier must have seen `prior_tier_items = Some(_)` after the classifier tier ran",
        );
        let mid = mems[0].id;
        let items = observed
            .get(&mid)
            .expect("classifier output for this memory must be in the prior-items map");
        assert_eq!(
            items.len(),
            2,
            "LLM tier must see exactly the two entities the classifier produced",
        );
        let surfaces: Vec<&str> = items
            .iter()
            .filter_map(|i| match i {
                TestExtractedItem::EntityMention(em) => Some(em.text.as_str()),
                _ => None,
            })
            .collect();
        assert!(surfaces.contains(&"Alice Wong"));
        assert!(surfaces.contains(&"Acme Corp"));
    }

    /// The worker's own default width is the resolved fan-out, not a literal
    /// this crate carries — a literal here was the figure a `cfg`-gated shim
    /// in the server crate forked 4× against.
    #[test]
    fn default_knobs_batch_size_matches_constant() {
        let k = ExtractorKnobs::default();
        assert_eq!(k.batch_size, brain_core::bounds::active().llm_fanout);
        assert_eq!(k.drain_per_cycle, DEFAULT_EXTRACTOR_DRAIN_PER_CYCLE);
    }

    fn bounds_with_inflight(inflight: usize) -> brain_core::bounds::MachineBounds {
        brain_core::bounds::MachineBounds {
            inflight_memories: inflight,
            ..brain_core::bounds::MachineBounds::default()
        }
    }

    /// The overlap window is counted in memories, so how many micro-batches a
    /// cycle may have in flight is the residency divided by the batch width.
    #[test]
    fn the_overlap_window_follows_the_resolved_residency() {
        assert_eq!(overlapped_batches(&bounds_with_inflight(64), 30), 2);
        assert_eq!(overlapped_batches(&bounds_with_inflight(64), 8), 8);
        assert_eq!(overlapped_batches(&bounds_with_inflight(8), 8), 1);
    }

    /// A cycle that launches no batch derives nothing from a queue that is not
    /// empty, so the window never falls to zero — not when the residency is
    /// narrower than one batch, and not on a batch width of zero.
    #[test]
    fn a_cycle_always_launches_at_least_one_micro_batch() {
        assert_eq!(overlapped_batches(&bounds_with_inflight(8), 30), 1);
        assert_eq!(overlapped_batches(&bounds_with_inflight(0), 8), 1);
        assert_eq!(overlapped_batches(&bounds_with_inflight(64), 0), 64);
    }

    #[test]
    fn llm_selection_replaces_system_with_own_namespace_extractor() {
        use std::collections::HashSet;
        // Two namespaces declare their own LLM extractor; `globex` doesn't.
        let owning: HashSet<&str> = ["brain", "acme"].into_iter().collect();

        // A memory in `acme` runs ONLY acme's extractor — the system default
        // is suppressed (kills the double cost).
        assert!(llm_extractor_effective_for("acme", "acme", &owning));
        assert!(!llm_extractor_effective_for("brain", "acme", &owning));

        // A memory in `globex` (no own extractor) falls back to the system
        // `brain` default; a user extractor from another namespace never
        // runs over it (no cross-tenant over-run).
        assert!(llm_extractor_effective_for("brain", "globex", &owning));
        assert!(!llm_extractor_effective_for("acme", "globex", &owning));

        // A memory in `brain` (the system namespace) runs the system default.
        assert!(llm_extractor_effective_for("brain", "brain", &owning));
        assert!(!llm_extractor_effective_for("acme", "brain", &owning));
    }

    /// End-to-end routing through `run_llm_tier_into`: a mixed-namespace
    /// batch must send each memory only to the LLM extractor(s) effective
    /// for its namespace — the system default runs solely over memories
    /// whose namespace has no own LLM extractor.
    #[test]
    fn run_llm_tier_routes_each_memory_to_its_namespace_extractor() {
        use brain_core::ExtractorId as TestExtractorId;
        use brain_core::ExtractorKind;
        use brain_extractors::{ExtractionFuture, ExtractionResult, Extractor as TestExtractor};
        use std::sync::Mutex as StdMutex;

        struct RecordingNsLlm {
            id: TestExtractorId,
            name: String,
            seen: Arc<StdMutex<Vec<u128>>>,
        }
        impl TestExtractor for RecordingNsLlm {
            fn id(&self) -> TestExtractorId {
                self.id
            }
            fn kind(&self) -> ExtractorKind {
                ExtractorKind::Llm
            }
            fn name(&self) -> &str {
                &self.name
            }
            fn run<'a>(
                &'a self,
                _ctx: &'a ExtractionContext<'a>,
                mem: &'a CoreMemory,
            ) -> ExtractionFuture<'a> {
                let seen = self.seen.clone();
                let id = mem.id.raw();
                Box::pin(async move {
                    seen.lock().unwrap().push(id);
                    ExtractionResult::success(Vec::new(), 0, 0)
                })
            }
        }

        let sys_seen = Arc::new(StdMutex::new(Vec::new()));
        let acme_seen = Arc::new(StdMutex::new(Vec::new()));
        let sys: Arc<dyn Extractor> = Arc::new(RecordingNsLlm {
            id: TestExtractorId::from(1),
            name: "brain:llm".into(),
            seen: sys_seen.clone(),
        });
        let acme: Arc<dyn Extractor> = Arc::new(RecordingNsLlm {
            id: TestExtractorId::from(2),
            name: "acme:llm".into(),
            seen: acme_seen.clone(),
        });

        // m0 owned by acme (own extractor → suppress system),
        // m1 by brain (system), m2 by globex (no own → system default).
        let mems = vec![
            make_mem(10, "acme memory"),
            make_mem(11, "brain memory"),
            make_mem(12, "globex memory"),
        ];
        let mem_namespaces = vec![
            "acme".to_string(),
            "brain".to_string(),
            "globex".to_string(),
        ];

        let empty_reg = ExtractorRegistry::new();
        let ctx = ExtractionContext {
            memory_namespaces: None,
            schema_version: 1,
            now_unix_nanos: 0,
            registry: &empty_reg,
            prior_tier_items: None,
            extractor_context: None,
            declared_entity_types: None,
            candidate_predicates: None,
            declared_kinds: None,
            entity_type_labels: None,
            llm_cache: None,
        };
        let mut outcomes: Vec<PipelineOutcome> = (0..mems.len())
            .map(|_| PipelineOutcome {
                classification: Default::default(),
                pattern_run: tier_status::ABSENT,
                classifier_progress: HashMap::new(),
                classifier_seen: HashSet::new(),
                classifier_completed: HashSet::new(),
                completed_tiers: HashMap::new(),
                provider: Default::default(),
                items: Vec::new(),
                pattern: tier_status::ABSENT,
                classifier: tier_status::ABSENT,
                llm: tier_status::ABSENT,
                pattern_audit: None,
                classifier_audit: None,
                llm_audit: None,
                failure_reason: None,
                llm_failure_class: ExtractionFailureClass::Unclassified,
                llm_cost_micro_usd: 0,
            })
            .collect();

        futures_lite::future::block_on(run_llm_tier_into(
            &[sys, acme],
            &ctx,
            &mems,
            &mem_namespaces,
            &mut outcomes,
        ));

        let m0 = mems[0].id.raw();
        let m1 = mems[1].id.raw();
        let m2 = mems[2].id.raw();

        let mut acme_ran = acme_seen.lock().unwrap().clone();
        acme_ran.sort_unstable();
        assert_eq!(
            acme_ran,
            vec![m0],
            "acme extractor runs over its own memory only"
        );

        let mut sys_ran = sys_seen.lock().unwrap().clone();
        sys_ran.sort_unstable();
        assert_eq!(
            sys_ran,
            vec![m1, m2],
            "system default covers brain + the ownerless globex memory, and is suppressed for acme",
        );

        // Every memory's LLM tier byte records a run.
        for o in &outcomes {
            assert_eq!(o.llm, tier_status::RAN);
        }
    }

    // ---------------------------------------------------------------------
    // §3c's subject column and §12a's tier inheritance.
    // ---------------------------------------------------------------------

    /// A zero embedder: the apply pass needs one, and nothing here asserts
    /// about vectors.
    struct __ZeroEmbed;
    impl brain_embed::Dispatcher for __ZeroEmbed {
        fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0; brain_embed::VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0; brain_embed::VECTOR_DIM]; t.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0xCD; 16]
        }
    }

    fn subject_tier_scope(
        ctx: &WorkerContext,
        metadata: &MetadataStore,
    ) -> brain_metadata::RowScope {
        __upload_schema_scope(
            ctx,
            metadata,
            "namespace fixture\ndefine entity_type Person {}",
            "fixture",
        )
    }

    /// Two cited entity mentions and one statement about their relationship.
    fn subject_tier_outcome(who: &str, whom: &str, classifier: u32) -> (String, PipelineOutcome) {
        use brain_core::StatementKind;
        use brain_extractors::StatementMention;
        let source = format!("{who} is managed by {whom}.");
        let mention = |text: &str, start: usize| {
            ExtractedItem::EntityMention(EntityMention {
                entity_type_qname: "fixture:Person".into(),
                text: text.into(),
                start,
                end: start + text.len(),
                confidence: 0.95,
                extractor_id: classifier,
            })
        };
        let outcome = PipelineOutcome {
            classification: Default::default(),
            pattern_run: tier_status::ABSENT,
            classifier_progress: HashMap::new(),
            classifier_seen: HashSet::new(),
            classifier_completed: HashSet::new(),
            completed_tiers: HashMap::new(),
            provider: Default::default(),
            items: vec![
                mention(who, 0),
                mention(whom, who.len() + " is managed by ".len()),
                ExtractedItem::StatementMention(StatementMention {
                    kind: StatementKind::Fact.as_u8(),
                    subject_text: Some(who.into()),
                    subject_is_memory: false,
                    predicate_qname: "fixture:managed_by".into(),
                    object_text: Some(whom.into()),
                    confidence: 0.9,
                    extractor_id: 3,
                    is_stateful: false,
                    object_is_entity: false,
                    event_at_unix_nanos: None,
                    subject_is_self: false,
                    retract: false,
                }),
            ],
            pattern: tier_status::ABSENT,
            classifier: tier_status::ABSENT,
            llm: tier_status::RAN,
            pattern_audit: None,
            classifier_audit: None,
            llm_audit: None,
            failure_reason: None,
            llm_failure_class: ExtractionFailureClass::Unclassified,
            llm_cost_micro_usd: 0,
        };
        (source, outcome)
    }

    /// §12a: "A statement extracted from `REPORTED` text WOULD BE
    /// `REPORTED`." It is, and the tier on the statement row is the
    /// assertion — a memory the application marked third-party cannot yield
    /// an `OBSERVED` claim, which is the raise through extraction §12a names
    /// as the attack the inheritance rule exists to stop.
    ///
    /// Two memories at two tiers in one run, because a single tier cannot
    /// distinguish the rule from a new constant: the statement's tier has to
    /// track the memory it was extracted from.
    #[test]
    fn a_memory_written_reported_yields_reported_statements() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_core::{MemoryId, TrustTier};
        use brain_metadata::entity::ops::entity_lookup_by_name_tag;
        use brain_metadata::statement::{statement_list, StatementListFilter};

        use crate::context::WorkerContext;

        let tempdir = tempfile::tempdir().unwrap();
        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(__ZeroEmbed) as Arc<dyn brain_embed::Dispatcher>,
        );
        let metadata = fx.tenant.clone();
        let ops =
            Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);
        let scope = subject_tier_scope(&ctx, &metadata);
        let classifier = fixture_classifier_id(&metadata);

        let subject = brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
        let reported_mem = MemoryId::pack(scope.namespace_id, 1, 1);
        let asserted_mem = MemoryId::pack(scope.namespace_id, 2, 1);
        __seed_memory_row_as(&metadata, reported_mem, scope, subject, TrustTier::Reported);
        __seed_memory_row_as(&metadata, asserted_mem, scope, subject, TrustTier::Asserted);

        let (text, out) = subject_tier_outcome("Priya", "Dana", classifier);
        set_cited_text(&metadata, reported_mem, &text);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, reported_mem, &out))
            .expect("apply over the REPORTED memory");
        let (text, out2) = subject_tier_outcome("Mina", "Kofi", classifier);
        set_cited_text(&metadata, asserted_mem, &text);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, asserted_mem, &out2))
            .expect("apply over the ASSERTED memory");

        let rtxn = metadata.read_txn().unwrap();
        let tier_of = |name: &str| {
            let e = entity_lookup_by_name_tag(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                __person_in(&rtxn, scope),
                name,
            )
            .unwrap()
            .unwrap_or_else(|| panic!("{name} created by the apply pass"));
            let rows = statement_list(
                &rtxn,
                scope,
                &StatementListFilter {
                    subject: Some(e),
                    ..StatementListFilter::default()
                },
            )
            .unwrap();
            assert_eq!(rows.len(), 1, "{name} must have exactly one claim");
            rows[0].tier
        };

        assert_eq!(
            tier_of("Priya"),
            TrustTier::Reported,
            "a claim extracted from REPORTED text must be REPORTED; OBSERVED here is the raise \
             through extraction §12a exists to stop"
        );
        assert_eq!(
            tier_of("Mina"),
            TrustTier::Asserted,
            "the tier is the MIN over the evidence, so an ASSERTED memory yields ASSERTED — not \
             a constant the extractor chose"
        );
    }

    /// §3c: "A first-party write names itself." The mention carrying a
    /// spelling is filed under the subject of the memory that supplied it,
    /// and a second writer's under a different one — so destroying one
    /// subject's data key reaches that subject's spellings and leaves the
    /// other's readable.
    ///
    /// The missing column cost exactly this: with no subject on the memory
    /// row there was nothing to file a mention under, so the extractor wrote
    /// none at all.
    #[test]
    fn a_first_party_mention_is_filed_under_that_writers_own_subject() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_core::{MemoryId, TrustTier};
        use brain_metadata::entity::ops::{entity_lookup_by_name_tag, entity_mentions};
        use brain_metadata::tables::entity_mention::SubjectId;

        use crate::context::WorkerContext;

        let alice = SubjectId::from_bytes([0xA1; 16]);
        let bob = SubjectId::from_bytes([0xB2; 16]);

        let tempdir = tempfile::tempdir().unwrap();
        let fx = crate::test_support::shard_fixture_admitting(
            tempdir.path(),
            Arc::new(__ZeroEmbed) as Arc<dyn brain_embed::Dispatcher>,
            &[alice, bob],
        );
        let metadata = fx.tenant.clone();
        let ops =
            Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);
        let scope = subject_tier_scope(&ctx, &metadata);
        let classifier = fixture_classifier_id(&metadata);

        let alices_mem = MemoryId::pack(scope.namespace_id, 11, 1);
        let bobs_mem = MemoryId::pack(scope.namespace_id, 12, 1);
        __seed_memory_row_as(&metadata, alices_mem, scope, alice, TrustTier::Asserted);
        __seed_memory_row_as(&metadata, bobs_mem, scope, bob, TrustTier::Asserted);

        let (text, outcome) = subject_tier_outcome("Priya", "Dana", classifier);
        set_cited_text(&metadata, alices_mem, &text);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, alices_mem, &outcome))
            .expect("apply over alice's memory");
        let (text, outcome) = subject_tier_outcome("Mina", "Kofi", classifier);
        set_cited_text(&metadata, bobs_mem, &text);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, bobs_mem, &outcome))
            .expect("apply over bob's memory");

        let keys = {
            use brain_metadata::tables::entity_mention::{InMemoryEntityKeys, KEY_LEN};
            let mut k = InMemoryEntityKeys::new([0x5A; KEY_LEN]);
            for s in [alice, bob] {
                let mut dk = [0u8; KEY_LEN];
                dk[..16].copy_from_slice(&s.to_bytes());
                k.admit_subject(s, dk);
            }
            k
        };
        let rtxn = metadata.read_txn().unwrap();
        let subjects_of = |name: &str| -> Vec<SubjectId> {
            let e = entity_lookup_by_name_tag(&rtxn, &keys, scope, __person_in(&rtxn, scope), name)
                .unwrap()
                .unwrap_or_else(|| panic!("{name} created by the apply pass"));
            entity_mentions(&rtxn, e)
                .unwrap()
                .into_iter()
                .filter_map(|m| m.subject())
                .collect()
        };

        assert_eq!(
            subjects_of("Priya"),
            vec![alice],
            "the spelling alice's memory supplied must be filed under alice"
        );
        assert_eq!(
            subjects_of("Mina"),
            vec![bob],
            "the spelling bob's memory supplied must be filed under bob"
        );
        // The property that matters: one erasure reaches one subject's
        // spellings. Alice's mention set and bob's share no subject, so
        // destroying alice's data key leaves bob's spelling readable.
        assert!(
            !subjects_of("Priya").contains(&bob) && !subjects_of("Mina").contains(&alice),
            "two writers' spellings under one subject puts both beyond the reach of either erasure"
        );
    }

    /// A write that named no end user leaves a memory with no subject, and
    /// the typed-graph half of its extraction is refused rather than filed
    /// under the delegating credential, which would put every end user's
    /// spellings on one identity.
    ///
    /// The refusal says so: the audit row carries the reason, so a skipped
    /// extraction is a stated fact rather than a silent absence.
    #[test]
    fn a_write_naming_no_subject_is_refused_and_the_refusal_says_so() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_core::{EntityType, MemoryId, TrustTier};
        use brain_metadata::entity::ops::entity_lookup_by_name_tag;

        use crate::context::WorkerContext;

        let tempdir = tempfile::tempdir().unwrap();
        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(__ZeroEmbed) as Arc<dyn brain_embed::Dispatcher>,
        );
        let metadata = fx.tenant.clone();
        let ops =
            Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);

        // What a delegated ENCODE leaves: OBSERVED by construction (§12a),
        // and naming no end user.
        let delegated_mem = MemoryId::pack(0, 21, 1);
        {
            use brain_core::{MemoryKind, SessionId};
            use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
            let row = MemoryMetadata::new_active(
                delegated_mem,
                __ts().namespace(),
                __ts().space(),
                SessionId(0),
                0,
                0,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0u8; 16],
                1.0,
                0,
                0,
            );
            let wtxn = metadata.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
                t.insert(&delegated_mem.to_be_bytes(), &row).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let (_, outcome) = subject_tier_outcome("Priya", "Dana", fixture_classifier_id(&metadata));
        let got =
            futures_lite::future::block_on(apply_outcome(&worker, &ctx, delegated_mem, &outcome))
                .expect("apply must report a skip, not an error");

        assert_eq!(
            got.status_byte,
            pipeline_status::SKIPPED,
            "an extraction with no subject to attribute to must report SKIPPED"
        );
        assert_eq!(
            got.reason, NO_MENTION_SUBJECT,
            "the refusal must name its cause"
        );
        assert!(
            got.reason.contains("names no subject"),
            "the reason must say the source memory names no subject: {}",
            got.reason
        );
        assert_eq!(
            got.counts.entities, 0,
            "no entity may be written under a stand-in subject"
        );

        let rtxn = metadata.read_txn().unwrap();
        assert!(
            entity_lookup_by_name_tag(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                __ts(),
                EntityType::PERSON_ID,
                "Priya",
            )
            .unwrap()
            .is_none(),
            "a subjectless extraction must leave the entity graph untouched"
        );
    }

    /// Open-vocab apply is axis-faithful: an extracted item is written on
    /// the axis the extractor chose, never re-axised. A `StatementMention`
    /// becomes a statement (its predicate coined on the fly — predicates are
    /// an open vocabulary) and a `RelationMention` becomes a relation (its
    /// relation_type coined best-effort). Nothing is dropped to a wildcard
    /// sink and nothing is silently flipped across axes; the grounded read
    /// reconciles related concepts semantically at query time. Verified
    /// end-to-end through `apply_outcome`, reading the rows back.
    #[test]
    fn apply_writes_extracted_items_on_their_emitted_axis() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_core::{MemoryId, StatementKind};
        use brain_embed::{Dispatcher, VECTOR_DIM};

        use brain_metadata::entity::ops::entity_lookup_by_name_tag;
        use brain_metadata::relation::ops::{relation_list_from, RelationListFilter};
        use brain_metadata::relation::types::relation_type_intern_or_get;
        use brain_metadata::schema::predicate::predicate_intern_or_get;
        use brain_metadata::statement::{statement_list, StatementListFilter};

        use brain_extractors::{RelationMention, StatementMention};

        use crate::context::WorkerContext;

        struct ZeroDispatcher;
        impl Dispatcher for ZeroDispatcher {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xCD; 16]
            }
        }

        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        );
        // The store the sweep reaches, not the shard store.
        let metadata = fx.tenant.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };

        let scope = __upload_schema_scope(
            &ctx,
            &metadata,
            "namespace fixture\ndefine entity_type Person {}\ndefine entity_type Organization {}",
            "fixture",
        );
        let txn = metadata.write_txn().unwrap();
        let person =
            brain_metadata::test_support::fixture_entity_type(&txn, scope.namespace_id, "Person");
        brain_metadata::test_support::fixture_entity_type(&txn, scope.namespace_id, "Organization");
        brain_metadata::relation::types::relation_type_intern(
            &txn,
            brain_metadata::DeclScope::base("fixture"),
            "managed_by",
            None,
            None,
            brain_core::Cardinality::ManyToOne,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        txn.commit().unwrap();
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);

        let source = "Priya reports to Dana and partners with Acme. Veyrana's kids like dinosaurs.";
        let classifier = fixture_classifier_id(&metadata);
        let mention = |text: &str, qn: &str| {
            let start = source.find(text).unwrap();
            ExtractedItem::EntityMention(EntityMention {
                entity_type_qname: qn.into(),
                text: text.into(),
                start,
                end: start + text.len(),
                confidence: 0.95,
                extractor_id: classifier,
            })
        };
        let outcome = PipelineOutcome {
            classification: Default::default(),
            pattern_run: tier_status::ABSENT,
            classifier_progress: HashMap::new(),
            classifier_seen: HashSet::new(),
            classifier_completed: HashSet::new(),
            completed_tiers: HashMap::new(),
            provider: Default::default(),
            items: vec![
                mention("Priya", "fixture:Person"),
                mention("Dana", "fixture:Person"),
                mention("Acme", "fixture:Organization"),
                mention("Veyrana's kids", "fixture:Person"),
                // Emitted as a statement with an open predicate. Even though
                // `fixture:managed_by` also exists as a relation type,
                // open-vocab apply is axis-faithful: it writes the statement
                // (coining the managed_by predicate), it does not re-axis it
                // into a relation.
                ExtractedItem::StatementMention(StatementMention {
                    kind: StatementKind::Fact.as_u8(),
                    subject_text: Some("Priya".into()),
                    subject_is_memory: false,
                    predicate_qname: "fixture:managed_by".into(),
                    object_text: Some("Dana".into()),
                    confidence: 0.9,
                    extractor_id: 3,
                    is_stateful: false,
                    object_is_entity: false,
                    event_at_unix_nanos: None,
                    subject_is_self: false,
                    retract: false,
                }),
                // Emitted as a `kind=Relation` StatementMention whose object is
                // an entity (Priya -> Acme). An entity↔entity link is a graph
                // edge, so apply routes it into the relations table (coining the
                // `partner_of` relation_type) rather than persisting it as a
                // kind=Relation statement, which would leave the typed-edge
                // traversal + cardinality enforcement dead.
                ExtractedItem::StatementMention(StatementMention {
                    kind: statement_kind_to_byte(StatementKind::Relation),
                    subject_text: Some("Priya".into()),
                    subject_is_memory: false,
                    predicate_qname: "brain:partner_of".into(),
                    object_text: Some("Acme".into()),
                    confidence: 0.9,
                    extractor_id: 3,
                    is_stateful: false,
                    object_is_entity: true,
                    event_at_unix_nanos: None,
                    subject_is_self: false,
                    retract: false,
                }),
                // Emitted as a relation. `brain:member_of` is not a seeded
                // relation_type, but open-vocab apply coins it best-effort and
                // writes the relation Priya -> Acme, rather than dropping the
                // row or flipping it into a statement.
                ExtractedItem::RelationMention(RelationMention {
                    relation_type_qname: "brain:member_of".into(),
                    subject_text: "Priya".into(),
                    object_text: "Acme".into(),
                    confidence: 0.9,
                    extractor_id: 3,
                }),
                // The schema declares the kind of this predicate.
                ExtractedItem::StatementMention(StatementMention {
                    kind: statement_kind_to_byte(StatementKind::Fact),
                    subject_text: Some("Veyrana's kids".into()),
                    subject_is_memory: false,
                    predicate_qname: "brain:likes".into(),
                    object_text: Some("dinosaurs".into()),
                    confidence: 0.9,
                    extractor_id: 3,
                    is_stateful: false,
                    object_is_entity: false,
                    event_at_unix_nanos: None,
                    subject_is_self: false,
                    retract: false,
                }),
                // This subject has no classifier evidence.
                ExtractedItem::StatementMention(StatementMention {
                    kind: StatementKind::Fact.as_u8(),
                    subject_text: Some("they".into()),
                    subject_is_memory: false,
                    predicate_qname: "brain:likes".into(),
                    object_text: Some("noise".into()),
                    confidence: 0.9,
                    extractor_id: 3,
                    is_stateful: false,
                    object_is_entity: false,
                    event_at_unix_nanos: None,
                    subject_is_self: false,
                    retract: false,
                }),
            ],
            pattern: tier_status::ABSENT,
            classifier: tier_status::ABSENT,
            llm: tier_status::RAN,
            pattern_audit: None,
            classifier_audit: None,
            llm_audit: None,
            failure_reason: None,
            llm_failure_class: ExtractionFailureClass::Unclassified,
            llm_cost_micro_usd: 0,
        };

        let memory_id = MemoryId::pack(scope.namespace_id, 1, 1);
        __seed_memory_row(&metadata, memory_id, scope);
        set_cited_text(&metadata, memory_id, source);
        let _ = futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        // Resolve the ids the apply pass coined. managed_by was written as a
        // predicate (the StatementMention axis); member_of was written as a
        // relation_type (the RelationMention axis). intern_or_get is
        // idempotent by qname, so it returns the rows the apply pass produced.
        let (managed_by_pred, member_of_rt) = {
            let wtxn = metadata.write_txn().unwrap();
            let p = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("fixture"),
                "managed_by",
                0,
                0,
            )
            .unwrap();
            let r = relation_type_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "member_of",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            (p, r)
        };

        let rtxn = metadata.read_txn().unwrap();
        let priya = entity_lookup_by_name_tag(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            person,
            "Priya",
        )
        .unwrap()
        .expect("Priya created during apply pass 1");

        // (a) The managed_by StatementMention is written as a *statement* on the
        // coined managed_by predicate — axis-faithful, not flipped to a relation.
        let stmts = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(priya),
                predicate: Some(managed_by_pred),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(
            stmts.len(),
            1,
            "managed_by StatementMention must persist as a statement"
        );
        assert_eq!(stmts[0].predicate, managed_by_pred);

        // (b) The member_of RelationMention is written as a *relation* on the
        // coined member_of relation_type — axis-faithful, not flipped to a
        // statement and not dropped.
        let rels = relation_list_from(
            &rtxn,
            scope,
            priya,
            &RelationListFilter {
                relation_type: Some(member_of_rt),
                ..RelationListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(
            rels.len(),
            1,
            "member_of RelationMention must persist as a relation"
        );
        assert_eq!(rels[0].relation_type, member_of_rt);

        // (b') A `kind=Relation` StatementMention with an entity object is an
        // entity↔entity link: it must persist as a *relation* on a coined
        // relation_type, never as a kind=Relation statement.
        let (partner_pred, partner_rt) = {
            let wtxn = metadata.write_txn().unwrap();
            let p = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "partner_of",
                0,
                0,
            )
            .unwrap();
            let r = relation_type_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "partner_of",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            (p, r)
        };
        let partner_rels = relation_list_from(
            &rtxn,
            scope,
            priya,
            &RelationListFilter {
                relation_type: Some(partner_rt),
                ..RelationListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(
            partner_rels.len(),
            1,
            "kind=Relation StatementMention with an entity object must persist as a relation"
        );
        assert_eq!(partner_rels[0].relation_type, partner_rt);
        let partner_stmts = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(priya),
                predicate: Some(partner_pred),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert!(
            partner_stmts.is_empty(),
            "entity↔entity link must not also persist as a statement"
        );

        // A cited subject keeps its fact under the schema-declared kind.
        let likes_id = {
            let wtxn = metadata.write_txn().unwrap();
            let p = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "likes",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            p
        };
        let kids = brain_metadata::entity_resolve_canonical_all_types(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            "Veyrana's kids",
        )
        .unwrap();
        assert_eq!(kids.len(), 1, "the cited subject should resolve once");
        let kids_stmts = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(kids[0]),
                predicate: Some(likes_id),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(kids_stmts.len(), 1, "the cited subject’s fact must persist");
        assert!(
            brain_metadata::entity_resolve_canonical_all_types(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                "they"
            )
            .unwrap()
            .is_empty(),
            "a subject without entity evidence must stay unresolved"
        );
    }

    /// Accuracy + domain/language generality through `apply_outcome`:
    /// - a non-ASCII predicate persists (open-vocab, no per-memory abort),
    /// - one un-anchorable triple (pronoun subject) is skipped + counted while
    ///   every other item in the SAME memory still lands (per-item skip),
    /// - an entity-subject Event with no timestamp persists AS an Event
    ///   (event_at = None) — the reader answers "when" from the memory time,
    ///   so a dateless action keeps its Time slot instead of being flattened,
    ///   (requires the data model to accept an Event with no event_at),
    /// - an entity relation persists when both endpoints are cited.
    #[test]
    fn apply_is_domain_agnostic_and_lossless() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_core::{MemoryId, StatementKind};
        use brain_embed::{Dispatcher, VECTOR_DIM};

        use brain_metadata::entity::ops::entity_lookup_by_name_tag;
        use brain_metadata::relation::ops::{relation_list_from, RelationListFilter};
        use brain_metadata::relation::types::relation_type_intern_or_get;
        use brain_metadata::schema::predicate::predicate_intern_or_get;
        use brain_metadata::statement::{statement_list, StatementListFilter};

        use brain_extractors::{RelationMention, StatementMention};

        use crate::context::WorkerContext;

        struct ZeroDispatcher;
        impl Dispatcher for ZeroDispatcher {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xCD; 16]
            }
        }

        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        );
        // The store the sweep reaches, not the shard store.
        let metadata = fx.tenant.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let scope = __fixture_scope(&ctx, &metadata);
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);

        let source = "李明 collaborates with Vem, works with warfarin and traveled to Shanghai.";
        let classifier = fixture_classifier_id(&metadata);
        let mention = |text: &str, qn: &str| {
            let start = source.find(text).unwrap();
            ExtractedItem::EntityMention(EntityMention {
                entity_type_qname: qn.into(),
                text: text.into(),
                start,
                end: start + text.len(),
                confidence: 0.95,
                extractor_id: classifier,
            })
        };
        let stmt = |subject: &str, predicate: &str, object: &str, kind: StatementKind| {
            ExtractedItem::StatementMention(StatementMention {
                // Wire convention (core byte + 1) — the same byte the LLM tier
                // emits and `statement_kind_from_byte` decodes.
                kind: statement_kind_to_byte(kind),
                subject_text: Some(subject.into()),
                subject_is_memory: false,
                predicate_qname: predicate.into(),
                object_text: Some(object.into()),
                confidence: 0.9,
                extractor_id: 3,
                is_stateful: false,
                object_is_entity: false,
                event_at_unix_nanos: None,
                subject_is_self: false,
                retract: false,
            })
        };
        let outcome = PipelineOutcome {
            classification: Default::default(),
            pattern_run: tier_status::ABSENT,
            classifier_progress: HashMap::new(),
            classifier_seen: HashSet::new(),
            classifier_completed: HashSet::new(),
            completed_tiers: HashMap::new(),
            provider: Default::default(),
            items: vec![
                mention("李明", "fixture:Person"),
                mention("Vem", "fixture:Person"),
                // Non-ASCII, open-vocab predicate — must persist, must not abort
                // the whole memory.
                stmt("李明", "brain:作用于", "warfarin", StatementKind::Fact),
                // Entity-subject Event with no event time — must persist AS an
                // Event (event_at = None), keeping its Time slot for the read-path
                // memory-time fallback.
                stmt(
                    "李明",
                    "brain:traveled_to",
                    "Shanghai",
                    StatementKind::Event,
                ),
                // An unresolved subject leaves the other candidates eligible.
                stmt("they", "brain:likes", "noise", StatementKind::Fact),
                // Both endpoints have classifier evidence.
                ExtractedItem::RelationMention(RelationMention {
                    relation_type_qname: "brain:collaborates_with".into(),
                    subject_text: "李明".into(),
                    object_text: "Vem".into(),
                    confidence: 0.9,
                    extractor_id: 3,
                }),
            ],
            pattern: tier_status::ABSENT,
            classifier: tier_status::ABSENT,
            llm: tier_status::RAN,
            pattern_audit: None,
            classifier_audit: None,
            llm_audit: None,
            failure_reason: None,
            llm_failure_class: ExtractionFailureClass::Unclassified,
            llm_cost_micro_usd: 0,
        };

        let memory_id = MemoryId::pack(0, 1, 1);
        __seed_memory_row(&metadata, memory_id, scope);
        set_cited_text(&metadata, memory_id, source);
        let applied =
            futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
                .expect("apply_outcome must not error on per-item problems");
        // Two entity-subject statements landed (作用于 + traveled_to-as-Fact);
        // the pronoun triple did not.
        assert_eq!(applied.counts.statements, 2, "both real facts must persist");
        assert_eq!(
            applied.counts.relations, 1,
            "a relation with cited endpoints must persist"
        );

        let (zuoyongyu, traveled_to, collaborates) = {
            let wtxn = metadata.write_txn().unwrap();
            let a = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "作用于",
                0,
                0,
            )
            .unwrap();
            let b = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "traveled_to",
                0,
                0,
            )
            .unwrap();
            let c = relation_type_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "collaborates_with",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            (a, b, c)
        };

        let rtxn = metadata.read_txn().unwrap();
        let liming = entity_lookup_by_name_tag(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            __person_in(&rtxn, scope),
            "李明",
        )
        .unwrap()
        .expect("李明 minted in pass 1");

        // Non-ASCII predicate statement persisted.
        let zuo = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(liming),
                predicate: Some(zuoyongyu),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(zuo.len(), 1, "non-ASCII predicate fact must persist");
        // The claim belongs to the subject whose memory asserted it: the one
        // the seeded memory row names.
        assert_eq!(
            zuo[0].asserted_by,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            "an extracted claim must carry its source memory's subject"
        );

        // Event-with-no-timestamp persisted AS an Event, event_at = None.
        let trav = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(liming),
                predicate: Some(traveled_to),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(trav.len(), 1, "dateless Event must persist, not drop");
        assert_eq!(
            trav[0].kind,
            StatementKind::Event,
            "entity-subject action stays an Event even without a timestamp"
        );
        assert_eq!(
            trav[0].event_at_unix_nanos, None,
            "no distinct date resolved; the reader supplies the memory-time fallback"
        );

        // The cited endpoint is available to the relation.
        assert!(
            !brain_metadata::entity_resolve_canonical_all_types(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                "Vem"
            )
            .unwrap()
            .is_empty(),
            "the cited endpoint must resolve"
        );
        let rels = relation_list_from(
            &rtxn,
            scope,
            liming,
            &RelationListFilter {
                relation_type: Some(collaborates),
                ..RelationListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(
            rels.len(),
            1,
            "a relation with cited endpoints must persist"
        );

        // An unresolved subject is counted.
        assert!(
            brain_metadata::entity_resolve_canonical_all_types(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                "they"
            )
            .unwrap()
            .is_empty(),
            "a subject without entity evidence must stay unresolved"
        );
        let dropped = worker.metrics().snapshot().apply_dropped_total;
        assert!(
            dropped.get("subject_unresolved").copied().unwrap_or(0) >= 1,
            "an unresolved subject must be counted: {dropped:?}"
        );
    }

    /// Object axis (#1) + entity-subject event time (#2):
    /// - an entity object with classifier evidence links as an `Entity` object;
    /// - a literal object stays a text `Value` (never minted as junk);
    /// - an entity-subject Event WITH a resolved time persists as an Event
    ///   carrying `event_at`; one WITHOUT a time stays an Event with
    ///   `event_at = None` (answered via the read-path memory-time fallback).
    #[test]
    fn apply_object_axis_and_event_time() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_core::{MemoryId, StatementKind, StatementObject};
        use brain_embed::{Dispatcher, VECTOR_DIM};

        use brain_metadata::entity::ops::entity_lookup_by_name_tag;
        use brain_metadata::schema::predicate::predicate_intern_or_get;
        use brain_metadata::statement::{statement_list, StatementListFilter};

        use brain_extractors::StatementMention;

        use crate::context::WorkerContext;

        struct ZeroDispatcher;
        impl Dispatcher for ZeroDispatcher {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xCD; 16]
            }
        }

        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        );
        // The store the sweep reaches, not the shard store.
        let metadata = fx.tenant.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let scope = __fixture_scope(&ctx, &metadata);
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);

        let source = "Alice traveled to Tokyo, visited Berlin, likes blue and ran a charity race.";
        let classifier = fixture_classifier_id(&metadata);
        let mention = |text: &str| {
            let start = source.find(text).unwrap();
            ExtractedItem::EntityMention(EntityMention {
                entity_type_qname: "fixture:Person".into(),
                text: text.into(),
                start,
                end: start + text.len(),
                confidence: 0.95,
                extractor_id: classifier,
            })
        };
        #[allow(clippy::too_many_arguments)]
        let stmt = |predicate: &str,
                    object: &str,
                    object_is_entity: bool,
                    kind: StatementKind,
                    event_at: Option<u64>| {
            ExtractedItem::StatementMention(StatementMention {
                kind: statement_kind_to_byte(kind),
                subject_text: Some("Alice".into()),
                subject_is_memory: false,
                predicate_qname: predicate.into(),
                object_text: Some(object.into()),
                confidence: 0.9,
                extractor_id: 3,
                is_stateful: false,
                object_is_entity,
                event_at_unix_nanos: event_at,
                subject_is_self: false,
                retract: false,
            })
        };
        const T: u64 = 1_577_836_800_000_000_000; // 2020-01-01
        let outcome = PipelineOutcome {
            classification: Default::default(),
            pattern_run: tier_status::ABSENT,
            classifier_progress: HashMap::new(),
            classifier_seen: HashSet::new(),
            classifier_completed: HashSet::new(),
            completed_tiers: HashMap::new(),
            provider: Default::default(),
            items: vec![
                mention("Alice"),
                mention("Tokyo"),
                mention("Berlin"),
                // A cited entity object and a resolved event time.
                stmt(
                    "brain:traveled_to",
                    "Tokyo",
                    true,
                    StatementKind::Event,
                    Some(T),
                ),
                // Literal object → stays a text Value, never minted as an entity.
                stmt(
                    "brain:favorite_color",
                    "blue",
                    false,
                    StatementKind::Fact,
                    None,
                ),
                // Event WITHOUT a time → stays an Event (event_at = None),
                // keeping its Time slot for the read-path memory-time fallback.
                stmt("brain:visited", "Berlin", true, StatementKind::Event, None),
                // Reified time slot: the tier emitted this fact as a plain Fact
                // but resolved an event date for it. The entity statement must
                // OWN that time — promoted to Event carrying event_at, not
                // orphaned to a memory-subject occurred_at row.
                stmt(
                    "brain:ran",
                    "charity race",
                    false,
                    StatementKind::Fact,
                    Some(T),
                ),
            ],
            pattern: tier_status::ABSENT,
            classifier: tier_status::ABSENT,
            llm: tier_status::RAN,
            pattern_audit: None,
            classifier_audit: None,
            llm_audit: None,
            failure_reason: None,
            llm_failure_class: ExtractionFailureClass::Unclassified,
            llm_cost_micro_usd: 0,
        };

        let memory_id = MemoryId::pack(0, 1, 1);
        __seed_memory_row(&metadata, memory_id, scope);
        set_cited_text(&metadata, memory_id, source);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let (traveled_to, favorite_color, visited, ran) = {
            let wtxn = metadata.write_txn().unwrap();
            let a = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "traveled_to",
                0,
                0,
            )
            .unwrap();
            let b = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "favorite_color",
                0,
                0,
            )
            .unwrap();
            let c = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "visited",
                0,
                0,
            )
            .unwrap();
            let d = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "ran",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            (a, b, c, d)
        };
        let rtxn = metadata.read_txn().unwrap();
        let alice = entity_lookup_by_name_tag(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            __person_in(&rtxn, scope),
            "Alice",
        )
        .unwrap()
        .expect("Alice minted");
        let one = |pred| {
            let v = statement_list(
                &rtxn,
                scope,
                &StatementListFilter {
                    subject: Some(alice),
                    predicate: Some(pred),
                    ..StatementListFilter::default()
                },
            )
            .unwrap();
            assert_eq!(
                v.len(),
                1,
                "expected exactly one statement for the predicate"
            );
            v.into_iter().next().unwrap()
        };

        // #2: Event with a time persists as an Event carrying event_at.
        let trav = one(traveled_to);
        assert_eq!(
            trav.kind,
            StatementKind::Event,
            "kept as Event (has a time)"
        );
        assert_eq!(trav.event_at_unix_nanos, Some(T), "event_at plumbed");
        // #1: the flagged entity object (Tokyo) is minted + linked as an Entity.
        assert!(
            matches!(trav.object, StatementObject::Entity(_)),
            "flagged entity object must be an Entity ref, got {:?}",
            trav.object
        );
        assert!(
            !brain_metadata::entity_resolve_canonical_all_types(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                "Tokyo"
            )
            .unwrap()
            .is_empty(),
            "object entity 'Tokyo' must be minted"
        );

        // #1: a literal object stays a text Value and is NOT minted.
        let fav = one(favorite_color);
        assert!(
            matches!(fav.object, StatementObject::Value(_)),
            "literal object must stay a Value, got {:?}",
            fav.object
        );
        assert!(
            brain_metadata::entity_resolve_canonical_all_types(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                "blue"
            )
            .unwrap()
            .is_empty(),
            "literal 'blue' must NOT be minted as an entity"
        );

        // #2: an Event with no time stays an Event (event_at = None) and still
        // persists (and its flagged entity object is still minted/linked).
        let vis = one(visited);
        assert_eq!(
            vis.kind,
            StatementKind::Event,
            "timeless action stays an Event, keeping its Time slot"
        );
        assert_eq!(vis.event_at_unix_nanos, None);
        assert!(
            matches!(vis.object, StatementObject::Entity(_)),
            "flagged entity object minted for the dateless Event"
        );

        // #2 (reified time slot): a Fact-kinded mention that carries a resolved
        // event date is promoted to an Event so the entity fact OWNS its time.
        let ran = one(ran);
        assert_eq!(
            ran.kind,
            StatementKind::Event,
            "fact with a resolved date promoted to Event"
        );
        assert_eq!(
            ran.event_at_unix_nanos,
            Some(T),
            "event_at stamped on the entity statement itself"
        );
    }

    /// A supplied event date is carried to the entity statement.
    #[test]
    fn apply_stamps_resolved_event_date_on_entity_statement() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_core::StatementKind;
        use brain_embed::{Dispatcher, VECTOR_DIM};

        use brain_metadata::entity::ops::entity_lookup_by_name_tag;
        use brain_metadata::schema::predicate::predicate_intern_or_get;
        use brain_metadata::statement::{statement_list, StatementListFilter};

        use brain_extractors::StatementMention;

        use crate::context::WorkerContext;

        struct ZeroDispatcher;
        impl Dispatcher for ZeroDispatcher {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xDE; 16]
            }
        }

        /// 2026-01-01T00:00:00Z — what "January 2026" must resolve to.
        const JAN_2026: u64 = 1_767_225_600_000_000_000;
        /// 2026-07-20T00:00:00Z — the ingest ANCHOR (a different day, so the
        /// resolved date is a genuine event time, not the message date).
        const INGEST: u64 = 1_784_505_600_000_000_000;

        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        );
        // The store the sweep reaches, not the shard store.
        let metadata = fx.tenant.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let scope = __fixture_scope(&ctx, &metadata);
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);

        let source = "Diego joined the billing team";
        let mention = |text: &str, ty: &str| {
            let start = source
                .find(text)
                .expect("the mention is cut from the source");
            ExtractedItem::EntityMention(EntityMention {
                entity_type_qname: ty.into(),
                text: text.into(),
                start,
                end: start + text.len(),
                confidence: 0.95,
                extractor_id: __CLASSIFIER_EXTRACTOR,
            })
        };
        // What the LLM tier emits for this sentence: an Event triple with NO
        // per-statement time (verified against a live extraction). The date has
        // to reach it through the memory-date join, not from the mention.
        let joined = ExtractedItem::StatementMention(StatementMention {
            kind: statement_kind_to_byte(StatementKind::Event),
            subject_text: Some("Diego".into()),
            subject_is_memory: false,
            predicate_qname: "brain:joined".into(),
            object_text: Some("billing team".into()),
            confidence: 0.9,
            extractor_id: 3,
            is_stateful: false,
            object_is_entity: true,
            event_at_unix_nanos: None,
            subject_is_self: false,
            retract: false,
        });
        let mut items = vec![
            mention("Diego", "fixture:Person"),
            mention("billing team", "fixture:Organization"),
            joined,
        ];
        items.push(__memory_date(JAN_2026));
        let outcome = PipelineOutcome {
            classification: Default::default(),
            pattern_run: tier_status::ABSENT,
            classifier_progress: HashMap::new(),
            classifier_seen: HashSet::new(),
            classifier_completed: HashSet::new(),
            completed_tiers: HashMap::new(),
            provider: Default::default(),
            items,
            pattern: tier_status::RAN,
            classifier: tier_status::RAN,
            llm: tier_status::RAN,
            pattern_audit: None,
            classifier_audit: None,
            llm_audit: None,
            failure_reason: None,
            llm_failure_class: ExtractionFailureClass::Unclassified,
            llm_cost_micro_usd: 0,
        };

        let memory_id = MemoryId::pack(0, 1, 1);
        __seed_memory_row_created_at(&metadata, memory_id, scope, INGEST, source);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let joined_pid = {
            let wtxn = metadata.write_txn().unwrap();
            let p = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "joined",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            p
        };
        let rtxn = metadata.read_txn().unwrap();
        let diego = entity_lookup_by_name_tag(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            __person_in(&rtxn, scope),
            "Diego",
        )
        .unwrap()
        .expect("Diego minted");
        let stmts = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(diego),
                predicate: Some(joined_pid),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(stmts.len(), 1, "the joined statement must persist");
        assert_eq!(
            stmts[0].kind,
            StatementKind::Event,
            "a statement carrying a resolved date is an Event"
        );
        assert_eq!(
            stmts[0].event_at_unix_nanos,
            Some(JAN_2026),
            "the memory's sole resolved date must be stamped on the joined statement"
        );
    }

    #[test]
    fn apply_object_missing_drops_not_fabricates() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_core::{MemoryId, StatementKind};
        use brain_embed::{Dispatcher, VECTOR_DIM};

        use brain_metadata::entity::ops::entity_lookup_by_name_tag;
        use brain_metadata::schema::predicate::predicate_intern_or_get;
        use brain_metadata::statement::{statement_list, StatementListFilter};

        use brain_extractors::StatementMention;

        use crate::context::WorkerContext;

        struct ZeroDispatcher;
        impl Dispatcher for ZeroDispatcher {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xAB; 16]
            }
        }

        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        );
        // The store the sweep reaches, not the shard store.
        let metadata = fx.tenant.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let scope = __fixture_scope(&ctx, &metadata);
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);

        let outcome = PipelineOutcome {
            classification: Default::default(),
            pattern_run: tier_status::ABSENT,
            classifier_progress: HashMap::new(),
            classifier_seen: HashSet::new(),
            classifier_completed: HashSet::new(),
            completed_tiers: HashMap::new(),
            provider: Default::default(),
            items: vec![
                ExtractedItem::EntityMention(EntityMention {
                    entity_type_qname: "fixture:Person".into(),
                    text: "Priya".into(),
                    start: 0,
                    end: 5,
                    confidence: 0.95,
                    extractor_id: __CLASSIFIER_EXTRACTOR,
                }),
                // The LLM emitted subject + predicate but no "object" key at
                // all — the exact malformed shape schema validation should
                // normally catch upstream; this exercises the backstop.
                ExtractedItem::StatementMention(StatementMention {
                    kind: statement_kind_to_byte(StatementKind::Fact),
                    subject_text: Some("Priya".into()),
                    subject_is_memory: false,
                    predicate_qname: "brain:manages".into(),
                    object_text: None,
                    confidence: 0.9,
                    extractor_id: 3,
                    is_stateful: false,
                    object_is_entity: false,
                    event_at_unix_nanos: None,
                    subject_is_self: false,
                    retract: false,
                }),
            ],
            pattern: tier_status::ABSENT,
            classifier: tier_status::ABSENT,
            llm: tier_status::RAN,
            pattern_audit: None,
            classifier_audit: None,
            llm_audit: None,
            failure_reason: None,
            llm_failure_class: ExtractionFailureClass::Unclassified,
            llm_cost_micro_usd: 0,
        };

        let memory_id = MemoryId::pack(0, 1, 1);
        __seed_memory_row(&metadata, memory_id, scope);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let manages = {
            let wtxn = metadata.write_txn().unwrap();
            let pid = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "manages",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            pid
        };
        let rtxn = metadata.read_txn().unwrap();
        let priya = entity_lookup_by_name_tag(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            __person_in(&rtxn, scope),
            "Priya",
        )
        .unwrap()
        .expect("Priya minted from the entity mention");

        // No statement was persisted for the object-missing mention — in
        // particular, never a fabricated `Value(Text(""))`.
        let stmts = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(priya),
                predicate: Some(manages),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert!(
            stmts.is_empty(),
            "object-missing mention must not persist any statement, got {stmts:?}"
        );

        // The drop is observable, not silent.
        let dropped = worker.metrics().snapshot().apply_dropped_total;
        assert!(
            dropped.get("object_missing").copied().unwrap_or(0) >= 1,
            "the object-missing mention must be counted, not silent: {dropped:?}"
        );
    }

    #[test]
    fn unresolved_entity_object_requires_cited_text() {
        let (_, _, metadata) = __join_env();
        let wtxn = metadata.write_txn().unwrap();
        let ExtractedItem::StatementMention(statement) = __entity_stmt(
            "brain:manages",
            "billing platform team",
            true,
            StatementKind::Fact,
            None,
        ) else {
            unreachable!()
        };
        let entities = HashMap::new();
        let resolve =
            |source| resolve_statement_object(&wtxn, &statement, None, &entities, source).unwrap();
        assert_eq!(
            resolve("Alice manages the billing platform team"),
            Some(StatementObject::Value(StatementValue::Text(
                "billing platform team".into()
            ))),
        );
        assert_eq!(resolve("Alice manages operations"), None);
    }

    // ----- Deterministic apply-time date->fact join (Change 2). -----

    /// Build an isolated apply environment (worker + ctx + metadata) with a
    /// zero-vector embedder. Returns the pieces the join tests drive.
    #[cfg(test)]
    fn __join_env() -> (
        ExtractorWorker,
        crate::context::WorkerContext,
        brain_planner::SharedMetadataDb,
    ) {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_embed::{Dispatcher, VECTOR_DIM};

        use crate::context::WorkerContext;

        struct JoinDispatcher;
        impl Dispatcher for JoinDispatcher {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xEF; 16]
            }
        }

        let tempdir = tempfile::tempdir().unwrap();

        let crate::test_support::ShardParts {
            stores,
            index,
            hnsw_writer,
            ..
        } = crate::test_support::shard_parts(tempdir.path());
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
        let executor =
            crate::test_support::executor_over(&stores, index, Arc::new(JoinDispatcher), writer);
        let metadata = crate::test_support::tenant_store(&executor);

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let (_tx, rx) = flume::unbounded();
        // Keep the on-disk temp dir alive past this helper's return: the redb
        // Database holds it open, so the tests read/write it after we return.
        // A test-only, bounded leak of one temp dir per test.
        std::mem::forget(tempdir);
        (ExtractorWorker::new(rx), ctx, metadata)
    }

    /// The "Alice" entity mention, so the subject resolves to a typed Person
    /// entity the tests can look up by canonical name.
    #[cfg(test)]
    fn __alice() -> ExtractedItem {
        ExtractedItem::EntityMention(EntityMention {
            entity_type_qname: "fixture:Person".into(),
            text: "Alice".into(),
            start: 0,
            end: 5,
            confidence: 0.95,
            extractor_id: __CLASSIFIER_EXTRACTOR,
        })
    }

    /// An entity-subject statement mention ("Alice --pred--> object").
    #[cfg(test)]
    fn __entity_stmt(
        predicate: &str,
        object: &str,
        object_is_entity: bool,
        kind: StatementKind,
        event_at: Option<u64>,
    ) -> ExtractedItem {
        ExtractedItem::StatementMention(brain_extractors::StatementMention {
            kind: statement_kind_to_byte(kind),
            subject_text: Some("Alice".into()),
            subject_is_memory: false,
            predicate_qname: predicate.into(),
            object_text: Some(object.into()),
            confidence: 0.9,
            extractor_id: 3,
            is_stateful: false,
            object_is_entity,
            event_at_unix_nanos: event_at,
            subject_is_self: false,
            retract: false,
        })
    }

    /// A memory-subject `occurred_at` mention carrying a resolved date — what
    /// the temporal extractor emits for a memory's date. Both `object_text`
    /// (decimal nanos) and `event_at_unix_nanos` are set, as in production.
    #[cfg(test)]
    fn __memory_date(date_nanos: u64) -> ExtractedItem {
        ExtractedItem::StatementMention(brain_extractors::StatementMention {
            kind: statement_kind_to_byte(StatementKind::Event),
            subject_text: None,
            subject_is_memory: true,
            predicate_qname: "brain:occurred_at".into(),
            object_text: Some(date_nanos.to_string()),
            confidence: 0.6,
            extractor_id: 4,
            is_stateful: false,
            object_is_entity: false,
            event_at_unix_nanos: Some(date_nanos),
            subject_is_self: false,
            retract: false,
        })
    }

    #[cfg(test)]
    fn __outcome(items: Vec<ExtractedItem>) -> PipelineOutcome {
        PipelineOutcome {
            classification: Default::default(),
            pattern_run: tier_status::ABSENT,
            classifier_progress: HashMap::new(),
            classifier_seen: HashSet::new(),
            classifier_completed: HashSet::new(),
            completed_tiers: HashMap::new(),
            provider: Default::default(),
            items,
            pattern: tier_status::RAN,
            classifier: tier_status::ABSENT,
            llm: tier_status::RAN,
            pattern_audit: None,
            classifier_audit: None,
            llm_audit: None,
            failure_reason: None,
            llm_failure_class: ExtractionFailureClass::Unclassified,
            llm_cost_micro_usd: 0,
        }
    }

    /// Apply `outcome` for a fresh memory and return the single statement
    /// stored under `brain:<name>` for the minted "Alice" entity (or panic).
    #[cfg(test)]
    fn __apply_and_get(
        worker: &ExtractorWorker,
        ctx: &crate::context::WorkerContext,
        metadata: &brain_planner::SharedMetadataDb,
        memory_id: brain_core::MemoryId,
        outcome: &PipelineOutcome,
        name: &str,
    ) -> brain_core::Statement {
        use brain_metadata::schema::predicate::predicate_intern_or_get;
        use brain_metadata::statement::{statement_list, StatementListFilter};

        let scope = __fixture_scope(ctx, metadata);
        __seed_memory_row(metadata, memory_id, scope);
        __cite_outcome(metadata, memory_id, outcome);
        futures_lite::future::block_on(apply_outcome(worker, ctx, memory_id, outcome))
            .expect("apply_outcome");

        let pid = {
            let wtxn = metadata.write_txn().unwrap();
            let p = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                name,
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            p
        };
        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);
        let v = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(alice),
                predicate: Some(pid),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(
            v.len(),
            1,
            "expected exactly one statement for brain:{name}"
        );
        v.into_iter().next().unwrap()
    }

    /// Per-call extraction audit: applying an outcome writes one
    /// `ExtractionAudit` row per tier that ran (absent tiers write none),
    /// each reachable through the by-memory / by-extractor / by-time
    /// indexes, and a re-apply ADDS rows rather than overwriting (history
    /// preserved — the whole point of the append-only UUIDv7 log).
    #[test]
    fn apply_emits_per_call_extraction_audit_rows() {
        use brain_metadata::{audit_by_extractor, audit_by_memory, audit_recent};

        let (worker, ctx, metadata) = __join_env();
        let memory_id = brain_core::MemoryId::pack(0, 7, 1);
        __seed_memory_row(&metadata, memory_id, __ts());

        // A pattern tier and an LLM tier both ran, attributed to distinct
        // extractor ids; the classifier tier is absent (no extractor).
        let mut outcome = __outcome(vec![
            __alice(),
            __entity_stmt("brain:likes", "coffee", false, StatementKind::Fact, None),
        ]);
        outcome.pattern_audit = Some(TierAudit {
            extractor_id: 11,
            status: extraction_status::SUCCESS,
            reason: String::new(),
        });
        outcome.classifier_audit = None;
        outcome.llm_audit = Some(TierAudit {
            extractor_id: 22,
            status: extraction_status::SUCCESS,
            reason: String::new(),
        });
        outcome.llm_cost_micro_usd = 500;

        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        {
            let rtxn = metadata.read_txn().unwrap();
            // Two tiers ran → two rows, reachable by-memory.
            let by_mem = audit_by_memory(&rtxn, memory_id, 100).unwrap();
            assert_eq!(by_mem.len(), 2, "one audit row per tier that ran");
            // by-extractor isolates each tier's extractor.
            assert_eq!(audit_by_extractor(&rtxn, 11, 100).unwrap().len(), 1);
            let llm_rows = audit_by_extractor(&rtxn, 22, 100).unwrap();
            assert_eq!(llm_rows.len(), 1);
            assert_eq!(llm_rows[0].cost_micro_usd, 500, "LLM cost attributed");
            // The absent classifier tier wrote nothing.
            assert!(audit_by_extractor(&rtxn, 33, 100).unwrap().is_empty());
            // by-time returns both.
            assert_eq!(audit_recent(&rtxn, 0, 100).unwrap().len(), 2);
        }

        // A SECOND apply ADDS new rows (append-only history), never overwrites.
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome re-run");
        {
            let rtxn = metadata.read_txn().unwrap();
            assert_eq!(
                audit_by_memory(&rtxn, memory_id, 100).unwrap().len(),
                4,
                "re-extraction ADDS rows; never overwrites",
            );
        }
    }

    /// A failed tier records a Failure row carrying its reason; a skipped
    /// LLM tier records a skip row carrying why it did not run.
    #[test]
    fn apply_emits_failure_and_skip_audit_rows() {
        use brain_metadata::audit_by_extractor;

        let (worker, ctx, metadata) = __join_env();
        let memory_id = brain_core::MemoryId::pack(0, 8, 1);
        __seed_memory_row(&metadata, memory_id, __ts());

        let mut outcome = __outcome(vec![__alice()]);
        outcome.pattern_audit = Some(TierAudit {
            extractor_id: 44,
            status: extraction_status::FAILURE,
            reason: "boom".to_string(),
        });
        outcome.classifier_audit = None;
        outcome.llm_audit = Some(TierAudit {
            extractor_id: 55,
            status: extraction_status::SKIPPED_DISABLED,
            reason: "namespace has no llm credential".to_string(),
        });

        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        let failed = audit_by_extractor(&rtxn, 44, 10).unwrap();
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].status, extraction_status::FAILURE);
        assert_eq!(failed[0].status_reason, "boom");
        let skipped = audit_by_extractor(&rtxn, 55, 10).unwrap();
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].status, extraction_status::SKIPPED_DISABLED);
    }

    /// An extractor that reports a fixed provider cost for every memory it is
    /// handed. Stands in for the real LLM tier so the batch path's spend
    /// accounting is observable without a provider.
    struct Costing {
        id: brain_core::ExtractorId,
        kind: brain_core::ExtractorKind,
        name: String,
        cost_micro_usd: u64,
    }

    impl Extractor for Costing {
        fn id(&self) -> brain_core::ExtractorId {
            self.id
        }
        fn kind(&self) -> brain_core::ExtractorKind {
            self.kind
        }
        fn name(&self) -> &str {
            &self.name
        }
        fn run<'a>(
            &'a self,
            _ctx: &'a ExtractionContext<'a>,
            _mem: &'a CoreMemory,
        ) -> brain_extractors::ExtractionFuture<'a> {
            let cost = self.cost_micro_usd;
            Box::pin(async move { ExtractionResult::success(Vec::new(), 0, 0).with_cost(cost) })
        }
    }

    /// A worker + context whose live registry holds one `Costing` extractor of
    /// the given tier, billing `cost_micro_usd` per memory.
    fn __spend_env(
        kind: brain_core::ExtractorKind,
        cost_micro_usd: u64,
    ) -> (
        ExtractorWorker,
        crate::context::WorkerContext,
        brain_planner::SharedMetadataDb,
    ) {
        let (worker, ctx, metadata) = __join_env();
        let mut reg = ExtractorRegistry::new();
        reg.register(Arc::new(Costing {
            id: brain_core::ExtractorId::from(91),
            kind,
            name: "brain:costing".to_string(),
            cost_micro_usd,
        }) as Arc<dyn Extractor>);
        *ctx.ops.extractor_registry.write() = reg;
        (worker, ctx, metadata)
    }

    /// Drain one micro-batch of freshly-seeded memories through the real batch
    /// path, exactly as a cycle would. The LLM tier fetches extractor context,
    /// which embeds its cue on Glommio's blocking pool, so the batch runs on a
    /// reactor; the worker and its context are `!Send`, so the executor comes
    /// up on this thread.
    fn __drain_spend_batch(
        worker: &ExtractorWorker,
        ctx: &crate::context::WorkerContext,
        metadata: &brain_metadata::MetadataDb,
        slots: &[u64],
    ) {
        let items: Vec<ExtractorEnqueue> = slots
            .iter()
            .map(|&slot| {
                let memory_id = brain_core::MemoryId::pack(0, slot, 1);
                __seed_memory_row(metadata, memory_id, __ts());
                (memory_id, Arc::<str>::from("Alice shipped the release."))
            })
            .collect();
        glommio::LocalExecutor::default().run(drain_batch(worker, ctx, &items));
    }

    /// Every memory the LLM tier billed for is summed into the shard's
    /// cumulative spend metric — the figure an operator reconciles against the
    /// provider invoice.
    #[test]
    fn a_batch_reports_what_it_spent() {
        let (worker, ctx, metadata) = __spend_env(brain_core::ExtractorKind::Llm, 1_200);
        __drain_spend_batch(&worker, &ctx, &metadata, &[101, 102, 103]);
        assert_eq!(
            worker.metrics.snapshot().llm_micro_usd_spent_total,
            3_600,
            "three memories at 1200 µ$ each",
        );
    }

    /// Spend is cumulative across batches: nothing resets it between cycles,
    /// so the metric is a running total for the shard's lifetime.
    #[test]
    fn spend_accumulates_across_batches() {
        let (worker, ctx, metadata) = __spend_env(brain_core::ExtractorKind::Llm, 500);
        __drain_spend_batch(&worker, &ctx, &metadata, &[201, 202]);
        assert_eq!(worker.metrics.snapshot().llm_micro_usd_spent_total, 1_000);
        __drain_spend_batch(&worker, &ctx, &metadata, &[203]);
        assert_eq!(
            worker.metrics.snapshot().llm_micro_usd_spent_total,
            1_500,
            "the second batch adds to the first; no per-cycle reset",
        );
    }

    /// A batch that calls no provider reports zero rather than an estimate: a
    /// pattern tier costs nothing, and a free path must not inflate the
    /// invoice reconciliation.
    #[test]
    fn a_free_batch_reports_zero_spend() {
        let (worker, ctx, metadata) = __spend_env(brain_core::ExtractorKind::Pattern, 0);
        __drain_spend_batch(&worker, &ctx, &metadata, &[301, 302]);
        assert_eq!(worker.metrics.snapshot().llm_micro_usd_spent_total, 0);
    }

    /// Nothing in the engine stops derivation once a tenant's spend reaches
    /// any particular figure. This is a BYOK product: how much of their own
    /// provider quota a tenant spends is theirs to decide, so a batch that
    /// has already billed heavily is followed by one that bills just the
    /// same, and both are reported.
    #[test]
    fn spending_heavily_does_not_stop_the_next_batch() {
        let (worker, ctx, metadata) = __spend_env(brain_core::ExtractorKind::Llm, 400_000);
        __drain_spend_batch(&worker, &ctx, &metadata, &[401]);
        assert_eq!(worker.metrics.snapshot().llm_micro_usd_spent_total, 400_000);
        __drain_spend_batch(&worker, &ctx, &metadata, &[402]);
        assert_eq!(
            worker.metrics.snapshot().llm_micro_usd_spent_total,
            800_000,
            "the second batch runs its LLM tier and bills in full",
        );
    }

    const D1: u64 = 1_684_540_800_000_000_000; // 2023-05-20
    const D2: u64 = 1_579_046_400_000_000_000; // 2020-01-15

    /// Single resolved date + one Event fact (no per-statement time): the date
    /// is joined onto the entity fact's Time slot FOR SURE. The charity-race
    /// case — the LLM emitted an Event but missed "last Saturday", so the
    /// deterministic join fills it.
    #[test]
    fn join_single_date_stamps_event_fact() {
        let (worker, ctx, metadata) = __join_env();
        let outcome = __outcome(vec![
            __alice(),
            __memory_date(D1),
            __entity_stmt(
                "brain:ran",
                "charity race",
                false,
                StatementKind::Event,
                None,
            ),
        ]);
        let ran = __apply_and_get(
            &worker,
            &ctx,
            &metadata,
            brain_core::MemoryId::pack(0, 1, 1),
            &outcome,
            "ran",
        );
        assert_eq!(ran.kind, StatementKind::Event, "stays Event via the join");
        assert_eq!(
            ran.event_at_unix_nanos,
            Some(D1),
            "memory's sole date joined onto the Event fact",
        );
    }

    /// Single date + an Event fact AND an atemporal fact: only the Event gets
    /// the date; the atemporal statement's Time slot stays empty.
    #[test]
    fn join_single_date_excludes_atemporal_fact() {
        let (worker, ctx, metadata) = __join_env();
        let memory_id = brain_core::MemoryId::pack(0, 2, 1);
        let outcome = __outcome(vec![
            __alice(),
            __memory_date(D1),
            __entity_stmt(
                "brain:ran",
                "charity race",
                false,
                StatementKind::Event,
                None,
            ),
            // A plain Fact-kinded statement (LLM did not classify it as Event):
            // never stamped, because the join is gated to Event-kind.
            __entity_stmt(
                "brain:favorite_color",
                "blue",
                false,
                StatementKind::Fact,
                None,
            ),
        ]);
        let scope = __fixture_scope(&ctx, &metadata);
        __seed_memory_row(&metadata, memory_id, scope);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        use brain_metadata::schema::predicate::predicate_intern_or_get;
        use brain_metadata::statement::{statement_list, StatementListFilter};
        let (ran_pid, color_pid) = {
            let wtxn = metadata.write_txn().unwrap();
            let a = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "ran",
                0,
                0,
            )
            .unwrap();
            let b = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "favorite_color",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            (a, b)
        };
        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);
        let one = |pid| {
            statement_list(
                &rtxn,
                scope,
                &StatementListFilter {
                    subject: Some(alice),
                    predicate: Some(pid),
                    ..StatementListFilter::default()
                },
            )
            .unwrap()
            .into_iter()
            .next()
            .expect("statement present")
        };
        let ran = one(ran_pid);
        let color = one(color_pid);
        assert_eq!(ran.event_at_unix_nanos, Some(D1), "Event fact stamped");
        assert_eq!(
            color.event_at_unix_nanos, None,
            "atemporal Fact never stamped with the memory date",
        );
        assert_eq!(color.kind, StatementKind::Fact, "atemporal fact stays Fact");
    }

    /// Two DISTINCT dates in one memory: ambiguous which date pairs with which
    /// fact, so the deterministic join stamps nothing (leaves the Time slots to
    /// the LLM's per-statement event_at). Assert no wrong stamping.
    #[test]
    fn join_multiple_dates_skips() {
        let (worker, ctx, metadata) = __join_env();
        let outcome = __outcome(vec![
            __alice(),
            __memory_date(D1),
            __memory_date(D2),
            __entity_stmt(
                "brain:ran",
                "charity race",
                false,
                StatementKind::Event,
                None,
            ),
        ]);
        let ran = __apply_and_get(
            &worker,
            &ctx,
            &metadata,
            brain_core::MemoryId::pack(0, 3, 1),
            &outcome,
            "ran",
        );
        // Event with no resolvable time stays an Event (event_at = None) rather
        // than being stamped with an arbitrary one of the two ambiguous dates —
        // the reader answers "when" from the memory's own time.
        assert_eq!(
            ran.event_at_unix_nanos, None,
            "multi-date memory must not stamp a guessed date",
        );
        assert_eq!(
            ran.kind,
            StatementKind::Event,
            "action stays an Event even when no date can be joined",
        );
    }

    /// The LLM already set `event_at` on the fact: the deterministic join
    /// never overrides it, even when the memory carries a single (different)
    /// date.
    #[test]
    fn join_never_overrides_llm_event_at() {
        let (worker, ctx, metadata) = __join_env();
        let outcome = __outcome(vec![
            __alice(),
            __memory_date(D1),
            __entity_stmt(
                "brain:ran",
                "charity race",
                false,
                StatementKind::Event,
                Some(D2),
            ),
        ]);
        let ran = __apply_and_get(
            &worker,
            &ctx,
            &metadata,
            brain_core::MemoryId::pack(0, 4, 1),
            &outcome,
            "ran",
        );
        assert_eq!(
            ran.event_at_unix_nanos,
            Some(D2),
            "the LLM-set event_at is preserved, not overridden by the join",
        );
    }

    /// No resolved date: the Event simply gets no distinct time and stays an
    /// Event (event_at = None). The expected, correct outcome for a dateless
    /// memory — no guessing; the reader supplies the memory-time fallback.
    #[test]
    fn join_no_date_leaves_event_timeless() {
        let (worker, ctx, metadata) = __join_env();
        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:ran",
                "charity race",
                false,
                StatementKind::Event,
                None,
            ),
        ]);
        let ran = __apply_and_get(
            &worker,
            &ctx,
            &metadata,
            brain_core::MemoryId::pack(0, 5, 1),
            &outcome,
            "ran",
        );
        assert_eq!(ran.event_at_unix_nanos, None, "no date to join");
        assert_eq!(
            ran.kind,
            StatementKind::Event,
            "timeless action stays an Event",
        );
    }

    // 2023-05-25 00:00 UTC (5 days after D1) + a 13:14 wall-clock offset — the
    // memory's MESSAGE time. The temporal extractor resolves this same day at
    // midnight, so the anchor exclusion must compare at DAY granularity.
    const ANCHOR_MIDNIGHT: u64 = 1_684_972_800_000_000_000;
    const ANCHOR_OCCURRED: u64 = ANCHOR_MIDNIGHT + 47_640_000_000_000;

    /// Apply an outcome for a memory with an explicit `occurred_at`, then return
    /// the single statement stored under `brain:ran` for the minted "Alice".
    #[cfg(test)]
    fn __apply_ran_with_anchor(
        worker: &ExtractorWorker,
        ctx: &crate::context::WorkerContext,
        metadata: &brain_planner::SharedMetadataDb,
        memory_id: brain_core::MemoryId,
        created_at_nanos: u64,
        items: Vec<ExtractedItem>,
    ) -> brain_core::Statement {
        use brain_metadata::schema::predicate::predicate_intern_or_get;
        use brain_metadata::statement::{statement_list, StatementListFilter};

        let scope = __fixture_scope(ctx, metadata);
        let outcome = __outcome(items);
        __seed_memory_row_created_at(
            metadata,
            memory_id,
            scope,
            created_at_nanos,
            &__cited_text(&outcome),
        );
        futures_lite::future::block_on(apply_outcome(worker, ctx, memory_id, &outcome))
            .expect("apply_outcome");
        let pid = {
            let wtxn = metadata.write_txn().unwrap();
            let p = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "ran",
                0,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            p
        };
        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);
        let v = statement_list(
            &rtxn,
            scope,
            &StatementListFilter {
                subject: Some(alice),
                predicate: Some(pid),
                ..StatementListFilter::default()
            },
        )
        .unwrap();
        assert_eq!(v.len(), 1, "expected exactly one brain:ran statement");
        v.into_iter().next().unwrap()
    }

    /// Anchor exclusion: two resolved dates, one equal to the memory's message
    /// day (the anchor) and one distinct. The anchor date is dropped — it is
    /// already on the memory record — so the pre-scan sees exactly ONE genuine
    /// event date and stamps it on the Event fact. (The "last Saturday" case.)
    #[test]
    fn join_anchor_equal_date_excluded_distinct_stamped() {
        let (worker, ctx, metadata) = __join_env();
        let ran = __apply_ran_with_anchor(
            &worker,
            &ctx,
            &metadata,
            brain_core::MemoryId::pack(0, 6, 1),
            ANCHOR_OCCURRED,
            vec![
                __alice(),
                // The message day itself (midnight) — must be excluded.
                __memory_date(ANCHOR_MIDNIGHT),
                // "last Saturday" — the genuine, distinct event date.
                __memory_date(D1),
                __entity_stmt(
                    "brain:ran",
                    "charity race",
                    false,
                    StatementKind::Event,
                    None,
                ),
            ],
        );
        assert_eq!(ran.kind, StatementKind::Event, "stays Event via the join");
        assert_eq!(
            ran.event_at_unix_nanos,
            Some(D1),
            "the distinct event date (not the excluded anchor) is stamped",
        );
    }

    /// Same-day event: the memory's only resolved date equals the anchor day, so
    /// after exclusion there is NO distinct event date. The Event carries no
    /// `event_at` but stays an Event; the read falls back to the memory's own
    /// occurred_at for "when".
    #[test]
    fn join_same_day_event_leaves_event_timeless() {
        let (worker, ctx, metadata) = __join_env();
        let ran = __apply_ran_with_anchor(
            &worker,
            &ctx,
            &metadata,
            brain_core::MemoryId::pack(0, 7, 1),
            ANCHOR_OCCURRED,
            vec![
                __alice(),
                // Only the message day is resolved ("ran a race today").
                __memory_date(ANCHOR_MIDNIGHT),
                __entity_stmt(
                    "brain:ran",
                    "charity race",
                    false,
                    StatementKind::Event,
                    None,
                ),
            ],
        );
        assert_eq!(
            ran.event_at_unix_nanos, None,
            "same-day event carries no distinct event_at",
        );
        assert_eq!(
            ran.kind,
            StatementKind::Event,
            "same-day action stays an Event",
        );
    }

    /// After excluding the anchor day, two genuinely-distinct event dates remain
    /// — still ambiguous, so the join stamps nothing.
    #[test]
    fn join_two_distinct_after_anchor_exclusion_skips() {
        let (worker, ctx, metadata) = __join_env();
        let ran = __apply_ran_with_anchor(
            &worker,
            &ctx,
            &metadata,
            brain_core::MemoryId::pack(0, 8, 1),
            ANCHOR_OCCURRED,
            vec![
                __alice(),
                __memory_date(ANCHOR_MIDNIGHT),
                __memory_date(D1),
                __memory_date(D2),
                __entity_stmt(
                    "brain:ran",
                    "charity race",
                    false,
                    StatementKind::Event,
                    None,
                ),
            ],
        );
        assert_eq!(
            ran.event_at_unix_nanos, None,
            "two distinct event dates remain ambiguous → no stamp",
        );
        assert_eq!(
            ran.kind,
            StatementKind::Event,
            "action stays an Event; ambiguous dates just aren't stamped",
        );
    }

    // ----- Extraction CoreMemory space threading + queue over-drain. -----

    /// Minimal worker fixture: a temp metadata db (seeds the brain: system
    /// schema) wired into an ops context, plus the metadata handle and the
    /// tempdir the metadata db lives in (kept alive by the caller).
    fn __worker_fixture() -> (
        crate::context::WorkerContext,
        brain_planner::SharedMetadataDb,
        tempfile::TempDir,
    ) {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        use brain_embed::{Dispatcher, VECTOR_DIM};

        use crate::context::WorkerContext;

        struct ZeroDispatcher;
        impl Dispatcher for ZeroDispatcher {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xCD; 16]
            }
        }

        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        );
        // The store the sweep reaches, not the shard store.
        let metadata = fx.tenant.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        (ctx, metadata, tempdir)
    }

    #[test]
    fn extraction_core_memory_preserves_ingestion_nanoseconds() {
        use brain_core::TrustTier;
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

        let (ctx, metadata, _tempdir) = __worker_fixture();
        let id = MemoryId::pack(0, 42, 1);
        let ingested_at = 1_700_000_000_123_456_789;
        let scope = __ts();
        let row = MemoryMetadata::new_active(
            id,
            scope.namespace(),
            scope.space(),
            SessionId::NONE,
            0,
            0,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            1.0,
            5,
            ingested_at,
        );
        let wtxn = metadata.write_txn().unwrap();
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), &row)
            .unwrap();
        wtxn.commit().unwrap();

        let live = [(0, id, Arc::from("hello"))];
        let facts = load_row_facts(&ctx, &live);
        let memories = build_extraction_core_memories(&live, &facts);
        assert_eq!(memories[0].ingested_at.unix_nanos(), ingested_at);
    }

    #[test]
    fn extraction_core_memory_carries_real_space_for_stable_cache_key() {
        use brain_core::{MemoryId, NamespaceId, SessionId, SpaceId};
        use std::sync::Arc;

        let (ctx, metadata, _tempdir) = __worker_fixture();

        // Seed a memory row owning a known, non-NIL space.
        let ns = NamespaceId::from(9);
        let space = SpaceId::derive_from_string("tenant9", "space-x");
        assert_ne!(space, SpaceId::NIL);
        let mid = MemoryId::pack(0, 42, 1);
        __seed_memory_row(&metadata, mid, brain_metadata::RowScope::new(ns, space));

        let live: Vec<(usize, MemoryId, Arc<str>)> = vec![(0, mid, Arc::from("hello world"))];
        let facts = load_row_facts(&ctx, &live);
        assert_eq!(facts[&mid].scope, brain_metadata::RowScope::new(ns, space));
        let mems = build_extraction_core_memories(&live, &facts);
        assert_eq!(mems.len(), 1);
        assert_eq!(
            mems[0].space, space,
            "CoreMemory must carry the memory's REAL space (the LLM cache key folds it), \
             not a freshly-minted per-call SpaceId"
        );
        assert_eq!(mems[0].session_id, SessionId(0));

        // The old bug minted a fresh SpaceId every call, so two builds of the
        // same id diverged and the response cache never hit across cycles.
        // With the fix the space is stable, so the cache-key input is stable.
        let mems2 = build_extraction_core_memories(&live, &facts);
        assert_eq!(
            mems[0].space, mems2[0].space,
            "the extraction CoreMemory space must be stable across cycles"
        );
        assert_eq!(
            <[u8; 16]>::from(mems[0].space),
            <[u8; 16]>::from(space),
            "the exact 16 bytes the LLM cache key folds must match the stored space"
        );
    }

    #[test]
    fn load_pending_batch_pages_past_backing_off_front_rows() {
        use brain_core::MemoryId;
        use brain_metadata::{
            extraction_queue_enqueue, failure_class, pipeline_record_extracted, pipeline_status,
            tier_status, ExtractorItemCounts, ExtractorPipelineAuditEntry,
        };

        let (ctx, metadata, _tempdir) = __worker_fixture();

        // namespace=0 keeps the queue's MemoryId
        // byte order is slot order: the low-slot front rows come first, the
        // high-slot due row last.
        let front: Vec<MemoryId> = (1..=4).map(|s| MemoryId::pack(0, s, 1)).collect();
        let due_id = MemoryId::pack(0, 100, 1);

        let now = now_unix_nanos();
        {
            let wtxn = metadata.write_txn().unwrap();
            for id in &front {
                extraction_queue_enqueue(&wtxn, *id, now).unwrap();
                // A retryable transient LLM failure with a high attempt count:
                // its exponential backoff (capped at 1h) has NOT elapsed, so
                // the row is queued-but-not-due this cycle.
                let entry = ExtractorPipelineAuditEntry::new(
                    *id,
                    now,
                    pipeline_status::FAILURE,
                    String::new(),
                    tier_status::SKIPPED,
                    tier_status::SKIPPED,
                    tier_status::FAILED,
                    ExtractorItemCounts::zero(),
                    0,
                )
                .with_attempts(20)
                .with_failure_class(failure_class::TRANSIENT);
                pipeline_record_extracted(&wtxn, &entry).unwrap();
            }
            // A newer row deeper in the queue with no audit row → due now.
            extraction_queue_enqueue(&wtxn, due_id, now).unwrap();
            wtxn.commit().unwrap();
        }

        // `want` is smaller than the backing-off front window: draining exactly
        // `want` (the old behaviour) would return only front rows, filter them
        // all out, and make zero progress. The over-drain must page past them
        // and surface the due row this cycle.
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx);
        let due = load_pending_batch(&worker, &ctx, 2).unwrap();
        assert!(
            due.contains(&due_id),
            "a due row behind a backing-off front window must be found this cycle"
        );
        for id in &front {
            assert!(
                !due.contains(id),
                "backing-off front rows must not be returned as due"
            );
        }
    }

    // ----- The namespace a derivation runs under. -----

    /// A shard whose registry has interned `tenant`, and the id it was
    /// interned under.
    fn __registry_with_tenant(
        dir: &std::path::Path,
        tenant: &str,
    ) -> (NamespaceStores, brain_core::NamespaceId) {
        let shard: brain_planner::SharedMetadataDb = Arc::new(
            brain_metadata::MetadataDb::open(dir.join("metadata.redb")).expect("shard store"),
        );
        let wtxn = shard.write_txn().expect("write txn");
        let id =
            brain_metadata::namespace::namespace_intern_or_get(&wtxn, tenant, 1).expect("intern");
        wtxn.commit().expect("commit");
        (NamespaceStores::new(shard, dir.to_path_buf()), id)
    }

    fn __row_facts_for(memory_id: MemoryId, namespace_id: u32) -> HashMap<MemoryId, RowFacts> {
        let mut facts = HashMap::new();
        facts.insert(
            memory_id,
            RowFacts {
                ingested_at: IngestedAt::from_commit_clock(0),
                source: None,
                namespace_id,
                space: SpaceId::NIL,
                scope: brain_metadata::RowScope::from_bytes(namespace_id, [0; 16]),
                session_id: SessionId(0),
                kind: MemoryKind::Episodic,
                cache_keying: None,
            },
        );
        facts
    }

    /// A tenant's derivation runs under the tenant's namespace, so it resolves
    /// the tenant's provider credential. The name lives in the shard registry;
    /// the tenant's own store carries only the seeded system row, and answering
    /// from there names every tenant `brain`.
    #[test]
    fn a_tenant_memory_resolves_its_own_namespace_not_the_system_one() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (stores, tenant_id) = __registry_with_tenant(dir.path(), "support_copilot");

        let tenant_store = stores.get(tenant_id).expect("tenant store");
        let rtxn = tenant_store.read_txn().expect("read txn");
        assert_eq!(
            brain_metadata::namespace::namespace_name(&rtxn, tenant_id).expect("name read"),
            None,
            "the tenant's own store holds no registry row for it",
        );
        drop(rtxn);

        let memory_id = MemoryId::pack(tenant_id.raw(), 1, 1);
        let row_facts = __row_facts_for(memory_id, tenant_id.raw());
        assert_eq!(
            resolve_namespace_names(&stores, std::iter::once(memory_id), &row_facts),
            vec![Some("support_copilot".to_string())],
        );
    }

    /// A memory whose owning namespace carries no registry row is refused. It
    /// must not be served by the system namespace, whose credential belongs to
    /// the deployment rather than to the tenant whose text is being derived.
    #[test]
    fn a_memory_with_no_registry_row_is_refused_not_served_by_brain() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (stores, _tenant_id) = __registry_with_tenant(dir.path(), "support_copilot");

        let unregistered = brain_core::NamespaceId::from(4242u32);
        let memory_id = MemoryId::pack(unregistered.raw(), 1, 1);
        let row_facts = __row_facts_for(memory_id, unregistered.raw());
        assert_eq!(
            resolve_namespace_names(&stores, std::iter::once(memory_id), &row_facts),
            vec![None::<String>],
            "an unregistered namespace refuses rather than resolving to the system namespace",
        );

        let no_row = MemoryId::pack(unregistered.raw(), 2, 1);
        assert_eq!(
            resolve_namespace_names(&stores, std::iter::once(no_row), &HashMap::new()),
            vec![None::<String>],
            "a memory with no row refuses too",
        );
    }

    /// Every extraction audit row and every `llm_spend` entry a derivation
    /// writes is billed to the tenant the shard registry names. The rows are
    /// written into the tenant's OWN store, whose registry carries nothing but
    /// the seeded system row — so a name taken from the store the row lands in
    /// would bill every tenant on the shard to `brain`.
    #[test]
    fn an_extraction_audit_row_names_the_tenant_the_registry_names() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (stores, tenant_id) = __registry_with_tenant(dir.path(), "support_copilot");
        let tenant_store = stores.get(tenant_id).expect("tenant store");

        let memory_id = MemoryId::pack(tenant_id.raw(), 7, 1);
        let row_facts = __row_facts_for(memory_id, tenant_id.raw());
        let namespace = resolve_namespace_names(&stores, std::iter::once(memory_id), &row_facts)
            .pop()
            .flatten()
            .expect("the registry names this tenant");

        let mut outcome = __outcome(Vec::new());
        outcome.pattern_audit = Some(TierAudit {
            extractor_id: 11,
            status: extraction_status::SUCCESS,
            reason: String::new(),
        });
        outcome.llm_audit = Some(TierAudit {
            extractor_id: 22,
            status: extraction_status::SUCCESS,
            reason: String::new(),
        });
        outcome.llm_cost_micro_usd = 1234;

        let wtxn = tenant_store.write_txn().expect("write txn");
        assert_eq!(
            brain_metadata::namespace::namespace_name_wtxn(&wtxn, tenant_id).expect("name read"),
            None,
            "the store the audit rows land in cannot name the tenant that owns them",
        );
        emit_per_call_extraction_audit(&wtxn, memory_id, &namespace, &outcome, 42, [0u8; 32]);
        wtxn.commit().expect("commit");

        let rtxn = tenant_store.read_txn().expect("read txn");
        let rows = brain_metadata::audit_by_memory(&rtxn, memory_id, 16)
            .expect("audit rows for the memory");
        assert_eq!(rows.len(), 2, "one row per tier that ran");
        for row in &rows {
            assert_eq!(
                row.namespace, "support_copilot",
                "the audit row bills the tenant the registry names, never the system namespace",
            );
        }
    }

    // ----- Namespace-aware resolution of schema-declared vocabulary. -----

    /// A user schema for namespace `mirror` declaring the predicates /
    /// relation types the live test exercised. Relation endpoints are `Any` so
    /// the declared endpoint-type check doesn't reject the Person test subject.
    macro_rules! __mirror_declarations {
        () => {
            r#"
        define entity_type CloneEnv { attributes {} }
        define predicate success_rate {
            kind: Fact
            object: Value<number>
            description: "Fraction of episodes completed successfully."
        }
        define predicate blocked_by {
            kind: Fact
            object: Value<text>
        }
        define predicate clone_status {
            kind: Fact
            object: Value<enum [draft, building, ready, failed, archived]>
        }
        define relation_type clones {
            from: Any
            to: Any
            cardinality: many-to-one
        }
        define relation_type forked_from {
            from: Any
            to: Any
            cardinality: many-to-one
        }
    "#
        };
    }
    const __MIRROR_SCHEMA: &str = concat!("namespace mirror\n", __mirror_declarations!());

    /// [`__MIRROR_SCHEMA`] that also declares the `Person` the fixture's
    /// "Alice" mention names: a classifier mention grounds only a type the
    /// memory's namespace declares.
    const __MIRROR_PERSON_SCHEMA: &str = concat!(
        "namespace mirror\ndefine entity_type Person { attributes {} }\n",
        __mirror_declarations!()
    );

    /// The entity types the fixture's classifier mentions name, declared by a
    /// tenant namespace of their own.
    const __FIXTURE_VOCABULARY: &str = r#"
        namespace fixture
        define entity_type Person { attributes {} }
        define entity_type Organization { attributes {} }
    "#;

    /// A memory scope in the `fixture` namespace, whose schema declares the
    /// types the fixture's mentions name.
    fn __fixture_scope(
        ctx: &crate::context::WorkerContext,
        metadata: &brain_planner::SharedMetadataDb,
    ) -> brain_metadata::RowScope {
        __upload_schema_scope(ctx, metadata, __FIXTURE_VOCABULARY, "fixture")
    }

    /// The id the system classifier registers under on a fresh store. An
    /// entity mention grounds only when the classifier is its source.
    const __CLASSIFIER_EXTRACTOR: u32 = 1;

    /// Store the source text `outcome` cites as `memory_id`'s text: the
    /// subject spelling every entity mention opens at offset 0, followed by
    /// each statement and relation object, so every mention and entity object
    /// is cited by the memory it was extracted from.
    fn __cite_outcome(
        metadata: &MetadataStore,
        memory_id: brain_core::MemoryId,
        outcome: &PipelineOutcome,
    ) {
        assert_eq!(
            fixture_classifier_id(metadata),
            __CLASSIFIER_EXTRACTOR,
            "the fixture's mentions cite the system classifier",
        );
        set_cited_text(metadata, memory_id, &__cited_text(outcome));
    }

    /// A classifier mention of `text` of type `ty`, cut from `source`.
    fn __mention_in(source: &str, text: &str, ty: &str) -> ExtractedItem {
        let start = source
            .find(text)
            .expect("the mention is cut from the source");
        ExtractedItem::EntityMention(EntityMention {
            entity_type_qname: ty.into(),
            text: text.into(),
            start,
            end: start + text.len(),
            confidence: 0.95,
            extractor_id: __CLASSIFIER_EXTRACTOR,
        })
    }

    /// The source text [`__cite_outcome`] stores for `outcome`.
    fn __cited_text(outcome: &PipelineOutcome) -> String {
        let mut text = String::new();
        for item in &outcome.items {
            let object = match item {
                ExtractedItem::EntityMention(mention) => {
                    if text.is_empty() {
                        text.push_str(&mention.text);
                    }
                    continue;
                }
                ExtractedItem::StatementMention(statement) => statement.object_text.as_deref(),
                ExtractedItem::RelationMention(relation) => Some(relation.object_text.as_str()),
                _ => None,
            };
            if let Some(object) = object {
                text.push(' ');
                text.push_str(object);
            }
        }
        text
    }

    /// Upload `src` and intern its namespace; returns the row scope a memory
    /// owned by that namespace carries.
    /// The shard registry's id for `ns`, interning it if the shard has not
    /// seen the name yet.
    ///
    /// The registry is shard-level: the write path interns a key's namespace
    /// there at AUTH, and the id it allocates is the one stamped on every row
    /// that namespace owns. A fixture that interns only into the tenant's own
    /// store builds a shard no derivation can name a tenant on.
    fn __registry_id(ctx: &crate::context::WorkerContext, ns: &str) -> brain_core::NamespaceId {
        let wtxn = ctx
            .ops
            .executor
            .stores
            .shared()
            .write_txn()
            .expect("registry txn");
        let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, ns, 1).expect("intern");
        wtxn.commit().expect("registry commit");
        id
    }

    /// `ns` registered on the shard, with `src` uploaded as its namespace-wide
    /// schema. The scope is keyed on the registry's id, which is what a row
    /// written by this tenant carries.
    fn __upload_schema_scope(
        ctx: &crate::context::WorkerContext,
        metadata: &brain_planner::SharedMetadataDb,
        src: &str,
        ns: &str,
    ) -> brain_metadata::RowScope {
        use brain_protocol::schema::{parse_schema, validate};
        let validated = validate(&parse_schema(src).expect("parse")).expect("validate");
        let ns_id = __registry_id(ctx, ns);
        let wtxn = metadata.write_txn().unwrap();
        brain_metadata::schema::store::schema_upload(
            &wtxn,
            &validated,
            brain_metadata::tables::scope::SPACE_BASE,
            1,
        )
        .expect("upload");
        wtxn.commit().unwrap();
        brain_metadata::RowScope::from_bytes(ns_id.raw(), [0xA1; 16])
    }

    /// A namespace with NO schema, registered on the shard and present in its
    /// own store, so its name resolves on both.
    fn __plain_namespace_scope(
        ctx: &crate::context::WorkerContext,
        metadata: &brain_planner::SharedMetadataDb,
        ns: &str,
    ) -> brain_metadata::RowScope {
        let ns_id = __registry_id(ctx, ns);
        let wtxn = metadata.write_txn().unwrap();
        brain_metadata::namespace::namespace_intern_or_get(&wtxn, ns, 1).unwrap();
        wtxn.commit().unwrap();
        brain_metadata::RowScope::from_bytes(ns_id.raw(), [0xA1; 16])
    }

    /// The `Person` type `scope`'s namespace declares.
    fn __person_in(
        rtxn: &redb::ReadTransaction,
        scope: brain_metadata::RowScope,
    ) -> brain_core::EntityTypeId {
        brain_metadata::entity_type_lookup_rtxn(
            rtxn,
            brain_metadata::TypeScope::space(scope.namespace_id, scope.space_id_bytes),
            "Person",
        )
        .unwrap()
        .expect("the memory's namespace declares Person")
        .id()
    }

    fn __alice_in(
        rtxn: &redb::ReadTransaction,
        scope: brain_metadata::RowScope,
    ) -> brain_core::EntityId {
        brain_metadata::entity::ops::entity_lookup_by_name_tag(
            rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            __person_in(rtxn, scope),
            "Alice",
        )
        .unwrap()
        .expect("Alice minted")
    }

    fn __statements_for(
        rtxn: &redb::ReadTransaction,
        scope: brain_metadata::RowScope,
        subject: brain_core::EntityId,
        ns: &str,
        name: &str,
    ) -> Vec<brain_core::Statement> {
        use brain_metadata::statement::{statement_list, StatementListFilter};
        let Some(p) = brain_metadata::predicate_lookup_by_qname(
            rtxn,
            brain_metadata::DeclScope::base(ns),
            name,
        )
        .unwrap() else {
            return Vec::new();
        };
        statement_list(
            rtxn,
            scope,
            &StatementListFilter {
                subject: Some(subject),
                predicate: Some(p.id),
                ..StatementListFilter::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn vocab_target_namespace_rules() {
        // Declared in the memory's own namespace wins over the emitted prefix.
        assert_eq!(vocab_target_namespace("brain", "mirror", true), "mirror");
        // Undeclared: system / own namespace kept as emitted (today's behavior).
        assert_eq!(vocab_target_namespace("brain", "mirror", false), "brain");
        assert_eq!(vocab_target_namespace("mirror", "mirror", false), "mirror");
        assert_eq!(vocab_target_namespace("brain", "brain", false), "brain");
        // A foreign namespace is never written into.
        assert_eq!(vocab_target_namespace("globex", "mirror", false), "brain");
        assert_eq!(vocab_target_namespace("mirror", "globex", false), "brain");
    }

    /// A declared RELATION type emitted with a literal value ("defines_task:
    /// 20-step") must not mint a `mirror:defines_task` predicate or statement.
    #[test]
    fn declared_relation_with_a_value_object_is_dropped() {
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 8);
        __seed_memory_row(&metadata, memory_id, scope);
        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt("mirror:clones", "20-step", false, StatementKind::Fact, None),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        assert!(
            brain_metadata::predicate_lookup_by_qname(
                &rtxn,
                brain_metadata::DeclScope::base("mirror"),
                "clones"
            )
            .unwrap()
            .is_none(),
            "no predicate may be minted under a declared relation type's name"
        );
        let alice = __alice_in(&rtxn, scope);
        assert!(__statements_for(&rtxn, scope, alice, "mirror", "clones").is_empty());
    }

    /// The live-test failure: `brain:success_rate` / `brain:blocked_by` /
    /// `brain:clones` extracted for a `mirror` memory must land on the declared
    /// `mirror:` vocabulary — with the declared kind (Fact, over the LLM's
    /// Attribute guess), the declared `Value<number>` object type, and the
    /// declared relation type — and never coin the `brain:` twins.
    #[test]
    fn a_value_outside_a_declared_enum_is_refused() {
        // `clone_status` declares a lifecycle, not free text. A tier can
        // answer with the environment's own name — observed live as
        // `clone_status = "slack-clone-v1"` — and storing that verbatim makes
        // a reader filtering on `ready` silently skip the row, leaving the
        // declaration decorative.
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 41);
        __seed_memory_row(&metadata, memory_id, scope);

        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:clone_status",
                "ready",
                false,
                StatementKind::Fact,
                None,
            ),
            __entity_stmt(
                "brain:clone_status",
                "slack-clone-v1",
                false,
                StatementKind::Fact,
                None,
            ),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);
        let rows = __statements_for(&rtxn, scope, alice, "mirror", "clone_status");
        assert_eq!(rows.len(), 1, "only the declared variant may persist");
        assert_eq!(
            rows[0].object,
            StatementObject::Value(StatementValue::Text("ready".into())),
        );
    }

    #[test]
    fn a_declared_boolean_reads_only_the_json_boolean_literals_never_words() {
        let schema = brain_protocol::schema::parse_schema(
            "namespace mirror\ndefine predicate on_call {\n kind: Fact\n object: Value<bool>\n}\n",
        )
        .unwrap();
        let declared = schema
            .items
            .iter()
            .find_map(|item| match item {
                brain_protocol::schema::SchemaItem::Predicate(predicate) => Some(predicate),
                _ => None,
            })
            .unwrap();
        let read = |text: &str| {
            coerce_declared_value(
                StatementObject::Value(StatementValue::Text(text.into())),
                Some(declared),
            )
        };
        assert_eq!(
            read("true"),
            Some(StatementObject::Value(StatementValue::Bool(true)))
        );
        assert_eq!(
            read("false"),
            Some(StatementObject::Value(StatementValue::Bool(false)))
        );
        for words in ["yes", "no", "Yes", "ja", "oui", "TRUE"] {
            assert_eq!(read(words), None, "{words}");
        }
        let typed = StatementObject::Value(StatementValue::Bool(true));
        assert_eq!(
            coerce_declared_value(typed.clone(), Some(declared)),
            Some(typed)
        );
    }

    #[test]
    fn enum_matching_normalises_to_the_declared_spelling() {
        // "Ready" and "ready" are one status. Storing both would split every
        // aggregate over the predicate, so the declared spelling wins.
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 42);
        __seed_memory_row(&metadata, memory_id, scope);

        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:clone_status",
                "ReAdY",
                false,
                StatementKind::Fact,
                None,
            ),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);
        let rows = __statements_for(&rtxn, scope, alice, "mirror", "clone_status");
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].object,
            StatementObject::Value(StatementValue::Text("ready".into())),
            "must store the DECLARED spelling, not the tier's casing",
        );
    }

    #[test]
    fn a_declared_value_object_stays_a_literal_even_when_it_names_an_entity() {
        // `blocked_by` declares `object: Value<text>`, so its object is a
        // literal whatever the tier guessed. The case that breaks it is an
        // object whose TEXT happens to match an entity the same memory
        // mentioned: the tier sets `object_is_entity`, and if the declared
        // constraint does not win, the statement binds to that entity instead
        // of storing the words — producing a self-referential edge like
        // `trello-clone-v7 -(clone_status)-> trello-clone-v7` rather than the
        // status value.
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 31);
        __seed_memory_row(&metadata, memory_id, scope);

        let outcome = __outcome(vec![
            __alice(),
            // Object text == the mentioned entity's name, tier says entity.
            __entity_stmt("brain:blocked_by", "Alice", true, StatementKind::Fact, None),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);
        let rows = __statements_for(&rtxn, scope, alice, "mirror", "blocked_by");
        assert_eq!(rows.len(), 1, "the statement must persist");
        assert_eq!(
            rows[0].object,
            StatementObject::Value(StatementValue::Text("Alice".into())),
            "a declared Value<text> object must stay a literal, not bind to the entity",
        );
    }

    #[test]
    fn a_declared_relation_type_does_not_also_mint_a_predicate() {
        // A name the namespace declares ONLY as a relation type, emitted as a
        // statement triple with an entity object, is written to the relations
        // table, and only there. ALSO minting an `ImplicitFromWrite` predicate
        // of the same name leaves a row nothing ever references — a duplicate
        // of a name the schema already declares on the other axis, which then
        // shows up in the operator's promotion shortlist.
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 21);
        __seed_memory_row(&metadata, memory_id, scope);

        let mut outcome = __outcome(vec![
            __alice(),
            __entity_stmt("brain:clones", "Linear", true, StatementKind::Fact, None),
        ]);
        // The object is an entity the classifier found in the same memory.
        let source = __cited_text(&outcome);
        outcome
            .items
            .push(__mention_in(&source, "Linear", "mirror:CloneEnv"));
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        // The edge landed.
        let rt = brain_metadata::relation_type_lookup_by_qname(
            &rtxn,
            brain_metadata::DeclScope::base("mirror"),
            "clones",
        )
        .unwrap()
        .expect("mirror:clones declared");
        let alice = __alice_in(&rtxn, scope);
        let edges = brain_metadata::relation::ops::relation_list_from(
            &rtxn,
            scope,
            alice,
            &brain_metadata::relation::ops::RelationListFilter {
                relation_type: Some(rt.id),
                current_only: true,
                limit: 0,
            },
        )
        .unwrap();
        assert_eq!(edges.len(), 1, "the triple must persist as a relation");

        // And no predicate twin was minted on either namespace spelling.
        for ns in ["mirror", "brain"] {
            assert!(
                brain_metadata::predicate_lookup_by_qname(
                    &rtxn,
                    brain_metadata::DeclScope::base(ns),
                    "clones"
                )
                .unwrap()
                .is_none(),
                "{ns}:clones must not be minted as a predicate",
            );
        }
    }

    #[test]
    fn a_declared_relation_type_with_an_unresolvable_object_still_gets_a_predicate() {
        // The deferred mint is predicated on the LLM's `object_is_entity`
        // flag, which is a prediction. When the surface does not resolve to an
        // entity the triple is an ordinary value statement after all, and it
        // must still get a predicate rather than being silently lost.
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 22);
        __seed_memory_row(&metadata, memory_id, scope);

        // `object_is_entity: false` → the earlier guard drops a declared
        // relation type carrying a value object, so use the entity axis with a
        // surface no entity mention backs.
        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:clones",
                "a product nobody mentioned",
                true,
                StatementKind::Fact,
                None,
            ),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        // Whichever axis it landed on, the triple was not dropped on the floor.
        let alice = __alice_in(&rtxn, scope);
        // The namespace declares `clones` only as a relation type, so the
        // value statement's predicate is coined under the emitted `brain:`
        // prefix (see `vocab_target_namespace`).
        let as_statement = __statements_for(&rtxn, scope, alice, "brain", "clones");
        let rt = brain_metadata::relation_type_lookup_by_qname(
            &rtxn,
            brain_metadata::DeclScope::base("mirror"),
            "clones",
        )
        .unwrap()
        .expect("declared");
        let as_relation = brain_metadata::relation::ops::relation_list_from(
            &rtxn,
            scope,
            alice,
            &brain_metadata::relation::ops::RelationListFilter {
                relation_type: Some(rt.id),
                current_only: true,
                limit: 0,
            },
        )
        .unwrap();
        assert!(
            as_statement.len() + as_relation.len() == 1,
            "the triple must persist exactly once, on one axis or the other",
        );
    }

    #[test]
    fn a_value_that_violates_a_declared_number_type_is_refused() {
        // `success_rate` is declared `object: Value<number>`. A tier can hand
        // it "medium"; storing that verbatim as text makes a numeric read over
        // the predicate silently skip the row, and the typed graph then holds
        // a fact contradicting its own schema.
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 23);
        __seed_memory_row(&metadata, memory_id, scope);

        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:success_rate",
                "medium",
                false,
                StatementKind::Fact,
                None,
            ),
            // A coercible sibling, so the test distinguishes "rejected the bad
            // one" from "rejected everything".
            __entity_stmt(
                "brain:success_rate",
                "0.62",
                false,
                StatementKind::Fact,
                None,
            ),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);
        let rows = __statements_for(&rtxn, scope, alice, "mirror", "success_rate");
        assert_eq!(rows.len(), 1, "only the numeric value may persist");
        assert_eq!(
            rows[0].object,
            StatementObject::Value(StatementValue::Float(0.62)),
        );
    }

    #[test]
    fn apply_resolves_declared_vocabulary_of_memory_namespace() {
        use brain_core::{MemoryId, StatementKind};
        use brain_metadata::relation::ops::{relation_list_from, RelationListFilter};
        use brain_metadata::relation_type_lookup_by_qname;

        let (worker, ctx, metadata) = __join_env();
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 7);
        __seed_memory_row(&metadata, memory_id, scope);

        let mut outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:success_rate",
                "0.74",
                false,
                StatementKind::Attribute,
                None,
            ),
            __entity_stmt(
                "brain:blocked_by",
                "the OAuth login flow",
                false,
                StatementKind::Fact,
                None,
            ),
            // Declared as a RELATION TYPE: routed to the typed edge even though
            // the LLM classified it as a Fact.
            __entity_stmt("brain:clones", "Linear", true, StatementKind::Fact, None),
            // Direct relation mention path.
            ExtractedItem::RelationMention(brain_extractors::RelationMention {
                relation_type_qname: "brain:forked_from".into(),
                subject_text: "Alice".into(),
                object_text: "linear-sandbox".into(),
                confidence: 0.9,
                extractor_id: 3,
            }),
        ]);
        // Both relation objects are entities the classifier found in the memory.
        let source = __cited_text(&outcome);
        for object in ["Linear", "linear-sandbox"] {
            outcome
                .items
                .push(__mention_in(&source, object, "mirror:CloneEnv"));
        }
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);

        let rate = __statements_for(&rtxn, scope, alice, "mirror", "success_rate");
        assert_eq!(
            rate.len(),
            1,
            "success_rate must resolve to mirror:success_rate"
        );
        assert_eq!(
            rate[0].kind,
            StatementKind::Fact,
            "declared Fact kind must override the LLM's Attribute guess"
        );
        assert_eq!(
            rate[0].object,
            StatementObject::Value(StatementValue::Float(0.74)),
            "declared Value<number> must store a number, not text"
        );
        let blocked = __statements_for(&rtxn, scope, alice, "mirror", "blocked_by");
        assert_eq!(
            blocked.len(),
            1,
            "blocked_by must resolve to mirror:blocked_by"
        );
        assert_eq!(blocked[0].kind, StatementKind::Fact);

        // No open-vocab brain: twins were coined for the declared predicates.
        for name in ["success_rate", "blocked_by"] {
            assert!(
                brain_metadata::predicate_lookup_by_qname(
                    &rtxn,
                    brain_metadata::DeclScope::base("brain"),
                    name
                )
                .unwrap()
                .is_none(),
                "brain:{name} must not be coined for a declared mirror predicate"
            );
        }

        // Both relations landed on the declared mirror: relation types.
        for name in ["clones", "forked_from"] {
            let rt = relation_type_lookup_by_qname(
                &rtxn,
                brain_metadata::DeclScope::base("mirror"),
                name,
            )
            .unwrap()
            .expect("declared relation type");
            let rels = relation_list_from(
                &rtxn,
                scope,
                alice,
                &RelationListFilter {
                    relation_type: Some(rt.id),
                    current_only: true,
                    limit: 0,
                },
            )
            .unwrap();
            assert_eq!(rels.len(), 1, "one Alice --mirror:{name}--> edge");
            assert!(
                relation_type_lookup_by_qname(
                    &rtxn,
                    brain_metadata::DeclScope::base("brain"),
                    name
                )
                .unwrap()
                .is_none(),
                "brain:{name} relation type must not be coined"
            );
        }
    }

    /// Declared vocabulary beats embedding consolidation onto a `brain:`
    /// synonym: with an existing open-vocab `brain:success_rates` whose
    /// embedding is identical (cosine 1.0 ≥ floor), a `mirror` memory's
    /// `brain:success_rate` still lands on `mirror:success_rate`.
    #[test]
    fn declared_predicate_wins_over_brain_consolidation() {
        use brain_core::{MemoryId, StatementKind};
        use brain_embed::{Dispatcher, VECTOR_DIM};

        struct ConstEmbed;
        impl Dispatcher for ConstEmbed {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move {
                    let mut v = [0.0; VECTOR_DIM];
                    v[0] = 1.0;
                    Ok(v)
                })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move {
                    let mut out = Vec::with_capacity(t.len());
                    for t in t {
                        out.push(self.embed(t).await?);
                    }
                    Ok(out)
                })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xCE; 16]
            }
        }

        let (worker, ctx, metadata) = __join_env();
        let worker = worker.with_embed_deps(EmbeddingDeps {
            hnsw: std::sync::Arc::new(parking_lot::RwLock::new(
                brain_index::entity_hnsw::EntityHnswIndex::new(
                    brain_index::entity_hnsw::EntityHnswParams::default(),
                )
                .unwrap(),
            )),
            embedder: std::sync::Arc::new(ConstEmbed) as std::sync::Arc<dyn Dispatcher>,
            embed_threshold: brain_extractors::resolver::EMBED_RESOLVE_THRESHOLD,
        });
        // An existing open-vocab brain: near-synonym carrying a vector.
        {
            let wtxn = metadata.write_txn().unwrap();
            let p = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("brain"),
                "success_rates",
                0,
                1,
            )
            .unwrap();
            let mut v = vec![0.0f32; VECTOR_DIM];
            v[0] = 1.0;
            brain_metadata::predicate_embedding_put(&wtxn, p, &v).unwrap();
            wtxn.commit().unwrap();
        }
        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 8);
        __seed_memory_row(&metadata, memory_id, scope);
        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:success_rate",
                "0.5",
                false,
                StatementKind::Fact,
                None,
            ),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, scope);
        assert_eq!(
            __statements_for(&rtxn, scope, alice, "mirror", "success_rate").len(),
            1,
            "declared mirror:success_rate must win"
        );
        assert!(
            __statements_for(&rtxn, scope, alice, "brain", "success_rates").is_empty(),
            "must not consolidate onto the brain: synonym"
        );
    }

    #[test]
    fn the_apply_pass_embeds_on_the_source_memorys_tenant_credential() {
        use brain_core::{MemoryId, StatementKind};
        use brain_embed::{Dispatcher, VECTOR_DIM};
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        use std::sync::Arc;

        /// Counts the embeds it served, so the test can tell which key paid.
        struct CountingEmbedder {
            calls: Arc<AtomicUsize>,
        }

        impl Dispatcher for CountingEmbedder {
            fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move {
                    self.calls.fetch_add(1, AtomicOrdering::SeqCst);
                    let mut v = [0.0; VECTOR_DIM];
                    v[0] = 1.0;
                    Ok(v)
                })
            }
            fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move {
                    let mut out = Vec::with_capacity(t.len());
                    for t in t {
                        out.push(self.embed(t).await?);
                    }
                    Ok(out)
                })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xB3; 16]
            }
        }

        /// Serves one embedder to exactly one namespace, and records every
        /// scope it was asked about.
        struct TenantEmbedderDouble {
            serves: String,
            embedder: Arc<dyn Dispatcher>,
            asked: std::sync::Mutex<Vec<(String, [u8; 16])>>,
        }

        impl std::fmt::Debug for TenantEmbedderDouble {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("TenantEmbedderDouble")
                    .finish_non_exhaustive()
            }
        }

        impl brain_ops::embed_credential::TenantEmbedderResolver for TenantEmbedderDouble {
            fn embedder_for(
                &self,
                namespace: &str,
                space: [u8; 16],
            ) -> Result<
                Option<Arc<dyn Dispatcher>>,
                brain_ops::embed_credential::TenantEmbedderResolutionError,
            > {
                self.asked
                    .lock()
                    .expect("asked log")
                    .push((namespace.to_string(), space));
                Ok((namespace == self.serves).then(|| self.embedder.clone()))
            }
        }

        let (worker, ctx, metadata) = __join_env();
        // The embedder the shard wired into the resolver bundle. Once the
        // memory's namespace brings its own key this one must never run.
        let wired_calls = Arc::new(AtomicUsize::new(0));
        let tenant_calls = Arc::new(AtomicUsize::new(0));
        let worker = worker.with_embed_deps(EmbeddingDeps {
            hnsw: Arc::new(parking_lot::RwLock::new(
                brain_index::entity_hnsw::EntityHnswIndex::new(
                    brain_index::entity_hnsw::EntityHnswParams::default(),
                )
                .unwrap(),
            )),
            embedder: Arc::new(CountingEmbedder {
                calls: wired_calls.clone(),
            }) as Arc<dyn Dispatcher>,
            embed_threshold: brain_extractors::resolver::EMBED_RESOLVE_THRESHOLD,
        });
        let resolver = Arc::new(TenantEmbedderDouble {
            serves: "mirror".to_string(),
            embedder: Arc::new(CountingEmbedder {
                calls: tenant_calls.clone(),
            }),
            asked: std::sync::Mutex::new(Vec::new()),
        });
        let ctx = crate::context::WorkerContext {
            ops: Rc::new(
                (*ctx.ops)
                    .clone()
                    .with_tenant_embedder_resolver(Some(resolver.clone())),
            ),
            shutdown: ctx.shutdown.clone(),
        };

        let scope = __upload_schema_scope(&ctx, &metadata, __MIRROR_PERSON_SCHEMA, "mirror");
        let memory_id = MemoryId::pack(0, 1, 9);
        __seed_memory_row(&metadata, memory_id, scope);
        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:zqx_unrelated_predicate",
                "0.5",
                false,
                StatementKind::Fact,
                None,
            ),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        glommio::LocalExecutorBuilder::default()
            .make()
            .expect("create glommio test executor")
            .run(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        assert!(
            tenant_calls.load(AtomicOrdering::SeqCst) > 0,
            "the apply pass must embed on the credential the source memory's \
             namespace registered"
        );
        assert_eq!(
            wired_calls.load(AtomicOrdering::SeqCst),
            0,
            "the shard's own embedder must not be billed for a namespace that \
             brought a key"
        );
        let asked = resolver.asked.lock().expect("asked log").clone();
        assert_eq!(
            asked.as_slice(),
            &[("mirror".to_string(), scope.space_id_bytes)],
            "the apply pass resolves once, under the source memory's own scope"
        );
    }

    /// Tenant isolation: a memory in a namespace WITHOUT a schema behaves
    /// exactly as before (`brain:blocked_by` stays `brain:`), and an emitted
    /// qname naming ANOTHER namespace's declared vocabulary is coerced to
    /// `brain:` rather than written into that namespace.
    #[test]
    fn declared_vocabulary_never_crosses_namespaces() {
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let _mirror = __upload_schema_scope(&ctx, &metadata, __MIRROR_SCHEMA, "mirror");
        let globex = __upload_schema_scope(
            &ctx,
            &metadata,
            "namespace globex\ndefine entity_type Person { attributes {} }",
            "globex",
        );
        let memory_id = MemoryId::pack(0, 1, 9);
        __seed_memory_row(&metadata, memory_id, globex);
        let outcome = __outcome(vec![
            __alice(),
            __entity_stmt(
                "brain:blocked_by",
                "a flaky CI",
                false,
                StatementKind::Fact,
                None,
            ),
            __entity_stmt(
                "mirror:success_rate",
                "0.9",
                false,
                StatementKind::Fact,
                None,
            ),
        ]);
        __cite_outcome(&metadata, memory_id, &outcome);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        let alice = __alice_in(&rtxn, globex);
        assert_eq!(
            __statements_for(&rtxn, globex, alice, "brain", "blocked_by").len(),
            1,
            "a namespace declaring no predicate keeps the open-vocab brain: predicate"
        );
        assert!(
            __statements_for(&rtxn, globex, alice, "mirror", "blocked_by").is_empty(),
            "a globex memory must never resolve onto mirror's vocabulary"
        );
        assert!(
            __statements_for(&rtxn, globex, alice, "mirror", "success_rate").is_empty(),
            "an emitted foreign qname must not write into mirror's vocabulary"
        );
        let coerced = __statements_for(&rtxn, globex, alice, "brain", "success_rate");
        assert_eq!(coerced.len(), 1, "foreign qname coerced to brain:");
        assert_eq!(
            coerced[0].object,
            StatementObject::Value(StatementValue::Text("0.9".into())),
            "mirror's declared Value<number> must not apply to a globex memory"
        );
    }

    /// The per-memory prompt block carries ONLY the owning namespace's
    /// declared vocabulary, appended after the existing `brain:` candidates.
    #[test]
    fn declared_vocab_blocks_are_per_namespace() {
        let (_worker, ctx, metadata) = __join_env();
        let _ = __upload_schema_scope(&ctx, &metadata, __MIRROR_SCHEMA, "mirror");
        let mem_namespaces = vec![
            "mirror".to_string(),
            "globex".to_string(),
            SYSTEM_NAMESPACE.to_string(),
            "mirror".to_string(),
        ];
        let rtxn = metadata.read_txn().unwrap();
        let blocks = declared_vocab_blocks(&rtxn, &mem_namespaces);
        assert_eq!(
            blocks.len(),
            1,
            "only mirror declares vocabulary: {blocks:?}"
        );
        let block = &blocks["mirror"];
        assert!(
            block.contains("- mirror:success_rate (Fact, Value<number>)"),
            "{block}"
        );
        assert!(
            block.contains("- mirror:clones (Any -> Any, many-to-one)"),
            "{block}"
        );

        let mems: Vec<CoreMemory> = (1..=4).map(|i| make_mem(i, "text")).collect();
        let mut map: HashMap<MemoryId, String> = HashMap::new();
        map.insert(mems[0].id, "- brain:works_at\n".to_string());
        merge_declared_vocab_blocks(&mut map, &mems, &mem_namespaces, &blocks);

        let m0 = &map[&mems[0].id];
        assert!(m0.starts_with("- brain:works_at\n\n"), "{m0}");
        assert!(m0.ends_with(block.as_str()), "{m0}");
        assert!(
            !map.contains_key(&mems[1].id),
            "globex memory gets no block"
        );
        assert!(!map.contains_key(&mems[2].id), "brain memory gets no block");
        assert_eq!(
            &map[&mems[3].id], block,
            "second mirror memory gets the block"
        );
        // Deterministic: re-rendering yields identical bytes.
        assert_eq!(declared_vocab_blocks(&rtxn, &mem_namespaces), blocks);
    }

    /// Declared kind prompt blocks contain only the owning namespace's kinds
    /// while retaining the deployment-wide built-in taxonomy.
    #[test]
    fn declared_kinds_blocks_are_scoped_to_memory_namespace() {
        let (_worker, ctx, metadata) = __join_env();
        const MIRROR_KINDS: &str = r#"
namespace mirror
define kind clone_run {
    cardinality: set
    temporal: event
    hint: "a clone finished a run"
}
"#;
        const GLOBEX_KINDS: &str = r#"
namespace globex
define kind audit_entry {
    cardinality: set
    temporal: event
    hint: "an audit entry landed"
}
"#;
        let _ = __upload_schema_scope(&ctx, &metadata, MIRROR_KINDS, "mirror");
        let _ = __upload_schema_scope(&ctx, &metadata, GLOBEX_KINDS, "globex");
        let rtxn = metadata.read_txn().unwrap();
        let blocks = declared_kinds_blocks(&rtxn, &["mirror".into(), "globex".into()]);
        let mirror = &blocks["mirror"];
        assert!(mirror.contains("mirror:clone_run"));
        assert!(mirror.contains("a clone finished a run"));
        assert!(!mirror.contains("audit_entry"));
        assert!(!mirror.contains("an audit entry landed"));
        let globex = &blocks["globex"];
        assert!(globex.contains("globex:audit_entry"));
        assert!(globex.contains("an audit entry landed"));
        assert!(!globex.contains("clone_run"));
        assert!(!globex.contains("a clone finished a run"));
        assert!(mirror.contains("Attribute"));
        assert!(globex.contains("Attribute"));
    }

    // ----- Per-namespace entity-type vocabulary. -----

    #[test]
    fn group_indices_by_namespace_preserves_first_seen_order() {
        let ns: Vec<String> = ["mirror", "globex", "mirror", "brain", "globex"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            group_indices_by_namespace(&ns),
            vec![
                ("mirror", vec![0, 2]),
                ("globex", vec![1, 4]),
                ("brain", vec![3]),
            ]
        );
        assert!(group_indices_by_namespace(&[]).is_empty());
    }

    /// Schema entity types are visible to their own namespace.
    #[test]
    fn entity_vocab_is_scoped_to_memory_namespace() {
        let (_worker, ctx, metadata) = __join_env();
        let _ = __upload_schema_scope(&ctx, &metadata, __MIRROR_SCHEMA, "mirror");
        let _ = __plain_namespace_scope(&ctx, &metadata, "globex");
        let rtxn = metadata.read_txn().unwrap();
        let vocab = entity_vocab_by_namespace(
            &rtxn,
            &[
                "mirror".to_string(),
                "globex".to_string(),
                "brain".to_string(),
            ],
        );
        let has = |ns: &str, l: &str| vocab[ns].labels.iter().any(|x| x == l);
        // Types registered outside any namespace schema (the fixture's own
        // vocabulary) reach every namespace alike; only a schema declaration
        // scopes a type to its namespace.
        let shared = |ns: &str| {
            let mut labels: Vec<&String> = vocab[ns]
                .labels
                .iter()
                .filter(|label| label.as_str() != "brain:CloneEnv")
                .collect();
            labels.sort_unstable();
            labels
        };
        assert_eq!(shared("mirror"), shared("globex"));
        assert_eq!(shared("globex"), shared("brain"));
        assert!(
            has("mirror", "brain:CloneEnv"),
            "mirror sees its own CloneEnv"
        );
        assert!(vocab["mirror"].block.contains("- brain:CloneEnv\n"));
        for ns in ["globex", "brain"] {
            assert!(
                !has(ns, "brain:CloneEnv"),
                "{ns} must not see mirror's CloneEnv"
            );
            assert!(!vocab[ns].block.contains("CloneEnv"), "{ns}");
        }
    }

    /// A missing namespace vocabulary is authoritative and must reach the
    /// classifier as an empty label set instead of activating shard labels.
    #[test]
    fn a_namespace_with_no_vocab_gets_empty_labels_not_the_shard_set() {
        use brain_core::{ExtractorId as TestExtractorId, ExtractorKind};
        use std::sync::Mutex as StdMutex;

        let seen: RecordingSeen = Arc::new(StdMutex::new(Vec::new()));
        let extractors: Vec<Arc<dyn Extractor>> = vec![Arc::new(RecordingLabels {
            id: TestExtractorId::from(4),
            kind: ExtractorKind::Classifier,
            name: "brain:classifier".into(),
            seen: seen.clone(),
        })];
        let mems = vec![make_mem(30, "a")];
        let mem_namespaces = vec!["globex".to_string()];
        let entity_vocab: HashMap<String, NamespaceEntityVocab> = HashMap::new();
        let _ = futures_lite::future::block_on(run_pipeline_per_namespace(
            extractors,
            &mems,
            &mem_namespaces,
            None,
            &entity_vocab,
            None,
            &HashMap::new(),
            None,
            &ClassifierBatchState::default(),
            &test_classifier_budget(),
        ));
        let recorded = seen.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].2, Some(Vec::new()));
    }

    /// End to end through the pipeline: each LLM / classifier call receives
    /// ONLY its memory's namespace vocabulary, and outcomes come back in
    /// batch order.
    #[test]
    fn pipeline_hands_each_namespace_its_own_entity_types() {
        use brain_core::ExtractorId as TestExtractorId;
        use brain_core::ExtractorKind;
        use brain_extractors::{ExtractionFuture, ExtractionResult, Extractor as TestExtractor};
        use std::sync::Mutex as StdMutex;

        type Seen = Arc<StdMutex<Vec<(u128, Option<String>, Option<Vec<String>>)>>>;
        struct Recording {
            id: TestExtractorId,
            kind: ExtractorKind,
            name: String,
            seen: Seen,
        }
        impl TestExtractor for Recording {
            fn id(&self) -> TestExtractorId {
                self.id
            }
            fn kind(&self) -> ExtractorKind {
                self.kind
            }
            fn name(&self) -> &str {
                &self.name
            }
            fn run<'a>(
                &'a self,
                ctx: &'a ExtractionContext<'a>,
                mem: &'a CoreMemory,
            ) -> ExtractionFuture<'a> {
                let seen = self.seen.clone();
                let rec = (
                    mem.id.raw(),
                    ctx.declared_entity_types.map(str::to_string),
                    ctx.entity_type_labels.map(<[String]>::to_vec),
                );
                // Tag the outcome with the memory id so batch order is checkable.
                let item = ExtractedItem::EntityMention(EntityMention {
                    entity_type_qname: "fixture:Person".into(),
                    text: format!("m{}", mem.id.raw()),
                    start: 0,
                    end: 0,
                    confidence: 0.9,
                    extractor_id: self.id.raw(),
                });
                Box::pin(async move {
                    seen.lock().unwrap().push(rec);
                    ExtractionResult::success(vec![item], 0, 0)
                })
            }
        }

        let llm_seen: Seen = Arc::new(StdMutex::new(Vec::new()));
        let cls_seen: Seen = Arc::new(StdMutex::new(Vec::new()));
        let extractors: Vec<Arc<dyn Extractor>> = vec![
            Arc::new(Recording {
                id: TestExtractorId::from(2),
                kind: ExtractorKind::Classifier,
                name: "brain:classifier".into(),
                seen: cls_seen.clone(),
            }),
            Arc::new(Recording {
                id: TestExtractorId::from(3),
                kind: ExtractorKind::Llm,
                name: "brain:llm".into(),
                seen: llm_seen.clone(),
            }),
        ];
        let vocab = |labels: &[&str]| {
            let labels: Vec<String> = labels.iter().map(|s| s.to_string()).collect();
            NamespaceEntityVocab {
                block: brain_metadata::render_entity_type_labels_block(&labels),
                labels,
            }
        };
        let mut entity_vocab = HashMap::new();
        entity_vocab.insert(
            "mirror".to_string(),
            vocab(&["fixture:Person", "brain:CloneEnv"]),
        );
        entity_vocab.insert("globex".to_string(), vocab(&["fixture:Person"]));

        let mems = vec![make_mem(20, "a"), make_mem(21, "b"), make_mem(22, "c")];
        let mem_namespaces = vec![
            "mirror".to_string(),
            "globex".to_string(),
            "mirror".to_string(),
        ];
        let outcomes = futures_lite::future::block_on(run_pipeline_per_namespace(
            extractors,
            &mems,
            &mem_namespaces,
            None,
            &entity_vocab,
            None,
            &HashMap::new(),
            None,
            &ClassifierBatchState::default(),
            &test_classifier_budget(),
        ));

        // Outcomes are scattered back into batch order.
        assert_eq!(outcomes.len(), 3);
        for (m, o) in mems.iter().zip(&outcomes) {
            let want = format!("m{}", m.id.raw());
            assert!(
                o.items
                    .iter()
                    .any(|i| matches!(i, ExtractedItem::EntityMention(e) if e.text == want)),
                "outcome for {want} out of order"
            );
        }

        let globex_id = mems[1].id.raw();
        for (tier, seen) in [("llm", &llm_seen), ("classifier", &cls_seen)] {
            let seen = seen.lock().unwrap();
            assert_eq!(seen.len(), 3, "{tier} ran once per memory");
            for (mid, block, labels) in seen.iter() {
                let block = block.clone().unwrap_or_default();
                let labels = labels.clone().unwrap_or_default();
                if *mid == globex_id {
                    if tier == "llm" {
                        assert!(
                            !block.contains("CloneEnv"),
                            "globex LLM prompt leaked: {block}"
                        );
                        assert!(block.contains("fixture:Person"), "{block}");
                    } else {
                        assert_eq!(labels, vec!["fixture:Person".to_string()], "globex labels");
                    }
                } else if tier == "llm" {
                    assert!(
                        block.contains("- brain:CloneEnv\n"),
                        "mirror prompt: {block}"
                    );
                } else {
                    assert!(
                        labels.contains(&"brain:CloneEnv".to_string()),
                        "mirror labels"
                    );
                }
            }
        }
    }

    // ----- Concurrency of the derivation fan-out. -----

    /// Proof device for "these futures were in flight at the same moment".
    /// Each party announces its arrival and then waits for the others; it only
    /// gets past the wait if the executor had every party started at once.
    ///
    /// The wait gives up after a bounded number of polls instead of blocking
    /// forever, so a caller that runs the parties one after another reports a
    /// failed assertion rather than hanging the test binary.
    struct Rendezvous {
        parties: usize,
        arrived: std::sync::atomic::AtomicUsize,
    }

    impl Rendezvous {
        fn new(parties: usize) -> Arc<Self> {
            Arc::new(Self {
                parties,
                arrived: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        /// Returns true iff every party was mid-flight alongside this one.
        /// The poll budget only has to exceed the number of parties; it is
        /// generous so a loaded machine cannot turn a pass into a flake.
        async fn wait(&self) -> bool {
            use std::sync::atomic::Ordering;
            self.arrived.fetch_add(1, Ordering::SeqCst);
            for _ in 0..1024 {
                if self.arrived.load(Ordering::SeqCst) >= self.parties {
                    return true;
                }
                YieldOnce::default().await;
            }
            false
        }
    }

    /// Returns `Pending` exactly once, re-waking itself, so the executor gets
    /// a turn to drive the sibling futures before polling this one again.
    #[derive(Default)]
    struct YieldOnce {
        yielded: bool,
    }

    impl Future for YieldOnce {
        type Output = ();

        fn poll(mut self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<()> {
            if self.yielded {
                return std::task::Poll::Ready(());
            }
            self.yielded = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    }

    /// An extractor whose every call parks on a shared rendezvous and reports,
    /// as an entity mention, whether its siblings were running at the same
    /// time. The mention text also carries the memory id and the summary this
    /// call was handed, so ordering and context routing stay checkable.
    struct Rendezvousing {
        id: brain_core::ExtractorId,
        kind: brain_core::ExtractorKind,
        name: String,
        gate: Arc<Rendezvous>,
    }

    impl Extractor for Rendezvousing {
        fn id(&self) -> brain_core::ExtractorId {
            self.id
        }
        fn kind(&self) -> brain_core::ExtractorKind {
            self.kind
        }
        fn name(&self) -> &str {
            &self.name
        }
        fn run<'a>(
            &'a self,
            ctx: &'a ExtractionContext<'a>,
            mem: &'a CoreMemory,
        ) -> brain_extractors::ExtractionFuture<'a> {
            let gate = self.gate.clone();
            let ext_id = self.id.raw();
            let memory_id = mem.id.raw();
            let summary = ctx
                .extractor_context
                .and_then(|m| m.get(&mem.id))
                .and_then(|c| c.summary.clone())
                .unwrap_or_else(|| "none".to_string());
            Box::pin(async move {
                let overlapped = gate.wait().await;
                let item = ExtractedItem::EntityMention(EntityMention {
                    entity_type_qname: "fixture:Person".into(),
                    text: format!("e{ext_id}/m{memory_id}/{summary}/{overlapped}"),
                    start: 0,
                    end: 0,
                    confidence: 1.0,
                    extractor_id: ext_id,
                });
                ExtractionResult::success(vec![item], 0, 0)
            })
        }
    }

    /// Every mention text a batch of outcomes produced, flattened in outcome
    /// order so the caller can assert on ordering as well as content.
    fn mention_texts(outcomes: &[PipelineOutcome]) -> Vec<String> {
        outcomes
            .iter()
            .flat_map(|o| o.items.iter())
            .filter_map(|i| match i {
                ExtractedItem::EntityMention(e) => Some(e.text.clone()),
                _ => None,
            })
            .collect()
    }

    /// Calibrates the proof device the two tests below depend on: awaiting the
    /// parties one after another must NOT report overlap, while composing them
    /// must. Without this, a passing overlap assertion could mean nothing more
    /// than that the rendezvous always says yes.
    #[test]
    fn the_rendezvous_tells_serial_awaits_from_composed_ones() {
        let gate = Rendezvous::new(2);
        let serial = futures_lite::future::block_on(async {
            let first = gate.wait().await;
            let second = gate.wait().await;
            (first, second)
        });
        assert_eq!(
            serial,
            (false, true),
            "awaited in sequence, the first party is alone while it waits",
        );

        let gate = Rendezvous::new(2);
        let composed = futures_lite::future::block_on(futures_util::future::join_all(vec![
            gate.wait(),
            gate.wait(),
        ]));
        assert_eq!(composed, vec![true, true], "composed, both are in flight");
    }

    /// Two extractors registered in the same tier must have their batches in
    /// flight together: each one parks until the other has entered, which only
    /// resolves if `run_tier_into` composes their futures instead of awaiting
    /// them one after the other.
    #[test]
    fn a_tier_runs_its_extractors_concurrently() {
        let gate = Rendezvous::new(2);
        let extractors: Vec<Arc<dyn Extractor>> = vec![
            Arc::new(Rendezvousing {
                id: brain_core::ExtractorId::from(41),
                kind: brain_core::ExtractorKind::Pattern,
                name: "brain:first".into(),
                gate: gate.clone(),
            }),
            Arc::new(Rendezvousing {
                id: brain_core::ExtractorId::from(42),
                kind: brain_core::ExtractorKind::Pattern,
                name: "brain:second".into(),
                gate,
            }),
        ];
        let mems = vec![make_mem(70, "a")];
        let mem_namespaces = vec![SYSTEM_NAMESPACE.to_string()];

        let outcomes = futures_lite::future::block_on(run_pipeline_batch(
            extractors,
            &mems,
            &mem_namespaces,
            None,
            None,
            None,
            None,
            None,
            None,
            &ClassifierBatchState::default(),
            &test_classifier_budget(),
        ));

        let id = mems[0].id.raw();
        assert_eq!(
            mention_texts(&outcomes),
            vec![
                format!("e41/m{id}/none/true"),
                format!("e42/m{id}/none/true"),
            ],
            "both tier extractors must overlap, and fold in registration order",
        );
    }

    /// Namespace groups must run as one fan-out: each group's pipeline parks
    /// until the other group has entered. The assertion also pins the two
    /// invariants concurrency could have broken — outcomes stay in batch
    /// order, and each memory's extractor context follows it into its own
    /// group (a memory with no context entry still runs).
    #[test]
    fn namespace_groups_run_concurrently() {
        let gate = Rendezvous::new(2);
        let extractors: Vec<Arc<dyn Extractor>> = vec![Arc::new(Rendezvousing {
            id: brain_core::ExtractorId::from(43),
            kind: brain_core::ExtractorKind::Llm,
            name: "brain:llm".into(),
            gate,
        })];

        let mems = vec![make_mem(80, "a"), make_mem(81, "b")];
        let mem_namespaces = vec!["mirror".to_string(), "globex".to_string()];

        // Only the first memory carries a context entry; the second must run
        // regardless, and must not inherit the first's.
        let mut context_map: HashMap<MemoryId, ExtractorContext> = HashMap::new();
        context_map.insert(
            mems[0].id,
            ExtractorContext {
                neighbors: Vec::new(),
                summary: Some("mirror-ctx".to_string()),
            },
        );

        let entity_vocab: HashMap<String, NamespaceEntityVocab> = HashMap::new();
        let outcomes = futures_lite::future::block_on(run_pipeline_per_namespace(
            extractors,
            &mems,
            &mem_namespaces,
            Some(context_map),
            &entity_vocab,
            None,
            &HashMap::new(),
            None,
            &ClassifierBatchState::default(),
            &test_classifier_budget(),
        ));

        let (first, second) = (mems[0].id.raw(), mems[1].id.raw());
        assert_eq!(
            mention_texts(&outcomes),
            vec![
                format!("e43/m{first}/mirror-ctx/true"),
                format!("e43/m{second}/none/true"),
            ],
            "namespace groups must overlap, keep batch order, and keep their own context",
        );
    }

    /// A micro-batch's per-memory context fetches must be one fan-out: every
    /// memory's fetch parks until all of them have entered, which only
    /// resolves if the batch composes the fetches instead of awaiting them one
    /// after another. The assertion also pins what concurrency could have
    /// broken — one entry per memory, each carrying its OWN memory's result
    /// and not a sibling's.
    #[test]
    fn a_batch_fetches_its_memory_contexts_concurrently() {
        let mems = vec![make_mem(90, "a"), make_mem(91, "b"), make_mem(92, "c")];
        let gate = Rendezvous::new(mems.len());
        let metrics = ExtractorMetrics::new();

        let map = futures_lite::future::block_on(context_map_from_fetches(
            &mems,
            &metrics,
            |m: &CoreMemory| {
                let gate = gate.clone();
                let id = m.id.raw();
                async move {
                    let overlapped = gate.wait().await;
                    Ok::<_, String>(ExtractorContext {
                        neighbors: Vec::new(),
                        summary: Some(format!("m{id}/{overlapped}")),
                    })
                }
            },
        ));

        let summaries: Vec<String> = mems
            .iter()
            .map(|m| {
                map.get(&m.id)
                    .and_then(|c| c.summary.clone())
                    .unwrap_or_else(|| "missing".to_string())
            })
            .collect();
        let ids: Vec<u128> = mems.iter().map(|m| m.id.raw()).collect();
        assert_eq!(
            summaries,
            ids.iter()
                .map(|id| format!("m{id}/true"))
                .collect::<Vec<_>>(),
            "every memory's context fetch must overlap the others and land under its own id",
        );
        assert_eq!(map.len(), mems.len(), "exactly one entry per input memory");
    }

    /// Micro-batches inside the in-flight window must be live at the same
    /// moment: each one parks until every other has entered, which only
    /// resolves if the driver composes them instead of awaiting each in turn.
    /// Each task reports whether it overlapped, so the sum is the number of
    /// batches that genuinely ran together.
    #[test]
    fn micro_batches_overlap_inside_the_in_flight_window() {
        let gate = Rendezvous::new(3);
        let batches = (0..3).map(|_| {
            let gate = gate.clone();
            async move { usize::from(gate.wait().await) }
        });

        let overlapped =
            futures_lite::future::block_on(run_bounded_concurrently(batches, 3, || false));
        assert_eq!(
            overlapped, 3,
            "every micro-batch in the window must be in flight alongside the others",
        );
    }

    /// The window is a real bound, not a hint: with six batches queued behind
    /// a window of two, at no instant may more than two be resident. This is
    /// the property the preparation-stage memory ceiling rests on.
    #[test]
    fn the_in_flight_window_bounds_resident_micro_batches() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let batches = (0..6).map(|_| {
            let live = live.clone();
            let peak = peak.clone();
            async move {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                for _ in 0..4 {
                    YieldOnce::default().await;
                }
                live.fetch_sub(1, Ordering::SeqCst);
                1
            }
        });

        let drained =
            futures_lite::future::block_on(run_bounded_concurrently(batches, 2, || false));
        assert_eq!(drained, 6, "every queued micro-batch must still be drained");
        assert_eq!(
            peak.load(Ordering::SeqCst),
            2,
            "never more micro-batches resident than the window allows",
        );
    }

    #[test]
    fn extraction_idle_wait_requires_work_or_deadline() {
        let (mut worker, _, _) = __join_env();
        let (space_tx, space_rx) = flume::bounded(1);
        *worker.next_wake.lock() = None;
        worker = worker.with_space_input(space_rx);
        assert!(worker.event_driven());
        glommio::LocalExecutor::default().run(async {
            assert!(glommio::timer::timeout(Duration::from_millis(30), async {
                worker.wait_for_work().await;
                Ok(())
            })
            .await
            .is_err());
            space_tx.try_send(()).unwrap();
            glommio::timer::timeout(Duration::from_millis(30), async {
                worker.wait_for_work().await;
                Ok(())
            })
            .await
            .unwrap();
            *worker.next_wake.lock() = Some(Instant::now() + Duration::from_millis(5));
            glommio::timer::timeout(Duration::from_millis(50), async {
                worker.wait_for_work().await;
                Ok(())
            })
            .await
            .unwrap();
        });
    }

    /// The cycle's runtime cut-off and the shutdown signal stop the worker
    /// LAUNCHING further micro-batches; the ones already in flight run to
    /// completion, because each one owns durable queue-row removals and
    /// per-memory stage publishes that must not be abandoned half-done.
    #[test]
    fn the_cycle_cut_off_stops_launching_and_lets_the_launched_finish() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let launched = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));
        let batches = (0..8).map(|_| {
            let launched = launched.clone();
            let completed = completed.clone();
            async move {
                launched.fetch_add(1, Ordering::SeqCst);
                for _ in 0..4 {
                    YieldOnce::default().await;
                }
                completed.fetch_add(1, Ordering::SeqCst);
                1
            }
        });

        // Trips as soon as anything is running, standing in for the runtime
        // budget expiring or the shard being told to shut down mid-cycle.
        let cut_off = launched.clone();
        let drained =
            futures_lite::future::block_on(run_bounded_concurrently(batches, 2, move || {
                cut_off.load(Ordering::SeqCst) > 0
            }));

        assert_eq!(
            launched.load(Ordering::SeqCst),
            2,
            "the cut-off must stop further micro-batches from being launched",
        );
        assert_eq!(
            completed.load(Ordering::SeqCst),
            2,
            "every micro-batch already in flight must still run to completion",
        );
        assert_eq!(drained, 2, "the cycle counts only what actually ran");
    }

    #[test]
    fn classifier_identity_accepts_numeric_leading_cited_spans() {
        for name in [
            "42 東京",
            "42 東京 International Advanced Systems Research and Development Center",
        ] {
            let source = format!("• {name}");
            let start = "• ".len();
            let mut mention = EntityMention {
                entity_type_qname: "fixture:Organization".into(),
                text: name.into(),
                start,
                end: source.len(),
                confidence: 0.9,
                extractor_id: 2,
            };
            assert!(classifier_mention_is_cited(&mention, &source));
            mention.start = start + "42 ".len() + 1;
            assert!(!classifier_mention_is_cited(&mention, &source));
        }
    }

    #[test]
    fn entity_guard_rejects_json_fragments_and_selector_ids() {
        for bad in [
            "Mirror},{",
            "{\"name\":\"Acme\"}",
            "Acme\",\"",
            "Acme\"",
            "[Acme",
            "Acme)",
            "space:da6ce18abcb75e7bacc022e44956b287",
        ] {
            assert!(
                !entity_mention_is_acceptable(bad),
                "{bad:?} must be rejected"
            );
            assert!(!statement_subject_mintable(bad), "{bad:?} must not mint");
        }
        for good in [
            "Mirror",
            "AT&T",
            "Ben & Jerry's",
            "Q3 roadmap (draft)",
            "\"Linear\"",
            "linear-sandbox",
            "space:not-a-selector",
        ] {
            assert!(
                entity_mention_is_acceptable(good),
                "{good:?} must be accepted"
            );
        }
    }

    /// End to end: a JSON-fragment surface from any tier never becomes an
    /// entity, neither via pass 1 nor as a coined statement subject.
    #[test]
    fn apply_never_mints_json_fragment_entity() {
        use brain_core::{MemoryId, StatementKind};

        let (worker, ctx, metadata) = __join_env();
        let memory_id = MemoryId::pack(0, 1, 10);
        __seed_memory_row(&metadata, memory_id, __ts());
        let outcome = __outcome(vec![
            ExtractedItem::EntityMention(EntityMention {
                entity_type_qname: "fixture:Organization".into(),
                text: "Mirror},{".into(),
                start: 0,
                end: 9,
                confidence: 0.9,
                extractor_id: 3,
            }),
            ExtractedItem::StatementMention(brain_extractors::StatementMention {
                kind: statement_kind_to_byte(StatementKind::Fact),
                subject_text: Some("space:da6ce18abcb75e7bacc022e44956b287".into()),
                subject_is_memory: false,
                predicate_qname: "brain:role".into(),
                object_text: Some("lead".into()),
                confidence: 0.9,
                extractor_id: 3,
                is_stateful: false,
                object_is_entity: false,
                event_at_unix_nanos: None,
                subject_is_self: false,
                retract: false,
            }),
        ]);
        futures_lite::future::block_on(apply_outcome(&worker, &ctx, memory_id, &outcome))
            .expect("apply_outcome");

        let rtxn = metadata.read_txn().unwrap();
        for name in ["Mirror},{", "space:da6ce18abcb75e7bacc022e44956b287"] {
            let hits = brain_metadata::entity_resolve_canonical_all_types(
                &rtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                __ts(),
                name,
            )
            .unwrap_or_default();
            assert!(hits.is_empty(), "{name:?} must never be minted: {hits:?}");
        }
    }

    /// The exact-space phase against a fake owner port.
    mod space_drain {
        use std::cell::{Cell, RefCell};
        use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
        use std::num::NonZeroUsize;
        use std::rc::Rc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        use brain_core::nodes::assertion_derivation::{
            AssertionSchema, CandidateOutcome, ComposeFailure, ComposeReason, ComposeRefusal,
            ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationGeneration,
            DerivationKey, DerivationReceipt, DetectFailure, DetectedMatch, DetectedSpans,
            DetectionLabel, DetectionLabelGroup, DetectionLabelId, FactFieldPath, LabelGroupKind,
            SchemaGenerationId, SchemaViewLimits, StageState,
        };
        use brain_core::time::Span;
        use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_extractors::framework::assertion_stages::{
            ComposeInput, ComposePort, DetectInput, DetectPort, StageFuture, StageOutput,
        };
        use brain_metadata::{DerivedCounts, SubjectId, MAX_DERIVATIONS_PER_RECORD};

        use parking_lot::Mutex;

        use super::super::{
            abandonment_verdict, derive_space_attempt, failed_attempt, failed_attempt_reason,
            now_unix_nanos, plan_abandonment, run_space_phase, AbandonmentError, CycleDeadline,
            ExtractorWorker, MemberLifecycle, Released, SpacePermitLimits, SpacePhaseReport,
            SpaceStageFailure, SpaceStageTimeouts, SpaceVerdict, SpaceVisits,
        };
        use crate::context::WorkerContext;
        use crate::worker::Worker;
        use crate::workers::space_backoff::{NO_CREDENTIAL_RETRY_MS, SPACE_BACKOFF_CAPACITY};
        use crate::workers::space_derivation::{
            ActiveDerivationInput, CommitFuture, CommitGate, CommitRefusal,
            DerivationMemberOutcome, PortFuture, SpaceDerivationCommitted, SpaceDerivationInput,
            SpaceDerivationMember, SpaceDerivationPort, SpaceDerivationPortError,
            SpaceDerivationStages, SpaceDerivationTarget,
        };
        use brain_core::commit_counts::HeldBack;
        use brain_core::conflict_key::ConflictKeys;
        use brain_core::derivation_order::OriginKey;

        fn target() -> SpaceDerivationTarget {
            SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([0x5A; 16]))
        }

        fn other() -> SpaceDerivationTarget {
            SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([0x6B; 16]))
        }

        fn input(slot: u64) -> SpaceDerivationInput {
            input_with_text(slot, format!("Alice Johnson met Bob Smith ({slot})"))
        }

        fn input_with_text(slot: u64, text: impl Into<Arc<str>>) -> SpaceDerivationInput {
            input_with_schema(slot, text.into(), 1, LabelGroupKind::ActionState)
        }

        fn classifier_input(slot: u64) -> SpaceDerivationInput {
            input_with_schema(
                slot,
                format!("Alice met Bob ({slot})").into(),
                1,
                LabelGroupKind::Entity,
            )
        }

        fn input_with_schema(
            slot: u64,
            text: Arc<str>,
            schema_id: u8,
            kind: LabelGroupKind,
        ) -> SpaceDerivationInput {
            input_for_attempt(slot, text, schema_id, kind, slot)
        }

        fn input_for_attempt(
            slot: u64,
            text: Arc<str>,
            schema_id: u8,
            kind: LabelGroupKind,
            write_lsn: u64,
        ) -> SpaceDerivationInput {
            input_for_namespace(7, slot, text, schema_id, kind, write_lsn)
        }

        fn input_for_namespace(
            namespace: u32,
            slot: u64,
            text: Arc<str>,
            schema_id: u8,
            kind: LabelGroupKind,
            write_lsn: u64,
        ) -> SpaceDerivationInput {
            let memory_id = MemoryId::pack(namespace, slot, 1);
            let generation = DerivationGeneration::new(u64::from(schema_id)).unwrap();
            let key = DerivationKey::new(memory_id, generation).unwrap();
            let schema = AssertionSchema::new(
                SchemaGenerationId::from_bytes([schema_id; 32]),
                vec![DetectionLabelGroup {
                    key: "fixture_group".into(),
                    kind,
                    labels: vec![DetectionLabel {
                        id: DetectionLabelId(0),
                        key: "fixture_label".into(),
                        prompt: "fixture label".into(),
                        entity_type: None,
                    }]
                    .into_boxed_slice(),
                }]
                .into_boxed_slice(),
                Box::default(),
                SchemaViewLimits {
                    max_entries: 8,
                    max_text_bytes: 64,
                },
            )
            .unwrap();
            SpaceDerivationInput::new(
                DerivationAttemptContext::new(
                    key,
                    write_lsn,
                    None,
                    brain_core::nodes::IngestedAt::from_commit_clock(0),
                    Arc::new(schema),
                )
                .unwrap(),
                text,
                "acme".into(),
                SessionId::from(3),
                MemoryKind::Episodic,
                Some(SubjectId::from_bytes([0x5B; 16])),
            )
        }

        fn queue_full(retry_after_ms: u32) -> SpaceDerivationPortError {
            SpaceDerivationPortError::QueueFull { retry_after_ms }
        }

        /// One member of a commit batch as the fake owner received it.
        #[derive(Clone, Debug, PartialEq)]
        struct Member {
            memory_id: MemoryId,
            abandoned: Option<String>,
            entities: usize,
        }

        fn complete_member(slot: u64) -> Member {
            Member {
                memory_id: MemoryId::pack(7, slot, 1),
                abandoned: None,
                entities: 2,
            }
        }

        /// What the fake owner was asked, in order.
        #[derive(Clone, Debug, PartialEq)]
        enum Call {
            Pending,
            Load(SpaceDerivationTarget),
            CommitBatch(SpaceDerivationTarget, Vec<Member>),
        }

        /// An owner holding one queue per target. A committed memory leaves
        /// its queue. Scripted answers replace the next calls' outcomes: a
        /// batch error, a member refusal, or an answer covering only the
        /// first members of the next batch.
        struct FakePort {
            targets: Vec<SpaceDerivationTarget>,
            paged_targets: Option<Vec<SpaceDerivationTarget>>,
            queues: RefCell<Vec<(SpaceDerivationTarget, Vec<SpaceDerivationInput>)>>,
            pending_answer: RefCell<Option<SpaceDerivationPortError>>,
            pending_store_owners:
                RefCell<Option<(std::sync::Weak<brain_metadata::MetadataDb>, usize)>>,
            load_answers: RefCell<VecDeque<SpaceDerivationPortError>>,
            last_tracked_load: Cell<Option<SpaceDerivationTarget>>,
            head_snapshot: RefCell<Option<Vec<SpaceDerivationInput>>>,
            tracked_probes: RefCell<HashMap<SpaceDerivationTarget, usize>>,
            commit_answers: RefCell<VecDeque<SpaceDerivationPortError>>,
            /// An answer replacing the next commit of one target's batch.
            target_commit_answers:
                RefCell<HashMap<SpaceDerivationTarget, SpaceDerivationPortError>>,
            commit_fault: Cell<Option<fn() -> SpaceDerivationPortError>>,
            refused_targets: RefCell<HashSet<SpaceDerivationTarget>>,
            member_refusals: RefCell<HashMap<MemoryId, String>>,
            /// Memories whose preparation takes an order-sensitive identity
            /// path: the owner holds each back while a write before it is
            /// unseen.
            order_sensitive: RefCell<HashSet<MemoryId>>,
            refuse_abandonments: Cell<bool>,
            answer_limit: Cell<Option<usize>>,
            calls: RefCell<Vec<Call>>,
            pipeline_running: Arc<AtomicUsize>,
            calls_during_pipeline: Cell<usize>,
            schema_ids: RefCell<Vec<SchemaGenerationId>>,
            failure_receipts: RefCell<Vec<(MemoryId, DerivationReceipt)>>,
            stale_inputs: RefCell<HashMap<MemoryId, SpaceDerivationInput>>,
            /// Cells a committed memory records: committing the key offers the
            /// listed known properties to the queued memory beside it.
            offers_after_commit:
                RefCell<HashMap<MemoryId, (MemoryId, brain_core::nodes::KnownProperties)>>,
            /// The property names each committed composition stated, in commit order.
            committed_properties: RefCell<Vec<(MemoryId, Vec<String>)>>,
            /// When each committed member reached the owner, in commit order.
            committed_at: RefCell<Vec<Instant>>,
        }

        impl FakePort {
            fn new(
                pipeline_running: Arc<AtomicUsize>,
                queues: Vec<(SpaceDerivationTarget, Vec<SpaceDerivationInput>)>,
            ) -> Rc<Self> {
                Rc::new(Self {
                    targets: queues.iter().map(|(t, _)| *t).collect(),
                    paged_targets: None,
                    queues: RefCell::new(queues),
                    pending_answer: RefCell::new(None),
                    pending_store_owners: RefCell::new(None),
                    load_answers: RefCell::new(VecDeque::new()),
                    last_tracked_load: Cell::new(None),
                    head_snapshot: RefCell::new(None),
                    tracked_probes: RefCell::new(HashMap::new()),
                    commit_answers: RefCell::new(VecDeque::new()),
                    target_commit_answers: RefCell::new(HashMap::new()),
                    commit_fault: Cell::new(None),
                    refused_targets: RefCell::new(HashSet::new()),
                    member_refusals: RefCell::new(HashMap::new()),
                    order_sensitive: RefCell::new(HashSet::new()),
                    refuse_abandonments: Cell::new(false),
                    answer_limit: Cell::new(None),
                    calls: RefCell::new(Vec::new()),
                    pipeline_running,
                    calls_during_pipeline: Cell::new(0),
                    schema_ids: RefCell::new(Vec::new()),
                    failure_receipts: RefCell::new(Vec::new()),
                    stale_inputs: RefCell::new(HashMap::new()),
                    offers_after_commit: RefCell::new(HashMap::new()),
                    committed_properties: RefCell::new(Vec::new()),
                    committed_at: RefCell::new(Vec::new()),
                })
            }

            fn record(&self, call: Call) {
                if self.pipeline_running.load(Ordering::SeqCst) != 0 {
                    self.calls_during_pipeline
                        .set(self.calls_during_pipeline.get() + 1);
                }
                self.calls.borrow_mut().push(call);
            }

            fn calls(&self) -> Vec<Call> {
                self.calls.borrow().clone()
            }

            fn take_calls(&self) -> Vec<Call> {
                std::mem::take(&mut *self.calls.borrow_mut())
            }

            fn batches(&self) -> Vec<Vec<Member>> {
                self.calls()
                    .into_iter()
                    .filter_map(|call| match call {
                        Call::CommitBatch(_, members) => Some(members),
                        _ => None,
                    })
                    .collect()
            }

            fn commits(&self) -> Vec<(MemoryId, Option<String>, usize)> {
                self.batches()
                    .into_iter()
                    .flatten()
                    .map(|m| (m.memory_id, m.abandoned, m.entities))
                    .collect()
            }

            fn queued(&self, target: SpaceDerivationTarget) -> Vec<MemoryId> {
                self.queues
                    .borrow()
                    .iter()
                    .find(|(t, _)| *t == target)
                    .map(|(_, q)| q.iter().map(SpaceDerivationInput::memory_id).collect())
                    .unwrap_or_default()
            }
        }

        impl SpaceDerivationPort for FakePort {
            fn pending_spaces<'a>(
                &'a self,
                limit: NonZeroUsize,
                cursor: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
            ) -> PortFuture<'a, Vec<SpaceDerivationTarget>> {
                Box::pin(async move {
                    self.last_tracked_load.set(None);
                    self.record(Call::Pending);
                    if let Some((store, owners)) = self.pending_store_owners.borrow().as_ref() {
                        assert_eq!(
                            store.strong_count(),
                            *owners,
                            "the extractor sweep pinned the namespace store"
                        );
                    }
                    let page = if let Some(targets) = &self.paged_targets {
                        let index = match *cursor {
                            None => 0,
                            Some((namespace, space)) => {
                                targets
                                    .iter()
                                    .position(|target| {
                                        (target.namespace(), Some(target.space()))
                                            == (namespace, space)
                                    })
                                    .expect("cursor must name a scripted page")
                                    + 1
                            }
                        };
                        let target = targets.get(index).copied();
                        *cursor = target.map(|target| (target.namespace(), Some(target.space())));
                        target.into_iter().collect()
                    } else {
                        self.targets.iter().copied().take(limit.get()).collect()
                    };
                    match self.pending_answer.borrow_mut().take() {
                        Some(answer) => Err(answer),
                        None => Ok(page),
                    }
                })
            }

            fn load(
                &self,
                target: SpaceDerivationTarget,
                limit: NonZeroUsize,
            ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
                Box::pin(async move {
                    if self.last_tracked_load.take() != Some(target) {
                        self.record(Call::Load(target));
                    }
                    if let Some(answer) = self.load_answers.borrow_mut().pop_front() {
                        return Err(answer);
                    }
                    if let Some(snapshot) = self.head_snapshot.borrow_mut().take() {
                        return Ok(snapshot.into_iter().take(limit.get()).collect());
                    }
                    let queues = self.queues.borrow();
                    let queue = queues
                        .iter()
                        .find(|(t, _)| *t == target)
                        .map(|(_, q)| q.iter().take(limit.get()).cloned().collect())
                        .unwrap_or_default();
                    Ok(queue)
                })
            }

            fn load_tracked(
                &self,
                target: SpaceDerivationTarget,
                ids: Vec<MemoryId>,
            ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
                Box::pin(async move {
                    self.record(Call::Load(target));
                    *self.tracked_probes.borrow_mut().entry(target).or_default() += ids.len();
                    if let Some(answer) = self.load_answers.borrow_mut().pop_front() {
                        return Err(answer);
                    }
                    self.last_tracked_load.set(Some(target));
                    let queues = self.queues.borrow();
                    let Some((_, queue)) = queues.iter().find(|(t, _)| *t == target) else {
                        return Ok(Vec::new());
                    };
                    let queued: BTreeMap<_, _> = queue
                        .iter()
                        .map(|input| (input.memory_id(), input))
                        .collect();
                    Ok(ids
                        .into_iter()
                        .filter_map(|id| queued.get(&id).map(|&input| input.clone()))
                        .collect())
                })
            }

            fn commit_batch(
                &self,
                target: SpaceDerivationTarget,
                settlements: Vec<SpaceDerivationMember>,
                gate: CommitGate,
            ) -> CommitFuture<'_> {
                Box::pin(async move {
                    let mut held = Vec::new();
                    let mut settled = Vec::new();
                    for (index, member) in settlements.into_iter().enumerate() {
                        let waits = self.order_sensitive.borrow().contains(&member.memory_id())
                            && OriginKey::new(member.attempt().source_revision())
                                .is_some_and(|origin| gate.unseen_before(origin));
                        if waits {
                            held.push((index, member));
                        } else {
                            settled.push(member);
                        }
                    }
                    let pending: HashSet<_> = settled
                        .iter()
                        .filter_map(|member| match member.stages() {
                            SpaceDerivationStages::DetectionCatchUp(_) => Some(member.memory_id()),
                            _ => None,
                        })
                        .collect();
                    let members: Vec<Member> = settled
                        .iter()
                        .map(|member| {
                            self.schema_ids
                                .borrow_mut()
                                .push(member.attempt().schema_generation_id());
                            let (abandoned, entities) = match member.stages() {
                                SpaceDerivationStages::Failed(receipt)
                                | SpaceDerivationStages::DetectionCatchUp(receipt) => {
                                    self.failure_receipts
                                        .borrow_mut()
                                        .push((member.memory_id(), receipt.clone()));
                                    (Some(failed_attempt_reason(receipt).to_owned()), 0)
                                }
                                SpaceDerivationStages::Completed { findings, composed } => {
                                    assert_eq!(
                                        composed.as_slice()[0].outcome,
                                        fixture_rejected_row().outcome
                                    );
                                    let properties = composed
                                        .as_slice()
                                        .iter()
                                        .filter_map(|row| match &row.outcome {
                                            CandidateOutcome::Decoded(candidate) => candidate
                                                .parts()
                                                .property
                                                .as_ref()
                                                .map(|property| property.name().to_owned()),
                                            CandidateOutcome::Rejected(_) => None,
                                        })
                                        .collect();
                                    self.committed_properties
                                        .borrow_mut()
                                        .push((member.memory_id(), properties));
                                    (None, findings.as_slice().len())
                                }
                            };
                            Member {
                                memory_id: member.memory_id(),
                                abandoned,
                                entities,
                            }
                        })
                        .collect();
                    self.record(Call::CommitBatch(target, members.clone()));
                    let at = Instant::now();
                    self.committed_at
                        .borrow_mut()
                        .extend(members.iter().map(|_| at));
                    let refusal = self
                        .commit_answers
                        .borrow_mut()
                        .pop_front()
                        .or_else(|| self.target_commit_answers.borrow_mut().remove(&target));
                    if let Some(answer) = refusal {
                        // A scripted refusal comes before staging takes the
                        // batch's members, and hands them back.
                        let untaken = settled
                            .into_iter()
                            .chain(held.into_iter().map(|(_, member)| member))
                            .collect();
                        return Err(CommitRefusal::new(answer, untaken));
                    }
                    if let Some(fault) = self.commit_fault.get() {
                        return Err(fault().into());
                    }
                    if self.refused_targets.borrow().contains(&target) {
                        return Err(
                            SpaceDerivationPortError::Refused("owner refused".into()).into()
                        );
                    }
                    let answered = self.answer_limit.take().unwrap_or(members.len());
                    let mut outcomes = Vec::with_capacity(answered);
                    for member in members.into_iter().take(answered) {
                        if member.abandoned.is_some() && self.refuse_abandonments.get() {
                            outcomes.push(DerivationMemberOutcome::Refused("retry later".into()));
                            continue;
                        }
                        if let Some(reason) =
                            self.member_refusals.borrow_mut().remove(&member.memory_id)
                        {
                            outcomes.push(DerivationMemberOutcome::Refused(reason));
                            continue;
                        }
                        let mut queues = self.queues.borrow_mut();
                        if let Some((_, queue)) = queues.iter_mut().find(|(t, _)| *t == target) {
                            if let Some(new_input) =
                                self.stale_inputs.borrow_mut().remove(&member.memory_id)
                            {
                                let queued = queue
                                    .iter_mut()
                                    .find(|row| row.memory_id() == member.memory_id)
                                    .unwrap();
                                *queued = new_input;
                                outcomes.push(DerivationMemberOutcome::Stale);
                                continue;
                            }
                            let index = queue
                                .iter()
                                .position(|input| input.memory_id() == member.memory_id)
                                .expect("the owner settles a pending memory once");
                            if pending.contains(&member.memory_id) {
                                queue[index] = queue[index].clone().with_detection_catch_up(true);
                            } else {
                                queue.remove(index);
                            }
                            if let Some((later, known)) = self
                                .offers_after_commit
                                .borrow_mut()
                                .remove(&member.memory_id)
                            {
                                for row in queue.iter_mut().filter(|row| row.memory_id() == later) {
                                    *row = offered(row, known.clone());
                                }
                            }
                        }
                        outcomes.push(DerivationMemberOutcome::Committed(
                            SpaceDerivationCommitted::new(
                                DerivedCounts {
                                    entities: u32::try_from(member.entities).unwrap(),
                                    ..DerivedCounts::default()
                                },
                                Vec::new(),
                                false,
                            ),
                        ));
                    }
                    for (index, member) in held {
                        outcomes.insert(
                            index.min(outcomes.len()),
                            DerivationMemberOutcome::HeldBack {
                                cause: HeldBack::Order,
                                keys: ConflictKeys::Space,
                                member: Box::new(member),
                            },
                        );
                    }
                    Ok(outcomes)
                })
            }

            fn commit_stale(
                &self,
                _: SpaceDerivationTarget,
                _: Vec<MemoryId>,
            ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
                unreachable!("fake queue contains only active memories")
            }
        }

        struct RecordingDetectorModel {
            requests: parking_lot::Mutex<Vec<(MemoryId, usize)>>,
            started: Option<flume::Sender<()>>,
            wait_for_deadline: bool,
        }

        impl brain_extractors::ClassifierModel for RecordingDetectorModel {
            fn predict(
                &self,
                _text: &str,
                _labels: &[&str],
            ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError>
            {
                panic!("exact-space detection submits grouped requests")
            }

            fn predict_grouped(
                &self,
                request: &mut brain_extractors::classifier::model::GroupedClassifyRequest,
                budget: &brain_extractors::classifier::model::ClassifyBudget,
            ) -> Result<
                brain_extractors::classifier::model::GroupedClassifyOutcome,
                brain_extractors::ExtractorError,
            > {
                use brain_extractors::classifier::model::GroupedClassifyOutcome;
                self.requests
                    .lock()
                    .push((request.memory_id(), request.groups().len()));
                if let Some(started) = &self.started {
                    started
                        .try_send(())
                        .expect("classifier request started once");
                }
                if self.wait_for_deadline {
                    while !budget.is_spent() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    return Ok(GroupedClassifyOutcome::Deferred(None));
                }
                let label = request.groups()[0][0].id;
                Ok(GroupedClassifyOutcome::Complete(vec![vec![
                    DetectedMatch {
                        label,
                        span: Span::new(0, 1).unwrap(),
                        score: 0.9,
                    },
                    DetectedMatch {
                        label,
                        span: Span::new(1, 2).unwrap(),
                        score: 0.9,
                    },
                ]]))
            }

            fn version(&self) -> &str {
                "recording-model"
            }
        }

        fn fixture_rejected_row() -> ComposedCandidate {
            ComposedCandidate {
                ordinal: 0,
                outcome: CandidateOutcome::Rejected(ComposeRefusal::new(
                    ComposeReason::MalformedTime,
                    FactFieldPath::new(0, &[]).unwrap(),
                )),
            }
        }

        struct ClassifierFixtureComposer(Option<flume::Receiver<()>>);

        impl ComposePort for ClassifierFixtureComposer {
            fn compose<'a>(
                &'a self,
                input: ComposeInput<'a>,
            ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
            {
                Box::pin(async move {
                    if input.followup().is_some() {
                        return input.complete(0, Vec::new());
                    }
                    if let Some(started) = &self.0 {
                        started
                            .recv_async()
                            .await
                            .expect("classifier dispatch observed");
                    } else {
                        while input.window_findings().is_empty() {
                            glommio::timer::sleep(Duration::from_millis(1)).await;
                        }
                    }
                    input.complete(1, vec![fixture_rejected_row()])
                })
            }
        }

        fn record_classifier(
            env: &mut Env,
            wait_for_deadline: bool,
        ) -> (
            Arc<RecordingDetectorModel>,
            Arc<crate::GlommioClassifierOffload>,
        ) {
            let (signal, observed) = flume::bounded(1);
            let model = Arc::new(RecordingDetectorModel {
                requests: parking_lot::Mutex::new(Vec::new()),
                started: wait_for_deadline.then_some(signal),
                wait_for_deadline,
            });
            env.worker.space_composer = Some(Rc::new(ClassifierFixtureComposer(
                wait_for_deadline.then_some(observed),
            )));
            env.worker.space_stage_timeouts.compose = Duration::from_secs(5);
            let offload = Arc::new(crate::GlommioClassifierOffload::default());
            let classifier = brain_extractors::ClassifierExtractor::new(
                model.clone(),
                offload.clone(),
                brain_extractors::classifier::ClassifierDetectionConfig::default(),
            );
            env.worker.space_detector = Some(Rc::new(classifier));
            (model, offload)
        }

        #[test]
        fn derivation_drains_multiple_memories_with_one_grouped_request_each() {
            let mut env = setup(None);
            let (model, offload) = record_classifier(&mut env, false);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=5).map(classifier_input).collect())],
            );
            glommio::LocalExecutor::default().run(async {
                assert_eq!(run_phase(&env, &port, now_unix_nanos).await.settled, 5);
                offload.drain().await;
            });
            let mut calls = model.requests.lock().clone();
            calls.sort_unstable();
            assert_eq!(
                calls.as_slice(),
                &(1..=5)
                    .map(|slot| (input(slot).memory_id(), 1))
                    .collect::<Vec<_>>()
            );
            assert!(port.queued(target()).is_empty());
        }

        #[test]
        fn a_detection_deadline_records_catch_up_before_any_composition() {
            let mut env = setup(None);
            env.worker.space_stage_timeouts.detect = Duration::from_millis(200);
            let (model, offload) = record_classifier(&mut env, true);
            let input = classifier_input(1);
            let memory = input.memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![input])]);
            glommio::LocalExecutor::default().run(async {
                let report = run_phase(&env, &port, || 0).await;
                assert_eq!((report.settled, report.backing_off), (0, 1));
                offload.drain().await;
            });
            let queues = port.queues.borrow();
            assert!(queues[0].1[0].active().unwrap().detection_catch_up());
            assert_eq!(port.commits().len(), 1);
            assert_eq!(model.requests.lock().as_slice(), &[(memory, 1)]);
        }

        #[test]
        fn composition_deadline_keeps_completed_detection() {
            struct PendingComposer;

            impl ComposePort for PendingComposer {
                fn compose<'a>(
                    &'a self,
                    _input: ComposeInput<'a>,
                ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
                {
                    Box::pin(std::future::pending())
                }
            }

            let input = input(1);
            let detector = ScriptedDetector {
                runs: Cell::new(0),
                fail_first: 0,
            };
            let timeouts = SpaceStageTimeouts {
                compose: Duration::from_millis(20),
                ..SpaceStageTimeouts::DEFAULT
            };
            let result = glommio::LocalExecutor::default().run(derive_space_attempt(
                input.active().unwrap(),
                Some(&detector),
                Some(&PendingComposer),
                timeouts,
                None,
            ));
            let Err(SpaceStageFailure::Compose(findings, failure)) = result else {
                panic!("composition should expire after detection completes");
            };
            assert_eq!(failure.reason(), ComposeFailure::Deadline);
            assert_eq!(findings.as_slice().len(), 2);
        }

        struct ScriptedDetector {
            runs: Cell<usize>,
            fail_first: usize,
        }

        impl DetectPort for ScriptedDetector {
            fn detect<'a>(
                &'a self,
                input: DetectInput<'a>,
            ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
                Box::pin(async move {
                    let attempt = self.runs.get();
                    self.runs.set(attempt + 1);
                    if attempt < self.fail_first {
                        return Err(DetectFailure::Unavailable);
                    }
                    let label = input.labels().groups()[0].labels[0].id;
                    input.complete(vec![
                        DetectedMatch {
                            label,
                            span: Span::new(0, 1).unwrap(),
                            score: 0.9,
                        },
                        DetectedMatch {
                            label,
                            span: Span::new(1, 2).unwrap(),
                            score: 0.9,
                        },
                    ])
                })
            }
        }

        struct ScriptedComposer {
            running: Arc<AtomicUsize>,
            runs: Arc<AtomicUsize>,
            failure: Option<ComposeFailure>,
            fail_first: usize,
        }

        impl ComposePort for ScriptedComposer {
            fn compose<'a>(
                &'a self,
                input: ComposeInput<'a>,
            ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
            {
                Box::pin(async move {
                    self.running.fetch_add(1, Ordering::SeqCst);
                    let attempt = self.runs.fetch_add(1, Ordering::SeqCst);
                    futures_lite::future::yield_now().await;
                    self.running.fetch_sub(1, Ordering::SeqCst);

                    if let Some(reason) = self.failure.filter(|_| attempt < self.fail_first) {
                        return Err(reason);
                    }
                    input.complete(1, vec![fixture_rejected_row()])
                })
            }
        }

        /// `input` with `known` offered to its composition.
        fn offered(
            input: &SpaceDerivationInput,
            known: brain_core::nodes::KnownProperties,
        ) -> SpaceDerivationInput {
            let input = input.active().unwrap();
            SpaceDerivationInput::new(
                input.attempt().clone().with_known_properties(known),
                input.text().clone(),
                input.namespace_name().to_owned(),
                input.session_id(),
                input.kind(),
                input.subject(),
            )
        }

        /// A composer that states one single-valued property per memory: the
        /// first offered cell's property when it is offered one (it cites it),
        /// else the property its script names for the memory's slot; a slot
        /// with no scripted property states none. Records each slot's offer size.
        #[derive(Default)]
        struct PropertyComposer {
            properties: BTreeMap<u64, &'static str>,
            offers: RefCell<Vec<(u64, usize)>>,
            /// Offered a cell, the composer states nothing.
            empty_when_offered: bool,
            /// The owner whose commits each composition counts when it starts.
            port: RefCell<Option<Rc<FakePort>>>,
            /// Per composition: its slot and the commits made before it started.
            commits_seen: RefCell<Vec<(u64, usize)>>,
            /// Keyed by slot and whether the composition was offered a cell:
            /// that composition finishes only once the memory has committed
            /// to `port`.
            commit_waits: BTreeMap<(u64, bool), MemoryId>,
        }

        impl ComposePort for PropertyComposer {
            fn compose<'a>(
                &'a self,
                input: ComposeInput<'a>,
            ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
            {
                Box::pin(async move {
                    if input.followup().is_some() {
                        return input.complete(0, Vec::new());
                    }
                    let text = input.memory_text();
                    let (_, slot) = text.rsplit_once('(').unwrap();
                    let slot = slot.trim_end_matches(')').parse::<u64>().unwrap();
                    let known = input.known_properties();
                    self.offers
                        .borrow_mut()
                        .push((slot, known.as_slice().len()));
                    let port = self.port.borrow().clone();
                    if let Some(port) = port.as_ref() {
                        self.commits_seen
                            .borrow_mut()
                            .push((slot, port.commits().len()));
                    }
                    let offered = !known.as_slice().is_empty();
                    if let (Some(&waited), Some(port)) =
                        (self.commit_waits.get(&(slot, offered)), port.as_ref())
                    {
                        let deadline = Instant::now() + Duration::from_secs(10);
                        while !port.commits().iter().any(|(id, _, _)| *id == waited) {
                            assert!(
                                Instant::now() < deadline,
                                "{waited:?} never committed while slot {slot} composed"
                            );
                            glommio::timer::sleep(Duration::from_millis(1)).await;
                        }
                    }
                    let property = match known.as_slice().first() {
                        Some(_) if self.empty_when_offered => None,
                        Some(cell) => Some(cell.property().name().to_owned()),
                        None => self.properties.get(&slot).map(|name| (*name).to_owned()),
                    };
                    let mut rows = vec![fixture_rejected_row()];
                    rows.extend(property.map(|name| property_row(text, &name)));
                    input.complete(1, rows)
                })
            }
        }

        /// A decoded fact stating `name`, single-valued, of the memory's text.
        fn property_row(text: &str, name: &str) -> ComposedCandidate {
            use brain_core::nodes::assertion_derivation::{
                AssertionCandidate, AssertionCandidateParts, CandidateCitation, CandidatePredicate,
                CandidateRole, CandidateSlot, CitationRef,
            };
            use brain_core::nodes::{
                AssertionKind, AssertionPredicate, Modality, Polarity, PredicateResolution,
                PropertyValues, Recurrence, StateProperty, StructuralSlot,
            };
            let whole = Span::new(0, text.len() as u32).unwrap();
            let literal = |slot| CandidateRole::Slot {
                slot,
                value: CandidateSlot::Literal {
                    text: text.into(),
                    citation: CandidateCitation::Quote(CitationRef::Text(whole)),
                },
            };
            let candidate = AssertionCandidate::new(AssertionCandidateParts {
                id: 1,
                text: text.into(),
                span: CitationRef::Text(whole),
                kind: AssertionKind::State,
                predicate: Some(CandidatePredicate {
                    sense: AssertionPredicate::new(
                        "be".into(),
                        "have a value".into(),
                        None,
                        None,
                        "en".into(),
                        PredicateResolution::Open,
                        text,
                    )
                    .unwrap(),
                    citation: None,
                }),
                roles: vec![
                    literal(StructuralSlot::Subject),
                    literal(StructuralSlot::Object),
                ],
                circumstances: Vec::new(),
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                recurrence: Recurrence::Single,
                property: Some(StateProperty::new(name, PropertyValues::One).unwrap()),
                attribution: Vec::new(),
                links: Vec::new(),
                nested: false,
                schema_generation: SchemaGenerationId::from_bytes([1; 32]),
            })
            .unwrap();
            ComposedCandidate {
                ordinal: 1,
                outcome: CandidateOutcome::Decoded(candidate),
            }
        }

        /// An update composed beside the fact it updates is composed again
        /// against the cell that fact committed, in the same phase, and cites
        /// it; the members after it commit meanwhile, a member stating no
        /// property is never held back, and no attempt composes a third time.
        #[test]
        fn space_drain_recomposes_once_a_member_offered_a_cell_an_earlier_member_committed() {
            let mut env = setup(None);
            let composer = Rc::new(PropertyComposer {
                properties: BTreeMap::from([(1, "contract price"), (2, "renewal price")]),
                offers: RefCell::default(),
                empty_when_offered: false,
                port: RefCell::default(),
                commits_seen: RefCell::default(),
                // Member 3 composes once member 1 committed, and member 2's
                // second composition finishes once member 3 committed.
                commit_waits: BTreeMap::from([
                    ((3, false), MemoryId::pack(7, 1, 1)),
                    ((2, true), MemoryId::pack(7, 3, 1)),
                ]),
            });
            env.worker.space_composer = Some(composer.clone());
            let row = |slot: u64, text: &str| input_with_text(slot, format!("{text} ({slot})"));
            let id = |slot| MemoryId::pack(7, slot, 1);
            let port = FakePort::new(
                env.running.clone(),
                vec![(
                    target(),
                    vec![
                        row(1, "Acme Corp renewed the contract at $48,000 per year"),
                        row(2, "Acme Corp later reduced the renewal to $45,000 per year"),
                        row(3, "Neria Chen met Bob Smith"),
                    ],
                )],
            );
            let cell =
                brain_core::nodes::KnownProperties::new([brain_core::nodes::KnownProperty::new(
                    "Acme Corp",
                    "contract price",
                    Some("$48,000 per year"),
                )
                .unwrap()]);
            // Member 3 commits one more cell before member 2's second
            // composition commits: no third composition follows.
            let later = brain_core::nodes::KnownProperties::new([
                brain_core::nodes::KnownProperty::new("Acme Corp", "contract price", None).unwrap(),
                brain_core::nodes::KnownProperty::new("Acme Corp", "headcount", None).unwrap(),
            ]);
            port.offers_after_commit
                .borrow_mut()
                .extend([(id(1), (id(2), cell)), (id(3), (id(2), later))]);
            *composer.port.borrow_mut() = Some(port.clone());
            glommio::LocalExecutor::default().run(async {
                let report = run_phase(&env, &port, now_unix_nanos).await;
                assert_eq!((report.settled, report.offers_refreshed), (3, 1));
                assert!(port.queued(target()).is_empty());
                assert_eq!(
                    port.commits()
                        .iter()
                        .map(|(id, _, _)| *id)
                        .collect::<Vec<_>>(),
                    vec![id(1), id(3), id(2)]
                );
                assert_eq!(env.worker.members.lock().tracked(), 0);
            });
            let mut offers = composer.offers.borrow().clone();
            offers.sort_unstable();
            assert_eq!(offers, vec![(1, 0), (2, 0), (2, 1), (3, 0)]);
            // Member 2's second composition started before member 3 committed:
            // it overlaps the rest of the batch's commits.
            let seen = composer.commits_seen.borrow();
            let second = seen.iter().filter(|(slot, _)| *slot == 2).nth(1).unwrap();
            assert_eq!(second.1, 1, "{seen:?}");
        }

        #[test]
        fn ready_groups_keep_settling_while_an_offer_refresh_waits() {
            struct HeldRefresh {
                inner: PropertyComposer,
                release_refresh: flume::Receiver<()>,
                release_suffix: flume::Receiver<()>,
                refreshing: Cell<bool>,
            }

            impl ComposePort for HeldRefresh {
                fn compose<'a>(
                    &'a self,
                    input: ComposeInput<'a>,
                ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
                {
                    Box::pin(async move {
                        if input.followup().is_none() {
                            let (_, slot) = input.memory_text().rsplit_once('(').unwrap();
                            let slot: u64 = slot.trim_end_matches(')').parse().unwrap();
                            if slot > 2 {
                                self.release_suffix.recv_async().await.unwrap();
                            } else if slot == 2 && !input.known_properties().as_slice().is_empty() {
                                self.refreshing.set(true);
                                self.release_refresh.recv_async().await.unwrap();
                            }
                        }
                        self.inner.compose(input).await
                    })
                }
            }

            for count in [3, 5, 8] {
                let mut env = setup(None);
                env.worker.space_permit_limits =
                    SpacePermitLimits::fixture(count, memories(count as u64));
                let (send_refresh, release_refresh) = flume::bounded(1);
                let (send_suffix, release_suffix) = flume::bounded(count - 2);
                let composer = Rc::new(HeldRefresh {
                    inner: PropertyComposer {
                        properties: BTreeMap::from([(1, "frequency"), (2, "repetition rate")]),
                        ..PropertyComposer::default()
                    },
                    release_refresh,
                    release_suffix,
                    refreshing: Cell::new(false),
                });
                env.worker.space_composer = Some(composer.clone());
                let rows: Vec<_> = (1..=count as u64)
                    .map(|slot| input_with_text(slot, format!("Generated signal sample ({slot})")))
                    .collect();
                let origin = rows[0].memory_id();
                let refresh_id = rows[1].memory_id();
                let port = FakePort::new(env.running.clone(), vec![(target(), rows)]);
                let known = brain_core::nodes::KnownProperties::new([
                    brain_core::nodes::KnownProperty::new("Signal", "frequency", Some("4"))
                        .unwrap(),
                ]);
                port.offers_after_commit
                    .borrow_mut()
                    .insert(origin, (refresh_id, known));

                glommio::LocalExecutor::default().run(async {
                    let mut phase = std::pin::pin!(run_phase(&env, &port, now_unix_nanos));
                    poll_until(phase.as_mut(), || composer.refreshing.get()).await;
                    for _ in 2..count {
                        send_suffix.try_send(()).unwrap();
                    }
                    poll_until(phase.as_mut(), || port.commits().len() == count - 1).await;
                    assert!(!port.commits().iter().any(|(id, _, _)| *id == refresh_id));
                    send_refresh.try_send(()).unwrap();
                    assert_eq!(phase.await.settled, count);
                });
                assert!(port.queued(target()).is_empty());
            }
        }

        /// A member whose commit the owner refused at a full lane comes back
        /// with its finished composition and resumes from it at its next
        /// attempt, though a later write changed the value of the cell it was
        /// offered: the provider is not called again, and the member commits.
        #[test]
        fn space_drain_resumes_a_kept_composition_whose_offered_cell_changed_value() {
            use brain_core::nodes::{KnownProperties, KnownProperty};

            let mut env = setup(None);
            let composer = Rc::new(PropertyComposer::default());
            env.worker.space_composer = Some(composer.clone());
            let cell = |value| {
                KnownProperties::new([KnownProperty::new(
                    "Acme Corp",
                    "contract price",
                    Some(value),
                )
                .unwrap()])
            };
            let row = input_with_text(1, "Acme Corp renewed the contract at $48,000 (1)");
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![offered(&row, cell("$40,000"))])],
            );
            port.commit_answers.borrow_mut().push_back(queue_full(400));
            glommio::LocalExecutor::default().run(async {
                let first = run_phase(&env, &port, || 0).await;
                assert!(first.queue_full);
                assert_eq!(first.settled, 0);
                port.queues.borrow_mut()[0].1 = vec![offered(&row, cell("$45,000"))];

                let next = run_phase(&env, &port, || 400_000_000).await;
                assert_eq!(next.settled, 1);
                assert!(port.queued(target()).is_empty());
            });
            assert_eq!(composer.offers.borrow().as_slice(), &[(1, 1)]);
        }

        /// A commit refused because the owner is shutting down spends no
        /// attempt: allowed one attempt, the member stays queued and unfailed,
        /// and the next start commits its composition without composing again.
        #[test]
        fn a_closing_owner_refusal_spends_no_compose_attempt() {
            let mut env = setup(None);
            env.worker.retry_policy.max_apply_attempts_per_memory = 1;
            let composer = Rc::new(PropertyComposer::default());
            env.worker.space_composer = Some(composer.clone());
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![input(1)])]);
            port.commit_answers
                .borrow_mut()
                .push_back(SpaceDerivationPortError::OwnerClosing);
            glommio::LocalExecutor::default().run(async {
                let closing = run_phase(&env, &port, || 0).await;
                assert_eq!(closing.settled, 0);
                assert_eq!(port.queued(target()), vec![input(1).memory_id()]);
                assert!(env
                    .worker
                    .members
                    .lock()
                    .retry_at(target(), input(1).memory_id())
                    .is_none());
                port.take_calls();

                let reopened = run_phase(&env, &port, || 0).await;
                assert_eq!(reopened.settled, 1);
                assert_eq!(port.batches(), vec![vec![complete_member(1)]]);
                assert!(port.queued(target()).is_empty());
            });
            assert!(port.failure_receipts.borrow().is_empty());
            assert_eq!(composer.offers.borrow().len(), 1);
        }

        /// A second composition that states nothing never replaces a first
        /// one that stated a value: the member commits its first composition.
        #[test]
        fn space_drain_commits_the_first_composition_when_the_second_states_nothing() {
            let mut env = setup(None);
            let composer = Rc::new(PropertyComposer {
                properties: BTreeMap::from([(1, "monthly rent"), (2, "rent")]),
                offers: RefCell::default(),
                empty_when_offered: true,
                port: RefCell::default(),
                commits_seen: RefCell::default(),
                commit_waits: BTreeMap::new(),
            });
            env.worker.space_composer = Some(composer.clone());
            let row = |slot: u64, text: &str| input_with_text(slot, format!("{text} ({slot})"));
            let id = |slot| MemoryId::pack(7, slot, 1);
            let port = FakePort::new(
                env.running.clone(),
                vec![(
                    target(),
                    vec![
                        row(1, "The lease for Unit 4B runs at $2,100 per month"),
                        row(2, "Rent for Unit 4B goes up to $2,250 per month"),
                    ],
                )],
            );
            let cell =
                brain_core::nodes::KnownProperties::new([brain_core::nodes::KnownProperty::new(
                    "Unit 4B",
                    "monthly rent",
                    Some("$2,100 per month"),
                )
                .unwrap()]);
            port.offers_after_commit
                .borrow_mut()
                .insert(id(1), (id(2), cell));
            glommio::LocalExecutor::default().run(async {
                let report = run_phase(&env, &port, now_unix_nanos).await;
                assert_eq!((report.settled, report.offers_refreshed), (2, 1));
            });
            assert_eq!(
                *port.committed_properties.borrow(),
                vec![
                    (id(1), vec!["monthly rent".to_owned()]),
                    (id(2), vec!["rent".to_owned()]),
                ]
            );
            let mut offers = composer.offers.borrow().clone();
            offers.sort_unstable();
            assert_eq!(offers, vec![(1, 0), (2, 0), (2, 1)]);
        }

        #[test]
        fn a_stalled_offer_refresh_cannot_hold_settlement_past_the_run_horizon() {
            struct StalledRefresh {
                inner: PropertyComposer,
                refreshes: Cell<usize>,
            }

            impl ComposePort for StalledRefresh {
                fn compose<'a>(
                    &'a self,
                    input: ComposeInput<'a>,
                ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
                {
                    if input.known_properties().as_slice().is_empty() {
                        return self.inner.compose(input);
                    }
                    self.refreshes.set(self.refreshes.get() + 1);
                    Box::pin(std::future::pending())
                }
            }

            for (burst, budget) in [(2, 2), (4, 3), (5, 5), (7, 4), (9, 6), (11, 3)] {
                let mut env = setup(None);
                env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(budget));
                env.worker.space_stage_timeouts.compose = Duration::from_secs(4);
                let composer = Rc::new(StalledRefresh {
                    inner: PropertyComposer {
                        properties: BTreeMap::from([(1, "level"), (2, "level")]),
                        ..PropertyComposer::default()
                    },
                    refreshes: Cell::new(0),
                });
                env.worker.space_composer = Some(composer.clone());
                let rows: Vec<_> = (1..=burst)
                    .map(|id| input_with_text(id, format!("Sensor measured level ({id})")))
                    .collect();
                let expected: std::collections::BTreeSet<_> =
                    rows.iter().map(SpaceDerivationInput::memory_id).collect();
                let first = rows[0].memory_id();
                let second = rows[1].memory_id();
                let port = FakePort::new(env.running.clone(), vec![(target(), rows)]);
                let cell = brain_core::nodes::KnownProperties::new([
                    brain_core::nodes::KnownProperty::new("Sensor", "level", Some("3")).unwrap(),
                ]);
                port.offers_after_commit
                    .borrow_mut()
                    .insert(first, (second, cell));
                glommio::LocalExecutor::default().run(async {
                    let report = futures_lite::future::or(
                        run_space_phase(
                            &env.worker,
                            &env.ctx,
                            port.as_ref(),
                            CycleDeadline::new(Instant::now(), Duration::from_millis(300)),
                            now_unix_nanos,
                        ),
                        async {
                            glommio::timer::sleep(Duration::from_secs(2)).await;
                            panic!("optional restatement held the lane beyond its horizon");
                        },
                    )
                    .await;
                    assert!(report.settled >= 2);
                    assert_eq!(composer.refreshes.get(), 1);
                    if !port.queued(target()).is_empty() {
                        run_phase(&env, &port, now_unix_nanos).await;
                    }
                });
                assert!(port.queued(target()).is_empty());
                assert_eq!(env.worker.members.lock().tracked(), 0);
                let committed = port.commits();
                assert_eq!(committed.len(), expected.len());
                assert_eq!(
                    committed
                        .into_iter()
                        .map(|(id, _, _)| id)
                        .collect::<std::collections::BTreeSet<_>>(),
                    expected,
                );
            }
        }

        struct Env {
            worker: ExtractorWorker,
            ctx: WorkerContext,
            running: Arc<AtomicUsize>,
            runs: Arc<AtomicUsize>,
            detector: Rc<ScriptedDetector>,
        }

        fn setup(failure: Option<ComposeFailure>) -> Env {
            setup_with_failures(failure, usize::MAX, 0)
        }

        fn setup_with_failures(
            failure: Option<ComposeFailure>,
            fail_first: usize,
            detect_fail_first: usize,
        ) -> Env {
            let (mut worker, ctx, _metadata) = super::__join_env();
            // Bytes for a full queue page, so a space loads a page per visit.
            worker.space_permit_limits = SpacePermitLimits::fixture(
                64,
                memories(super::super::EXTRACTION_QUEUE_MAX_SCAN as u64),
            );
            let running = Arc::new(AtomicUsize::new(0));
            let runs = Arc::new(AtomicUsize::new(0));
            let detector = Rc::new(ScriptedDetector {
                runs: Cell::new(0),
                fail_first: detect_fail_first,
            });
            let composer = Rc::new(ScriptedComposer {
                running: running.clone(),
                runs: runs.clone(),
                failure,
                fail_first,
            });
            Env {
                worker: worker.with_space_stages(detector.clone(), composer),
                ctx,
                running,
                runs,
                detector,
            }
        }

        /// Bytes that hold `count` fixture memories' preparations at once.
        fn memories(count: u64) -> u64 {
            count * (brain_core::bounds::PER_MEMORY_PREP_BYTES + 2 * 1024)
        }

        fn phase(env: &Env, port: &FakePort) -> SpacePhaseReport {
            glommio::LocalExecutor::default().run(run_phase(env, port, now_unix_nanos))
        }

        async fn run_phase(env: &Env, port: &FakePort, now: impl Fn() -> u64) -> SpacePhaseReport {
            run_space_phase(
                &env.worker,
                &env.ctx,
                port,
                CycleDeadline::new(Instant::now(), Duration::from_secs(30)),
                now,
            )
            .await
        }

        /// A composer that answers every memory except the stalled ones: a
        /// stalled memory's provider either never answers or stops after the
        /// first bytes of its reply.
        struct StallingComposer {
            stalled: String,
            first_bytes_then_stall: bool,
        }

        impl ComposePort for StallingComposer {
            fn compose<'a>(
                &'a self,
                input: ComposeInput<'a>,
            ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
            {
                Box::pin(async move {
                    if input.memory_text() == self.stalled {
                        if self.first_bytes_then_stall {
                            if let Some(diagnostics) = input.provider_diagnostics() {
                                diagnostics.start_timing();
                                diagnostics.observe_body_bytes(64);
                            }
                        }
                        std::future::pending::<()>().await;
                    }
                    input.complete(1, vec![fixture_rejected_row()])
                })
            }
        }

        fn stalled_provider_env(
            stalled: &str,
            first_bytes_then_stall: bool,
            compose: Duration,
        ) -> Env {
            let mut env = setup(None);
            env.worker.retry_policy.max_apply_attempts_per_memory = 1;
            env.worker.space_stage_timeouts.compose = compose;
            env.worker.space_composer = Some(Rc::new(StallingComposer {
                stalled: stalled.to_owned(),
                first_bytes_then_stall,
            }));
            env
        }

        /// The stalled memory settles failed with a composition deadline, the
        /// other memory commits its facts, and the run ends within a few
        /// composition bounds.
        fn assert_stall_fails_only_its_memory(
            first_bytes_then_stall: bool,
            stalled_text: &str,
            next_text: &str,
        ) {
            let compose = Duration::from_millis(200);
            let stalled = input_with_text(1, stalled_text.to_owned());
            let next = input_with_text(2, next_text.to_owned());
            let (stalled_id, next_id) = (stalled.memory_id(), next.memory_id());
            let env = stalled_provider_env(stalled_text, first_bytes_then_stall, compose);
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![stalled, next])]);
            let started = Instant::now();
            let report = glommio::LocalExecutor::default().run(run_phase(&env, &port, || 0));
            assert!(
                started.elapsed() < compose * 10,
                "the run waited {:?} on a provider that never finished",
                started.elapsed()
            );
            assert_eq!(report.settled, 2);
            let commits = port.commits();
            assert!(commits.contains(&(next_id, None, 2)));
            assert!(commits.contains(&(
                stalled_id,
                Some("assertion composition failed".to_owned()),
                0
            )));
            let receipts = port.failure_receipts.borrow();
            let (_, receipt) = receipts
                .iter()
                .find(|(id, _)| *id == stalled_id)
                .expect("the stalled memory carries a failure receipt");
            assert_eq!(
                receipt.compose(),
                &StageState::Failed(ComposeFailure::Deadline)
            );
            assert!(port.queued(target()).is_empty());
        }

        #[test]
        fn a_provider_that_never_answers_fails_its_memory_by_the_deadline_and_the_next_memory_extracts(
        ) {
            assert_stall_fails_only_its_memory(
                false,
                "Dr. Rao prescribed metformin to Maria after her A1C came back at 7.9",
                "Acme Bank wired 40,000 EUR to Globex on the third of March",
            );
        }

        #[test]
        fn a_reply_that_stalls_mid_stream_fails_its_memory_by_the_deadline_and_the_next_memory_extracts(
        ) {
            assert_stall_fails_only_its_memory(
                true,
                "The court in Lyon ruled that the lease between Dupont and Martin was void",
                "Priya booked a flight from Pune to Oslo for the twelfth of June",
            );
        }

        /// The fake owner, except that its commits never answer while
        /// `stalled` is set.
        struct StalledCommits {
            owner: Rc<FakePort>,
            stalled: Cell<bool>,
        }

        impl SpaceDerivationPort for StalledCommits {
            fn pending_spaces<'a>(
                &'a self,
                limit: NonZeroUsize,
                cursor: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
            ) -> PortFuture<'a, Vec<SpaceDerivationTarget>> {
                self.owner.pending_spaces(limit, cursor)
            }

            fn load(
                &self,
                target: SpaceDerivationTarget,
                limit: NonZeroUsize,
            ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
                self.owner.load(target, limit)
            }

            fn load_tracked(
                &self,
                target: SpaceDerivationTarget,
                ids: Vec<MemoryId>,
            ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
                self.owner.load_tracked(target, ids)
            }

            fn commit_batch(
                &self,
                target: SpaceDerivationTarget,
                members: Vec<SpaceDerivationMember>,
                gate: CommitGate,
            ) -> CommitFuture<'_> {
                if self.stalled.get() {
                    return Box::pin(std::future::pending());
                }
                self.owner.commit_batch(target, members, gate)
            }

            fn commit_stale(
                &self,
                target: SpaceDerivationTarget,
                ids: Vec<MemoryId>,
            ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
                self.owner.commit_stale(target, ids)
            }
        }

        fn stalled_commit_env(texts: &[&str]) -> (Env, StalledCommits) {
            let mut env = setup(None);
            env.worker.space_stage_timeouts.step = Duration::from_millis(200);
            let inputs = texts
                .iter()
                .zip(1..)
                .map(|(text, slot)| input_with_text(slot, (*text).to_owned()))
                .collect();
            let owner = FakePort::new(env.running.clone(), vec![(target(), inputs)]);
            let port = StalledCommits {
                owner,
                stalled: Cell::new(true),
            };
            (env, port)
        }

        async fn run_phase_on(
            env: &Env,
            port: &dyn SpaceDerivationPort,
            horizon: Duration,
            now: u64,
        ) -> SpacePhaseReport {
            run_space_phase(
                &env.worker,
                &env.ctx,
                port,
                CycleDeadline::new(Instant::now(), horizon),
                move || now,
            )
            .await
        }

        #[test]
        fn an_owner_commit_that_never_answers_ends_the_run_by_its_step_deadline_and_the_memories_commit_next_run(
        ) {
            let (env, port) = stalled_commit_env(&[
                "Nurse Kim logged a fever of 39.2 for the patient in bed 4",
                "The warehouse in Rotterdam shipped 300 pallets of steel to Bilbao",
            ]);
            glommio::LocalExecutor::default().run(async {
                let started = Instant::now();
                let stalled = run_phase_on(&env, &port, Duration::from_secs(30), 0).await;
                assert!(
                    started.elapsed() < Duration::from_secs(5),
                    "the run waited {:?} on an owner that never answered",
                    started.elapsed()
                );
                assert_eq!(stalled.settled, 0);
                assert_eq!(port.owner.queued(target()).len(), 2);

                port.stalled.set(false);
                let an_hour_later = 3_600_000_000_000;
                let resumed =
                    run_phase_on(&env, &port, Duration::from_secs(30), an_hour_later).await;
                assert_eq!(resumed.settled, 2);
                assert!(port.owner.queued(target()).is_empty());
            });
        }

        #[test]
        fn shutdown_during_a_stalled_owner_commit_ends_the_run_at_once() {
            let (mut env, port) = stalled_commit_env(&[
                "The pharmacist in Kyoto refilled the insulin order for Mr. Sato",
                "Northwind invoiced Contoso 12,500 USD for the March audit",
            ]);
            env.worker.space_stage_timeouts.step = Duration::from_secs(600);
            let shutdown = Arc::clone(&env.ctx.shutdown);
            glommio::LocalExecutor::default().run(async {
                let started = Instant::now();
                let run = run_phase_on(&env, &port, Duration::from_secs(1200), 0);
                let stop = async {
                    glommio::timer::sleep(Duration::from_millis(300)).await;
                    shutdown.store(true, Ordering::Relaxed);
                };
                let (report, ()) = futures_util::future::join(run, stop).await;
                assert!(
                    started.elapsed() < Duration::from_secs(3),
                    "the run outlived shutdown by {:?}",
                    started.elapsed()
                );
                assert_eq!(report.settled, 0);
                assert_eq!(port.owner.queued(target()).len(), 2);
            });
        }

        /// A commit stopped by shutdown spends no attempt: with one attempt
        /// allowed, the memories keep no attempt row and commit after the
        /// restart without a failure.
        #[test]
        fn a_commit_stopped_by_shutdown_charges_no_attempt_and_commits_after_restart() {
            let (mut env, port) = stalled_commit_env(&[
                "The lab in Basel sequenced the tumour sample for patient 17",
                "Fabrikam leased two forklifts to Tailspin for the winter season",
            ]);
            env.worker.space_stage_timeouts.step = Duration::from_secs(600);
            env.worker.retry_policy.max_apply_attempts_per_memory = 1;
            let ids = port.owner.queued(target());
            let shutdown = Arc::clone(&env.ctx.shutdown);
            glommio::LocalExecutor::default().run(async {
                let run = run_phase_on(&env, &port, Duration::from_secs(1200), 0);
                let stop = async {
                    glommio::timer::sleep(Duration::from_millis(300)).await;
                    shutdown.store(true, Ordering::Relaxed);
                };
                let (stopped, ()) = futures_util::future::join(run, stop).await;
                assert_eq!((stopped.settled, stopped.backing_off), (0, 0));
                for id in &ids {
                    assert!(!has_apply_attempts(&env, *id), "shutdown charged {id:?}");
                }

                env.worker.members.lock().restart();
                shutdown.store(false, Ordering::Relaxed);
                port.stalled.set(false);
                let resumed = run_phase_on(&env, &port, Duration::from_secs(30), 0).await;
                assert_eq!((resumed.settled, resumed.abandoned), (2, 0));
                assert!(port.owner.failure_receipts.borrow().is_empty());
                assert!(port.owner.queued(target()).is_empty());
            });
        }

        /// A commit stopped by its step deadline may still land: it spends
        /// no attempt, and its memories wait one backoff step.
        #[test]
        fn a_commit_stopped_by_its_deadline_charges_no_attempt() {
            let (mut env, port) = stalled_commit_env(&[
                "The clinic in Accra vaccinated forty children against measles",
                "Litware sold its Lisbon office to Adatum for 3 million EUR",
            ]);
            env.worker.retry_policy.max_apply_attempts_per_memory = 1;
            let ids = port.owner.queued(target());
            glommio::LocalExecutor::default().run(async {
                let stalled = run_phase_on(&env, &port, Duration::from_secs(30), 0).await;
                assert_eq!((stalled.settled, stalled.backing_off), (0, 2));
                for id in &ids {
                    assert!(
                        !has_apply_attempts(&env, *id),
                        "the deadline charged {id:?}"
                    );
                    assert_eq!(
                        retry_due(&env, *id),
                        env.worker.retry_policy.backoff.delay_nanos(1)
                    );
                }

                port.stalled.set(false);
                let an_hour_later = 3_600_000_000_000;
                let resumed =
                    run_phase_on(&env, &port, Duration::from_secs(30), an_hour_later).await;
                assert_eq!((resumed.settled, resumed.abandoned), (2, 0));
                assert!(port.owner.failure_receipts.borrow().is_empty());
            });
        }

        /// A failed member whose claim was superseded commits nothing on
        /// that claim's behalf: planning its failure is refused and the
        /// newer claim's member keeps its schedule.
        #[test]
        fn a_failed_member_commit_after_its_claim_was_superseded_commits_nothing() {
            let env = setup(None);
            let input = input(1);
            let input = input.active().unwrap();
            let id = input.memory_id();
            let stale = MemberLifecycle::claim(&env.worker.members, target(), input)
                .unwrap()
                .submit();
            env.worker.members.lock().dequeue(target(), id);
            let newer = MemberLifecycle::claim(&env.worker.members, target(), input).unwrap();
            let receipt =
                failed_attempt(SpaceStageFailure::Detect(DetectFailure::Unavailable)).unwrap();

            let planned = plan_abandonment(stale.claim(), input, receipt, 0);
            assert!(matches!(planned, Err(AbandonmentError::Released(Released))));
            assert!(matches!(
                abandonment_verdict(input, planned),
                SpaceVerdict::Deferred
            ));
            assert!(env.worker.members.lock().failure(target(), id).is_none());
            drop(stale);
            assert!(newer.claim().record_attempts(input).is_ok());
        }

        #[test]
        fn compose_deferral_retries_without_charging_a_failure() {
            let env = setup_with_failures(Some(ComposeFailure::Deferred), 2, 0);
            let id = input(1).memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![input(1)])]);
            glommio::LocalExecutor::default().run(async {
                for _ in 0..2 {
                    assert_eq!(run_phase(&env, &port, || 0).await.deferred, 1);
                    assert!(port.commits().is_empty());
                    assert_eq!(env.worker.members.lock().tracked(), 0);
                }
                assert_eq!(run_phase(&env, &port, || 0).await.settled, 1);
                assert_eq!(port.commits(), vec![(id, None, 2)]);
                assert_eq!(env.worker.members.lock().tracked(), 0);
            });
            assert_eq!(env.runs.load(Ordering::SeqCst), 3);
            assert_eq!(env.detector.runs.get(), 3);
        }

        #[test]
        fn space_drain_initial_attempt_commits_saved_abandonment() {
            use brain_metadata::tables::extractor_audit::{
                record_apply_failure, ApplyAttemptScope,
            };

            let mut env = setup(None);
            env.worker.retry_policy.max_apply_attempts_per_memory = 1;
            let target = target();
            let memory = input(1);
            let id = memory.memory_id();
            let scope = ApplyAttemptScope::new(
                target.namespace(),
                target.space(),
                memory.attempt().unwrap(),
            );
            let receipt =
                failed_attempt(SpaceStageFailure::Detect(DetectFailure::Unavailable)).unwrap();
            {
                let store = env.ctx.ops.executor.stores.shared();
                let txn = store.write_txn().unwrap();
                assert_eq!(
                    record_apply_failure(
                        &txn,
                        scope,
                        &receipt,
                        0,
                        env.worker.retry_policy.max_apply_attempts_per_memory,
                        false,
                    )
                    .unwrap(),
                    (1, true)
                );
                txn.commit().unwrap();
            }
            let port = FakePort::new(env.running.clone(), vec![(target, vec![memory])]);

            let report = phase(&env, &port);

            assert_eq!(
                env.detector.runs.get(),
                0,
                "saved abandonment skips detection"
            );
            assert_eq!(env.runs.load(Ordering::SeqCst), 0);
            assert_eq!((report.settled, report.abandoned), (1, 1));
            assert_eq!(*port.failure_receipts.borrow(), vec![(id, receipt)]);
            assert!(port.queued(target).is_empty());
        }

        #[test]
        fn a_settled_member_clears_its_durable_apply_attempts() {
            use brain_metadata::tables::extractor_audit::{apply_attempts, ApplyAttemptKey};

            let env = setup_with_failures(Some(ComposeFailure::Unavailable), 1, 0);
            let target = target();
            let memory = input(1);
            let id = memory.memory_id();
            let key = ApplyAttemptKey::new(target.namespace(), target.space(), id);
            let port = FakePort::new(env.running.clone(), vec![(target, vec![memory])]);
            let store = env.ctx.ops.executor.stores.shared();
            let has_attempts = || {
                let txn = store.read_txn().unwrap();
                apply_attempts(&txn, key).unwrap().is_some()
            };

            glommio::LocalExecutor::default().run(async {
                let first = run_phase(&env, &port, || 0).await;
                assert_eq!((first.settled, first.backing_off), (0, 1));
                assert!(
                    has_attempts(),
                    "composition failure must persist an attempt"
                );

                let due = env.worker.members.lock().retry_at(target, id).unwrap();
                let retry = run_phase(&env, &port, || due).await;
                assert_eq!((retry.settled, retry.abandoned), (1, 0));
                assert_eq!(port.commits(), vec![(id, None, 2)]);
                assert!(!has_attempts(), "settlement must clear the durable attempt");
            });
        }

        #[test]
        fn every_member_completes_after_detection_catches_up_under_generated_load() {
            use brain_core::nodes::assertion_derivation::{
                AssertionPredicateDef, AssertionRole, RoleMultiplicity, RoleValueKind, ScalarKind,
            };
            use brain_core::nodes::AssertionKind;

            struct GeneratedDetector {
                attempts: RefCell<HashMap<MemoryId, usize>>,
                failures: usize,
                delay: Duration,
                empty: bool,
            }

            impl DetectPort for GeneratedDetector {
                fn detect<'a>(
                    &'a self,
                    input: DetectInput<'a>,
                ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>>
                {
                    Box::pin(async move {
                        let attempt = {
                            let mut attempts = self.attempts.borrow_mut();
                            let attempt = attempts.entry(input.memory_id).or_default();
                            *attempt += 1;
                            *attempt
                        };
                        glommio::timer::sleep(self.delay).await;
                        if attempt <= self.failures {
                            return Err(DetectFailure::Unavailable);
                        }
                        let findings = (!self.empty)
                            .then(|| DetectedMatch {
                                label: input.labels().groups()[0].labels[0].id,
                                span: Span::new(0, 4).unwrap(),
                                score: 0.9,
                            })
                            .into_iter()
                            .collect();
                        input.complete(findings)
                    })
                }
            }

            let cases = [
                (1, 12, AssertionKind::State, 0, 1, 1, false),
                (7, 84, AssertionKind::Event, 2, 10, 1, false),
                (15, 180, AssertionKind::State, 3, 1, 2, true),
                (3, 320, AssertionKind::Event, 1, 7, 2, false),
                (24, 36, AssertionKind::Event, 4, 3, 1, true),
                (8, 125, AssertionKind::State, 0, 11, 1, false),
            ];
            for (fanout, size, kind, aliases, delay, failures, empty) in cases {
                let mut env = setup(None);
                env.worker.space_detector = Some(Rc::new(GeneratedDetector {
                    attempts: RefCell::default(),
                    failures,
                    delay: Duration::from_millis(delay),
                    empty,
                }));
                let inputs: Vec<_> = (1..=fanout)
                    .map(|slot| {
                        let text = format!("Unit{slot:02} {}", "segment ".repeat(size));
                        let row = input_with_text(slot, text);
                        let active = row.active().unwrap();
                        let schema = AssertionSchema::new(
                            active.attempt().schema_generation_id(),
                            active.attempt().schema().detection_labels().groups().into(),
                            vec![AssertionPredicateDef {
                                id: brain_core::PredicateId::from(1),
                                key: format!("fixture:operation_{size}").into(),
                                description: None,
                                aliases: (0..aliases)
                                    .map(|index| format!("operation_{size}_{index}").into())
                                    .collect(),
                                roles: Box::new([AssertionRole {
                                    name: "unit".into(),
                                    multiplicity: RoleMultiplicity::Required,
                                    value_kinds: Box::new([RoleValueKind::Scalar(
                                        ScalarKind::Text,
                                    )]),
                                    binding: None,
                                }]),
                                kinds: Box::new([kind]),
                                relation: None,
                            }]
                            .into_boxed_slice(),
                            SchemaViewLimits {
                                max_entries: 32,
                                max_text_bytes: 4096,
                            },
                        )
                        .unwrap();
                        let attempt = DerivationAttemptContext::new(
                            active.attempt().key(),
                            active.attempt().source_revision(),
                            None,
                            brain_core::nodes::IngestedAt::from_commit_clock(0),
                            Arc::new(schema),
                        )
                        .unwrap();
                        SpaceDerivationInput::new(
                            attempt,
                            active.text().clone(),
                            active.namespace_name().to_owned(),
                            active.session_id(),
                            active.kind(),
                            active.subject(),
                        )
                    })
                    .collect();
                let expected: std::collections::BTreeSet<_> =
                    inputs.iter().map(SpaceDerivationInput::memory_id).collect();
                let port = FakePort::new(env.running.clone(), vec![(target(), inputs)]);
                glommio::LocalExecutor::default().run(async {
                    let retry = super::super::RetryBackoff::default().delay_nanos(1);
                    for attempt in 0..failures {
                        let report = run_phase(&env, &port, || attempt as u64 * retry).await;
                        assert_eq!(report.settled, 0);
                        let queues = port.queues.borrow();
                        let queued = &queues[0].1;
                        assert_eq!(queued.len(), expected.len());
                        assert!(queued
                            .iter()
                            .all(|row| row.active().unwrap().detection_catch_up()));
                        assert_eq!(env.runs.load(Ordering::SeqCst), 0);
                    }
                    let report = run_phase(&env, &port, || failures as u64 * retry).await;
                    assert_eq!(report.settled, expected.len());
                });
                assert!(port.queued(target()).is_empty());
                let completed: Vec<_> = port
                    .commits()
                    .into_iter()
                    .filter(|(_, failure, _)| failure.is_none())
                    .collect();
                assert_eq!(completed.len(), expected.len());
                assert!(completed
                    .iter()
                    .all(|(_, _, count)| *count == usize::from(!empty)));
                assert_eq!(
                    completed
                        .into_iter()
                        .map(|(member, _, _)| member)
                        .collect::<std::collections::BTreeSet<_>>(),
                    expected
                );
            }
        }

        /// Each failure takes one route, decided by `SpaceStageFailure::route`
        /// from the stage, the failure and whether the write awaits catch-up.
        #[test]
        fn each_failed_attempt_takes_exactly_one_route() {
            use super::super::{FailureRoute, SpaceAttemptKind};

            let row = input(1);
            let active = row.active().unwrap();
            let compose = |reason: ComposeFailure| {
                let findings = DetectedSpans::new(
                    Vec::new(),
                    active.attempt().schema().detection_labels(),
                    active.text(),
                    0,
                )
                .unwrap();
                SpaceStageFailure::Compose(findings, reason.into())
            };
            let detect = SpaceStageFailure::Detect;
            let initial = SpaceAttemptKind::Initial;
            let cases = [
                // A first attempt with detection unavailable waits for detection.
                (
                    detect(DetectFailure::Deadline),
                    false,
                    true,
                    FailureRoute::RecordCatchUp(DetectFailure::Deadline),
                ),
                (
                    detect(DetectFailure::Unavailable),
                    false,
                    true,
                    FailureRoute::RecordCatchUp(DetectFailure::Unavailable),
                ),
                (
                    detect(DetectFailure::Deferred),
                    false,
                    true,
                    FailureRoute::RecordCatchUp(DetectFailure::Deferred),
                ),
                // A limit the text exceeds never waits for catch-up.
                (
                    detect(DetectFailure::LimitExceeded),
                    false,
                    true,
                    FailureRoute::Charge,
                ),
                // During catch-up only detection backpressure is free.
                (
                    detect(DetectFailure::Deferred),
                    true,
                    true,
                    FailureRoute::Pace,
                ),
                (
                    detect(DetectFailure::Unavailable),
                    true,
                    true,
                    FailureRoute::Charge,
                ),
                (
                    detect(DetectFailure::Deadline),
                    true,
                    true,
                    FailureRoute::Charge,
                ),
                (
                    detect(DetectFailure::InvalidOutput),
                    true,
                    true,
                    FailureRoute::Charge,
                ),
                (
                    detect(DetectFailure::LimitExceeded),
                    true,
                    true,
                    FailureRoute::Charge,
                ),
                (
                    detect(DetectFailure::Unavailable),
                    true,
                    false,
                    FailureRoute::Charge,
                ),
                (
                    compose(ComposeFailure::ProviderRefused),
                    true,
                    true,
                    FailureRoute::Charge,
                ),
                (
                    compose(ComposeFailure::Unavailable),
                    true,
                    true,
                    FailureRoute::Charge,
                ),
                (
                    compose(ComposeFailure::Deadline),
                    true,
                    true,
                    FailureRoute::Charge,
                ),
                (
                    compose(ComposeFailure::Deferred),
                    true,
                    true,
                    FailureRoute::Defer,
                ),
                (
                    compose(ComposeFailure::Deferred),
                    false,
                    true,
                    FailureRoute::Defer,
                ),
                (
                    compose(ComposeFailure::ProviderRefused),
                    false,
                    true,
                    FailureRoute::Charge,
                ),
            ];
            for (failure, catch_up, detecting, route) in cases {
                assert_eq!(failure.route(initial, catch_up, detecting), route);
                assert_eq!(
                    failure.route(SpaceAttemptKind::Restatement, catch_up, detecting),
                    FailureRoute::Defer,
                    "a restatement never settles a write",
                );
            }
            for (failure, terminal) in [
                (detect(DetectFailure::LimitExceeded), true),
                (detect(DetectFailure::Unavailable), false),
                (detect(DetectFailure::Deadline), false),
                (compose(ComposeFailure::ProviderRefused), true),
                (compose(ComposeFailure::LimitExceeded), true),
                (compose(ComposeFailure::Unavailable), false),
                (compose(ComposeFailure::Deadline), false),
            ] {
                assert_eq!(failure.is_terminal(), terminal);
            }
        }

        fn has_apply_attempts(env: &Env, id: MemoryId) -> bool {
            use brain_metadata::tables::extractor_audit::{apply_attempts, ApplyAttemptKey};
            let key = ApplyAttemptKey::new(target().namespace(), target().space(), id);
            let txn = env.ctx.ops.executor.stores.shared().read_txn().unwrap();
            apply_attempts(&txn, key).unwrap().is_some()
        }

        fn retry_due(env: &Env, id: MemoryId) -> u64 {
            env.worker.members.lock().retry_at(target(), id).unwrap()
        }

        #[test]
        fn catch_up_retries_widen_and_settle_failed_once_the_budget_is_spent() {
            let mut env = setup_with_failures(None, 0, usize::MAX);
            env.worker.retry_policy.max_apply_attempts_per_memory = 3;
            let backoff =
                super::super::RetryBackoff::new(Duration::from_secs(2), Duration::from_secs(3))
                    .unwrap();
            env.worker.retry_policy.backoff = backoff;
            let row = input(1).with_detection_catch_up(true);
            let id = row.memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![row])]);
            glommio::LocalExecutor::default().run(async {
                let first = run_phase(&env, &port, || 0).await;
                assert_eq!((first.settled, first.backing_off), (0, 1));
                assert_eq!(env.detector.runs.get(), 1);
                let due = retry_due(&env, id);
                assert_eq!(due, 2_000_000_000, "the first delay is the configured base");

                let early = run_phase(&env, &port, || due - 1).await;
                assert_eq!(early.settled, 0);
                assert_eq!(env.detector.runs.get(), 1, "a retry waits for its due time");

                run_phase(&env, &port, || due).await;
                assert_eq!(env.detector.runs.get(), 2);
                let second = retry_due(&env, id);
                assert_eq!(second - due, 3_000_000_000, "the ladder widens to its cap");

                let last = run_phase(&env, &port, || second).await;
                assert_eq!((last.settled, last.abandoned), (1, 1));
            });
            assert_eq!(env.detector.runs.get(), 3);
            assert_eq!(env.runs.load(Ordering::SeqCst), 0, "composition never ran");
            let receipt =
                failed_attempt(SpaceStageFailure::Detect(DetectFailure::Unavailable)).unwrap();
            assert_eq!(*port.failure_receipts.borrow(), vec![(id, receipt)]);
            assert!(port.queued(target()).is_empty());
            assert_eq!(env.worker.members.lock().tracked(), 0);
            assert!(!has_apply_attempts(&env, id));
        }

        #[test]
        fn a_terminal_composition_failure_during_catch_up_settles_at_once() {
            let env = setup(Some(ComposeFailure::ProviderRefused));
            let row = input(1).with_detection_catch_up(true);
            let id = row.memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![row])]);

            let report = phase(&env, &port);

            assert_eq!((report.settled, report.abandoned), (1, 1));
            assert_eq!(env.detector.runs.get(), 1);
            assert_eq!(env.runs.load(Ordering::SeqCst), 1);
            let receipts = port.failure_receipts.borrow();
            assert_eq!(receipts.len(), 1);
            assert_eq!(receipts[0].0, id);
            assert!(matches!(receipts[0].1.detect(), StageState::Completed(_)));
            assert_eq!(
                receipts[0].1.compose(),
                &StageState::Failed(ComposeFailure::ProviderRefused)
            );
            assert!(port.queued(target()).is_empty());
            assert_eq!(env.worker.members.lock().tracked(), 0);
            assert!(!has_apply_attempts(&env, id));
        }

        #[test]
        fn a_detection_limit_settles_failed_without_waiting_for_catch_up() {
            struct OverLimit;

            impl DetectPort for OverLimit {
                fn detect<'a>(
                    &'a self,
                    _input: DetectInput<'a>,
                ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>>
                {
                    Box::pin(async { Err(DetectFailure::LimitExceeded) })
                }
            }

            let mut env = setup(None);
            env.worker.space_detector = Some(Rc::new(OverLimit));
            let row = input(1);
            let id = row.memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![row])]);

            let report = phase(&env, &port);

            assert_eq!((report.settled, report.abandoned), (1, 1));
            assert_eq!(port.commits().len(), 1, "no catch-up is recorded");
            let receipt =
                failed_attempt(SpaceStageFailure::Detect(DetectFailure::LimitExceeded)).unwrap();
            assert_eq!(*port.failure_receipts.borrow(), vec![(id, receipt)]);
            assert!(port.queued(target()).is_empty());
            assert_eq!(env.worker.members.lock().tracked(), 0);
        }

        #[test]
        fn catch_up_without_a_detector_spends_its_budget() {
            let mut env = setup(None);
            env.worker.space_detector = None;
            env.worker.retry_policy.max_apply_attempts_per_memory = 2;
            let row = input(1).with_detection_catch_up(true);
            let id = row.memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![row])]);
            glommio::LocalExecutor::default().run(async {
                let first = run_phase(&env, &port, || 0).await;
                assert_eq!((first.settled, first.backing_off), (0, 1));
                let due = retry_due(&env, id);
                let last = run_phase(&env, &port, || due).await;
                assert_eq!((last.settled, last.abandoned), (1, 1));
            });
            assert_eq!(env.runs.load(Ordering::SeqCst), 0);
            let receipt =
                failed_attempt(SpaceStageFailure::Detect(DetectFailure::Unavailable)).unwrap();
            assert_eq!(*port.failure_receipts.borrow(), vec![(id, receipt)]);
            assert!(port.queued(target()).is_empty());
        }

        #[test]
        fn a_spent_catch_up_budget_settles_after_restart_without_detecting_again() {
            let mut env = setup_with_failures(None, 0, usize::MAX);
            env.worker.retry_policy.max_apply_attempts_per_memory = 1;
            let row = input(1).with_detection_catch_up(true);
            let id = row.memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![row])]);
            port.refuse_abandonments.set(true);
            glommio::LocalExecutor::default().run(async {
                let refused = run_phase(&env, &port, || 0).await;
                assert_eq!(refused.settled, 0);
                assert_eq!(env.detector.runs.get(), 1);
                assert!(has_apply_attempts(&env, id), "abandonment is durable");

                env.worker.members.lock().restart();
                port.refuse_abandonments.set(false);
                let restarted = run_phase(&env, &port, || 0).await;
                assert_eq!((restarted.settled, restarted.abandoned), (1, 1));
            });
            assert_eq!(
                env.detector.runs.get(),
                1,
                "the saved verdict is not re-derived"
            );
            let receipt =
                failed_attempt(SpaceStageFailure::Detect(DetectFailure::Unavailable)).unwrap();
            assert_eq!(
                *port.failure_receipts.borrow(),
                vec![(id, receipt.clone()), (id, receipt)]
            );
            assert!(port.queued(target()).is_empty());
            assert!(!has_apply_attempts(&env, id));
        }

        #[test]
        fn an_owner_refusal_of_a_caught_up_composition_settles_failed() {
            let env = setup(None);
            let row = input(1).with_detection_catch_up(true);
            let id = row.memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![row])]);
            port.member_refusals
                .borrow_mut()
                .insert(id, "owner refused".into());

            let report = phase(&env, &port);

            assert_eq!((report.settled, report.abandoned), (1, 1));
            assert_eq!(
                port.batches(),
                vec![
                    vec![complete_member(1)],
                    vec![Member {
                        memory_id: id,
                        abandoned: Some("assertion admission failed".into()),
                        entities: 0,
                    }],
                ]
            );
            assert!(port.queued(target()).is_empty());
            assert_eq!(env.worker.members.lock().tracked(), 0);
        }

        type ComposeResult = Result<(), ComposeFailure>;

        struct GatedComposer {
            running: Arc<AtomicUsize>,
            gates: BTreeMap<u64, flume::Receiver<ComposeResult>>,
            started: RefCell<Vec<u64>>,
            finished: RefCell<Vec<u64>>,
            active: Cell<usize>,
            peak: Cell<usize>,
        }

        struct ActiveCompose<'a>(&'a Cell<usize>, &'a AtomicUsize);

        impl Drop for ActiveCompose<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() - 1);
                self.1.fetch_sub(1, Ordering::SeqCst);
            }
        }

        impl GatedComposer {
            fn install(
                env: &mut Env,
                slots: impl IntoIterator<Item = u64>,
            ) -> (Rc<Self>, BTreeMap<u64, flume::Sender<ComposeResult>>) {
                let mut senders = BTreeMap::new();
                let mut gates = BTreeMap::new();
                for slot in slots {
                    let (sender, gate) = flume::bounded(1);
                    senders.insert(slot, sender);
                    gates.insert(slot, gate);
                }
                let composer = Rc::new(Self {
                    running: env.running.clone(),
                    gates,
                    started: RefCell::default(),
                    finished: RefCell::default(),
                    active: Cell::default(),
                    peak: Cell::default(),
                });
                env.worker.space_composer = Some(composer.clone());
                (composer, senders)
            }
        }

        impl ComposePort for GatedComposer {
            fn compose<'a>(
                &'a self,
                input: ComposeInput<'a>,
            ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
            {
                Box::pin(async move {
                    if input.followup().is_some() {
                        return input.complete(0, Vec::new());
                    }
                    let (_, slot) = input.memory_text().rsplit_once('(').unwrap();
                    let slot = slot.trim_end_matches(')').parse::<u64>().unwrap();
                    self.started.borrow_mut().push(slot);
                    self.active.set(self.active.get() + 1);
                    self.peak.set(self.peak.get().max(self.active.get()));
                    self.running.fetch_add(1, Ordering::SeqCst);
                    let _active = ActiveCompose(&self.active, &self.running);
                    let result = self.gates[&slot].recv_async().await.unwrap();
                    self.finished.borrow_mut().push(slot);
                    result?;
                    input.complete(1, vec![fixture_rejected_row()])
                })
            }
        }

        /// A member whose composition is running when its lane stops at a
        /// full owner queue finishes composing and keeps its result; the next
        /// run commits it and the member refused with the full queue from
        /// their kept results, and the provider composes each memory once.
        #[test]
        fn space_drain_keeps_a_composition_in_flight_when_its_lane_stops_and_never_composes_it_again(
        ) {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=2);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2)])],
            );
            port.commit_answers.borrow_mut().push_back(queue_full(400));
            glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.active.get() == 2).await;
                release[&1].try_send(Ok(())).unwrap();
                poll_until(cycle.as_mut(), || port.batches().len() == 1).await;
                settle(cycle.as_mut()).await;
                assert_eq!(composer.active.get(), 1, "the running composition goes on");
                release[&2].try_send(Ok(())).unwrap();
                let first = cycle.await;
                assert!(first.queue_full);
                assert_eq!(first.settled, 0);

                // A second composition of either memory would find its gate open.
                for gate in release.values() {
                    gate.try_send(Ok(())).unwrap();
                }
                let next = run_phase(&env, &port, || 400_000_000).await;
                assert_eq!(next.settled, 2);
                assert!(port.queued(target()).is_empty());
            });
            assert_eq!(sorted(&composer.started), vec![1, 2]);
        }

        /// A member reloaded while the preparation its ended lane launched
        /// still composes is left queued: the provider composes it once, and
        /// the running preparation's result commits.
        #[test]
        fn a_member_reloaded_while_its_composition_runs_is_not_composed_again() {
            let mut env = setup(None);
            env.worker.config.interval = Duration::from_millis(10);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(3, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            // The other space's running composition keeps the run listing.
            let port = FakePort::new(
                env.running.clone(),
                vec![
                    (target(), vec![input(1), input(2)]),
                    (other(), vec![input(3)]),
                ],
            );
            port.target_commit_answers
                .borrow_mut()
                .insert(target(), SpaceDerivationPortError::OwnerClosing);
            let settled = glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.active.get() == 3).await;
                release[&1].try_send(Ok(())).unwrap();
                // The lane ends at the refusal; a later listing reloads both
                // memories while the second one's composition still runs.
                poll_until(cycle.as_mut(), || port.batches().len() == 2).await;
                settle(cycle.as_mut()).await;
                assert_eq!(
                    port.batches()[1],
                    vec![complete_member(1)],
                    "the reload commits the kept result"
                );
                assert_eq!(sorted(&composer.started), vec![1, 2, 3]);
                assert_eq!(composer.active.get(), 2, "the running composition goes on");
                release[&2].try_send(Ok(())).unwrap();
                release[&3].try_send(Ok(())).unwrap();
                let first = cycle.await;
                // A second composition of the memory would find its gate open.
                release[&2].try_send(Ok(())).unwrap();
                let next = run_phase(&env, &port, || 400_000_000).await;
                first.settled + next.settled
            });
            assert_eq!(settled, 3);
            assert!(port.queued(target()).is_empty());
            assert_eq!(sorted(&composer.started), vec![1, 2, 3]);
        }

        #[test]
        fn space_drain_commits_each_result_as_it_finishes_in_write_order_within_a_batch() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(3, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            let row = |slot, lsn| {
                input_for_attempt(
                    slot,
                    format!("Alice Johnson met Bob Smith ({slot})").into(),
                    1,
                    LabelGroupKind::ActionState,
                    lsn,
                )
            };
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![row(1, 30), row(2, 10), row(3, 20)])],
            );
            glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.active.get() == 3).await;
                assert_eq!(composer.active.get(), 3);

                release[&3].try_send(Ok(())).unwrap();
                release[&1].try_send(Ok(())).unwrap();
                poll_until(cycle.as_mut(), || !port.batches().is_empty()).await;
                assert_eq!(sorted(&composer.finished), [1, 3]);
                assert!(!composer.finished.borrow().contains(&2));
                assert_eq!(
                    port.batches(),
                    [vec![complete_member(3), complete_member(1)]],
                    "finished results commit without waiting for the earlier write"
                );
                release[&2].try_send(Ok(())).unwrap();

                assert_eq!(cycle.await.settled, 3);
                assert_eq!(
                    port.batches(),
                    [
                        vec![complete_member(3), complete_member(1)],
                        vec![complete_member(2)]
                    ]
                );
                assert!(port.queued(target()).is_empty());
            });
        }

        #[test]
        fn space_drain_commits_a_failed_receipt_in_write_order_with_the_results_beside_it() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(3, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=3).map(input).collect())],
            );
            glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.active.get() == 3).await;
                release[&2]
                    .try_send(Err(ComposeFailure::LimitExceeded))
                    .unwrap();
                release[&3].try_send(Ok(())).unwrap();
                // The failure settles once its attempt is durable, which can be
                // after the result beside it has committed.
                poll_until(cycle.as_mut(), || port.batches().concat().len() == 2).await;
                assert_eq!(sorted(&composer.finished), [2, 3]);
                let failed = Member {
                    memory_id: input(2).memory_id(),
                    abandoned: Some("assertion composition failed".into()),
                    entities: 0,
                };
                let mut committed = port.batches().concat();
                committed.sort_by_key(|member| member.memory_id);
                assert_eq!(
                    committed,
                    [failed, complete_member(3)],
                    "the failed receipt and the result beside it commit without waiting \
                     for the earlier write"
                );
                assert_each_batch_in_write_order(&batch_ids(&port));
                assert!(!composer.finished.borrow().contains(&1));
                let before = port.batches().len();
                release[&1].try_send(Ok(())).unwrap();

                let report = cycle.await;
                assert_eq!((report.settled, report.abandoned), (3, 1));
                let batches = port.batches();
                assert_eq!(batches.len(), before + 1);
                assert_eq!(batches[before..], [vec![complete_member(1)]]);
                assert_each_batch_in_write_order(&batch_ids(&port));
                let failed = port.failure_receipts.borrow();
                assert_eq!(failed.len(), 1);
                assert_eq!(failed[0].0, input(2).memory_id());
                assert!(matches!(
                    failed[0].1.compose(),
                    StageState::Failed(ComposeFailure::LimitExceeded)
                ));
                assert!(port.queued(target()).is_empty());
            });
        }

        /// A transient failure keeps the memory queued on its retry ladder while
        /// later members settle; the attempt that spends the budget commits it abandoned.
        #[test]
        fn space_drain_retries_a_transient_failure_until_its_budget_is_spent() {
            let mut env = setup(None);
            let budget = env.worker.retry_policy.max_apply_attempts_per_memory;
            assert!(budget > 1);
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=3).map(input).collect())],
            );
            let failing = input(2).memory_id();
            glommio::LocalExecutor::default().run(async {
                release[&1].try_send(Ok(())).unwrap();
                release[&2]
                    .try_send(Err(ComposeFailure::Unavailable))
                    .unwrap();
                release[&3].try_send(Ok(())).unwrap();
                let report = run_phase(&env, &port, || 0).await;
                assert_eq!(
                    (report.settled, report.backing_off, report.abandoned),
                    (2, 1, 0)
                );
                assert_eq!(
                    port.batches().concat(),
                    [complete_member(1), complete_member(3)]
                );
                assert_eq!(port.queued(target()), vec![failing]);
                port.take_calls();

                for attempt in 2..=budget {
                    let due = env
                        .worker
                        .members
                        .lock()
                        .retry_at(target(), failing)
                        .unwrap();
                    let early = run_phase(&env, &port, || due - 1).await;
                    assert_eq!((early.backing_off, early.settled), (1, 0));
                    assert!(port.batches().is_empty());

                    release[&2]
                        .try_send(Err(ComposeFailure::Unavailable))
                        .unwrap();
                    let report = run_phase(&env, &port, || due).await;
                    if attempt < budget {
                        assert_eq!((report.backing_off, report.abandoned), (1, 0));
                        assert!(port.batches().is_empty());
                        assert_eq!(port.queued(target()), vec![failing]);
                    } else {
                        assert_eq!((report.settled, report.abandoned), (1, 1));
                        assert_eq!(
                            port.batches(),
                            [vec![Member {
                                memory_id: failing,
                                abandoned: Some("assertion composition failed".into()),
                                entities: 0,
                            }]]
                        );
                    }
                    port.take_calls();
                }
                assert!(port.queued(target()).is_empty());
                assert_eq!(env.worker.members.lock().tracked(), 0);
                let failed = port.failure_receipts.borrow();
                assert_eq!(failed.len(), 1);
                assert!(matches!(
                    failed[0].1.compose(),
                    StageState::Failed(ComposeFailure::Unavailable)
                ));
            });
            let attempts = composer
                .finished
                .borrow()
                .iter()
                .filter(|&&slot| slot == 2)
                .count();
            assert_eq!(attempts, budget as usize);
        }

        #[test]
        fn space_drain_bounds_running_and_buffered_memories_by_preparation_permits() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(2));
            let (composer, release) = GatedComposer::install(&mut env, 1..=5);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=5).map(input).collect())],
            );
            glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.started.borrow().len() == 2).await;
                settle(cycle.as_mut()).await;
                assert_eq!(sorted(&composer.started), [1, 2]);
                release[&2].try_send(Ok(())).unwrap();
                poll_until(cycle.as_mut(), || !port.batches().is_empty()).await;
                assert_eq!(*composer.finished.borrow(), [2]);
                assert_eq!(port.batches(), [vec![complete_member(2)]]);
                poll_until(cycle.as_mut(), || composer.started.borrow().len() == 3).await;
                settle(cycle.as_mut()).await;
                assert_eq!(
                    composer.started.borrow()[2..],
                    [3],
                    "a committed result frees its permit for the next memory"
                );
                assert_eq!(sorted(&composer.started), [1, 2, 3]);

                for slot in [1, 3, 4, 5] {
                    release[&slot].try_send(Ok(())).unwrap();
                }
                let report = cycle.await;
                assert_eq!((report.in_flight, report.settled), (2, 5));
                assert_eq!(composer.peak.get(), 2);
            });
        }

        #[test]
        fn space_drain_deadline_stops_admission_and_settles_in_flight_memories() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(64, memories(2));
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=3).map(input).collect())],
            );
            glommio::LocalExecutor::default().run(async {
                // Ten settle intervals: the admitted memories start composing
                // and the bound is shown to hold well before the deadline.
                let deadline = CycleDeadline::new(Instant::now(), SETTLE * 10);
                let mut cycle = std::pin::pin!(run_space_phase(
                    &env.worker,
                    &env.ctx,
                    &*port,
                    deadline,
                    || 0
                ));
                poll_until(cycle.as_mut(), || composer.started.borrow().len() == 2).await;
                settle(cycle.as_mut()).await;
                assert!(!deadline.expired());
                assert_eq!(sorted(&composer.started), [1, 2]);
                glommio::timer::sleep(deadline.remaining() + Duration::from_millis(1)).await;
                assert!(deadline.expired());
                release[&1].try_send(Ok(())).unwrap();
                release[&2].try_send(Ok(())).unwrap();

                let report = cycle.await;
                // The third memory's bytes never fit beside the first two, so
                // it was never loaded and stays queued.
                assert_eq!((report.settled, report.deferred), (2, 0));
                assert_eq!(sorted(&composer.finished), [1, 2]);
                assert_eq!(port.queued(target()), [input(3).memory_id()]);
            });
        }

        #[test]
        fn space_drain_shares_preparation_capacity_between_busy_and_small_spaces() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(2));
            let (composer, release) = GatedComposer::install(&mut env, 1..=4);
            let port = FakePort::new(
                env.running.clone(),
                vec![
                    (target(), (1..=3).map(input).collect()),
                    (other(), vec![input(4)]),
                ],
            );
            glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.started.borrow().len() == 2).await;
                settle(cycle.as_mut()).await;
                assert_eq!(sorted(&composer.started), [1, 4]);
                release[&4].try_send(Ok(())).unwrap();
                poll_until(cycle.as_mut(), || port.queued(other()).is_empty()).await;
                let commits: Vec<_> = port
                    .calls()
                    .into_iter()
                    .filter(|call| matches!(call, Call::CommitBatch(..)))
                    .collect();
                assert_eq!(
                    commits,
                    [Call::CommitBatch(other(), vec![complete_member(4)])],
                    "the small space commits while the busy space still composes"
                );
                assert!(port.queued(other()).is_empty());
                assert!(!composer.finished.borrow().contains(&1));
                for slot in 1..=3 {
                    release[&slot].try_send(Ok(())).unwrap();
                }
                let report = cycle.await;
                assert_eq!((report.in_flight, report.settled), (2, 4));
                assert!(port.queued(target()).is_empty());
            });
        }

        #[test]
        fn space_drain_probes_with_one_memory_after_provider_backoff() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(3, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=3).map(input).collect())],
            );
            env.worker.space_backoff.lock().provider_throttled(0, 400);
            glommio::LocalExecutor::default().run(async {
                let held = run_phase(&env, &port, || 399_999_999).await;
                assert_eq!(held.in_flight, 0);
                assert!(port.calls().is_empty());

                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 400_000_000));
                poll_until(cycle.as_mut(), || !composer.started.borrow().is_empty()).await;
                settle(cycle.as_mut()).await;
                assert_eq!(*composer.started.borrow(), [1]);
                release[&1].try_send(Ok(())).unwrap();
                poll_until(cycle.as_mut(), || composer.started.borrow().len() == 3).await;
                settle(cycle.as_mut()).await;
                assert_eq!(composer.started.borrow()[0], 1);
                assert_eq!(sorted(&composer.started), [1, 2, 3]);
                assert_eq!(composer.active.get(), 2);
                for slot in [2, 3] {
                    release[&slot].try_send(Ok(())).unwrap();
                }
                assert_eq!(cycle.await.settled, 3);
                let ids: Vec<_> = port.commits().iter().map(|entry| entry.0).collect();
                assert_eq!(
                    ids,
                    (1..=3)
                        .map(|slot| input(slot).memory_id())
                        .collect::<Vec<_>>()
                );
            });
        }

        /// One provider permit is shared by every pending space of the phase;
        /// each space still commits in its own LSN order.
        #[test]
        fn space_drain_one_permit_drains_every_space_in_one_phase() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(1, memories(64));
            let composer = DelayedComposer::install(&mut env, Duration::from_millis(5));
            let port = FakePort::new(
                env.running.clone(),
                vec![
                    (target(), (1..=3).map(input).collect()),
                    (other(), (4..=6).map(input).collect()),
                ],
            );
            let report = phase(&env, &port);
            assert_eq!(report.settled, 6);
            assert_eq!(composer.peak.get(), 1, "one provider call at a time");
            for (space, slots) in [(target(), 1..=3), (other(), 4..=6)] {
                let committed: Vec<_> = port
                    .calls()
                    .into_iter()
                    .filter_map(|call| match call {
                        Call::CommitBatch(committed, members) if committed == space => {
                            Some(members)
                        }
                        _ => None,
                    })
                    .flatten()
                    .collect();
                assert_eq!(committed, slots.map(complete_member).collect::<Vec<_>>());
            }
        }

        #[test]
        fn space_drain_shutdown_preserves_pending_rows_and_retries_them_once() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=3).map(input).collect())],
            );
            glommio::LocalExecutor::default().run(async {
                release[&1].try_send(Ok(())).unwrap();
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || {
                    !port.batches().is_empty() && composer.active.get() == 2
                })
                .await;
                settle(cycle.as_mut()).await;
                assert_eq!(port.batches(), [vec![complete_member(1)]]);
                assert_eq!(composer.active.get(), 2);
                release[&3].try_send(Ok(())).unwrap();
                poll_until(cycle.as_mut(), || port.batches().len() == 2).await;
                assert_eq!(composer.active.get(), 1);
                assert_eq!(
                    port.batches(),
                    [vec![complete_member(1)], vec![complete_member(3)]]
                );

                env.ctx.shutdown.store(true, Ordering::Relaxed);
                let report = cycle.await;
                assert_eq!((report.settled, report.deferred), (2, 1));
                assert_eq!(composer.active.get(), 0);
                assert_eq!(env.worker.members.lock().tracked(), 0);
                assert_eq!(port.queued(target()), [input(2).memory_id()]);

                let restarted = setup(None);
                assert_eq!(run_phase(&restarted, &port, || 0).await.settled, 1);
                assert_eq!(
                    port.batches(),
                    [
                        vec![complete_member(1)],
                        vec![complete_member(3)],
                        vec![complete_member(2)]
                    ]
                );
                assert!(port.queued(target()).is_empty());
            });
        }

        #[test]
        fn space_drain_one_cycle_commits_each_loaded_memory_once() {
            let mut env = setup(None);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2), input(3)])],
            );
            env.worker = env.worker.with_space_derivation(port.clone());
            let drained = glommio::LocalExecutor::default()
                .run(async { env.worker.run_cycle(&env.ctx).await.unwrap() });
            assert_eq!(drained, 3);
            let commits = port.commits();
            let ids: Vec<MemoryId> = commits.iter().map(|(id, _, _)| *id).collect();
            assert_eq!(
                ids,
                vec![
                    MemoryId::pack(7, 1, 1),
                    MemoryId::pack(7, 2, 1),
                    MemoryId::pack(7, 3, 1)
                ],
            );
            assert!(commits
                .iter()
                .all(|(_, abandoned, entities)| abandoned.is_none() && *entities == 2));
            assert_eq!(env.runs.load(Ordering::SeqCst), 3);
        }

        #[test]
        fn extractor_releases_sweep_handles_before_exact_space_derivation() {
            let mut env = setup(None);
            let store = env
                .ctx
                .ops
                .executor
                .stores
                .get(target().namespace())
                .unwrap();
            let weak = Arc::downgrade(&store);
            drop(store);
            let port = FakePort::new(env.running.clone(), Vec::new());
            *port.pending_store_owners.borrow_mut() = Some((weak.clone(), weak.strong_count()));
            env.worker = env.worker.with_space_derivation(port.clone());

            glommio::LocalExecutor::default()
                .run(async { env.worker.run_cycle(&env.ctx).await.unwrap() });
            assert!(port.calls().contains(&Call::Pending));
        }

        #[test]
        fn space_drain_reloads_a_stale_schema_attempt() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(1, memories(64));
            let original = input(1);
            let id = original.memory_id();
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![original])]);
            port.stale_inputs.borrow_mut().insert(
                id,
                input_with_schema(
                    1,
                    "The transfer completed.".into(),
                    2,
                    LabelGroupKind::ActionState,
                ),
            );
            let stale = phase(&env, &port);
            assert_eq!(
                (stale.settled, stale.deferred, stale.stale, stale.abandoned),
                (0, 1, 1, 0)
            );
            assert_eq!(port.queued(target()), vec![id]);
            assert_eq!(env.worker.members.lock().tracked(), 0);
            assert_eq!(phase(&env, &port).settled, 1);
            assert_eq!(env.runs.load(Ordering::SeqCst), 2);
            assert_eq!(
                port.schema_ids.borrow().as_slice(),
                [
                    SchemaGenerationId::from_bytes([1; 32]),
                    SchemaGenerationId::from_bytes([2; 32])
                ],
            );
        }

        #[test]
        fn space_drain_commits_the_ready_prefix_while_a_later_lsn_is_running() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=3).map(input).collect())],
            );
            glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.started.borrow().len() == 2).await;
                settle(cycle.as_mut()).await;
                assert_eq!(sorted(&composer.started), [1, 2]);
                release[&1].try_send(Ok(())).unwrap();
                poll_until(cycle.as_mut(), || {
                    !port.batches().is_empty() && composer.started.borrow().len() == 3
                })
                .await;
                settle(cycle.as_mut()).await;
                assert_eq!(port.batches(), [vec![complete_member(1)]]);
                assert_eq!(port.calls_during_pipeline.get(), 1);
                assert_eq!(composer.started.borrow()[2..], [3]);
                assert_eq!(sorted(&composer.started), [1, 2, 3]);
                for slot in [2, 3] {
                    release[&slot].try_send(Ok(())).unwrap();
                }
                assert_eq!(cycle.await.settled, 3);
            });
        }

        /// A composer whose every call takes one provider latency, recording
        /// how many calls overlap and when the most overlapping began.
        struct DelayedComposer {
            latency: Duration,
            started: Instant,
            starts: RefCell<Vec<Duration>>,
            active: Cell<usize>,
            peak: Cell<usize>,
            peak_at: Cell<Duration>,
        }

        impl DelayedComposer {
            fn install(env: &mut Env, latency: Duration) -> Rc<Self> {
                let composer = Rc::new(Self {
                    latency,
                    started: Instant::now(),
                    starts: RefCell::default(),
                    active: Cell::new(0),
                    peak: Cell::new(0),
                    peak_at: Cell::new(Duration::ZERO),
                });
                env.worker.space_composer = Some(composer.clone());
                composer
            }
        }

        impl ComposePort for DelayedComposer {
            fn compose<'a>(
                &'a self,
                input: ComposeInput<'a>,
            ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
            {
                Box::pin(async move {
                    if input.followup().is_some() {
                        return input.complete(0, Vec::new());
                    }
                    self.starts.borrow_mut().push(self.started.elapsed());
                    self.active.set(self.active.get() + 1);
                    if self.active.get() > self.peak.get() {
                        self.peak.set(self.active.get());
                        self.peak_at.set(self.started.elapsed());
                    }
                    glommio::timer::sleep(self.latency).await;
                    self.active.set(self.active.get() - 1);
                    input.complete(1, vec![fixture_rejected_row()])
                })
            }
        }

        /// Memories written while an earlier memory of the space is composing
        /// take free permits at once; they do not wait for that memory to
        /// settle before their own provider calls start.
        #[test]
        fn space_drain_admits_memories_written_while_an_earlier_memory_composes() {
            const LATENCY: Duration = Duration::from_secs(2);
            const LATER_WRITES: u64 = 14;
            let mut env = setup(None);
            let (hint, hints) = flume::bounded(1);
            env.worker.space_input = Some(hints);
            let composer = DelayedComposer::install(&mut env, LATENCY);
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![input(1)])]);
            let written = Cell::new(false);
            let wall = glommio::LocalExecutor::default().run(async {
                let started = Instant::now();
                let writes = async {
                    glommio::timer::sleep(Duration::from_millis(100)).await;
                    port.queues.borrow_mut()[0]
                        .1
                        .extend((2..=1 + LATER_WRITES).map(input));
                    written.set(true);
                    let _ = hint.try_send(());
                };
                let scheduler = async {
                    loop {
                        run_phase(&env, &port, now_unix_nanos).await;
                        if written.get() && port.queued(target()).is_empty() {
                            break;
                        }
                    }
                };
                futures_util::future::join(writes, scheduler).await;
                started.elapsed()
            });
            eprintln!(
                "admission: peak_concurrent_compose={} peak_at_ms={} wall_ms={}",
                composer.peak.get(),
                composer.peak_at.get().as_millis(),
                wall.as_millis()
            );
            assert_eq!(composer.peak.get(), 1 + LATER_WRITES as usize);
            assert!(composer.peak_at.get() < LATENCY);
            assert!(wall < LATENCY * 3 / 2, "wall {wall:?}");
            // The earlier memory finishes first; the later writes commit as
            // they finish, each batch in write order.
            let committed: Vec<_> = port.commits().iter().map(|entry| entry.0).collect();
            assert_eq!(committed.first(), Some(&input(1).memory_id()));
            assert_each_batch_in_write_order(&batch_ids(&port));
            let mut committed = committed;
            committed.sort_unstable();
            assert_eq!(
                committed,
                (1..=1 + LATER_WRITES)
                    .map(|slot| input(slot).memory_id())
                    .collect::<Vec<_>>()
            );
        }

        /// Every pending memory gets its task in one phase; provider calls run
        /// at the permit limit wave after wave, with no gap between waves.
        #[test]
        fn space_drain_runs_every_pending_memory_at_provider_capacity_without_cycle_gaps() {
            const LATENCY: Duration = Duration::from_secs(2);
            const PENDING: u64 = 100;
            const PERMITS: usize = 25;
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(PERMITS, memories(PENDING));
            let composer = DelayedComposer::install(&mut env, LATENCY);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=PENDING).map(input).collect())],
            );
            let (report, wall) = glommio::LocalExecutor::default().run(async {
                let started = Instant::now();
                let report = run_phase(&env, &port, now_unix_nanos).await;
                (report, started.elapsed())
            });
            let waves = PENDING.div_ceil(PERMITS as u64) as u32;
            eprintln!(
                "capacity: scheduled={} peak_concurrent_compose={} peak_at_ms={} wall_ms={} \
                 ideal_ms={}",
                report.scheduled,
                composer.peak.get(),
                composer.peak_at.get().as_millis(),
                wall.as_millis(),
                (LATENCY * waves).as_millis()
            );
            assert_eq!(
                port.calls()
                    .iter()
                    .filter(|call| matches!(call, Call::Load(_)))
                    .count(),
                1,
                "one read schedules every pending memory"
            );
            assert_eq!((report.scheduled, report.settled), (100, 100));
            assert_eq!(composer.peak.get(), PERMITS);
            assert!(composer.peak_at.get() < Duration::from_millis(200));
            for (index, start) in composer.starts.borrow().iter().enumerate() {
                let wave = LATENCY * (index / PERMITS) as u32;
                assert!(
                    *start >= wave && *start < wave + Duration::from_millis(300),
                    "call {index} started at {start:?}, its wave at {wave:?}"
                );
            }
            assert!(
                wall < LATENCY * waves + Duration::from_millis(500),
                "wall {wall:?}"
            );
            assert!(port.queued(target()).is_empty());
        }

        fn spaces(count: u8) -> Vec<SpaceDerivationTarget> {
            (1..=count)
                .map(|n| SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([n; 16])))
                .collect()
        }

        /// `per_space` queued memories in each of `targets`, every slot distinct.
        fn queues_over(
            targets: &[SpaceDerivationTarget],
            per_space: u64,
        ) -> Vec<(SpaceDerivationTarget, Vec<SpaceDerivationInput>)> {
            targets
                .iter()
                .zip(0u64..)
                .map(|(target, index)| {
                    let first = index * per_space + 1;
                    (*target, (first..first + per_space).map(input).collect())
                })
                .collect()
        }

        /// Machine bounds of a four-shard deployment whose derivation share
        /// affords the measured residency ceiling, with `overrides` applied.
        fn four_shard_bounds(
            overrides: brain_core::bounds::Overrides,
        ) -> brain_core::bounds::MachineBounds {
            brain_core::bounds::resolve(
                &brain_core::bounds::Probe {
                    derivation_share_bytes: Some(1 << 30),
                    shards: 4,
                    ..brain_core::bounds::Probe::unconfigured()
                },
                &overrides,
            )
        }

        /// Queued writes in each of the four spaces of [`sixty_writes`].
        const SIXTY_PER_SPACE: u64 = 15;

        /// What one namespace's sixty queued writes over four spaces saw when
        /// its provider window share was `window` on a shard with `bounds`.
        struct SixtyWrites {
            peak_compositions: usize,
            /// Most memories admitted and not yet settled at once.
            resident_peak: usize,
            /// Most queued memories held loaded at once.
            loaded_peak: usize,
            /// Most resident bytes the loaded memories held at once.
            loaded_peak_bytes: u64,
            commits: Vec<(SpaceDerivationTarget, Vec<MemoryId>)>,
        }

        fn sixty_writes(window: usize, bounds: &brain_core::bounds::MachineBounds) -> SixtyWrites {
            let mut env = setup(None);
            env.worker.space_permit_limits =
                SpacePermitLimits::from_bounds(bounds).with_tenant_slots(window);
            let composer = DelayedComposer::install(&mut env, Duration::from_millis(200));
            let targets = spaces(4);
            let port = FakePort::new(env.running.clone(), queues_over(&targets, SIXTY_PER_SPACE));
            let (resident_peak, loaded_peak, loaded_peak_bytes) = glommio::LocalExecutor::default()
                .run(async {
                    let (mut resident, mut loaded, mut loaded_bytes) = (0, 0, 0);
                    let mut phases = 0;
                    while targets
                        .iter()
                        .any(|target| !port.queued(*target).is_empty())
                    {
                        assert!(phases < 64, "the queues never drained");
                        let report = run_phase(&env, &port, now_unix_nanos).await;
                        resident = resident.max(report.in_flight);
                        loaded = loaded.max(report.loaded_peak);
                        loaded_bytes = loaded_bytes.max(report.loaded_peak_bytes);
                        phases += 1;
                    }
                    (resident, loaded, loaded_bytes)
                });
            let commits = port
                .calls()
                .into_iter()
                .filter_map(|call| match call {
                    Call::CommitBatch(target, members) => Some((
                        target,
                        members.iter().map(|member| member.memory_id).collect(),
                    )),
                    _ => None,
                })
                .collect();
            SixtyWrites {
                peak_compositions: composer.peak.get(),
                resident_peak,
                loaded_peak,
                loaded_peak_bytes,
                commits,
            }
        }

        /// Each space's memories commit once, each batch in write order, in
        /// batches no larger than one write record. Results commit as they
        /// finish, so the order across batches follows when each finished.
        fn assert_committed_in_order(writes: &SixtyWrites) {
            let targets = spaces(4);
            let expected = queues_over(&targets, SIXTY_PER_SPACE);
            for (target, inputs) in expected {
                let batches: Vec<Vec<MemoryId>> = writes
                    .commits
                    .iter()
                    .filter(|(space, _)| *space == target)
                    .map(|(_, ids)| ids.clone())
                    .collect();
                assert_each_batch_in_write_order(&batches);
                let mut committed = batches.concat();
                committed.sort_unstable();
                let written: Vec<MemoryId> =
                    inputs.iter().map(SpaceDerivationInput::memory_id).collect();
                assert_eq!(committed, written);
            }
            assert!(writes
                .commits
                .iter()
                .all(|(_, ids)| ids.len() <= MAX_DERIVATIONS_PER_RECORD));
        }

        /// A namespace whose provider window has grown past the shard's WAL
        /// request lane composes up to its window share: its spaces all live
        /// on one shard, and compositions hold no write lane.
        #[test]
        fn a_namespace_window_wider_than_the_request_lane_fills_the_window() {
            const WINDOW: usize = 40;
            let bounds = four_shard_bounds(brain_core::bounds::Overrides::default());
            assert!(bounds.requests_per_shard < WINDOW && WINDOW < bounds.inflight_memories);
            let writes = sixty_writes(WINDOW, &bounds);
            eprintln!(
                "window: requests_per_shard={} window={WINDOW} peak={}",
                bounds.requests_per_shard, writes.peak_compositions
            );
            assert!(writes.peak_compositions > bounds.requests_per_shard);
            assert_eq!(writes.peak_compositions, WINDOW);
            assert!(writes.resident_peak <= writes.loaded_peak);
            assert_committed_in_order(&writes);
        }

        /// A narrow window holds the namespace to it, however many memories
        /// wait and however much the shard could hold.
        #[test]
        fn a_namespace_never_composes_past_its_window_share() {
            const WINDOW: usize = 8;
            let bounds = four_shard_bounds(brain_core::bounds::Overrides::default());
            let writes = sixty_writes(WINDOW, &bounds);
            assert_eq!(writes.peak_compositions, WINDOW);
            assert!(writes.resident_peak <= writes.loaded_peak);
            assert_committed_in_order(&writes);
        }

        /// A window wider than the shard's resident bytes is held to them:
        /// the shard never composes more memories than its bytes pay for, and
        /// the rows it holds loaded never pass the bytes.
        #[test]
        fn the_resident_bytes_cap_compositions_under_a_wide_window() {
            const WINDOW: usize = 40;
            const RESIDENT: usize = 24;
            let bounds = four_shard_bounds(brain_core::bounds::Overrides {
                inflight_memories_ceiling: Some(RESIDENT),
                ..Default::default()
            });
            let limits = SpacePermitLimits::from_bounds(&bounds);
            let charge = limits.charge(input_text_bytes(1));
            let affordable = (limits.resident_bytes() / charge) as usize;
            assert!(affordable < RESIDENT);
            let writes = sixty_writes(WINDOW, &bounds);
            assert!(
                writes.peak_compositions <= affordable,
                "{} compositions over {affordable} affordable",
                writes.peak_compositions
            );
            assert!(writes.peak_compositions > RESIDENT / 2);
            assert!(writes.loaded_peak_bytes <= limits.resident_bytes());
            assert!(writes.resident_peak <= writes.loaded_peak);
            assert_committed_in_order(&writes);
        }

        /// Bytes of the text [`input`] writes for `slot`.
        fn input_text_bytes(slot: u64) -> usize {
            format!("Alice Johnson met Bob Smith ({slot})").len()
        }

        /// One space keeps more than sixty-four provider calls in flight when
        /// its bytes and its tenant's window allow, with results waiting for
        /// ordered commit holding bytes only; the rows it holds never pass
        /// its resident bytes.
        #[test]
        fn one_space_keeps_more_than_sixty_four_calls_in_flight_when_bytes_allow() {
            const LATENCY: Duration = Duration::from_millis(400);
            const PENDING: u64 = 300;
            const WINDOW: usize = 128;
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(WINDOW, memories(200));
            let composer = DelayedComposer::install(&mut env, LATENCY);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=PENDING).map(input).collect())],
            );
            let report = phase(&env, &port);
            eprintln!(
                "one space: peak_calls={} calls_peak={} resident_peak={} loaded_peak={} \
                 loaded_peak_bytes={}",
                composer.peak.get(),
                report.calls_peak,
                report.in_flight,
                report.loaded_peak,
                report.loaded_peak_bytes,
            );
            assert_eq!(report.settled, PENDING as usize);
            assert_eq!(composer.peak.get(), WINDOW, "calls fill the window");
            assert_eq!(report.calls_peak, WINDOW);
            assert!(
                report.in_flight > WINDOW,
                "results awaiting commit hold no call"
            );
            let charge = env.worker.space_permit_limits.charge(input_text_bytes(1));
            assert!(report.in_flight as u64 * charge <= memories(200));
            assert!(report.loaded_peak_bytes <= memories(200));
            assert!(port.queued(target()).is_empty());
        }

        /// The byte cap blocks loading while it is spent and every commit
        /// frees room for the next rows: a long queue drains through a bound
        /// of a few memories without the holding ever passing it.
        #[test]
        fn the_byte_cap_holds_loading_and_commits_release_it() {
            const PENDING: u64 = 40;
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(64, memories(4));
            DelayedComposer::install(&mut env, Duration::from_millis(20));
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=PENDING).map(input).collect())],
            );
            let report = phase(&env, &port);
            assert_eq!(report.settled, PENDING as usize);
            assert_eq!(report.loaded_peak, 4);
            assert!(report.loaded_peak_bytes <= memories(4));
            assert!(report.calls_peak <= 4);
            assert!(port.queued(target()).is_empty());
        }

        fn percentile(sorted: &[Duration], pct: usize) -> Duration {
            sorted[(sorted.len() * pct / 100).min(sorted.len() - 1)]
        }

        /// Memories queued across many spaces of one namespace keep the
        /// provider at its permit limit: the run keeps loading spaces as rows
        /// settle, so the calls run wave after wave.
        #[test]
        fn memories_queued_across_many_spaces_keep_the_provider_at_its_permit_limit() {
            const LATENCY: Duration = Duration::from_millis(300);
            const SPACES: u8 = 16;
            const PER_SPACE: u64 = 5;
            const PERMITS: usize = 16;
            let pending = u64::from(SPACES) * PER_SPACE;
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(PERMITS, memories(pending));
            let composer = DelayedComposer::install(&mut env, LATENCY);
            let targets = spaces(SPACES);
            let port = FakePort::new(env.running.clone(), queues_over(&targets, PER_SPACE));
            let (phases, wall) = glommio::LocalExecutor::default().run(async {
                let started = Instant::now();
                let mut phases = 0;
                while targets
                    .iter()
                    .any(|target| !port.queued(*target).is_empty())
                {
                    assert!(phases < 64, "the queues never drained");
                    run_phase(&env, &port, now_unix_nanos).await;
                    phases += 1;
                }
                (phases, started.elapsed())
            });
            let started = composer.started;
            let mut settle: Vec<_> = port
                .committed_at
                .borrow()
                .iter()
                .map(|at| at.duration_since(started))
                .collect();
            settle.sort_unstable();
            let waves = pending.div_ceil(PERMITS as u64) as u32;
            eprintln!(
                "spread: spaces={SPACES} per_space={PER_SPACE} permits={PERMITS} phases={phases} \
                 peak={} wall_ms={} ideal_ms={} settle_p50_ms={} settle_p95_ms={}",
                composer.peak.get(),
                wall.as_millis(),
                (LATENCY * waves).as_millis(),
                percentile(&settle, 50).as_millis(),
                percentile(&settle, 95).as_millis(),
            );
            assert_eq!(settle.len(), pending as usize, "every memory settles once");
            assert_eq!(composer.peak.get(), PERMITS, "calls reach the permit limit");
            assert!(
                wall < LATENCY * waves + Duration::from_millis(500),
                "{pending} memories settle in {waves} provider latencies: {wall:?}"
            );
        }

        /// The scheduler loads a further space only while the memories it
        /// holds are under the shard's resident bound, and one run still
        /// drains every space. A space longer than the bound is loaded and
        /// refilled within the bound.
        #[test]
        fn a_space_is_loaded_only_while_the_held_memories_are_under_the_resident_bound() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(64, memories(10));
            let targets = spaces(4);
            let port = FakePort::new(env.running.clone(), queues_over(&targets, 5));
            let report = phase(&env, &port);
            assert_eq!((report.unvisited, report.settled), (0, 20));
            assert!(report.spaces >= 4);
            assert!(report.loaded_peak <= 10, "held {} rows", report.loaded_peak);
            for target in &targets {
                assert!(port.queued(*target).is_empty());
            }

            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(64, memories(3));
            let port = FakePort::new(env.running.clone(), queues_over(&spaces(1), 5));
            let report = phase(&env, &port);
            assert_eq!((report.settled, report.loaded_peak), (5, 3));
        }

        /// How long one step of a test waits for the run to reach a state.
        /// Before a memory composes, and before a failure settles, the run
        /// waits on blocking-pool jobs: a few redb transactions of at most
        /// one fsync each. This bound leaves orders of magnitude of headroom
        /// over that on a loaded host, so only a run that never gets there
        /// fails it.
        const STEP_DEADLINE: Duration = Duration::from_secs(5);

        /// The pause between two polls of a waiting step: one timer tick, in
        /// which the blocking pool's threads finish their jobs.
        const STEP_POLL_INTERVAL: Duration = Duration::from_millis(1);

        /// How long a test keeps polling to show that a bound holds once the
        /// run reached its expected state: many times the blocking read an
        /// admission makes before its composition starts, so an admission
        /// past the bound would have started within it.
        const SETTLE: Duration = Duration::from_millis(100);

        /// Polls the run until `ready` holds; the run must not end first.
        async fn poll_until(
            mut run: std::pin::Pin<&mut impl std::future::Future<Output = SpacePhaseReport>>,
            ready: impl Fn() -> bool,
        ) {
            let deadline = Instant::now() + STEP_DEADLINE;
            while !ready() {
                assert!(
                    futures_lite::future::poll_once(run.as_mut())
                        .await
                        .is_none(),
                    "the run ended before it reached the expected state"
                );
                if ready() {
                    return;
                }
                assert!(
                    Instant::now() < deadline,
                    "the run never reached the expected state within {STEP_DEADLINE:?}"
                );
                glommio::timer::sleep(STEP_POLL_INTERVAL).await;
            }
        }

        /// Keeps polling the run for [`SETTLE`]; the run must not end meanwhile.
        async fn settle(
            mut run: std::pin::Pin<&mut impl std::future::Future<Output = SpacePhaseReport>>,
        ) {
            let until = Instant::now() + SETTLE;
            while Instant::now() < until {
                assert!(
                    futures_lite::future::poll_once(run.as_mut())
                        .await
                        .is_none(),
                    "the run ended while it settled"
                );
                glommio::timer::sleep(STEP_POLL_INTERVAL).await;
            }
        }

        /// The slots `started` holds, in slot order.
        fn sorted(started: &RefCell<Vec<u64>>) -> Vec<u64> {
            let mut slots = started.borrow().clone();
            slots.sort_unstable();
            slots
        }

        /// Asserts every batch lists its members in write order. Each fixture
        /// row of one namespace is written at its slot, and its memory id
        /// grows with the slot.
        ///
        /// Write order within a batch is the guarantee: `commit_ordered`
        /// sorts each batch by origin. Order across batches is not: a lane
        /// commits results as they finish, and only a result whose
        /// preparation depends on an earlier unseen write of its space, or on
        /// keys a held result reads or writes, waits for exactly that
        /// (`extractor/commit_scheduler.rs`; spec
        /// `15_background_workers/06_typed_graph_workers.md`, space drain).
        /// So tests compare members across batches as a set.
        fn assert_each_batch_in_write_order(batches: &[Vec<MemoryId>]) {
            for batch in batches {
                assert!(
                    batch.windows(2).all(|pair| pair[0] < pair[1]),
                    "a batch out of write order: {batches:?}"
                );
            }
        }

        /// Runs one phase at `now` in which `composing` memories compose:
        /// once they all compose, and the bound is shown to hold, their gates
        /// open together, so their results are ready in one step.
        async fn run_releasing_together(
            env: &Env,
            port: &FakePort,
            now: u64,
            composer: &GatedComposer,
            release: &BTreeMap<u64, flume::Sender<ComposeResult>>,
            composing: usize,
        ) -> SpacePhaseReport {
            let mut cycle = std::pin::pin!(run_phase(env, port, || now));
            if composing > 0 {
                poll_until(cycle.as_mut(), || composer.active.get() == composing).await;
                settle(cycle.as_mut()).await;
                assert_eq!(composer.active.get(), composing);
                let started = composer.started.borrow().clone();
                let finished = composer.finished.borrow().clone();
                for (slot, gate) in release {
                    let count = |slots: &[u64]| slots.iter().filter(|s| *s == slot).count();
                    if count(&started) > count(&finished) {
                        gate.try_send(Ok(())).unwrap();
                    }
                }
            }
            cycle.await
        }

        fn batch_ids(port: &FakePort) -> Vec<Vec<MemoryId>> {
            port.batches()
                .iter()
                .map(|batch| batch.iter().map(|member| member.memory_id).collect())
                .collect()
        }

        /// A slow memory never holds the rest back: while it composes, each
        /// permit that frees goes to the next row or the next space, and those
        /// commit; its own space commits behind it, in order, once it ends.
        #[test]
        fn a_slow_memory_never_blocks_other_memories_from_starting_or_committing() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(3));
            let (composer, release) = GatedComposer::install(&mut env, 1..=6);
            let targets = spaces(5);
            let mut queues = vec![(targets[0], vec![input(1), input(2)])];
            queues.extend(
                (3..=6)
                    .zip(&targets[1..])
                    .map(|(slot, t)| (*t, vec![input(slot)])),
            );
            let port = FakePort::new(env.running.clone(), queues);
            glommio::LocalExecutor::default().run(async {
                let mut run = std::pin::pin!(run_phase(&env, &port, || 0));
                let mut released = HashSet::new();
                while released.len() < 5 {
                    let next = || {
                        let started = composer.started.borrow();
                        started
                            .iter()
                            .copied()
                            .find(|slot| *slot != 1 && !released.contains(slot))
                    };
                    poll_until(run.as_mut(), || next().is_some()).await;
                    assert!(composer.active.get() <= 2, "permits never exceeded");
                    let slot = next().unwrap();
                    release[&slot].try_send(Ok(())).unwrap();
                    released.insert(slot);
                }
                let others: Vec<_> = (3..=6).map(|slot| input(slot).memory_id()).collect();
                poll_until(run.as_mut(), || {
                    let committed: Vec<_> = port.commits().iter().map(|c| c.0).collect();
                    others.iter().all(|id| committed.contains(id))
                })
                .await;
                assert!(
                    port.queued(targets[0]).len() == 2,
                    "the slow space waits in order"
                );
                assert!(!composer.finished.borrow().contains(&1));
                release[&1].try_send(Ok(())).unwrap();
                let report = run.await;
                assert_eq!((report.settled, report.spaces), (6, 5));
                assert!(report.loaded_peak <= 3, "held {} rows", report.loaded_peak);
            });
            let committed: Vec<_> = port.commits().iter().map(|c| c.0).collect();
            let first = committed.iter().position(|id| *id == input(1).memory_id());
            let second = committed.iter().position(|id| *id == input(2).memory_id());
            assert!(first < second, "{committed:?}");
        }

        /// A space written while the run is busy elsewhere is listed by the
        /// write's hint and starts at once; it commits while an earlier memory
        /// of another space still composes.
        #[test]
        fn a_space_written_during_a_run_starts_without_waiting_for_the_run_to_end() {
            let mut env = setup(None);
            let (hint, hints) = flume::bounded(1);
            env.worker.space_input = Some(hints);
            let (composer, release) = GatedComposer::install(&mut env, 1..=2);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1)]), (other(), Vec::new())],
            );
            glommio::LocalExecutor::default().run(async {
                let mut run = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(run.as_mut(), || composer.started.borrow().contains(&1)).await;
                port.queues.borrow_mut()[1].1.push(input(2));
                hint.try_send(()).unwrap();
                poll_until(run.as_mut(), || composer.started.borrow().contains(&2)).await;
                release[&2].try_send(Ok(())).unwrap();
                poll_until(run.as_mut(), || port.queued(other()).is_empty()).await;
                assert_eq!(port.commits(), vec![(input(2).memory_id(), None, 2)]);
                release[&1].try_send(Ok(())).unwrap();
                let report = run.await;
                assert_eq!(report.settled, 2);
                assert!(report.hinted);
            });
        }

        /// Spaces are loaded round-robin between tenants: a small tenant
        /// listed behind a busy tenant's many spaces is loaded next, and its
        /// memories commit before most of the busy tenant's.
        #[test]
        fn a_small_tenant_listed_behind_a_busy_tenant_settles_before_the_busy_tenant_drains() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(4));
            DelayedComposer::install(&mut env, Duration::from_millis(5));
            let busy = spaces(6);
            let small = SpaceDerivationTarget::new(NamespaceId::from(8), other().space());
            let small_rows: Vec<_> = (101..=102)
                .map(|slot| {
                    input_for_namespace(
                        8,
                        slot,
                        format!("Alice Johnson met Bob Smith ({slot})").into(),
                        1,
                        LabelGroupKind::ActionState,
                        slot,
                    )
                })
                .collect();
            let mut queues = queues_over(&busy, 4);
            queues.push((small, small_rows));
            let port = FakePort::new(env.running.clone(), queues);
            assert_eq!(phase(&env, &port).settled, 26);
            let batches: Vec<_> = port
                .calls()
                .into_iter()
                .filter_map(|call| match call {
                    Call::CommitBatch(target, _) => Some(target),
                    _ => None,
                })
                .collect();
            let last_small = batches.iter().rposition(|t| *t == small).unwrap();
            let busy_before = batches[..last_small]
                .iter()
                .filter(|t| **t != small)
                .count();
            assert!(busy_before * 2 < 24, "{batches:?}");
        }

        /// Shutdown mid-run stops loading and cancels what composes; no
        /// memory is lost: every unsettled memory stays queued, and one run
        /// after a restart commits each exactly once.
        #[test]
        fn shutdown_mid_run_loses_no_memory_and_a_restart_commits_each_once() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(2));
            let (composer, release) = GatedComposer::install(&mut env, 1..=8);
            let targets = spaces(4);
            let port = FakePort::new(env.running.clone(), queues_over(&targets, 2));
            glommio::LocalExecutor::default().run(async {
                release[&1].try_send(Ok(())).unwrap();
                let mut run = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(run.as_mut(), || !port.commits().is_empty()).await;
                poll_until(run.as_mut(), || composer.started.borrow().contains(&3)).await;
                assert_eq!(port.batches(), [vec![complete_member(1)]]);
                env.ctx.shutdown.store(true, Ordering::Relaxed);
                let report = run.await;
                assert_eq!(report.settled, 1);
                assert!(report.unvisited >= 1, "spaces left for the restart");
                assert_eq!(composer.active.get(), 0, "every call cancelled");
                let queued: usize = targets.iter().map(|t| port.queued(*t).len()).sum();
                assert_eq!(queued, 7);

                let restarted = setup(None);
                assert_eq!(run_phase(&restarted, &port, || 0).await.settled, 7);
            });
            let mut committed: Vec<_> = port.commits().iter().map(|c| c.0).collect();
            committed.sort_unstable();
            assert_eq!(
                committed,
                (1..=8)
                    .map(|slot| input(slot).memory_id())
                    .collect::<Vec<_>>()
            );
        }

        /// A composer whose call latency depends on the memory, recording the
        /// time-weighted mean of overlapping calls.
        struct VaryingComposer {
            active: Cell<usize>,
            peak: Cell<usize>,
            busy_ns: Cell<u128>,
            last: Cell<Option<Instant>>,
            span: Cell<(Option<Instant>, Option<Instant>)>,
        }

        impl VaryingComposer {
            fn step(&self, delta: isize) {
                let now = Instant::now();
                if let Some(last) = self.last.get() {
                    let elapsed = now.duration_since(last).as_nanos();
                    self.busy_ns
                        .set(self.busy_ns.get() + elapsed * self.active.get() as u128);
                }
                self.last.set(Some(now));
                let (first, _) = self.span.get();
                self.span.set((first.or(Some(now)), Some(now)));
                self.active
                    .set((self.active.get() as isize + delta) as usize);
                self.peak.set(self.peak.get().max(self.active.get()));
            }

            fn mean(&self) -> f64 {
                let (Some(first), Some(last)) = self.span.get() else {
                    return 0.0;
                };
                self.busy_ns.get() as f64 / last.duration_since(first).as_nanos().max(1) as f64
            }
        }

        impl ComposePort for VaryingComposer {
            fn compose<'a>(
                &'a self,
                input: ComposeInput<'a>,
            ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>>
            {
                Box::pin(async move {
                    if input.followup().is_some() {
                        return input.complete(0, Vec::new());
                    }
                    let (_, slot) = input.memory_text().rsplit_once('(').unwrap();
                    let slot = slot.trim_end_matches(')').parse::<u64>().unwrap();
                    let latency = if slot % 9 == 1 {
                        300
                    } else {
                        10 + slot * 37 % 50
                    };
                    self.step(1);
                    glommio::timer::sleep(Duration::from_millis(latency)).await;
                    self.step(-1);
                    input.complete(1, vec![fixture_rejected_row()])
                })
            }
        }

        /// Under provider latencies that vary thirty-fold, calls stay near the
        /// permit limit across spaces and never above it, the held memories
        /// stay within the resident bound and one queue page, and every space
        /// commits in its own order.
        #[test]
        fn varying_provider_latency_keeps_calls_near_the_permit_limit() {
            const PERMITS: usize = 4;
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(PERMITS, memories(6));
            let composer = Rc::new(VaryingComposer {
                active: Cell::new(0),
                peak: Cell::new(0),
                busy_ns: Cell::new(0),
                last: Cell::new(None),
                span: Cell::new((None, None)),
            });
            env.worker.space_composer = Some(composer.clone());
            let targets = spaces(12);
            let port = FakePort::new(env.running.clone(), queues_over(&targets, 3));
            let report = phase(&env, &port);
            eprintln!(
                "varying: settled={} peak={} mean_in_flight={:.2} loaded_peak={}",
                report.settled,
                composer.peak.get(),
                composer.mean(),
                report.loaded_peak
            );
            assert_eq!(report.settled, 36);
            assert_eq!(composer.peak.get(), PERMITS);
            assert!(
                composer.mean() >= 0.6 * PERMITS as f64,
                "{:.2}",
                composer.mean()
            );
            assert!(
                report.loaded_peak < 6 + 3,
                "held {} rows",
                report.loaded_peak
            );
            for (target, slots) in targets.iter().zip(queues_over(&targets, 3)) {
                let committed: Vec<_> = port
                    .batches()
                    .into_iter()
                    .zip(port.calls().into_iter().filter_map(|call| match call {
                        Call::CommitBatch(t, _) => Some(t),
                        _ => None,
                    }))
                    .filter(|(_, t)| t == target)
                    .flat_map(|(members, _)| members)
                    .map(|member| member.memory_id)
                    .collect();
                let expected: Vec<_> = slots
                    .1
                    .iter()
                    .map(SpaceDerivationInput::memory_id)
                    .collect();
                assert_eq!(committed, expected);
            }
        }

        /// A byte budget that holds one memory admits one at a time, and a
        /// budget smaller than one memory still admits it alone, so neither
        /// stalls the space.
        #[test]
        fn space_drain_byte_budget_applies_backpressure_without_deadlock() {
            for budget in [memories(1), 1024] {
                let mut env = setup(None);
                env.worker.space_permit_limits = SpacePermitLimits::fixture(64, budget);
                let composer = DelayedComposer::install(&mut env, Duration::from_millis(20));
                let port = FakePort::new(
                    env.running.clone(),
                    vec![(target(), (1..=6).map(input).collect())],
                );
                let report = glommio::LocalExecutor::default().run(run_phase(&env, &port, || 0));
                assert_eq!((report.settled, report.in_flight), (6, 1));
                assert_eq!(composer.peak.get(), 1);
                let committed: Vec<_> = port.commits().iter().map(|entry| entry.0).collect();
                assert_eq!(
                    committed,
                    (1..=6)
                        .map(|slot| input(slot).memory_id())
                        .collect::<Vec<_>>()
                );
            }
        }

        /// A composition that hangs holds only its own space: a space whose
        /// writes arrive while it hangs, past the cycle's soft runtime, is
        /// loaded, composed and committed before the hung memory finishes.
        #[test]
        fn a_hung_composition_never_stops_other_spaces_from_settling() {
            let mut env = setup(None);
            env.worker.config.max_runtime = Duration::from_millis(20);
            let (hint, hints) = flume::bounded(1);
            env.worker.space_input = Some(hints);
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            release[&2].try_send(Ok(())).unwrap();
            release[&3].try_send(Ok(())).unwrap();
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1)]), (other(), Vec::new())],
            );
            env.worker = env.worker.with_space_derivation(port.clone());
            glommio::LocalExecutor::default().run(async {
                let writes = async {
                    glommio::timer::sleep(Duration::from_millis(100)).await;
                    {
                        let mut queues = port.queues.borrow_mut();
                        queues[1].1.push(input(2));
                        queues[1].1.push(input(3));
                    }
                    let _ = hint.try_send(());
                    let waited = Instant::now();
                    while !port.queued(other()).is_empty() {
                        assert!(
                            waited.elapsed() < Duration::from_secs(5),
                            "the other space waited on the hung composition"
                        );
                        glommio::timer::sleep(Duration::from_millis(5)).await;
                    }
                    assert_eq!(composer.active.get(), 1);
                    assert_eq!(port.queued(target()), [input(1).memory_id()]);
                    release[&1].try_send(Ok(())).unwrap();
                };
                let ((), drained) =
                    futures_util::future::join(writes, env.worker.run_cycle(&env.ctx)).await;
                assert_eq!(drained.unwrap(), 3);
            });
            let committed: Vec<_> = port.commits().into_iter().map(|(id, _, _)| id).collect();
            assert_eq!(
                committed,
                [input(2), input(3), input(1)].map(|input| input.memory_id())
            );
        }

        /// At the run's horizon every preparation admitted within the last
        /// composition bound, or still waiting for a permit, is cancelled:
        /// its memory stays queued with nothing charged, and the next run
        /// commits each memory exactly once.
        #[test]
        fn the_run_horizon_cancels_fresh_preparations_and_the_next_run_commits_them_once() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(1, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=2);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2)])],
            );
            glommio::LocalExecutor::default().run(async {
                let started = Instant::now();
                let horizon = CycleDeadline::new(started, Duration::from_millis(50));
                let first = futures_lite::future::or(
                    run_space_phase(&env.worker, &env.ctx, &*port, horizon, || 0),
                    async {
                        glommio::timer::sleep(Duration::from_secs(5)).await;
                        panic!("the run outlived its horizon");
                    },
                )
                .await;
                assert_eq!((first.settled, first.abandoned), (0, 0));
                assert!(port.commits().is_empty());
                assert_eq!(
                    port.queued(target()),
                    [input(1).memory_id(), input(2).memory_id()]
                );
                assert_eq!(*composer.started.borrow(), [1]);
                assert_eq!(composer.active.get(), 0);
                assert_eq!(env.worker.members.lock().tracked(), 0);

                release[&1].try_send(Ok(())).unwrap();
                release[&2].try_send(Ok(())).unwrap();
                let next = run_phase(&env, &port, || 0).await;
                assert_eq!((next.settled, next.abandoned), (2, 0));
            });
            assert_eq!(
                port.batches().concat(),
                vec![complete_member(1), complete_member(2)]
            );
            assert_eq!(*composer.started.borrow(), [1, 1, 2]);
        }

        /// Spaces with queued work take turns: under a resident bound below
        /// the number of waiting spaces, every space commits once before
        /// any space commits twice.
        #[test]
        fn every_space_with_queued_work_is_served_before_any_space_is_served_twice() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(3));
            DelayedComposer::install(&mut env, Duration::from_millis(2));
            let targets = spaces(6);
            let port = FakePort::new(env.running.clone(), queues_over(&targets, 4));
            let report = phase(&env, &port);
            assert_eq!((report.settled, report.unvisited), (24, 0));
            assert!(report.loaded_peak <= 3, "held {} rows", report.loaded_peak);
            let committed: Vec<_> = port
                .calls()
                .into_iter()
                .filter_map(|call| match call {
                    Call::CommitBatch(target, members) => Some((target, members.len())),
                    _ => None,
                })
                .collect();
            let first_round: HashSet<_> = committed[..6].iter().map(|(t, _)| *t).collect();
            assert_eq!(first_round.len(), 6, "{committed:?}");
            assert!(committed.iter().all(|(_, members)| *members == 1));
        }

        /// A space alone keeps its whole share of the resident bound busy and
        /// refills past it within one run, without waiting a worker interval.
        #[test]
        fn a_lone_space_refills_past_its_quantum() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(4, memories(4));
            let composer = DelayedComposer::install(&mut env, Duration::from_millis(5));
            let port = FakePort::new(env.running.clone(), queues_over(&spaces(1), 40));
            let report = phase(&env, &port);
            assert_eq!((report.settled, report.loaded_peak), (40, 4));
            assert_eq!(composer.peak.get(), 4);
            assert!(port.queued(spaces(1)[0]).is_empty());
        }

        /// A composition past its request bound fails the attempt: its memory
        /// backs off, still queued, and its permit goes to the next memory.
        #[test]
        fn a_composition_past_its_deadline_backs_off_and_frees_its_permit() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(1, memories(64));
            env.worker.space_stage_timeouts = SpaceStageTimeouts {
                compose: Duration::from_millis(30),
                ..SpaceStageTimeouts::DEFAULT
            };
            let (composer, release) = GatedComposer::install(&mut env, 1..=2);
            release[&2].try_send(Ok(())).unwrap();
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2)])],
            );
            let report = glommio::LocalExecutor::default().run(async {
                futures_lite::future::or(run_phase(&env, &port, || 0), async {
                    glommio::timer::sleep(Duration::from_secs(5)).await;
                    panic!("the hung composition held its permit");
                })
                .await
            });
            assert_eq!(*composer.started.borrow(), [1, 2]);
            assert_eq!(report.abandoned, 0);
            assert_eq!(port.queued(target()), [input(1).memory_id()]);
            assert_eq!(
                port.commits()
                    .into_iter()
                    .map(|(id, _, _)| id)
                    .collect::<Vec<_>>(),
                [input(2).memory_id()]
            );
            let members = env.worker.members.lock();
            assert!(members
                .retry_at(target(), input(1).memory_id())
                .is_some_and(|at| at > 0));
        }

        /// One composition waits at most two provider read-idle bounds, every
        /// owner step of a run at most one composition, and a run's horizon
        /// is two compositions.
        #[test]
        fn the_compose_request_bound_is_two_provider_read_idle_bounds() {
            let timeouts = SpaceStageTimeouts::DEFAULT;
            assert_eq!(timeouts.compose, Duration::from_secs(300));
            assert_eq!(timeouts.compose, brain_llm::PROVIDER_READ_IDLE * 2);
            assert_eq!(timeouts.step(), timeouts.compose);
            assert_eq!(timeouts.run_horizon(), Duration::from_secs(600));
        }

        /// Hinted spaces that load nothing never hold the page: a space
        /// with queued work listed behind them drains within two phases,
        /// with no new write to wake it.
        #[test]
        fn a_queued_space_behind_hinted_spaces_that_load_nothing_drains_without_a_new_write() {
            let env = setup(None);
            let third = SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([0x7C; 16]));
            let port = FakePort::new(
                env.running.clone(),
                vec![
                    (target(), Vec::new()),
                    (other(), Vec::new()),
                    (third, vec![input(1)]),
                ],
            );
            glommio::LocalExecutor::default().run(async {
                let first = run_phase(&env, &port, || 0).await;
                let second = run_phase(&env, &port, || 0).await;
                assert!(
                    port.queued(third).is_empty(),
                    "queued space never visited: {:?}",
                    (first.settled, second.settled)
                );
            });
        }

        /// An order-sensitive member whose composition finished behind a
        /// deferred member waits for it and is not composed again: its next
        /// attempt resumes from the result.
        #[test]
        fn a_member_finished_behind_a_deferred_member_settles_without_composing_again() {
            let mut env = setup(None);
            let (composer, release) = GatedComposer::install(&mut env, 1..=2);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2)])],
            );
            port.order_sensitive
                .borrow_mut()
                .insert(input(2).memory_id());
            glommio::LocalExecutor::default().run(async {
                release[&2].try_send(Ok(())).unwrap();
                release[&1].try_send(Err(ComposeFailure::Deferred)).unwrap();
                let first = run_phase(&env, &port, || 0).await;
                assert_eq!(first.settled, 0);
                assert!(port.commits().is_empty());
                release[&1].try_send(Ok(())).unwrap();
                let second = run_phase(&env, &port, || 0).await;
                assert_eq!(second.settled, 2);
            });
            // Members admitted together start in either order; member 2 is
            // composed once and member 1 again after its deferral.
            let mut started = composer.started.borrow().clone();
            started.sort_unstable();
            assert_eq!(started, [1, 1, 2]);
            assert_eq!(env.detector.runs.get(), 3);
            assert_eq!(
                port.commits(),
                vec![
                    (input(1).memory_id(), None, 2),
                    (input(2).memory_id(), None, 2),
                ]
            );
        }

        /// A finished composition serves only the inputs it read: a member
        /// whose source changed before its next attempt is composed again.
        #[test]
        fn a_member_whose_source_changed_after_its_composition_finished_is_composed_again() {
            let mut env = setup(None);
            let (composer, release) = GatedComposer::install(&mut env, 1..=2);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2)])],
            );
            port.order_sensitive
                .borrow_mut()
                .insert(input(2).memory_id());
            glommio::LocalExecutor::default().run(async {
                release[&2].try_send(Ok(())).unwrap();
                release[&1].try_send(Err(ComposeFailure::Deferred)).unwrap();
                assert_eq!(run_phase(&env, &port, || 0).await.settled, 0);
                port.queues.borrow_mut()[0].1[1] = input_for_attempt(
                    2,
                    "Alice Johnson met Bob Smith (2)".into(),
                    1,
                    LabelGroupKind::ActionState,
                    9,
                );
                release[&1].try_send(Ok(())).unwrap();
                release[&2].try_send(Ok(())).unwrap();
                assert_eq!(run_phase(&env, &port, || 0).await.settled, 2);
            });
            let mut started = composer.started.borrow().clone();
            started.sort_unstable();
            assert_eq!(started, [1, 1, 2, 2]);
        }

        /// A queue far longer than a page drains page after page, each run
        /// loading one page of the space and settling every row it loaded.
        #[test]
        fn a_ten_thousand_row_queue_drains_page_after_page_within_its_permits() {
            use super::super::EXTRACTION_QUEUE_MAX_SCAN;

            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(3, memories(2));
            let count = 10_000;
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=count).map(input).collect())],
            );
            let mut settled = 0;
            glommio::LocalExecutor::default().run(async {
                while !port.queued(target()).is_empty() {
                    let report = run_phase(&env, &port, || 0).await;
                    assert_eq!(report.scheduled, report.settled);
                    assert!(report.loaded_peak <= EXTRACTION_QUEUE_MAX_SCAN);
                    assert_eq!(report.in_flight, 2);
                    settled += report.settled;
                }
            });
            assert_eq!(settled, count as usize);
            assert_eq!(env.worker.members.lock().tracked(), 0);
            assert!(port.queued(target()).is_empty());
        }

        #[test]
        fn space_drain_a_busy_namespace_does_not_use_another_namespaces_llm_permits() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(1, memories(4));
            let (composer, release) = GatedComposer::install(&mut env, 1..=5);
            let small = SpaceDerivationTarget::new(NamespaceId::from(8), other().space());
            let small_input = input_for_namespace(
                8,
                5,
                "Alice Johnson met Bob Smith (5)".into(),
                1,
                LabelGroupKind::ActionState,
                5,
            );
            // Retry discovery contributes the third space to the phase.
            seed_retry(&env, small, small_input.active().unwrap());
            let port = FakePort::new(
                env.running.clone(),
                vec![
                    (target(), vec![input(1), input(2)]),
                    (other(), vec![input(3), input(4)]),
                    (small, vec![small_input]),
                ],
            );
            glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.started.borrow().len() == 2).await;
                settle(cycle.as_mut()).await;
                let started = sorted(&composer.started);
                assert_eq!(started.len(), 2);
                assert_eq!(started[1], 5);
                release[&5].try_send(Ok(())).unwrap();
                poll_until(cycle.as_mut(), || port.queued(small).is_empty()).await;
                assert!(port.queued(small).is_empty());
                for slot in 1..=4 {
                    release[&slot].try_send(Ok(())).unwrap();
                }
                assert_eq!(cycle.await.settled, 5);
            });
        }

        /// No count of memories bounds a phase: a queue longer than the
        /// provider permits drains in one phase.
        #[test]
        fn space_drain_drains_a_queue_longer_than_its_provider_permits() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(64));
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=10).map(input).collect())],
            );
            let report = phase(&env, &port);
            assert_eq!((report.scheduled, report.settled), (10, 10));
            assert!(port.queued(target()).is_empty());
        }

        /// Fresh memories whose results are ready together go to the owner in
        /// queue order, in batches of at most one derivation record's members.
        #[test]
        fn space_drain_keeps_ordered_batches_within_the_record_limit() {
            let mut env = setup(None);
            let count = MAX_DERIVATIONS_PER_RECORD as u64 + 4;
            let (composer, release) = GatedComposer::install(&mut env, 1..=count);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), (1..=count).map(input).collect())],
            );
            let report = glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.active.get() == count as usize).await;
                for gate in release.values() {
                    gate.try_send(Ok(())).unwrap();
                }
                cycle.await
            });
            assert_eq!(report.settled, count as usize);
            assert!(report.batches >= 2);
            assert!(port
                .batches()
                .iter()
                .all(|batch| batch.len() <= MAX_DERIVATIONS_PER_RECORD));
            let ids: Vec<MemoryId> = port.commits().iter().map(|(id, _, _)| *id).collect();
            let expected: Vec<MemoryId> =
                (1..=count).map(|slot| MemoryId::pack(7, slot, 1)).collect();
            assert_eq!(ids, expected);
            assert!(port.queued(target()).is_empty());
        }

        /// A full write queue ends admission while the other space can settle its round.
        #[test]
        fn space_drain_queue_full_stops_admission_and_settles_the_other_space() {
            let queues = || {
                vec![
                    (target(), (1..=5).map(input).collect()),
                    (other(), (6..=8).map(input).collect()),
                ]
            };

            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(64, memories(4));
            let (composer, release) = GatedComposer::install(&mut env, 1..=8);
            let port = FakePort::new(env.running.clone(), queues());
            port.target_commit_answers
                .borrow_mut()
                .insert(target(), queue_full(250));
            // The four admitted memories finish together, so the first space's
            // two results meet the full queue in one batch.
            let report = glommio::LocalExecutor::default().run(async {
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.active.get() == 4).await;
                settle(cycle.as_mut()).await;
                assert_eq!(composer.active.get(), 4);
                for gate in release.values() {
                    gate.try_send(Ok(())).unwrap();
                }
                cycle.await
            });
            assert!(report.queue_full);
            assert_eq!(report.max_retry_after_ms, 250);
            assert_eq!(report.settled, 2);
            assert_eq!(composer.started.borrow().len(), 4);
            assert_eq!(
                port.queued(target()),
                (1..=5)
                    .map(|slot| input(slot).memory_id())
                    .collect::<Vec<_>>()
            );
            assert_eq!(port.queued(other()), [input(8).memory_id()]);

            let env = setup(None);
            let port = FakePort::new(env.running.clone(), queues());
            *port.pending_answer.borrow_mut() = Some(queue_full(250));
            let report = phase(&env, &port);
            assert!(report.queue_full);
            assert_eq!(port.calls(), vec![Call::Pending]);

            let env = setup(None);
            let port = FakePort::new(env.running.clone(), queues());
            port.load_answers.borrow_mut().push_back(queue_full(250));
            let report = phase(&env, &port);
            assert!(report.queue_full);
            assert_eq!(report.max_retry_after_ms, 250);
            assert_eq!(port.calls(), vec![Call::Pending, Call::Load(target())]);
        }

        #[test]
        fn space_drain_backs_off_a_full_space_for_its_retry_hint_then_retries() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(64, memories(2));
            let port = FakePort::new(
                env.running.clone(),
                vec![
                    (target(), vec![input(1), input(2)]),
                    (other(), vec![input(3), input(4)]),
                ],
            );
            port.commit_answers.borrow_mut().push_back(queue_full(400));
            glommio::LocalExecutor::default().run(async {
                let first = run_phase(&env, &port, || 0).await;
                assert!(first.queue_full);
                assert_eq!(first.settled, 1);
                port.take_calls();

                let next = run_phase(&env, &port, || 400_000_000 - 1).await;
                assert_eq!(next.settled, 1);
                assert_eq!(
                    port.take_calls(),
                    [
                        Call::Pending,
                        Call::Load(other()),
                        Call::CommitBatch(other(), vec![complete_member(4)]),
                    ]
                );

                let resumed = run_phase(&env, &port, || 400_000_000).await;
                assert_eq!(resumed.settled, 2);
                assert_eq!(
                    port.batches().concat(),
                    [complete_member(1), complete_member(2)]
                );
                assert!(port.queued(target()).is_empty());
            });
        }

        /// A refused pending-space listing holds back the whole phase until
        /// its retry hint has passed.
        #[test]
        fn space_drain_full_listing_holds_back_the_phase_for_its_retry_hint() {
            let retry_after_ms = 400;
            let env = setup(None);
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![input(1)])]);
            *port.pending_answer.borrow_mut() = Some(queue_full(retry_after_ms));
            let before_full = Instant::now();
            let report = phase(&env, &port);
            let after_full = Instant::now();
            assert!(report.queue_full);
            assert_eq!(port.take_calls(), vec![Call::Pending]);

            let report = phase(&env, &port);
            assert!(before_full.elapsed() < Duration::from_millis(u64::from(retry_after_ms)));
            assert_eq!(report.settled, 0);
            assert!(
                port.take_calls().is_empty(),
                "no call inside the retry hint"
            );

            std::thread::sleep(
                Duration::from_millis(u64::from(retry_after_ms))
                    .saturating_sub(after_full.elapsed())
                    + Duration::from_millis(20),
            );
            let report = phase(&env, &port);
            assert_eq!(report.settled, 1);
            assert_eq!(port.commits().len(), 1);
        }

        const SECOND_NS: u64 = 1_000_000_000;

        #[test]
        fn space_drain_owner_fault_backoff_waits_and_resets() {
            let mut env = setup(None);
            let (composer, release) = GatedComposer::install(&mut env, 1..=2);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2)])],
            );
            let fault = || SpaceDerivationPortError::Unavailable("owner unavailable".into());

            glommio::LocalExecutor::default().run(async {
                port.load_answers.borrow_mut().push_back(fault());
                run_phase(&env, &port, || 0).await;
                assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(target())]);

                for due in [SECOND_NS, 3 * SECOND_NS, 8 * SECOND_NS] {
                    let before = if due == 8 * SECOND_NS {
                        7 * SECOND_NS - 1
                    } else {
                        due - 1
                    };
                    run_phase(&env, &port, || before).await;
                    assert_eq!(port.take_calls(), vec![Call::Pending]);

                    if due == SECOND_NS {
                        port.load_answers.borrow_mut().push_back(fault());
                    } else if due == 3 * SECOND_NS {
                        port.commit_answers
                            .borrow_mut()
                            .push_back(SpaceDerivationPortError::Refused("batch refused".into()));
                    }
                    let report = if due == SECOND_NS {
                        run_phase(&env, &port, || due).await
                    } else if due == 3 * SECOND_NS {
                        // Both memories compose; their results are ready together.
                        let mut cycle = std::pin::pin!(run_phase(&env, &port, || due));
                        poll_until(cycle.as_mut(), || composer.active.get() == 2).await;
                        assert_eq!(composer.started.borrow().len(), 2);
                        for gate in release.values() {
                            gate.try_send(Ok(())).unwrap();
                        }
                        cycle.await
                    } else {
                        // The refused batch came back untaken: both memories
                        // resume from their kept results.
                        let report = run_phase(&env, &port, || due).await;
                        assert_eq!(composer.started.borrow().len(), 2);
                        report
                    };
                    if due == SECOND_NS {
                        assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(target())]);
                    } else {
                        assert_eq!(
                            port.batches(),
                            vec![vec![complete_member(1), complete_member(2)]]
                        );
                        assert_eq!(report.settled, if due == 8 * SECOND_NS { 2 } else { 0 });
                        if due == 3 * SECOND_NS {
                            assert_eq!(
                                port.queued(target()),
                                vec![input(1).memory_id(), input(2).memory_id()]
                            );
                            assert_eq!(env.worker.members.lock().tracked(), 2);
                        }
                        port.take_calls();
                    }
                }
                assert!(port.queued(target()).is_empty());
                assert!(env.worker.members.lock().tracked() == 0);

                port.load_answers.borrow_mut().push_back(fault());
                run_phase(&env, &port, || 8 * SECOND_NS).await;
                assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(target())]);
                run_phase(&env, &port, || 9 * SECOND_NS - 1).await;
                assert_eq!(port.take_calls(), vec![Call::Pending]);
                run_phase(&env, &port, || 9 * SECOND_NS).await;
                assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(target())]);
            });
        }

        #[test]
        fn whole_commit_refused_spends_member_budget() {
            assert_whole_commit_spends_budget(|| {
                SpaceDerivationPortError::Refused("test fault".into())
            });
        }

        #[test]
        fn whole_commit_unavailable_spends_member_budget() {
            assert_whole_commit_spends_budget(|| {
                SpaceDerivationPortError::Unavailable("test fault".into())
            });
        }

        fn assert_whole_commit_spends_budget(fault: fn() -> SpaceDerivationPortError) {
            for count in [1, 3] {
                let mut env = setup(None);
                // The composed memories' results are ready together, so one
                // refused commit answers for all of them.
                let (composer, release) = GatedComposer::install(&mut env, 1..=count);
                let port = FakePort::new(
                    env.running.clone(),
                    vec![(target(), (1..=count).map(input).collect())],
                );
                port.commit_fault.set(Some(fault));
                let budget = env.worker.retry_policy.max_apply_attempts_per_memory;
                let abandonment_reason = "assertion admission failed";

                glommio::LocalExecutor::default().run(async {
                    let mut now = 0;
                    for round in 0..budget + 4 {
                        let composing = if round < budget { count as usize } else { 0 };
                        let report = run_releasing_together(
                            &env, &port, now, &composer, &release, composing,
                        )
                        .await;
                        assert_eq!(report.settled, 0);
                        let expected: Vec<_> = (1..=count)
                            .map(|slot| {
                                if round < budget {
                                    complete_member(slot)
                                } else {
                                    Member {
                                        memory_id: input(slot).memory_id(),
                                        abandoned: Some(abandonment_reason.into()),
                                        entities: 0,
                                    }
                                }
                            })
                            .collect();
                        assert_eq!(port.batches(), vec![expected]);
                        port.take_calls();
                        assert_eq!(
                            composer.started.borrow().len(),
                            count as usize * (round + 1).min(budget) as usize,
                            "active attempts compose once; abandonment retries only settle"
                        );

                        let space_due = now + (1u64 << round).min(60) * SECOND_NS;
                        {
                            let backoff = env.worker.space_backoff.lock();
                            assert!(!backoff.space_due(target(), space_due - 1));
                            assert!(backoff.space_due(target(), space_due));
                        }
                        let member_due = env
                            .worker
                            .members
                            .lock()
                            .retry_at(target(), input(1).memory_id())
                            .unwrap();
                        if space_due < member_due {
                            run_phase(&env, &port, || space_due).await;
                            assert_eq!(
                                port.take_calls(),
                                vec![Call::Pending, Call::Load(target())]
                            );
                        }
                        now = space_due.max(member_due);
                    }
                });
            }
        }

        #[test]
        fn pending_abandonment_commits_after_owner_recovers() {
            for whole_batch in [true, false] {
                let mut env = setup(None);
                env.worker.retry_policy.max_apply_attempts_per_memory = 1;
                let port = FakePort::new(env.running.clone(), vec![(target(), vec![input(1)])]);
                let id = input(1).memory_id();
                if whole_batch {
                    port.commit_fault.set(Some(|| {
                        SpaceDerivationPortError::Refused("owner refused".into())
                    }));
                } else {
                    port.member_refusals
                        .borrow_mut()
                        .insert(id, "owner refused".into());
                    port.refuse_abandonments.set(true);
                }

                glommio::LocalExecutor::default().run(async {
                    run_phase(&env, &port, || 0).await;
                    port.take_calls();
                    let due = || env.worker.members.lock().retry_at(target(), id).unwrap();
                    let first_due = due();
                    let expected = vec![(id, Some("assertion admission failed".into()), 0)];

                    let report = run_phase(&env, &port, || first_due).await;
                    assert_eq!(report.abandoned, 0);
                    assert_eq!(port.commits(), expected);
                    port.take_calls();
                    let retry_due = due();
                    assert!(retry_due > first_due);

                    port.commit_fault.set(None);
                    port.refuse_abandonments.set(false);
                    let report = run_phase(&env, &port, || retry_due).await;
                    assert_eq!(report.abandoned, 1);
                    assert_eq!(port.commits(), expected);
                    assert_eq!(env.runs.load(Ordering::SeqCst), 1);
                    assert!(env.worker.members.lock().tracked() == 0);
                    assert!(port.queued(target()).is_empty());
                });
            }
        }

        fn seed_abandonment(env: &Env, target: SpaceDerivationTarget, slot: u64, due: u64) {
            let input = input(slot);
            let input = input.active().unwrap();
            let claim = MemberLifecycle::claim(&env.worker.members, target, input)
                .expect("the member takes a tracked slot");
            let receipt =
                failed_attempt(SpaceStageFailure::Detect(DetectFailure::Unavailable)).unwrap();
            plan_abandonment(claim.claim(), input, receipt, due).unwrap();
            drop(claim);
        }

        /// Tracks the member as due now, with a durable attempt row to settle.
        fn seed_retry(env: &Env, target: SpaceDerivationTarget, input: &ActiveDerivationInput) {
            let claim = MemberLifecycle::claim(&env.worker.members, target, input)
                .expect("the member takes a tracked slot");
            assert_eq!(claim.claim().record_attempts(input), Ok(()));
            drop(claim);
        }

        fn claimable(env: &Env, target: SpaceDerivationTarget, slot: u64) -> bool {
            let input = input(slot);
            MemberLifecycle::claim(&env.worker.members, target, input.active().unwrap()).is_ok()
        }

        fn reserve_target(i: usize) -> SpaceDerivationTarget {
            let mut bytes = [0xFE; 16];
            bytes[15] = u8::try_from(i).unwrap();
            SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from(bytes))
        }

        fn fill_newcomer_reserve(env: &Env, port: &FakePort) {
            use super::super::member_lifecycle::NEWCOMER_RESERVE;

            for i in 4..4 + NEWCOMER_RESERVE {
                let target = reserve_target(i);
                seed_abandonment(env, target, 1, u64::MAX);
                port.queues.borrow_mut().push((target, vec![input(1)]));
            }
        }

        #[test]
        fn space_retry_capacity_admits_healthy_space() {
            use super::super::member_lifecycle::{ORDINARY_CAPACITY, TRACKED_CAPACITY};

            let env = setup(None);
            let refused = [0, 1, 2, 3].map(reserve_target);
            let share = ORDINARY_CAPACITY / refused.len();
            let newcomer = other();
            let first = input(1).memory_id();
            for target in refused {
                seed_abandonment(&env, target, 1, 0);
            }
            for target in refused {
                for slot in 1..=share as u64 {
                    seed_abandonment(&env, target, slot, 0);
                }
                assert!(!claimable(&env, target, share as u64 + 1));
            }
            let queues = refused
                .into_iter()
                .map(|target| (target, (1..=share as u64).map(input).collect()))
                .chain([(target(), vec![input(1)]), (newcomer, Vec::new())])
                .collect();
            let mut port = FakePort::new(env.running.clone(), queues);
            port.refused_targets.borrow_mut().extend(refused);
            let discovery: Vec<_> = refused.into_iter().chain([target()]).collect();
            Rc::get_mut(&mut port).unwrap().paged_targets = Some(discovery.clone());

            glommio::LocalExecutor::default().run(async {
                let mut now = 0;
                let mut previous_cursor = None;
                for expected in discovery {
                    let revisit = run_phase(&env, &port, || now).await;
                    assert_eq!(
                        env.worker.space_visits.lock().hint_cursor(),
                        previous_cursor
                    );
                    now += 60 * SECOND_NS;

                    let discovered = run_phase(&env, &port, || now).await;
                    previous_cursor = Some((expected.namespace(), Some(expected.space())));
                    assert_eq!(
                        env.worker.space_visits.lock().hint_cursor(),
                        previous_cursor
                    );
                    // The healthy space settles in the step that lists it,
                    // whichever of the step's two phases drains it.
                    assert_eq!(
                        revisit.settled + discovered.settled,
                        usize::from(expected == target())
                    );
                    now += 60 * SECOND_NS;
                }
                let calls = port.take_calls();
                for expected in refused {
                    assert!(calls.iter().any(|call| matches!(
                        call, Call::CommitBatch(target, _) if *target == expected
                    )));
                    env.worker
                        .space_backoff
                        .lock()
                        .hold(expected, now, u32::MAX);
                }
                Rc::get_mut(&mut port).unwrap().paged_targets = None;
                assert!(port.queued(target()).is_empty());
                assert_eq!(env.runs.load(Ordering::SeqCst), 1);
                assert_eq!(env.worker.members.lock().tracked(), ORDINARY_CAPACITY);

                let reclaimed = reserve_target(4);
                seed_abandonment(&env, reclaimed, 1, u64::MAX);
                assert!(!claimable(&env, reclaimed, 2));
                fill_newcomer_reserve(&env, &port);
                assert_eq!(env.worker.members.lock().tracked(), TRACKED_CAPACITY);
                port.queues
                    .borrow_mut()
                    .iter_mut()
                    .find(|(target, _)| *target == newcomer)
                    .unwrap()
                    .1
                    .push(input(1));
                Rc::get_mut(&mut port).unwrap().targets = vec![newcomer];
                let full = run_phase(&env, &port, || now).await;
                assert!(full.deferred > 0);
                assert_eq!(env.runs.load(Ordering::SeqCst), 1);
                assert_eq!(port.queued(newcomer), [first]);

                port.queues
                    .borrow_mut()
                    .iter_mut()
                    .find(|(target, _)| *target == reclaimed)
                    .unwrap()
                    .1
                    .clear();
                Rc::get_mut(&mut port).unwrap().targets.insert(0, reclaimed);
                for _ in 0..2 {
                    now += 60 * SECOND_NS;
                    run_phase(&env, &port, || now).await;
                    if port.queued(newcomer).is_empty() {
                        break;
                    }
                }
                assert!(port.queued(newcomer).is_empty());
                assert_eq!(env.runs.load(Ordering::SeqCst), 2);
                assert_eq!(env.worker.members.lock().tracked(), TRACKED_CAPACITY - 1);
            });

            let singleton_targets = Mutex::new(MemberLifecycle::new(0));
            let mut claims = Vec::new();
            for i in 0..=ORDINARY_CAPACITY {
                let target = SpaceDerivationTarget::new(
                    NamespaceId::from(7),
                    SpaceId::from((i as u128).to_be_bytes()),
                );
                let member = input(1);
                let claim =
                    MemberLifecycle::claim(&singleton_targets, target, member.active().unwrap());
                claims.push(claim.expect("a space tracking nothing takes a slot"));
            }
        }

        #[test]
        fn space_retry_capacity_preserves_live_budgets() {
            use super::super::member_lifecycle::SWEEP_LADDER_TTL_NANOS;
            use super::super::member_lifecycle::{
                NEWCOMER_RESERVE, ORDINARY_CAPACITY, TRACKED_CAPACITY,
            };

            let start = SWEEP_LADDER_TTL_NANOS;
            for free in 0..=2 {
                let mut env = setup(None);
                // While memories compose, their results are ready together, so
                // one refused commit answers for every composed member.
                let gated = (free != 0).then(|| GatedComposer::install(&mut env, 1..=free));
                let cap = ORDINARY_CAPACITY as u64;
                let queue = [input(1), input(2)]
                    .into_iter()
                    .chain((10..10 + cap - free).map(input))
                    .collect();
                let port = FakePort::new(env.running.clone(), vec![(target(), queue)]);
                for slot in 10..10 + cap - free {
                    let due = if free == 0 && slot == 10 {
                        start + SECOND_NS
                    } else {
                        u64::MAX
                    };
                    seed_abandonment(&env, target(), slot, due);
                }
                let fault = || SpaceDerivationPortError::Refused("always refused".into());
                port.commit_fault.set(Some(fault));
                let budget = env.worker.retry_policy.max_apply_attempts_per_memory;
                glommio::LocalExecutor::default().run(async {
                    if free == 0 {
                        fill_newcomer_reserve(&env, &port);
                        env.worker
                            .space_backoff
                            .lock()
                            .fault(target(), start - SECOND_NS);
                        let full = run_phase(&env, &port, || start).await;
                        assert_eq!(full.deferred, 2);
                        assert!(port.batches().is_empty());
                        assert_eq!(env.runs.load(Ordering::SeqCst), 0);
                        port.take_calls();

                        let due = start + SECOND_NS;
                        run_phase(&env, &port, || due).await;
                        assert_eq!(
                            port.commits(),
                            vec![(
                                input(10).memory_id(),
                                Some("assertion detection failed".into()),
                                0
                            )]
                        );
                        assert_eq!(env.runs.load(Ordering::SeqCst), 0);
                        assert!(!env
                            .worker
                            .space_backoff
                            .lock()
                            .space_due(target(), due + 2 * SECOND_NS - 1));
                        assert_eq!(env.worker.members.lock().tracked(), TRACKED_CAPACITY);
                        port.take_calls();

                        port.commit_fault.set(None);
                        let recovered = run_phase(&env, &port, || due + 60 * SECOND_NS).await;
                        assert_eq!(recovered.abandoned, 1);
                        assert_eq!(env.worker.members.lock().tracked(), TRACKED_CAPACITY - 1);
                        port.take_calls();
                        port.queues.borrow_mut().truncate(1);
                        for _ in 1..NEWCOMER_RESERVE {
                            let releasing = run_phase(&env, &port, || due + 60 * SECOND_NS).await;
                            assert_eq!(releasing.settled, 0);
                        }
                        // The freed slot admits the newcomers one after
                        // another within the run.
                        let admitted = run_phase(&env, &port, || due + 60 * SECOND_NS).await;
                        assert_eq!(admitted.settled, 2);
                        assert_eq!(
                            port.batches().concat(),
                            vec![complete_member(1), complete_member(2)]
                        );
                        assert_eq!(env.runs.load(Ordering::SeqCst), 2);
                    } else {
                        let (composer, release) = gated.as_ref().unwrap();
                        for round in 0..budget + 4 {
                            let now = if round == 0 {
                                start
                            } else {
                                start + SWEEP_LADDER_TTL_NANOS + u64::from(round) * 60 * SECOND_NS
                            };
                            let composing = if round < budget { free as usize } else { 0 };
                            let report = run_releasing_together(
                                &env, &port, now, composer, release, composing,
                            )
                            .await;
                            assert_eq!(report.deferred, 2 - free as usize);
                            assert!(report.backing_off > 0);
                            if round == 0 {
                                assert_eq!(env.worker.members.lock().tracked(), cap as usize);
                                fill_newcomer_reserve(&env, &port);
                            }
                            assert_eq!(env.worker.members.lock().tracked(), TRACKED_CAPACITY);
                            let expected: Vec<_> = (1..=free)
                                .map(|slot| {
                                    if round < budget {
                                        complete_member(slot)
                                    } else {
                                        Member {
                                            memory_id: input(slot).memory_id(),
                                            abandoned: Some("assertion admission failed".into()),
                                            entities: 0,
                                        }
                                    }
                                })
                                .collect();
                            assert_eq!(port.batches(), vec![expected]);
                            assert_eq!(
                                composer.started.borrow().len(),
                                free as usize * (round + 1).min(budget) as usize,
                                "active attempts compose once; abandonment retries only settle"
                            );
                            port.take_calls();
                        }
                    }
                });
            }
        }

        #[test]
        fn space_retry_capacity_probe_prefix_starvation() {
            use super::super::member_lifecycle::{
                NEWCOMER_RESERVE, ORDINARY_CAPACITY, TRACKED_CAPACITY,
            };
            use super::super::EXTRACTION_QUEUE_MAX_SCAN;

            for prefix in [EXTRACTION_QUEUE_MAX_SCAN, 8_192] {
                let env = setup(None);
                let total = prefix + ORDINARY_CAPACITY;
                let queue = (1..=total as u64).map(input).collect();
                let port = FakePort::new(env.running.clone(), vec![(target(), queue)]);
                for slot in (prefix + 1) as u64..=total as u64 {
                    seed_abandonment(&env, target(), slot, 0);
                }
                fill_newcomer_reserve(&env, &port);
                for i in 4..4 + NEWCOMER_RESERVE {
                    env.worker
                        .space_backoff
                        .lock()
                        .hold(reserve_target(i), 0, u32::MAX);
                }
                port.load_answers
                    .borrow_mut()
                    .push_back(SpaceDerivationPortError::Unavailable(
                        "point read failed".into(),
                    ));

                glommio::LocalExecutor::default().run(async {
                    let faulted = run_phase(&env, &port, || 0).await;
                    assert_eq!(faulted.settled, 0);
                    assert_eq!(port.take_calls(), [Call::Pending, Call::Load(target())]);
                    assert_eq!(env.worker.members.lock().tracked(), TRACKED_CAPACITY);
                    assert_eq!(env.runs.load(Ordering::SeqCst), 0);
                    assert_eq!(
                        port.tracked_probes.borrow_mut().remove(&target()).unwrap(),
                        SpaceDerivationInput::MAX_TRACKED_IDS
                    );

                    // One run settles every due tracked page behind the
                    // untracked prefix, a page per visit, starting where the
                    // faulted probe stopped.
                    let page = SpaceDerivationInput::MAX_TRACKED_IDS;
                    let report = run_phase(&env, &port, || 60 * SECOND_NS).await;
                    assert_eq!(report.abandoned, ORDINARY_CAPACITY);
                    assert_eq!(
                        env.worker.members.lock().tracked(),
                        TRACKED_CAPACITY - ORDINARY_CAPACITY
                    );
                    let first_settled = (prefix + page + 1) as u64;
                    assert!(port
                        .commits()
                        .into_iter()
                        .map(|(id, _, _)| id)
                        .take(page)
                        .eq((first_settled..first_settled + page as u64)
                            .map(|slot| MemoryId::pack(7, slot, 1))));

                    // The untracked prefix then composes, and every memory
                    // commits exactly once.
                    for _ in 0..prefix {
                        if port.queued(target()).is_empty() {
                            break;
                        }
                        run_phase(&env, &port, || 60 * SECOND_NS).await;
                    }
                    let mut committed: Vec<_> =
                        port.commits().into_iter().map(|(id, _, _)| id).collect();
                    committed.sort_unstable();
                    assert!(committed
                        .into_iter()
                        .eq((1..=total as u64).map(|slot| MemoryId::pack(7, slot, 1))));
                    assert_eq!(env.runs.load(Ordering::SeqCst), prefix);
                    assert!(port.queued(target()).is_empty());
                });
            }
        }

        #[test]
        fn space_retry_capacity_reclaims_terminal_targets() {
            use super::super::member_lifecycle::ORDINARY_CAPACITY;

            for count in [2u128, 64] {
                let retries = Mutex::new(MemberLifecycle::new(0));
                let mut claims = Vec::new();
                let targets: Vec<_> = (1..=count)
                    .map(|index| {
                        SpaceDerivationTarget::new(
                            NamespaceId::from(7),
                            SpaceId::from(index.to_be_bytes()),
                        )
                    })
                    .collect();
                for target in &targets {
                    let first = input(1);
                    let claim = MemberLifecycle::claim(&retries, *target, first.active().unwrap());
                    claims.push(claim.expect("a space tracking nothing takes a slot"));
                }
                let retries = retries.lock();
                let mut visits = SpaceVisits::default();

                visits.omitted_after(targets[0]);
                let mut visited = 0;
                let omitted = visits.next_omitted(&retries, |target| {
                    visited += 1;
                    *target == targets[1]
                });
                assert_eq!(visited, 2);
                assert_eq!(omitted, Some(targets.get(2).copied().unwrap_or(targets[0])));

                visits.omitted_after(targets[0]);
                visited = 0;
                assert_eq!(
                    visits.next_omitted(&retries, |_| {
                        visited += 1;
                        true
                    }),
                    None
                );
                assert_eq!(visited, targets.len());
            }

            let env = setup(None);
            let mut port = FakePort::new(env.running.clone(), Vec::new());
            Rc::get_mut(&mut port).unwrap().paged_targets = Some(vec![target()]);
            port.pending_answer
                .replace(Some(SpaceDerivationPortError::QueueFull {
                    retry_after_ms: 1000,
                }));
            glommio::LocalExecutor::default().run(async {
                run_phase(&env, &port, || 0).await;
                assert_eq!(port.take_calls(), vec![Call::Pending]);
                assert_eq!(
                    env.worker.space_visits.lock().hint_cursor(),
                    Some((target().namespace(), Some(target().space())))
                );
                run_phase(&env, &port, || 0).await;
                assert!(port.take_calls().is_empty());

                run_phase(&env, &port, || SECOND_NS).await;
                assert_eq!(port.take_calls(), vec![Call::Pending]);
                assert_eq!(env.worker.space_visits.lock().hint_cursor(), None);
            });

            for gone in [true, false] {
                let env = setup(None);
                let unrelated =
                    SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([0x7C; 16]));
                let port = FakePort::new(env.running.clone(), vec![(other(), vec![input(1)])]);
                for slot in 1..ORDINARY_CAPACITY as u64 {
                    seed_abandonment(&env, target(), slot, u64::MAX);
                }
                seed_abandonment(&env, unrelated, 1, u64::MAX);
                port.queues.borrow_mut().push((unrelated, vec![input(1)]));

                let initial_len = env.worker.members.lock().tracked();
                glommio::LocalExecutor::default().run(async {
                    if gone {
                        port.load_answers
                            .borrow_mut()
                            .push_back(SpaceDerivationPortError::SpaceGone);
                    }
                    let report = run_phase(&env, &port, || 0).await;
                    assert_eq!(port.take_calls().get(1), Some(&Call::Load(target())));
                    assert_eq!(report.settled, 1);
                    assert_eq!(env.runs.load(Ordering::SeqCst), 1);
                    if !gone {
                        assert_eq!(
                            env.worker.members.lock().tracked(),
                            initial_len - SpaceDerivationInput::MAX_TRACKED_IDS,
                        );
                        for _ in 0..2 * initial_len.div_ceil(SpaceDerivationInput::MAX_TRACKED_IDS)
                        {
                            assert_eq!(run_phase(&env, &port, || 0).await.settled, 0);
                        }
                    }
                    let members = env.worker.members.lock();
                    assert_eq!(members.tracked(), 1);
                    assert!(members.retry_at(unrelated, input(1).memory_id()).is_some());
                    assert!(!members.has_scan_cursor(target()));
                });
            }

            let env = setup(None);
            let port = FakePort::new(env.running.clone(), Vec::new());
            seed_abandonment(&env, target(), 1, u64::MAX);
            seed_abandonment(&env, other(), 1, u64::MAX);
            port.queues
                .borrow_mut()
                .push((target(), vec![input(1), input(2)]));
            seed_abandonment(&env, target(), 3, u64::MAX);
            glommio::LocalExecutor::default().run(async {
                let report = run_phase(&env, &port, || 0).await;
                assert_eq!(report.backing_off, 1);
                assert_eq!(port.take_calls().get(1), Some(&Call::Load(target())));
                assert!(env
                    .worker
                    .members
                    .lock()
                    .retry_at(target(), input(3).memory_id())
                    .is_none());
                run_phase(&env, &port, || 0).await;
                assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(other())]);
                assert_eq!(env.worker.members.lock().tracked(), 1);
                assert!(!env.worker.members.lock().has_scan_cursor(other()));
                let before = port
                    .tracked_probes
                    .borrow()
                    .get(&target())
                    .copied()
                    .unwrap_or(0);
                let report = run_phase(&env, &port, || 0).await;
                assert_eq!(report.backing_off, 1);
                assert_eq!(
                    port.tracked_probes
                        .borrow()
                        .get(&target())
                        .copied()
                        .unwrap_or(0)
                        - before,
                    1
                );
                assert!(env
                    .worker
                    .members
                    .lock()
                    .retry_at(target(), input(1).memory_id())
                    .is_some());
            });

            let env = setup(None);
            let port = FakePort::new(env.running.clone(), vec![(target(), Vec::new())]);
            seed_abandonment(&env, target(), 1, u64::MAX);
            glommio::LocalExecutor::default().run(async {
                port.head_snapshot.replace(Some(vec![input(1)]));
                let head_only = run_phase(&env, &port, || 0).await;
                assert_eq!(head_only.backing_off, 1);
                assert_eq!(env.worker.members.lock().tracked(), 1);

                port.queues.borrow_mut()[0].1.push(input(1));
                seed_abandonment(&env, target(), 1, 0);
                port.head_snapshot.replace(Some(Vec::new()));
                let point_only = run_phase(&env, &port, || 0).await;
                assert_eq!(point_only.abandoned, 1);
                assert_eq!(env.worker.members.lock().tracked(), 0);
                assert_eq!(env.runs.load(Ordering::SeqCst), 0);
            });
        }

        #[test]
        fn space_drain_owner_fault_backoff_holds_and_drops_terminal_targets() {
            let env = setup(None);
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![input(1)])]);
            let due = u64::from(NO_CREDENTIAL_RETRY_MS) * 1_000_000;

            glommio::LocalExecutor::default().run(async {
                port.load_answers
                    .borrow_mut()
                    .push_back(SpaceDerivationPortError::NoCredential(
                        "missing credential".into(),
                    ));
                run_phase(&env, &port, || 0).await;
                assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(target())]);

                run_phase(&env, &port, || due - 1).await;
                assert_eq!(port.take_calls(), vec![Call::Pending]);
                port.load_answers
                    .borrow_mut()
                    .push_back(SpaceDerivationPortError::Unavailable(
                        "owner unavailable".into(),
                    ));
                run_phase(&env, &port, || due).await;
                assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(target())]);
                run_phase(&env, &port, || due + SECOND_NS - 1).await;
                assert_eq!(port.take_calls(), vec![Call::Pending]);

                port.load_answers
                    .borrow_mut()
                    .push_back(SpaceDerivationPortError::SpaceGone);
                run_phase(&env, &port, || due + SECOND_NS).await;
                assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(target())]);

                port.load_answers
                    .borrow_mut()
                    .push_back(SpaceDerivationPortError::Unavailable(
                        "owner unavailable".into(),
                    ));
                run_phase(&env, &port, || due + SECOND_NS).await;
                assert_eq!(port.take_calls(), vec![Call::Pending, Call::Load(target())]);
                run_phase(&env, &port, || due + 2 * SECOND_NS - 1).await;
                assert_eq!(port.take_calls(), vec![Call::Pending]);
                let report = run_phase(&env, &port, || due + 2 * SECOND_NS).await;
                assert_eq!(report.settled, 1);
                assert_eq!(
                    port.take_calls(),
                    vec![
                        Call::Pending,
                        Call::Load(target()),
                        Call::CommitBatch(target(), vec![complete_member(1)]),
                    ]
                );
            });
        }

        #[test]
        fn space_drain_owner_fault_backoff_evicts_at_capacity() {
            let env = setup(None);
            let space = |index: usize| {
                SpaceDerivationTarget::new(
                    target().namespace(),
                    SpaceId::from((index as u128).to_be_bytes()),
                )
            };
            assert_eq!(SPACE_BACKOFF_CAPACITY, 4096);

            glommio::LocalExecutor::default().run(async {
                for index in 0..2 * SPACE_BACKOFF_CAPACITY {
                    let port = FakePort::new(env.running.clone(), vec![(space(index), vec![])]);
                    port.load_answers.borrow_mut().push_back(
                        SpaceDerivationPortError::Unavailable("owner unavailable".into()),
                    );
                    run_phase(&env, &port, || u64::from(index != 0)).await;
                    assert_eq!(
                        port.take_calls(),
                        vec![Call::Pending, Call::Load(space(index))]
                    );

                    let backoff = env.worker.space_backoff.lock();
                    let inserted = index + 1;
                    if inserted == SPACE_BACKOFF_CAPACITY || inserted == 2 * SPACE_BACKOFF_CAPACITY
                    {
                        let suppressed = (0..inserted)
                            .filter(|&i| !backoff.space_due(space(i), 1))
                            .count();
                        assert_eq!(suppressed, SPACE_BACKOFF_CAPACITY);
                    }
                    if inserted == SPACE_BACKOFF_CAPACITY + 1 {
                        assert!(backoff.space_due(space(0), 1));
                        assert!(!backoff.space_due(space(index), 1));
                    }
                }
            });
        }

        /// A permanent LLM failure settles the memory as abandoned, and a
        /// refused member's graph is replaced by an abandonment naming the
        /// refusal in a follow-up batch, while the rest of its batch commits.
        /// A result commits as soon as it is ready, so the refused member's
        /// batch holds the members ready before its commit; a member ready
        /// after it commits once, behind the abandonment.
        #[test]
        fn space_drain_permanent_failure_commits_abandoned() {
            let env = setup(Some(ComposeFailure::LimitExceeded));
            let port = FakePort::new(env.running.clone(), vec![(target(), vec![input(1)])]);
            let report = phase(&env, &port);
            assert_eq!(report.abandoned, 1);
            let commits = port.commits();
            assert_eq!(commits.len(), 1);
            assert!(commits[0].1.as_deref().is_some_and(|r| !r.is_empty()));

            let env = setup(None);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(2), input(3)])],
            );
            port.member_refusals
                .borrow_mut()
                .insert(MemoryId::pack(7, 2, 1), "entity type".into());
            let report = phase(&env, &port);
            assert_eq!(report.settled, 2);
            assert_eq!(report.abandoned, 1);
            let batches = port.batches();
            let abandonment = vec![Member {
                memory_id: MemoryId::pack(7, 2, 1),
                abandoned: Some("assertion admission failed".into()),
                entities: 0,
            }];
            let expected = if batches[0].len() == 2 {
                vec![vec![complete_member(2), complete_member(3)], abandonment]
            } else {
                vec![
                    vec![complete_member(2)],
                    abandonment,
                    vec![complete_member(3)],
                ]
            };
            assert_eq!(batches, expected);
            assert_eq!(report.batches, batches.len());
            assert!(port.queued(target()).is_empty());
        }

        /// An unanswered owner suffix stays queued ahead of later work in the space.
        #[test]
        fn space_drain_unanswered_members_stay_ahead_of_later_work() {
            let mut env = setup(None);
            env.worker.space_permit_limits = SpacePermitLimits::fixture(2, memories(64));
            let (composer, release) = GatedComposer::install(&mut env, 1..=3);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2), input(3)])],
            );
            port.answer_limit.set(Some(1));
            glommio::LocalExecutor::default().run(async {
                // Both memories compose; their results are ready together,
                // so one commit carries both and the owner answers the first.
                let mut cycle = std::pin::pin!(run_phase(&env, &port, || 0));
                poll_until(cycle.as_mut(), || composer.active.get() == 2).await;
                assert_eq!(sorted(&composer.started), [1, 2]);
                release[&2].try_send(Ok(())).unwrap();
                release[&1].try_send(Ok(())).unwrap();
                let report = cycle.await;
                assert_eq!((report.settled, report.deferred), (1, 2));
            });
            assert_eq!(
                port.batches(),
                [vec![complete_member(1), complete_member(2)]]
            );
            assert_eq!(
                port.queued(target()),
                [input(2).memory_id(), input(3).memory_id()]
            );

            port.take_calls();
            let report = phase(&setup(None), &port);
            assert_eq!((report.settled, report.deferred), (2, 0));
            let submitted: Vec<_> = port.batches().into_iter().flatten().collect();
            assert_eq!(submitted, [complete_member(2), complete_member(3)]);
            assert!(port.queued(target()).is_empty());
        }

        /// One cycle runs the entity-vector phase after the derivation phase
        /// and commits each queued entity once, embedded by the namespace's
        /// model.
        #[test]
        fn space_drain_cycle_embeds_queued_entities_after_the_derivation_phase() {
            use brain_core::EntityId;

            use crate::workers::space_entity_index::{
                EntityEmbedCandidate, EntityEmbedLoad, EntityVector, SpaceEntityIndexPort,
            };

            struct EntityPort {
                derivation: Rc<FakePort>,
                queue: RefCell<Vec<EntityEmbedCandidate>>,
                loads_before_derivation: Cell<usize>,
                committed: RefCell<Vec<(EntityId, [u8; 16])>>,
            }

            impl SpaceEntityIndexPort for EntityPort {
                fn pending_spaces(
                    &self,
                    _limit: NonZeroUsize,
                ) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
                    Box::pin(async move { Ok(vec![target()]) })
                }

                fn load(
                    &self,
                    _target: SpaceDerivationTarget,
                    limit: NonZeroUsize,
                ) -> PortFuture<'_, EntityEmbedLoad> {
                    Box::pin(async move {
                        if self.derivation.commits().len() < 3 {
                            self.loads_before_derivation
                                .set(self.loads_before_derivation.get() + 1);
                        }
                        let queue = self.queue.borrow();
                        let taken = queue.iter().take(limit.get()).cloned().collect();
                        Ok(EntityEmbedLoad::new("acme".into(), taken))
                    })
                }

                fn commit(
                    &self,
                    _target: SpaceDerivationTarget,
                    model_fp: [u8; 16],
                    vectors: Vec<EntityVector>,
                ) -> PortFuture<'_, usize> {
                    Box::pin(async move {
                        let done: Vec<EntityId> =
                            vectors.iter().map(EntityVector::entity).collect();
                        self.queue
                            .borrow_mut()
                            .retain(|c| !done.contains(&c.entity()));
                        self.committed
                            .borrow_mut()
                            .extend(done.iter().map(|entity| (*entity, model_fp)));
                        Ok(done.len())
                    })
                }
            }

            let mut env = setup(None);
            let port = FakePort::new(
                env.running.clone(),
                vec![(target(), vec![input(1), input(2), input(3)])],
            );
            let entities: Vec<EntityId> =
                (1..=3u8).map(|n| EntityId::from_bytes([n; 16])).collect();
            let entity_port = Rc::new(EntityPort {
                derivation: port.clone(),
                queue: RefCell::new(
                    entities
                        .iter()
                        .map(|e| EntityEmbedCandidate::new(*e, "Alice Johnson".into(), None))
                        .collect(),
                ),
                loads_before_derivation: Cell::new(0),
                committed: RefCell::new(Vec::new()),
            });
            env.worker = env
                .worker
                .with_space_derivation(port.clone())
                .with_space_entity_index(entity_port.clone());
            let drained = glommio::LocalExecutor::default()
                .run(async { env.worker.run_cycle(&env.ctx).await.unwrap() });
            assert_eq!(drained, 3);
            assert_eq!(entity_port.loads_before_derivation.get(), 0);
            let committed = entity_port.committed.borrow().clone();
            assert_eq!(
                committed,
                entities
                    .iter()
                    .map(|e| (*e, [0xEF; 16]))
                    .collect::<Vec<_>>(),
            );
            assert!(entity_port.queue.borrow().is_empty());
        }
    }
}

/// Live registry-refresh on SCHEMA_UPLOAD: a newly-declared extractor
/// must appear in the running registry after the worker consumes the
/// dirty flag — without a shard restart.
#[cfg(test)]
mod registry_refresh_tests {
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use brain_core::MemoryId;

    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_extractors::MaterializeDeps;

    use brain_protocol::schema::{parse_schema, validate};

    use super::{maybe_rebuild_registry, ExtractorWorker};
    use crate::context::WorkerContext;

    struct ZeroDispatcher;
    impl Dispatcher for ZeroDispatcher {
        fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0xCD; 16]
        }
    }

    #[test]
    fn schema_upload_refreshes_registry_without_restart() {
        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        );
        // The shard-level store the live registry is materialised from.
        let metadata = fx.shard.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops: ops.clone(),
            shutdown: Arc::new(AtomicBool::new(false)),
        };

        // Worker wired with rebuild deps (no classifier model / LLM router
        // needed for a pattern extractor).
        let (_tx, rx) = flume::unbounded();
        let worker =
            ExtractorWorker::new(rx).with_registry_rebuild_deps(MaterializeDeps::default());

        // Boot-time registry is empty (nothing declared yet).
        assert_eq!(
            ctx.ops.extractor_registry.read().iter_enabled().count(),
            0,
            "registry starts empty",
        );

        // Persist a schema declaring a new pattern extractor, exactly as
        // SCHEMA_UPLOAD apply would, then flip the dirty flag the handler sets.
        let src = r#"
            namespace t
            define entity_type Person {
            }
            define extractor person_mentions {
                kind: pattern
                target: entity Person
                patterns [
                    /\b([A-Z][a-z]+)\b/
                ]
                confidence: 0.7
            }
        "#;
        let validated = validate(&parse_schema(src).expect("parse")).expect("validate");
        {
            let wtxn = metadata.write_txn().unwrap();
            brain_metadata::schema::store::schema_upload(
                &wtxn,
                &validated,
                brain_metadata::tables::scope::SPACE_BASE,
                1_700_000_000_000,
            )
            .expect("schema_upload");
            wtxn.commit().unwrap();
        }
        let expected_id = brain_metadata::extractor::ops::extractor_lookup_by_qname(
            &metadata.read_txn().unwrap(),
            brain_metadata::DeclScope::base("t"),
            "person_mentions",
        )
        .unwrap()
        .expect("extractor row persisted")
        .id();
        ctx.ops.extractors_dirty.store(true, Ordering::Release);

        // Consume the dirty flag: the worker rebuilds the registry in place.
        maybe_rebuild_registry(&worker, &ctx);

        // The declared extractor is now live, and the dirty flag is cleared.
        let reg = ctx.ops.extractor_registry.read();
        assert!(
            reg.iter_enabled().any(|e| e.id() == expected_id),
            "the SCHEMA_UPLOAD-declared extractor must be in the live registry",
        );
        assert!(
            !ctx.ops.extractors_dirty.load(Ordering::Acquire),
            "dirty flag cleared once the rebuild consumed it",
        );
    }

    #[test]
    fn rebuild_is_noop_when_flag_unset() {
        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        );
        // The shard-level store the live registry is materialised from.
        let metadata = fx.shard.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let (_tx, rx) = flume::unbounded();
        let worker =
            ExtractorWorker::new(rx).with_registry_rebuild_deps(MaterializeDeps::default());

        // Persist an extractor but leave the flag unset: rebuild must not run,
        // so the (empty) boot-time registry stays untouched.
        let src = r#"
            namespace t
            define entity_type Person {
            }
            define extractor person_mentions {
                kind: pattern
                target: entity Person
                patterns [
                    /\b([A-Z][a-z]+)\b/
                ]
                confidence: 0.7
            }
        "#;
        let validated = validate(&parse_schema(src).expect("parse")).expect("validate");
        {
            let wtxn = metadata.write_txn().unwrap();
            brain_metadata::schema::store::schema_upload(
                &wtxn,
                &validated,
                brain_metadata::tables::scope::SPACE_BASE,
                1_700_000_000_000,
            )
            .expect("schema_upload");
            wtxn.commit().unwrap();
        }

        maybe_rebuild_registry(&worker, &ctx);
        assert_eq!(
            ctx.ops.extractor_registry.read().iter_enabled().count(),
            0,
            "no rebuild without the dirty flag",
        );
    }

    fn test_memory_id(value: u128) -> MemoryId {
        MemoryId::from_be_bytes(value.to_be_bytes())
    }

    /// The ladder bound these cases exercise, read from the policy that sets
    /// it, so the expectations move with the default rather than pinning it.
    fn max_attempts() -> u32 {
        super::ExtractorRetryPolicy::default().max_apply_attempts_per_memory
    }

    use super::SweepFiling;

    /// The namespace sweep's ladder as the worker's lifecycle keeps it.
    struct Sweep(super::MemberLifecycle);

    impl Sweep {
        fn new() -> Self {
            Self(super::MemberLifecycle::new(0))
        }

        fn failed(
            &mut self,
            memory_id: MemoryId,
            now_unix_nanos: u64,
            deterministic: bool,
            max_attempts: u32,
        ) -> super::SweepVerdict {
            self.0.sweep_failed(
                (sweep_target(), memory_id),
                now_unix_nanos,
                deterministic,
                max_attempts,
                super::RetryBackoff::default(),
            )
        }

        fn holds(&self, memory_id: MemoryId) -> bool {
            self.0.sweep_waits(sweep_target(), memory_id, 0)
        }
    }

    fn sweep_target() -> super::SpaceDerivationTarget {
        super::SpaceDerivationTarget::new(
            brain_core::NamespaceId::from(7),
            brain_core::SpaceId::from([0x5A; 16]),
        )
    }

    #[test]
    fn apply_failure_retries_then_abandons() {
        let id = test_memory_id(1);
        let limit = max_attempts();
        let mut sweep = Sweep::new();
        // Every attempt below the bound stays on the ladder, numbered in order.
        for attempt in 1..limit {
            match sweep.failed(id, u64::from(attempt) - 1, false, limit) {
                super::SweepVerdict::Retry { attempts, .. } => assert_eq!(attempts, attempt),
                super::SweepVerdict::Abandon { .. } => {
                    panic!("attempt {attempt} below the bound abandoned")
                }
            }
        }
        // The attempt that reaches the bound abandons and drops the entry.
        match sweep.failed(id, u64::from(limit) - 1, false, limit) {
            super::SweepVerdict::Abandon { attempts } => assert_eq!(attempts, limit),
            super::SweepVerdict::Retry { .. } => {
                panic!("the attempt at the bound stayed on the ladder")
            }
        }
        assert!(!sweep.holds(id));
        assert_eq!(sweep.0.sweep_ladders(), 0);
    }

    /// A memory whose row cannot be read has no known space: its failure
    /// files no ladder under any space and leaves every other record alone.
    #[test]
    fn a_memory_whose_row_cannot_be_read_files_no_sweep_ladder() {
        let dir = tempfile::tempdir().unwrap();
        let db = brain_metadata::MetadataDb::open(dir.path().join("m.redb")).unwrap();
        let rtxn = db.read_txn().unwrap();
        let unread = test_memory_id(4);
        let scope = super::row_target(&rtxn, unread);
        assert!(
            scope.is_err(),
            "a memory without a readable row has no space"
        );

        let members = parking_lot::Mutex::new(super::MemberLifecycle::new(0));
        let other = test_memory_id(5);
        let policy = super::ExtractorRetryPolicy::default();
        let failed = super::StageDecision::AppliedFailed {
            reason: "commit failed".into(),
            deterministic: false,
        };
        let SweepFiling::Filed(super::SweepVerdict::Retry { retry_at, .. }) =
            super::file_sweep_decision(&members, Ok(sweep_target()), other, &failed, 0, &policy)
        else {
            panic!("a readable memory's failure climbs its ladder");
        };
        assert_eq!(
            super::file_sweep_decision(
                &members,
                scope.as_ref().copied(),
                unread,
                &failed,
                0,
                &policy
            ),
            SweepFiling::Unfiled
        );
        let settled = super::StageDecision::AlreadyExtracted;
        assert_eq!(
            super::file_sweep_decision(
                &members,
                scope.as_ref().copied(),
                unread,
                &settled,
                0,
                &policy
            ),
            SweepFiling::Untouched
        );
        let members = members.lock();
        assert_eq!(members.sweep_ladders(), 1);
        assert!(members.sweep_waits(sweep_target(), other, retry_at - 1));
        assert_eq!(members.next_retry_after(0), Some(retry_at));
        assert_eq!(members.tracked(), 0);
    }

    /// A store the sweep cannot read defers the whole sweep by the base fault
    /// delay, and the cycle wakes when the delay ends.
    #[test]
    fn an_unreadable_sweep_store_backs_the_sweep_off() {
        use crate::workers::space_backoff::FAULT_BACKOFF_BASE_MS;

        let (_tx, rx) = flume::unbounded();
        let worker = super::ExtractorWorker::new(rx);
        let now = 1_000;
        assert!(worker.sweep_backoff.lock().phase_due(now));
        super::sweep_read_failed(&worker, &"database closed", now);
        let due = now + u64::from(FAULT_BACKOFF_BASE_MS) * 1_000_000;
        let backoff = worker.sweep_backoff.lock();
        assert!(!backoff.phase_due(due - 1));
        assert!(backoff.phase_due(due));
        assert_eq!(backoff.next_due(now), Some(due));
        assert!(
            worker.space_backoff.lock().phase_due(now),
            "the space phase runs on"
        );
    }

    #[test]
    fn deterministic_apply_failure_abandons_without_state() {
        let id = test_memory_id(2);
        let mut sweep = Sweep::new();
        assert!(matches!(
            sweep.failed(id, 0, true, max_attempts()),
            super::SweepVerdict::Abandon { attempts: 1 }
        ));
        assert_eq!(sweep.0.sweep_ladders(), 0);
    }

    #[test]
    fn clear_apply_failure_resets_attempt_ladder() {
        let id = test_memory_id(3);
        let mut sweep = Sweep::new();
        assert!(matches!(
            sweep.failed(id, 0, false, max_attempts()),
            super::SweepVerdict::Retry { attempts: 1, .. }
        ));
        sweep.0.sweep_settled(sweep_target(), id);
        assert!(matches!(
            sweep.failed(id, 1, false, max_attempts()),
            super::SweepVerdict::Retry { attempts: 1, .. }
        ));
    }

    #[test]
    fn apply_retry_backoff_widens_and_saturates() {
        let backoff = super::RetryBackoff::default();
        assert_eq!(backoff.delay_nanos(1), 5_000_000_000);
        assert_eq!(backoff.delay_nanos(2), 10_000_000_000);
        assert_eq!(backoff.delay_nanos(3), 20_000_000_000);
        assert_eq!(backoff.delay_nanos(u32::MAX), backoff.cap_nanos());
    }

    #[test]
    fn apply_failure_determinism_reads_the_storage_fault() {
        use brain_metadata::db::MetadataReopenCause;

        for fault in [
            super::StorageFault::Corrupted,
            super::StorageFault::ValueTooLarge,
            super::StorageFault::Misuse,
        ] {
            assert!(super::apply_failure_is_deterministic(
                &super::ApplyError::Storage {
                    fault,
                    detail: "commit: ...".into(),
                }
            ));
        }
        for fault in [
            super::StorageFault::Transient,
            super::StorageFault::ReopenRequired(MetadataReopenCause::PreviousIo),
            super::StorageFault::ReopenRequired(MetadataReopenCause::DatabaseClosed),
        ] {
            assert!(!super::apply_failure_is_deterministic(
                &super::ApplyError::Storage {
                    fault,
                    detail: "commit: ...".into(),
                }
            ));
        }
        assert!(!super::apply_failure_is_deterministic(
            &super::ApplyError::Edge("edge failure".into())
        ));
    }

    #[test]
    fn reopen_required_apply_failure_retries_instead_of_abandoning() {
        use brain_metadata::db::MetadataReopenCause;

        let id = test_memory_id(1);
        for cause in [
            MetadataReopenCause::PreviousIo,
            MetadataReopenCause::DatabaseClosed,
        ] {
            let mut sweep = Sweep::new();
            let error = super::ApplyError::Storage {
                fault: super::StorageFault::ReopenRequired(cause),
                detail: "commit: metadata store must be reopened".into(),
            };
            let deterministic = super::apply_failure_is_deterministic(&error);
            assert!(matches!(
                sweep.failed(id, 0, deterministic, 2),
                super::SweepVerdict::Retry { attempts: 1, .. }
            ));
        }
    }

    #[test]
    fn apply_failure_tracking_map_is_bounded() {
        use super::member_lifecycle::SWEEP_CAPACITY;

        let mut sweep = Sweep::new();
        for value in 0..(SWEEP_CAPACITY + 64) {
            let _ = sweep.failed(
                test_memory_id(value as u128),
                value as u64,
                false,
                max_attempts(),
            );
        }
        assert_eq!(sweep.0.sweep_ladders(), SWEEP_CAPACITY);
        // The ladder whose last failure is newest survives; the oldest left.
        assert!(sweep.holds(test_memory_id((SWEEP_CAPACITY + 63) as u128)));
        assert!(!sweep.holds(test_memory_id(0)));
    }
}
