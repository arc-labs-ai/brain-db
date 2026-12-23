//! `Extractor` trait + execution context + result types.

use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

use brain_core::ExtractorId;
use brain_core::ExtractorKind;
use brain_core::Memory;
use brain_core::MemoryId;
use brain_metadata::CandidateRefusal;

use crate::classifier::model::{ClassifyBudget, ClassifyProgress};
use crate::framework::item::ExtractedItem;
use crate::framework::registry::ExtractorRegistry;
use crate::framework::trigger::TriggerDecision;

/// The reserved system-schema namespace (`brain`). Every seeded
/// extractor is declared under it; a runtime extractor whose qname
/// carries no namespace prefix defaults to it. Kept in lockstep with
/// `brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE` — the
/// framework can't depend on brain-metadata, so the literal is mirrored
/// here (a divergence would only surface as a namespace-selection miss,
/// caught by the worker's fallback-to-system default).
pub const SYSTEM_NAMESPACE: &str = "brain"; // protocol-token: Brain's reserved system namespace

// ---------------------------------------------------------------------------
// Bounded LLM context.
// ---------------------------------------------------------------------------

/// Bounded inferential context handed to the LLM extractor before each
/// call. Without it the LLM only sees the memory currently being
/// extracted and can't anchor predicates like "Alice mentioned earlier"
/// against any history. With it the prompt grows by at most a few
/// thousand tokens (top-m semantic neighbors + an optional rolling
/// summary), which is bounded so the cost-per-extraction stays
/// predictable even on long-running deployments.
///
/// Always construct via [`ExtractorContext::empty`] when no real
/// context is available — the LLM extractor's prompt builder handles
/// the empty case without emitting the context sections.
#[derive(Debug, Clone, Default)]
pub struct ExtractorContext {
    /// Most-similar prior memories from the same scope, ranked by
    /// descending cosine similarity. Capped at the caller-chosen
    /// `top_m` (10 by default) so the prompt budget can't grow
    /// unbounded.
    pub neighbors: Vec<NeighborMemory>,
    /// Optional rolling summary of recent activity in the same context.
    /// The ENCODE-path context fetch
    /// (`brain_ops::apply::encode_helpers::fetch_extractor_context`) always
    /// leaves this `None`, so in production the LLM prompt never carries a
    /// summary section.
    pub summary: Option<String>,
}

impl ExtractorContext {
    /// The zero-value: no neighbors, no summary. Callers pass this
    /// when they explicitly want to skip bounded-context injection
    /// (tests that compare against the no-context baseline, fallback
    /// paths after a context-fetch failure).
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// True when this context has no usable signal — the prompt
    /// builder uses this to short-circuit the section rendering.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.neighbors.is_empty() && self.summary.is_none()
    }
}

/// One bounded-context neighbor entry — the text content (truncated to
/// keep the prompt budget predictable), the similarity score it earned
/// against the cue, and its wall-clock creation time so the prompt can
/// render a "T-3h" recency hint.
#[derive(Debug, Clone)]
pub struct NeighborMemory {
    pub memory_id: MemoryId,
    pub text: String,
    pub similarity_score: f32,
    pub created_at_unix_nanos: u64,
}

// ---------------------------------------------------------------------------
// Trait.
// ---------------------------------------------------------------------------

/// Boxed-future return type for [`Extractor::run`]. Pattern +
/// classifier impls wrap their sync bodies via
/// `Box::pin(async move { ... })`; LLM impls use the async path
/// natively for HTTP calls.
pub type ExtractionFuture<'a> = Pin<Box<dyn Future<Output = ExtractionResult> + Send + 'a>>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExtractionOverflow {
    None,
    Counted(u64),
    Uncounted,
}

pub type TrackedProviderResult = (
    ExtractionResult,
    Vec<(u32, Result<ExtractedItem, CandidateRefusal>)>,
    ExtractionOverflow,
);

/// Object-safe extractor interface. The pattern, classifier and LLM
/// impls live in the [`crate::pattern`], [`crate::classifier`] and
/// [`crate::llm`] modules. The registry stores `Arc<dyn Extractor>`.
///
/// `run` returns a boxed future to let LLM extractors call out
/// to HTTP providers without blocking the executor thread. Sync
/// impls trivially wrap their bodies in `Box::pin(async move
/// { ... })`.
pub trait Extractor: Send + Sync {
    fn id(&self) -> ExtractorId;
    fn kind(&self) -> ExtractorKind;
    /// Canonical qname, e.g. `"acme:person_mentions"`.
    fn name(&self) -> &str;

    /// The namespace this extractor was declared under (`brain` for the
    /// seeded system extractors, the uploader's namespace for user
    /// `SCHEMA_UPLOAD`s). Derived from the qname's `namespace:name`
    /// prefix — every concrete extractor is constructed with its qname,
    /// so no separate field is needed. The LLM tier reads this to scope
    /// selection to a memory's own namespace: a namespace's own LLM
    /// extractor replaces the system default for that namespace's
    /// memories, which both kills the double-LLM cost and stops one
    /// tenant's extractor running over another's rows.
    fn namespace(&self) -> &str {
        self.name()
            .split_once(':')
            .map_or(SYSTEM_NAMESPACE, |(ns, _)| ns)
    }

    /// Whether this extractor fires for `mem` on the ENCODE path, given
    /// its declared `trigger`. The default is unconditional [`Run`] —
    /// an extractor without a trigger (and the pattern/classifier tiers,
    /// which don't honor triggers) always runs. The LLM tier overrides
    /// this to evaluate its `on encode where <cond>` clause and to stay
    /// inert for non-encode triggers (`on demand`, `periodic`,
    /// `on schema_change`).
    ///
    /// [`Run`]: TriggerDecision::Run
    fn encode_trigger_decision(&self, _mem: &Memory) -> TriggerDecision {
        TriggerDecision::Run
    }
    /// Run over `mem`. Returns a populated [`ExtractionResult`]
    /// including `started_at` / `completed_at` timestamps; the
    /// caller writes the audit row from these.
    fn run<'a>(&'a self, ctx: &'a ExtractionContext<'a>, mem: &'a Memory) -> ExtractionFuture<'a>;

    /// Run this extractor over a batch of memories in one logical
    /// invocation. The classifier tier overrides this to amortise the
    /// model forward pass across rows (single-input model inference
    /// is ~4s on CPU; a batched backbone pass over 8 memories
    /// completes in ~1-2x the single-input cost). Pattern + LLM
    /// extractors don't benefit from batching, so they fall through
    /// to the default impl that sequentially calls [`Self::run`].
    ///
    /// Output is aligned to input order: `result[i]` is the result for
    /// `mems[i]`. An empty `mems` returns an empty `Vec`.
    fn run_batch<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [Memory],
    ) -> Pin<Box<dyn Future<Output = Vec<ExtractionResult>> + Send + 'a>> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(mems.len());
            for m in mems {
                out.push(self.run(ctx, m).await);
            }
            out
        })
    }

    /// Return each input's result and the disposition of every emitted candidate.
    fn run_tracked_batch<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [Memory],
    ) -> Pin<Box<dyn Future<Output = Vec<TrackedProviderResult>> + Send + 'a>> {
        Box::pin(async move {
            self.run_batch(ctx, mems)
                .await
                .into_iter()
                .map(|mut result| {
                    let candidates = std::mem::take(&mut result.items)
                        .into_iter()
                        .enumerate()
                        .map(|(position, item)| (position as u32, Ok(item)))
                        .collect();
                    (result, candidates, ExtractionOverflow::None)
                })
                .collect()
        })
    }

    /// Run a batch with a cooperative classification budget. Results align
    /// with input order. The default runs every input to completion.
    fn run_batch_within<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [Memory],
        _budget: &'a ClassifyBudget,
    ) -> Pin<Box<dyn Future<Output = Vec<BatchRowOutcome>> + Send + 'a>> {
        Box::pin(async move {
            self.run_batch(ctx, mems)
                .await
                .into_iter()
                .map(BatchRowOutcome::Finished)
                .collect()
        })
    }

    /// Run a budgeted batch with row-aligned classifier progress. Other
    /// extractor tiers keep their normal budgeted behavior; the classifier
    /// overrides this seam to resume the supplied per-memory cursors.
    fn run_batch_with_progress<'a>(
        &'a self,
        ctx: &'a ExtractionContext<'a>,
        mems: &'a [Memory],
        budget: &'a ClassifyBudget,
        _progress: &'a [Option<ClassifyProgress>],
    ) -> Pin<Box<dyn Future<Output = Vec<BatchRowOutcome>> + Send + 'a>> {
        self.run_batch_within(ctx, mems, budget)
    }

    /// True iff the underlying capability is actually configured.
    /// Pattern + fully-wired classifier/LLM extractors return true;
    /// the `degraded` variants (missing API key, missing model
    /// files, schema compile failure, …) return false. Used by the
    /// encode response so the renderer can tell operators when 0
    /// statements is a "register a provider key" condition versus a
    /// content-coverage condition.
    fn is_wired(&self) -> bool {
        true
    }
}

/// The outcome for one input of a budgeted extraction batch.
pub enum BatchRowOutcome {
    /// Extraction produced a result for the memory.
    Finished(ExtractionResult),
    /// The budget was spent before classification finished. The memory stays
    /// queued and produces neither a success, a failure, nor an audit row.
    Deferred,
    /// The classifier worker could not serve this batch.
    WorkerUnavailable,
    /// The classifier budget expired after recording a resumable cursor.
    DeferredWithProgress {
        extractor_id: ExtractorId,
        progress: ClassifyProgress,
    },
}

// ---------------------------------------------------------------------------
// Context.
// ---------------------------------------------------------------------------

/// Read-only context handed to every `run` call. Carries the
/// schema version stamped onto outputs and a registry reference
/// for dep lookups.
pub struct ExtractionContext<'a> {
    pub schema_version: u32,
    pub now_unix_nanos: u64,
    pub registry: &'a ExtractorRegistry,
    /// Owning namespace per memory id.
    ///
    /// **Per-memory, not batch-level.** It is tempting to carry one namespace
    /// for the whole batch — the worker does split each drain cycle by
    /// namespace before dispatch — but the LLM tier re-derives the owning
    /// namespace per memory for a reason: `llm_extractor_effective_for` lets
    /// the *system-default* extractor serve every namespace that has not
    /// declared one of its own, so a single sub-batch legitimately spans
    /// several tenants.
    ///
    /// The LLM tier resolves its credential from this, so a batch-level
    /// approximation would bill one tenant's provider key for another
    /// tenant's extraction. Pattern + classifier tiers ignore it.
    ///
    /// `None`, or an absent memory id, resolves to [`SYSTEM_NAMESPACE`].
    pub memory_namespaces: Option<&'a HashMap<MemoryId, String>>,
    /// Items produced by earlier tiers in this cycle, keyed by
    /// memory id. The classifier tier populates this so
    /// the LLM tier can reference canonical entity names in its
    /// prompt without re-extracting. `None` for the first tier in
    /// the pipeline (pattern) and for callers that don't run a
    /// multi-tier pipeline.
    pub prior_tier_items: Option<&'a HashMap<MemoryId, Vec<ExtractedItem>>>,
    /// Bounded inferential context (top-m similar memories + optional
    /// rolling summary) keyed by the memory being extracted. The LLM
    /// tier reads from this map and injects the per-memory context
    /// into its prompt; absent (or absent for a given memory id)
    /// means context-free extraction. Pattern + classifier tiers
    /// ignore this field.
    pub extractor_context: Option<&'a HashMap<MemoryId, ExtractorContext>>,
    /// The active schema's declared entity types, pre-rendered as a prompt
    /// block (`brain_metadata::render_declared_entity_types_block`): one
    /// `- brain:<Name>` bullet per active type. The LLM tier substitutes
    /// this into its `{DECLARED_ENTITY_TYPES}` placeholder so its entity-type
    /// vocabulary tracks the active schema (system core + user
    /// `SCHEMA_UPLOAD`) at runtime. Batch-level (same for every memory).
    /// `None` = no block injected (the placeholder renders empty); pattern +
    /// classifier tiers ignore it.
    pub declared_entity_types: Option<&'a str>,
    /// Per-memory candidate-predicate blocks: for each memory id, the top-K
    /// existing `brain:` predicates nearest that memory's text, pre-rendered
    /// as `- brain:<name>` bullets. The LLM tier looks up its memory here and
    /// substitutes the block into `{CANDIDATE_PREDICATES}` so it reuses this
    /// DB's real relation vocabulary instead of coining a near-duplicate.
    /// Unlike the batch-level schema blocks this is per-memory (it depends on
    /// the memory-text embedding). `None`, or an absent memory id, injects an
    /// empty block; pattern + classifier tiers ignore it.
    pub candidate_predicates: Option<&'a HashMap<MemoryId, String>>,
    /// The active schema's declared statement kinds, pre-rendered as a
    /// prompt block (`brain_metadata::render_declared_kinds_block`): the
    /// six builtin kinds plus any user-declared ones. The LLM tier
    /// substitutes this into its `{DECLARED_KINDS}` placeholder so its
    /// kind taxonomy tracks the active schema at runtime. `None` = no
    /// block injected (the placeholder renders empty); pattern +
    /// classifier tiers ignore it.
    pub declared_kinds: Option<&'a str>,
    /// The active schema's entity-type label set (`brain:<Name>`, id-order),
    /// read fresh each drain cycle. The classifier tier uses this as
    /// its zero-shot label set so a user's `SCHEMA_UPLOAD` adding entity types
    /// reaches the classifier on the next batch — no shard restart. `None`
    /// falls back to the labels baked in at construction; pattern + LLM tiers
    /// ignore it.
    pub entity_type_labels: Option<&'a [String]>,
    /// What the LLM tier needs to reach the sealed response cache for this
    /// batch. `None` caches nothing: the tier asks the model every time.
    /// Pattern + classifier tiers ignore it.
    pub llm_cache: Option<&'a LlmCacheContext<'a>>,
}

/// How the LLM tier addresses and opens a cached provider response.
///
/// A cached response is derived from a memory's text, so it is sealed under
/// that memory's subject data key and keyed by the memory's scope, row and
/// subject. Both halves come from the store the memories' rows live in, never
/// from the request: the row names whose content it is.
pub struct LlmCacheContext<'a> {
    /// Per memory, the scope, row and subject its entry is keyed by.
    ///
    /// A memory with no entry names no subject or has no row, and is not
    /// cached: an entry no subject's erasure could reach is one the engine
    /// declines to create.
    pub keying: &'a HashMap<MemoryId, brain_metadata::LlmCacheKeying>,
    /// The key source of the store those rows live in.
    ///
    /// `Send + Sync` because the context is shared across the futures the
    /// tiers run on.
    pub keys: &'a (dyn brain_metadata::SubjectDataKeys + Send + Sync),
}

impl ExtractionContext<'_> {
    /// Owning namespace for `memory_id`, falling back to [`SYSTEM_NAMESPACE`].
    ///
    /// Centralised so the LLM tier's credential lookup and the worker's
    /// extractor-routing cannot drift apart on what a memory's namespace is.
    #[must_use]
    pub fn namespace_for(&self, memory_id: MemoryId) -> &str {
        self.memory_namespaces
            .and_then(|m| m.get(&memory_id))
            .map_or(SYSTEM_NAMESPACE, String::as_str)
    }
}

// ---------------------------------------------------------------------------
// Result.
// ---------------------------------------------------------------------------

/// Whether a `Failure` result is worth retrying. Tier-agnostic so any
/// tier can classify, though only the LLM tier sets it meaningfully today
/// (pattern/classifier failures are terminal regardless — their rows
/// already committed). The worker reads this to decide a failed memory's
/// fate: a `Transient` (or unclassified) LLM failure keeps the memory
/// queued for a backoff retry so a passing provider outage never
/// permanently drops its grounding; a `Permanent` one is terminal so a
/// bad key / no balance fails loudly instead of looping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExtractionFailureClass {
    /// Not a failure, or a failure carrying no retry signal — treated as
    /// retryable by the worker (retry-with-backoff is bounded and cheap;
    /// dropping a memory's grounding on an unclassified blip is not).
    #[default]
    Unclassified,
    /// The same call could succeed later — retry with backoff.
    Transient,
    /// The call can't succeed as-is — terminal; surface to the operator.
    Permanent,
}

/// One extractor invocation's full output. Whether `items` is
/// populated depends on `status`: `Success` always carries items
/// (possibly empty); the various `Skipped*` and `Failure` variants
/// carry an empty `items` vec.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractionResult {
    pub items: Vec<ExtractedItem>,
    pub status: ExtractionStatus,
    pub status_reason: String,
    /// Set on `Failure` results to drive the worker's retry decision;
    /// `Unclassified` for success / skip / unclassified failures.
    pub failure_class: ExtractionFailureClass,
    pub started_at_unix_nanos: u64,
    pub completed_at_unix_nanos: u64,
    /// Provider spend for this run, in dollar micro-units (1e-6 USD), summed
    /// across every billed call the run made including a schema retry.
    ///
    /// The worker writes it to the run's extraction audit row, where it is tied
    /// to the one memory and extractor that spent it. That audit row is one of
    /// Brain's two durable spend stores — see [`brain_llm::pricing`] for how it
    /// and the `llm_spend` ledger combine into a total.
    ///
    /// The worker also sums it into per-cycle spend accounting and the
    /// `brain_extractor_llm_micro_usd_spent_total` metric.
    pub cost_micro_usd: u64,
}

impl ExtractionResult {
    /// Convenience: an empty result with `Success`. Wall time is
    /// expected to be filled in by callers that wrap `run`. Cost
    /// defaults to `0`; LLM callers chain [`with_cost`](Self::with_cost).
    pub fn success(items: Vec<ExtractedItem>, started_at: u64, completed_at: u64) -> Self {
        Self {
            items,
            status: ExtractionStatus::Success,
            status_reason: String::new(),
            failure_class: ExtractionFailureClass::Unclassified,
            started_at_unix_nanos: started_at,
            completed_at_unix_nanos: completed_at,
            cost_micro_usd: 0,
        }
    }

    pub fn skipped(status: ExtractionStatus, reason: impl Into<String>, at: u64) -> Self {
        Self {
            items: Vec::new(),
            status,
            status_reason: reason.into(),
            failure_class: ExtractionFailureClass::Unclassified,
            started_at_unix_nanos: at,
            completed_at_unix_nanos: at,
            cost_micro_usd: 0,
        }
    }

    pub fn failure(reason: impl Into<String>, started_at: u64, completed_at: u64) -> Self {
        Self {
            items: Vec::new(),
            status: ExtractionStatus::Failure,
            status_reason: reason.into(),
            failure_class: ExtractionFailureClass::Unclassified,
            started_at_unix_nanos: started_at,
            completed_at_unix_nanos: completed_at,
            cost_micro_usd: 0,
        }
    }

    /// Attach the provider cost (micro-USD) this run incurred.
    #[must_use]
    pub fn with_cost(mut self, cost_micro_usd: u64) -> Self {
        self.cost_micro_usd = cost_micro_usd;
        self
    }

    /// Tag a `Failure` with whether it's worth retrying. The LLM tier sets
    /// this from [`brain_llm::LlmError::failure_class`] so the worker can
    /// keep transient failures queued (backoff retry) and terminate
    /// permanent ones (bad key / no balance) loudly.
    #[must_use]
    pub fn with_failure_class(mut self, class: ExtractionFailureClass) -> Self {
        self.failure_class = class;
        self
    }
}

// ---------------------------------------------------------------------------
// Status.
// ---------------------------------------------------------------------------

/// Audit-row status discriminant. Bytes match the `extraction_status` constants
/// in `brain_metadata` and are never reassigned; new variants append. Byte 3
/// carries no variant and is not reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExtractionStatus {
    Success = 1,
    Failure = 2,
    SkippedFilter = 4,
    SkippedDuplicate = 5,
    SkippedDisabled = 6,
}

impl ExtractionStatus {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[must_use]
    pub const fn from_u8(b: u8) -> Option<Self> {
        Some(match b {
            1 => Self::Success,
            2 => Self::Failure,
            4 => Self::SkippedFilter,
            5 => Self::SkippedDuplicate,
            6 => Self::SkippedDisabled,
            _ => return None,
        })
    }
}

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum ExtractorError {
    #[error("regex compilation failed at index {index}: {message}")]
    RegexCompile { index: usize, message: String },

    #[error("resource limit exceeded at pattern {index}: {limit}")]
    ResourceLimit { index: usize, limit: &'static str },

    #[error("extractor declared `pattern` kind but has no patterns")]
    EmptyPatterns,

    #[error("classifier model not found: {id:?}")]
    ModelNotFound { id: String },

    #[error("classifier model fingerprint mismatch at {path}: expected {expected}, got {actual}")]
    ModelIdentityMismatch {
        path: PathBuf,
        expected: &'static str,
        actual: String,
    },

    #[error("feature extraction failed: {reason}")]
    FeatureExtractionFailed { reason: String },

    #[error("inference failed: {reason}")]
    InferenceFailed { reason: String },

    #[error("classifier unavailable ({code}): {reason}")]
    ClassifierUnavailable { code: &'static str, reason: String },

    #[error("output decode failed: {reason}")]
    OutputDecodeFailed { reason: String },

    #[error("trigger evaluation error: {reason}")]
    TriggerEval { reason: String },
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_from_u8_round_trip() {
        for s in [
            ExtractionStatus::Success,
            ExtractionStatus::Failure,
            ExtractionStatus::SkippedFilter,
            ExtractionStatus::SkippedDuplicate,
            ExtractionStatus::SkippedDisabled,
        ] {
            assert_eq!(ExtractionStatus::from_u8(s.as_u8()), Some(s));
        }
        assert_eq!(ExtractionStatus::from_u8(0), None);
        // Byte 3 carries no variant; a row holding it does not decode to a status.
        assert_eq!(ExtractionStatus::from_u8(3), None);
        assert_eq!(ExtractionStatus::from_u8(255), None);
    }

    #[test]
    fn extraction_result_success_builder() {
        let r = ExtractionResult::success(Vec::new(), 10, 20);
        assert_eq!(r.status, ExtractionStatus::Success);
        assert!(r.items.is_empty());
        assert_eq!(r.completed_at_unix_nanos - r.started_at_unix_nanos, 10);
    }

    #[test]
    fn extraction_result_skipped_filter_builder() {
        let r = ExtractionResult::skipped(ExtractionStatus::SkippedFilter, "no match", 42);
        assert_eq!(r.status, ExtractionStatus::SkippedFilter);
        assert_eq!(r.status_reason, "no match");
        assert_eq!(r.started_at_unix_nanos, r.completed_at_unix_nanos);
    }

    #[test]
    fn extraction_result_failure_builder() {
        let r = ExtractionResult::failure("inference oom", 5, 7);
        assert_eq!(r.status, ExtractionStatus::Failure);
        assert!(r.items.is_empty());
    }

    #[test]
    fn extractor_error_messages_carry_position() {
        let e = ExtractorError::RegexCompile {
            index: 2,
            message: "bad".into(),
        };
        let s = e.to_string();
        assert!(s.contains("index 2"));
        assert!(s.contains("bad"));
    }
}
