//! Retrieval query executor.
//!
//! Consumes a `QueryPlan` + a `RetrievalExecutorContext`
//! (Arc handles to the three retrievers plus the `MetadataDb`
//! the filter chain reads), invokes each retriever per its
//! `PlannedRetriever` config, fuses via RRF, applies the
//! post-fusion filter chain, truncates to `limit`, and
//! returns a `QueryResult` with per-retriever latency and
//! outcome metadata for EXPLAIN/TRACE.
//!
//! Independent retrievers fan out concurrently — each
//! `invoke_retriever` call is wrapped in a future and the
//! whole set is driven via a small `join_all_local` helper.
//! The one dependency the executor honours is the memory-
//! anchor graph mode: when `GraphAnchorMode::MemoryFromSemantic`
//! is in the plan, the executor runs semantic eagerly and
//! feeds its top-K into the graph walk. Everything else runs
//! in parallel.
//!
//! Honest characterisation: the retriever traits are still
//! synchronous, so concurrent execution on a single-thread
//! Glommio executor gives **interleaving**, not true
//! parallelism. CPU-bound retrievers (HNSW search) only overlap
//! at task-poll boundaries. I/O-bound retrievers (Tantivy mmap
//! cold reads, redb cold reads) yield to the kernel inside
//! their syscalls and produce real overlap. The structural
//! fan-out is in place either way; the win arrives without
//! a planner / wire change when retrievers grow async I/O.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use brain_core::EntityId;
use brain_index::{
    GraphAnchor, GraphQuery, GraphRetriever, GraphRetrieverConfig, LexicalFilters, LexicalQuery,
    LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItem, RankedItemId,
    SemanticFilters, SemanticFiltersConfigSlot, SemanticQuery, SemanticRetriever,
    SemanticRetrieverConfig, SemanticScope, SpaceVectorSource,
};
use brain_metadata::MetadataDb;
use brain_rerank::RerankService;
use futures_lite::future::poll_fn;

use crate::retrieval::diversity::{mmr_reorder, tokenize, MMR_LAMBDA_LIST, MMR_WINDOW};
use crate::retrieval::filters::{FilterChainStats, FilterError};
use crate::retrieval::fusion::{fuse_rrf, FusedItem};
use crate::retrieval::planner::{
    PreFilterSet, PushdownTarget, QueryPlan, RetrieverConfig, LIST_MAX_TOP_N, MAX_TOP_N,
};
use crate::retrieval::rerank::{rerank_top_n, RerankCandidate, RERANK_TOP_N};
use crate::retrieval::router::{GraphAnchorMode, PerRetrieverWeights, QueryRequest, Retriever};

// ---------------------------------------------------------------------------
// Public types.
// ---------------------------------------------------------------------------

/// What the executor needs beyond a `QueryPlan`. Built from
/// `OpsContext`'s retriever slots in the caller. The three
/// retrievers are mandatory: every spawned shard wires real
/// impls and tests provide mocks.
#[derive(Clone)]
pub struct RetrievalExecutorContext {
    pub semantic: Arc<dyn SemanticRetriever>,
    pub lexical: Arc<dyn LexicalRetriever>,
    pub graph: Arc<dyn GraphRetriever>,
    pub metadata: Arc<MetadataDb>,
    /// Every store the read covers, when it covers more than the caller's
    /// own space: the stores of all the caller's spaces for a namespace-wide
    /// read (architecture §2 keeps each space's rows in its own file). Empty
    /// means `metadata` alone.
    pub stores: Vec<Arc<MetadataDb>>,
    /// The authenticated caller's namespace (tenant) for this request. The
    /// semantic vector lane stamps it onto `SemanticFilters` so the HNSW
    /// visit closure admits only rows belonging to this namespace — the
    /// tenant wall is unconditional and has no widening escape.
    pub caller_namespace: u32,
    /// The authenticated caller's space (app) — the inner wall. Paired
    /// with `caller_namespace` it forms the `(namespace, space)`
    /// scope under which every typed-graph read (entity anchor
    /// resolution, relation-graph expansion) is constrained: a query as
    /// `acme/chatbot` can never anchor on or expand into `acme/research`'s
    /// or `globex`'s typed-graph rows.
    pub caller_space: brain_core::SpaceId,
    /// Read-scope width for this request. `ScopeMode::Space` (the
    /// default) pins every scoped read to the caller's single
    /// `(namespace, space)`. `ScopeMode::Namespace` widens the *space*
    /// half only — the read admits every space the caller owns within its
    /// own namespace (namespace-wide RECALL). The namespace wall is never
    /// relaxed by this: even namespace-wide, a read stays inside the
    /// caller's tenant. Threaded into the graph config and every scoped
    /// post-filter; the semantic lane expresses the same widening by
    /// leaving its `space_ids` filter empty.
    pub scope_mode: brain_metadata::ScopeMode,
    /// Off-core cross-encoder handle for the always-on rerank pass.
    /// When `Some`, the executor reranks the top fused candidates on
    /// every query — there is no per-request opt-in. The forward pass
    /// runs on the service's dedicated thread, so the shard core never
    /// blocks on it. When `None` (the operator set
    /// `config.rerank.enabled = false`, or no model is on disk) the
    /// rerank stage is skipped and RRF order wins. No error either way.
    pub cross_encoder: Option<Arc<RerankService>>,
    /// Per-shard by-slot vector source (the arena), threaded from the
    /// shard's `ExecutorContext`. `Some` on the live read path; `None` in
    /// tests. Handed to the semantic retriever, whose lanes read every
    /// vector from the by-id rows rather than through it. Held as `Rc<dyn _>`
    /// (the arena is `!Send`), which keeps this context `!Send` — already
    /// true of the dispatch path.
    pub space_vectors: Option<std::rc::Rc<dyn SpaceVectorSource>>,
    /// A query vector prepared by an async caller. Supplying it keeps the
    /// synchronous retriever trait free of model work on the shard reactor.
    pub semantic_query: Option<SemanticQuery>,
    /// The namespace knowledge base, probed beside the caller's space (§5):
    /// every lane runs once more against it and its lists join the same
    /// rank fusion. `None` reads the caller's scope alone.
    pub kb: Option<KbScope>,
}

/// The knowledge-base scope of a read: the KB's store and how much its lanes
/// count in the fusion relative to the space's.
#[derive(Clone)]
pub struct KbScope {
    pub store: Arc<MetadataDb>,
    /// Multiplies every KB lane's rank contribution. Positive; a read that
    /// weighs the KB at zero carries no `KbScope` at all.
    pub weight: f32,
}

impl RetrievalExecutorContext {
    /// The stores this read covers, the caller's own first.
    #[must_use]
    pub fn read_stores(&self) -> Vec<&MetadataDb> {
        let mut stores: Vec<&MetadataDb> = vec![self.metadata.as_ref()];
        stores.extend(
            self.stores
                .iter()
                .chain(self.kb.iter().map(|kb| &kb.store))
                .filter(|s| !Arc::ptr_eq(s, &self.metadata))
                .map(AsRef::as_ref),
        );
        stores
    }

    /// Whether a row owned by `(namespace_id, space)` is inside this read:
    /// the caller's scope, or — when the read includes it — the namespace
    /// knowledge base of the caller's own namespace.
    #[must_use]
    pub fn admits_row(&self, namespace_id: u32, space: &[u8; 16]) -> bool {
        self.caller_scope()
            .admits(namespace_id, space, self.scope_mode)
            || (self.kb.is_some()
                && namespace_id == self.caller_namespace
                && *space == <[u8; 16]>::from(brain_core::SpaceId::KB))
    }

    /// The caller's `(namespace, space)` scope — the unconditional
    /// wall threaded into every typed-graph read on the retrieval path.
    #[must_use]
    pub fn caller_scope(&self) -> brain_metadata::RowScope {
        brain_metadata::RowScope::from_bytes(self.caller_namespace, self.caller_space.into())
    }
}

/// Final retrieval-query result.
#[derive(Debug, Clone)]
pub struct QueryResult {
    pub items: Vec<FusedItem>,
    pub metadata: QueryMetadata,
}

/// One entry of [`QueryMetadata::fusion_breakdown`]: a fused item's id,
/// its fused score, and the per-lane raw score of each retriever that
/// contributed to it.
pub type FusionBreakdownEntry = (RankedItemId, f64, Vec<(Retriever, f32)>);

/// Per-execution observability data — surfaces in EXPLAIN/TRACE.
/// Operators read this to see which retriever was slow, which filter
/// narrowed results most, total wall-time, etc.
///
/// The `retriever_candidates`, `fusion_breakdown`, `rerank_before_order`
/// and `rerank_after_order` fields are the opt-in full-detail trace:
/// they carry real per-item data (not just counts) but are only
/// populated when `execute`/`execute_once` is called with
/// `trace_detail = true`. On the default (`false`) fast path every one
/// of them stays an empty `Vec` and nothing extra is allocated or
/// cloned — the data they would hold (raw retriever hits, fused
/// contributions, rerank order) is already computed unconditionally
/// elsewhere in the pipeline; `trace_detail` only gates whether it gets
/// copied into `QueryMetadata` for a caller to inspect.
#[derive(Debug, Clone, Default)]
pub struct QueryMetadata {
    pub retriever_latencies_ms: Vec<(Retriever, f64)>,
    pub retriever_outcomes: Vec<RetrieverOutcome>,
    pub retriever_total_results: Vec<(Retriever, usize)>,
    pub filter_stats: FilterChainStats,
    pub total_latency_ms: f64,
    /// The plan's configured RRF smoothing constant used for this execution.
    pub effective_fusion_k: u32,
    /// Outcome of the always-on cross-encoder rerank stage. `None`
    /// means the cross-encoder isn't loaded on this shard (operator
    /// opted out, or no model on disk) so the result is RRF-only.
    pub rerank: Option<RerankOutcome>,
    /// Each retriever lane's raw `(id, score)` candidates, in that
    /// lane's own rank order (best first), captured just before fusion
    /// consumes them — i.e. after PRF / graph-expansion lane merging,
    /// so this reflects exactly what `fuse_rrf` received. Full-detail
    /// trace only (`trace_detail = true`); empty otherwise.
    pub retriever_candidates: Vec<(Retriever, Vec<(RankedItemId, f32)>)>,
    /// Per-fused-item breakdown, in fusion order (highest fused score
    /// first), from right after `fuse_rrf` runs — before the post-fusion
    /// filter chain or rerank touch the list. Each entry is `(id,
    /// fused_score, per_lane_component_scores)`, where the per-lane
    /// scores are that item's raw score in each retriever lane that
    /// contributed to it. Full-detail trace only; empty otherwise.
    pub fusion_breakdown: Vec<FusionBreakdownEntry>,
    /// The post-filter, pre-rerank id order, captured immediately
    /// before the rerank stage runs. Full-detail trace only, and only
    /// when the cross-encoder is loaded (the stage that would reorder
    /// anything); empty otherwise.
    pub rerank_before_order: Vec<RankedItemId>,
    /// The id order right after the rerank stage returns (before the
    /// list/diversity reorder or the final `limit` truncation). Pairs
    /// with `rerank_before_order` so a caller can see exactly what
    /// the cross-encoder moved. Full-detail trace only; empty
    /// otherwise.
    pub rerank_after_order: Vec<RankedItemId>,
}

/// What the rerank stage did. Surfaces in trace output so callers
/// can see whether the cross-encoder re-sorted the fused list. Only
/// produced when the cross-encoder is loaded; a shard with rerank
/// disabled leaves `QueryMetadata.rerank` as `None`.
#[derive(Debug, Clone, PartialEq)]
pub enum RerankOutcome {
    /// Cross-encoder ran and re-sorted the fused list.
    Applied { candidates: usize, latency_ms: f64 },
    /// Cross-encoder is loaded but the fused list had no candidates
    /// with fetchable text (no query text, tombstoned mid-query, or
    /// non-memory variants only). RRF order returned unchanged.
    SkippedNoCandidates,
}

#[derive(Debug, Clone)]
pub struct RetrieverOutcome {
    pub retriever: Retriever,
    pub status: RetrieverStatus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetrieverStatus {
    Success,
    /// Skipped because the request didn't have the right
    /// signal for this retriever (e.g. graph w/o anchor).
    /// `&'static str` reason surfaces in TRACE.
    Skipped(&'static str),
    /// Took longer than `config.timeout_ms`. Items still
    /// included; warn-logged. Hard cancellation deferred.
    Timeout,
    /// Retriever returned `Err(...)`. Items dropped from
    /// fusion; warn-logged. Other retrievers still
    /// contribute.
    Failure(String),
}

#[derive(Debug, thiserror::Error)]
pub enum ExecutionError {
    #[error("filter chain: {0}")]
    Filter(#[from] FilterError),
    #[error("recency ranking: {0}")]
    Recency(#[from] crate::retrieval::recency::RecencyError),
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------

/// Run a plan, with one optional dynamic-k deepening pass.
///
/// The first pass runs at the planner's per-class `top_n`. If its
/// post-filter survivor pool comes back below the caller's `limit`
/// **and** at least one retriever returned a full page (its candidate
/// cap was the binding constraint, so deeper retrieval can surface
/// more) **and** the initial depth was below the per-class ceiling, the
/// executor re-runs once at the ceiling and keeps whichever pass
/// yielded more results. Recall-additive by construction: it fires only
/// when the shallow pass would otherwise under-fill the request, so it
/// can never trade away a hit the shallow pass already found. The cost
/// is one extra fan-out, bounded to the under-recall case.
///
/// `trace_detail` mirrors how `include_statements` is already threaded
/// through this function: `false` (the default) is the fast path with
/// zero extra per-item collection; `true` additionally populates the
/// full-detail fields on the returned `QueryResult.metadata` (see
/// [`QueryMetadata`]) for callers that opted into a detailed trace.
pub async fn execute(
    plan: &QueryPlan,
    request: &QueryRequest,
    include_statements: bool,
    trace_detail: bool,
    ctx: &RetrievalExecutorContext,
) -> Result<QueryResult, ExecutionError> {
    // Cue→anchor: when the router left a blind memory-from-semantic graph
    // lane and the query names exactly one known entity, upgrade that
    // lane to an entity-anchored walk seeded from the resolved subject.
    // Returns a rewritten plan only when resolution succeeds; otherwise
    // the original plan stands.
    let rewritten = resolve_cue_anchor(plan, request, ctx);
    let plan = rewritten.as_ref().unwrap_or(plan);

    let result = execute_once(plan, request, include_statements, trace_detail, ctx).await?;

    let ceiling = if plan.routing.list_intent {
        LIST_MAX_TOP_N
    } else {
        MAX_TOP_N
    };
    // A retriever that returned at least its `top_n` page hit the cap —
    // deeper retrieval may yield more. One that returned fewer has
    // exhausted what the index holds for this query, so deepening it is
    // wasted work. `retriever_total_results` is built in plan order.
    let saturated = plan
        .retrievers
        .iter()
        .zip(result.metadata.retriever_total_results.iter())
        .any(|(r, (_retriever, total))| r.top_n > 0 && *total >= r.top_n);
    let under_target = plan.limit > 0 && (result.items.len() as u32) < plan.limit;
    let room_to_deepen = plan.retrievers.iter().any(|r| r.top_n < ceiling);

    if under_target && saturated && room_to_deepen {
        let mut deepened = plan.clone();
        for r in &mut deepened.retrievers {
            r.top_n = ceiling;
            // Raise HNSW exploration to match the deeper page — a
            // semantic top_k above ef_search would silently under-return.
            if let RetrieverConfig::Semantic { ef_search, .. } = &mut r.config {
                *ef_search = (*ef_search).max(ceiling);
            }
        }
        let retry = execute_once(&deepened, request, include_statements, trace_detail, ctx).await?;
        // Union the two passes rather than swapping wholesale. The passes
        // can rank shared hits differently as lane candidates change, and
        // `retry` is truncated to `limit` — a shallow survivor past `limit`
        // under the deep ordering would be dropped even though `retry` is
        // longer. Unioning keeps every shallow hit while filling the rest
        // with the deeper pass, honouring the recall-additive invariant.
        return Ok(union_deepened(result, retry, plan.limit as usize));
    }

    Ok(result)
}

/// Merge a shallow-pass result with a deeper-pass result so the deepening
/// can never drop a hit the shallow pass already surfaced.
///
/// Invariant on entry: `shallow.items.len() < limit` (the deepening only
/// runs when the shallow pass under-filled the request), so every shallow
/// hit fits within `limit` alongside some deep-only fill.
///
/// The result preserves the deep pass's ordering for the items it keeps,
/// then appends any shallow-only survivors the deep truncation dropped.
/// Deep-only items past the remaining budget are cut first — never a
/// shallow hit. Deterministic given deterministic input passes; the deep
/// pass's metadata is retained (it reflects the richer execution).
fn union_deepened(shallow: QueryResult, deep: QueryResult, limit: usize) -> QueryResult {
    if limit == 0 {
        return deep;
    }
    let shallow_ids: std::collections::HashSet<RankedItemId> =
        shallow.items.iter().map(|f| f.id).collect();
    // Reserve one slot per shallow hit; the rest is available to deep-only
    // items, in deep order. `shallow_ids.len() < limit` by the entry
    // invariant, so this budget is at least 1.
    let deep_only_budget = limit.saturating_sub(shallow_ids.len());

    let mut out: Vec<FusedItem> = Vec::with_capacity(limit);
    let mut seen: std::collections::HashSet<RankedItemId> = std::collections::HashSet::new();
    let mut deep_only_used = 0usize;
    for item in deep.items {
        if shallow_ids.contains(&item.id) {
            // A shallow hit that the deep pass also surfaced — always keep,
            // in the deep pass's (rank-appropriate) position.
            seen.insert(item.id);
            out.push(item);
        } else if deep_only_used < deep_only_budget {
            deep_only_used += 1;
            seen.insert(item.id);
            out.push(item);
        }
        // else: deep-only beyond budget — drop to reserve room for the
        // shallow-only survivors appended below.
    }
    // Append shallow hits the deep pass dropped, preserving shallow order.
    for item in shallow.items {
        if !seen.contains(&item.id) {
            out.push(item);
        }
    }

    let mut metadata = deep.metadata;
    metadata.filter_stats.after_limit = out.len() as u32;
    QueryResult {
        items: out,
        metadata,
    }
}

/// Try to upgrade a blind memory-from-semantic graph lane to an
/// entity-anchored walk by resolving the query's named subject.
///
/// Fires only when (a) the caller gave no explicit `entity_anchor`,
/// (b) the plan has a `MemoryFromSemantic` graph lane to upgrade, and
/// (c) the query text names **exactly one** entity that resolves by
/// exact canonical name. Two distinct named entities, an unresolvable
/// cue, or any resolution error all fall back to the original plan — a
/// noisy guess is worse than the existing semantic-seeded walk, so the
/// bar to switch is unambiguous single-subject resolution. Returns the
/// rewritten plan, or `None` to keep the original.
fn resolve_cue_anchor(
    plan: &QueryPlan,
    request: &QueryRequest,
    ctx: &RetrievalExecutorContext,
) -> Option<QueryPlan> {
    if request.entity_anchor.is_some() {
        return None;
    }
    let text = request.text.as_deref()?;
    let has_blind_graph = plan.retrievers.iter().any(|r| {
        matches!(
            &r.config,
            RetrieverConfig::Graph {
                anchor_mode: GraphAnchorMode::MemoryFromSemantic,
                ..
            }
        )
    });
    if !has_blind_graph {
        return None;
    }

    let cues = crate::retrieval::router::entity_cue_candidates(text);
    if cues.is_empty() {
        return None;
    }
    let rtxn = ctx.metadata.read_txn().ok()?;
    let keys = ctx.metadata.entity_keys().ok()?;
    let mut resolved: Option<EntityId> = None;
    for cue in &cues {
        let ids = brain_metadata::entity_resolve_canonical_all_types(
            &rtxn,
            keys,
            ctx.caller_scope(),
            cue,
        )
        .ok()?;
        for id in ids {
            match resolved {
                None => resolved = Some(id),
                Some(prev) if prev == id => {}
                // A second distinct entity — the query names more than
                // one subject. A single-anchor walk can't honour both,
                // so fall back rather than pick arbitrarily.
                Some(_) => return None,
            }
        }
    }
    let eid = resolved?;

    let mut p = plan.clone();
    for r in &mut p.retrievers {
        if let RetrieverConfig::Graph { anchor_mode, .. } = &mut r.config {
            if matches!(anchor_mode, GraphAnchorMode::MemoryFromSemantic) {
                *anchor_mode = GraphAnchorMode::MemoryFromEntityCue(eid);
            }
        }
    }
    Some(p)
}

/// Run a plan end-to-end. Returns the fused-then-filtered
/// result plus metadata.
///
/// Independent retrievers fan out concurrently. The one
/// exception is the memory-anchor graph mode: when the
/// schemaless retrieval path selects graph without an entity
/// anchor, the executor must run semantic first and feed its
/// top-K memory ids into the graph walk. We detect this
/// up-front, run semantic eagerly, stash its output, and let
/// the fan-out reuse it instead of re-invoking.
async fn execute_once(
    plan: &QueryPlan,
    request: &QueryRequest,
    include_statements: bool,
    trace_detail: bool,
    ctx: &RetrievalExecutorContext,
) -> Result<QueryResult, ExecutionError> {
    let total_started = Instant::now();

    // Pre-run semantic if graph depends on it. Without this the
    // fan-out would invoke graph with no anchors and either skip
    // or error.
    let needs_semantic_first = plan.retrievers.iter().any(|r| {
        matches!(
            &r.config,
            RetrieverConfig::Graph {
                anchor_mode: GraphAnchorMode::MemoryFromSemantic,
                ..
            }
        )
    });
    let pre_semantic_planned = if needs_semantic_first {
        plan.retrievers
            .iter()
            .find(|r| r.retriever == Retriever::Semantic)
            .cloned()
    } else {
        None
    };
    let mut cached_semantic: Option<Vec<RankedItem>> = None;
    let mut pre_semantic_latency_ms: f64 = 0.0;
    let mut pre_semantic_invocation: Option<Result<Vec<RankedItem>, RetrieverInvocationError>> =
        None;
    if let Some(sem) = &pre_semantic_planned {
        let started = Instant::now();
        let invocation = invoke_retriever(sem, request, ctx, None, include_statements);
        pre_semantic_latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        if let Ok(items) = &invocation {
            cached_semantic = Some(items.clone());
        }
        pre_semantic_invocation = Some(invocation);
    }

    // Build one future per planned retriever. Each future
    // returns `(index, elapsed_ms, invocation)` so we can
    // rebuild the per-retriever bookkeeping in plan order
    // after the fan-out.
    //
    // For the semantic-reuse case (semantic already ran
    // eagerly) the corresponding future returns the cached
    // result with the eager-run latency attribution intact —
    // no second HNSW search.
    type FanoutFut<'a> = Pin<
        Box<
            dyn Future<
                    Output = (
                        usize,
                        f64,
                        Result<Vec<RankedItem>, RetrieverInvocationError>,
                    ),
                > + 'a,
        >,
    >;
    let mut futures: Vec<FanoutFut<'_>> = Vec::with_capacity(plan.retrievers.len());
    for (idx, planned) in plan.retrievers.iter().enumerate() {
        if planned.retriever == Retriever::Semantic && pre_semantic_invocation.is_some() {
            let invocation = pre_semantic_invocation
                .take()
                .expect("invariant: guarded by is_some check above");
            let elapsed_ms = pre_semantic_latency_ms;
            futures.push(Box::pin(async move { (idx, elapsed_ms, invocation) }));
            continue;
        }
        let pre_anchors = if planned.retriever == Retriever::Graph
            && matches!(
                &planned.config,
                RetrieverConfig::Graph {
                    anchor_mode: GraphAnchorMode::MemoryFromSemantic,
                    ..
                }
            ) {
            cached_semantic.as_deref()
        } else {
            None
        };
        futures.push(Box::pin(async move {
            let started = Instant::now();
            let invocation =
                invoke_retriever(planned, request, ctx, pre_anchors, include_statements);
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            (idx, elapsed_ms, invocation)
        }));
    }

    let mut fanout_results = join_all_local(futures).await;
    // `join_all_local` preserves submission order, but sort
    // defensively so any future shuffling stays correct.
    fanout_results.sort_by_key(|(idx, _, _)| *idx);

    // Rebuild per-retriever bookkeeping in plan order.
    let mut outputs: Vec<(Retriever, Vec<RankedItem>)> = Vec::new();
    let mut latencies: Vec<(Retriever, f64)> = Vec::with_capacity(plan.retrievers.len());
    let mut outcomes: Vec<RetrieverOutcome> = Vec::with_capacity(plan.retrievers.len());
    let mut totals: Vec<(Retriever, usize)> = Vec::with_capacity(plan.retrievers.len());
    for (idx, elapsed_ms, invocation) in fanout_results {
        let planned = &plan.retrievers[idx];
        latencies.push((planned.retriever, elapsed_ms));
        match invocation {
            Ok(items) => {
                totals.push((planned.retriever, items.len()));
                let status = if elapsed_ms > f64::from(timeout_ms(&planned.config)) {
                    tracing::warn!(
                        target: "brain_planner::executor",
                        retriever = ?planned.retriever,
                        elapsed_ms,
                        budget_ms = timeout_ms(&planned.config),
                        "retriever exceeded soft timeout",
                    );
                    RetrieverStatus::Timeout
                } else {
                    RetrieverStatus::Success
                };
                outcomes.push(RetrieverOutcome {
                    retriever: planned.retriever,
                    status,
                });
                outputs.push((planned.retriever, items));
            }
            Err(RetrieverInvocationError::Skipped(reason)) => {
                totals.push((planned.retriever, 0));
                outcomes.push(RetrieverOutcome {
                    retriever: planned.retriever,
                    status: RetrieverStatus::Skipped(reason),
                });
            }
            Err(RetrieverInvocationError::Failure(msg)) => {
                tracing::warn!(
                    target: "brain_planner::executor",
                    retriever = ?planned.retriever,
                    error = %msg,
                    "retriever failed; continuing with partial results",
                );
                totals.push((planned.retriever, 0));
                outcomes.push(RetrieverOutcome {
                    retriever: planned.retriever,
                    status: RetrieverStatus::Failure(msg),
                });
            }
        }
    }

    // Lexical-lane PROVENANCE tracking for the PRF pass. PRF MERGES its
    // hits into the lexical lane, so after it fusion can no longer tell a
    // genuine query-term match from a derived one. That distinction is
    // load-bearing for honest abstention: a PRF hit is the SEMANTIC
    // top-hits' own terms echoed back (circular — not independent
    // evidence). Snapshot the bare-query lexical id-set so
    // `correct_derived_lexical` (below, post-fusion) can drop the echo tags.
    // Graph expansion does NOT need snapshotting: it routes its hits into
    // the GRAPH lane (see `maybe_apply_graph_expansion`), so those hits are
    // tagged Graph by fusion directly and never enter the lexical lane.
    let orig_lex_ids: std::collections::HashSet<RankedItemId> = outputs
        .iter()
        .find(|(r, _)| *r == Retriever::Lexical)
        .map(|(_, v)| v.iter().map(|i| i.id).collect())
        .unwrap_or_default();

    // Non-LLM read-time query expansion (pseudo-relevance feedback) for
    // the lexical lane. Fires only on low-specificity queries, where the
    // bare BM25 term set is too thin to bridge the query↔memory phrasing
    // gap. Pure local index math — harvests topical terms from the top
    // hits and re-probes lexical. Fail-open: leaves `outputs` untouched
    // on any miss, so it can never regress a hit the bare pass found.
    maybe_apply_lexical_prf(&mut outputs, plan, request, ctx, include_statements);

    // Read-side multi-hop: walk the typed graph N hops from the cue's anchor
    // and inject the connected entities' names as an independent GRAPH lane,
    // so a question that names neither the bridge nor the answer entity
    // ("Niraj's manager") still reaches the answer doc ("Meera … Infosys").
    // Pure graph + tantivy + RRF; no read-side LLM, no client knowledge of
    // the graph.
    let graph_expanded =
        maybe_apply_graph_expansion(&mut outputs, plan, request, ctx, include_statements);

    // The caller's configured k reaches fusion through the plan.
    let fusion_k = plan.fusion.k;
    // NOTE: the graph-expansion lane is intentionally NOT down-weighted. It is
    // the load-bearing mechanism for entity-terminal multi-hop ("Niraj's
    // manager's former employer's city" → Infosys → Bangalore): those answer
    // docs surface ONLY through the expansion lane, so reducing its weight trades
    // the multi-hop recall away. Taming the single-hop noise it can add (a
    // neighbour doc edging out a direct hit) without losing multi-hop needs a
    // signal the bare lanes don't carry — i.e. cross-encoder rerank, which is a
    // deploy-time gate — not a fusion-weight cut here.
    let _ = graph_expanded;

    // Full-detail trace: snapshot each lane's raw candidates exactly as
    // `fuse_rrf` is about to consume them (post PRF / graph-expansion
    // merge). `outputs` is only borrowed by `fuse`, so this clone (when
    // requested) doesn't disturb the fan-out below it. `false` skips
    // this entirely — no allocation on the fast path.
    let retriever_candidates: Vec<(Retriever, Vec<(RankedItemId, f32)>)> = if trace_detail {
        outputs
            .iter()
            .map(|(r, items)| (*r, items.iter().map(|i| (i.id, i.score)).collect()))
            .collect()
    } else {
        Vec::new()
    };

    let mut fused = fuse_rrf(&outputs, fusion_k, &plan.fusion.weights);
    // The knowledge base's lanes join the same fusion (§5): each lane's KB
    // list is ranked on its own and contributes by rank, scaled by the KB
    // weight, so a KB hit competes lane by lane before any top-K cut.
    if let Some(kb) = &ctx.kb {
        let kb_outputs = kb_lane_outputs(plan, request, ctx, kb, include_statements);
        let w = &plan.fusion.weights;
        let scaled = PerRetrieverWeights {
            semantic: w.semantic * kb.weight,
            lexical: w.lexical * kb.weight,
            graph: w.graph * kb.weight,
            temporal: w.temporal,
        };
        fused = merge_fused(fused, fuse_rrf(&kb_outputs, fusion_k, &scaled));
    }
    // Correct derived-lexical provenance before anything downstream (trace,
    // filter, rerank, and the caller's corroboration/abstention) consumes it.
    // Edits only `contributing` (the lane tags); `fused_score` is untouched, so
    // recall/ranking from PRF and graph-expansion is preserved.
    correct_derived_lexical(&mut fused, &orig_lex_ids);
    let fused_len = fused.len();

    // Full-detail trace: per-fused-item lane breakdown, captured right
    // after fusion and before the filter chain / rerank consume the
    // list. `FusedItem.contributing` is always computed by `fuse_rrf`
    // regardless of `trace_detail` (it's not new work); this just
    // copies it into `QueryMetadata` when a caller asked for it.
    let fusion_breakdown: Vec<FusionBreakdownEntry> = if trace_detail {
        fused
            .iter()
            .map(|f| {
                (
                    f.id,
                    f.fused_score,
                    f.contributing
                        .iter()
                        .map(|c| (c.retriever, c.raw_score))
                        .collect(),
                )
            })
            .collect()
    } else {
        Vec::new()
    };

    // Per-candidate fusion breakdown for deep diagnosis: which
    // retrievers brought each top hit in, at what rank and raw score.
    if tracing::enabled!(tracing::Level::DEBUG) {
        for (i, f) in fused.iter().take(8).enumerate() {
            let contribs: Vec<String> = f
                .contributing
                .iter()
                .map(|c| format!("{:?}#{}={:.3}", c.retriever, c.rank, c.raw_score))
                .collect();
            tracing::debug!(
                target: "brain_planner::executor",
                rank = i + 1,
                id = ?f.id,
                fused_score = f.fused_score,
                contributions = %contribs.join(" "),
                "fused candidate",
            );
        }
    }

    // Read pipeline order: filter the fused set BEFORE rerank. Reranking
    // first would spend the cross-encoder window on tombstoned/superseded
    // items and could push a valid hit out of the window behind junk that
    // is about to be dropped. Filter WITHOUT the final limit cut (pass 0),
    // rerank the survivors, then truncate to `limit` — applying the limit
    // before rerank would collapse the rerank window whenever `limit` is
    // smaller than it.
    let read_stores = ctx.read_stores();
    let (mut filtered, mut filter_stats) = crate::retrieval::filters::apply_filter_chain_across(
        fused,
        &plan.post_filters,
        &read_stores,
        0,
        trace_detail,
    )?;

    // Recency ranking (soft, additive, RRF-scale). Only when the query
    // carries a temporal signal — a temporal expression / explicit time
    // filter (`temporal_pushdown`) or an `as_of` anchor — so timeless
    // facts aren't penalised for being old. Reference point is the
    // `as_of` anchor when set, else wall-clock now. Folded into
    // `fused_score` BEFORE rerank so a fresh hit both enters the rerank
    // window and carries its recency into the rerank blend.
    let as_of = plan.post_filters.as_of_record_time_unix_nanos;
    if plan.routing.temporal_pushdown || as_of.is_some() {
        let reference_time = as_of.unwrap_or_else(now_unix_nanos);
        // The recency term uses the configured fusion k so its top-rank
        // vote, `1 / (k + 1)`, matches the per-retriever contribution scale.
        crate::retrieval::recency::apply_recency_boost_across(
            &mut filtered,
            &read_stores,
            reference_time,
            plan.fusion.weights.temporal,
            fusion_k,
        )?;
    }

    // Full-detail trace: the id order the rerank stage is about to
    // receive. Only worth capturing when the cross-encoder is loaded
    // (the branch below actually runs the stage); otherwise there's
    // nothing to compare a "before" order against.
    let rerank_before_order: Vec<RankedItemId> = if trace_detail && ctx.cross_encoder.is_some() {
        filtered.iter().map(|f| f.id).collect()
    } else {
        Vec::new()
    };

    // Rerank is always-on: the stage fires whenever the shard has a
    // cross-encoder loaded, regardless of any request field. When
    // the operator disabled the load (`cross_encoder` is `None`),
    // the result is RRF-only with no error.
    let (reranked, rerank_outcome) = if ctx.cross_encoder.is_some() {
        rerank_stage(filtered, request, ctx).await
    } else {
        (filtered, None)
    };

    // Full-detail trace: the id order right after the rerank stage
    // returned, before diversity/limit touch it further.
    let rerank_after_order: Vec<RankedItemId> = if trace_detail && ctx.cross_encoder.is_some() {
        reranked.iter().map(|f| f.id).collect()
    } else {
        Vec::new()
    };

    // Merge / diversity stage — internal, router-decided. Runs only when
    // the router detected list/aggregation intent (a set question), so a
    // single-answer query is never re-ordered. Spreads near-duplicate
    // members across the head before the caller's `top_k` cut, so a list
    // result is distinct items rather than paraphrases of the top one.
    let mut items = reranked;
    if plan.routing.list_intent {
        apply_diversity(&mut items, ctx);
    }

    if plan.limit > 0 && items.len() > plan.limit as usize {
        // Full-detail trace: snapshot exactly which ids this truncation
        // drops. `apply_filter_chain` above ran with `limit=0` (so rerank
        // could see the full filtered set) — its own dead `dropped_by_limit`
        // capture never fires on this path, so this is the one place the
        // real limit cut needs to record what it removed.
        if trace_detail {
            filter_stats.dropped_by_limit =
                items[plan.limit as usize..].iter().map(|f| f.id).collect();
        }
        items.truncate(plan.limit as usize);
    }
    filter_stats.after_limit = items.len() as u32;

    let total_latency_ms = total_started.elapsed().as_secs_f64() * 1000.0;

    // One-line recall summary. Counts where candidates came from and
    // where they survived to, so an empty/odd result is attributable
    // to a specific stage (retriever returned 0, fusion, or a filter).
    tracing::info!(
        target: "brain_planner::executor",
        query = request.text.as_deref().unwrap_or(""),
        class = ?plan.routing.query_class,
        fusion = "rrf",
        per_retriever = ?totals,
        outcomes = ?outcomes,
        fused = fused_len,
        filter = %format!(
            "before={} type={} temporal={} conf={} tomb={} sup={} limit={}",
            filter_stats.before,
            filter_stats.after_type,
            filter_stats.after_temporal,
            filter_stats.after_confidence,
            filter_stats.after_tombstone,
            filter_stats.after_supersession,
            filter_stats.after_limit,
        ),
        returned = items.len(),
        latency_ms = total_latency_ms,
        "recall executed",
    );

    Ok(QueryResult {
        items,
        metadata: QueryMetadata {
            retriever_latencies_ms: latencies,
            retriever_outcomes: outcomes,
            retriever_total_results: totals,
            filter_stats,
            total_latency_ms,
            effective_fusion_k: fusion_k,
            rerank: rerank_outcome,
            retriever_candidates,
            fusion_breakdown,
            rerank_before_order,
            rerank_after_order,
        },
    })
}

/// Run the cross-encoder rerank pass over the head of the fused
/// list. Fetches text for each in-window memory hit from the
/// per-shard `texts` table, scores the pairs on the off-core rerank
/// service (the shard core is parked, not blocked, while the model
/// runs), then delegates the re-sort to `rerank::rerank_top_n`.
/// Returns the (possibly re-ordered) fused list plus an outcome tag
/// for `QueryMetadata`.
async fn rerank_stage(
    fused: Vec<FusedItem>,
    request: &QueryRequest,
    ctx: &RetrievalExecutorContext,
) -> (Vec<FusedItem>, Option<RerankOutcome>) {
    // Only reached when `ctx.cross_encoder` is `Some` (the caller in
    // `execute` gates on it), so the service is guaranteed present.
    let Some(service) = ctx.cross_encoder.as_ref() else {
        return (fused, None);
    };
    let Some(query) = request.text.as_deref() else {
        // No query text → rerank has no `query` half of the pair.
        // Treat as "no candidates".
        return (fused, Some(RerankOutcome::SkippedNoCandidates));
    };

    // Walk the head of the fused list collecting memory hits up to
    // RERANK_TOP_N; fetch their text in a single read transaction.
    let head_ids: Vec<brain_core::MemoryId> = fused
        .iter()
        .take(RERANK_TOP_N)
        .filter_map(|item| match item.id {
            RankedItemId::Memory(m) => Some(m),
            _ => None,
        })
        .collect();

    if head_ids.is_empty() {
        return (fused, Some(RerankOutcome::SkippedNoCandidates));
    }

    let candidates = match fetch_texts(&head_ids, ctx) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(
                target: "brain_planner::executor",
                error = %e,
                "rerank text fetch failed; returning RRF-only ranking",
            );
            return (fused, Some(RerankOutcome::SkippedNoCandidates));
        }
    };
    if candidates.is_empty() {
        return (fused, Some(RerankOutcome::SkippedNoCandidates));
    }

    let candidate_count = candidates.len();
    let started = std::time::Instant::now();
    let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
    // Score off-core: `score_pairs` parks this task on the reply
    // channel while the worker thread runs the forward pass, so the
    // shard keeps serving other requests meanwhile.
    let scores = match service.score_pairs(query, &texts).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(
                target: "brain_planner::executor",
                error = %e,
                "cross-encoder scoring failed; returning RRF-only ranking",
            );
            return (fused, Some(RerankOutcome::SkippedNoCandidates));
        }
    };
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    // Capture the pre-rerank head before `fused` is consumed by the
    // re-sort. `head_ids` is exactly the RRF-order head fed to the
    // cross-encoder.
    let pre_head: Vec<u128> = head_ids.iter().map(|m| m.raw()).collect();
    let reranked = rerank_top_n(&scores, fused, &candidates);

    // Stage journal (R6 rerank). This is the one read stage logged
    // nowhere else — neither the wire trace nor any other log exposes the
    // ordering. Emit pre/post head ids so the eval probe can see whether
    // the cross-encoder actually reordered the list or merely confirmed
    // RRF. Guarded so prod (stage target off) pays no allocation.
    if tracing::enabled!(target: "brain_debug::stage", tracing::Level::DEBUG) {
        let post_head: Vec<u128> = reranked
            .iter()
            .take(RERANK_TOP_N)
            .filter_map(|item| match item.id {
                RankedItemId::Memory(m) => Some(m.raw()),
                _ => None,
            })
            .collect();
        tracing::debug!(
            target: "brain_debug::stage",
            stage = "R6_rerank",
            candidates = candidate_count,
            latency_ms,
            pre_head = ?pre_head,
            post_head = ?post_head,
            reordered = (pre_head != post_head),
            "read stage: cross-encoder rerank applied",
        );
    }

    (
        reranked,
        Some(RerankOutcome::Applied {
            candidates: candidate_count,
            latency_ms,
        }),
    )
}

/// Fetch text for each `MemoryId` in `ids` from the per-shard
/// `texts` table, opening each payload under its own subject's data key.
///
/// A memory that never had text, or whose row is gone mid-query, is skipped
/// and the returned `Vec` may be shorter than `ids.len()`; order is
/// preserved. A text that exists and does not open is an error, not a skip:
/// a destroyed subject key must not read as a candidate that happened to
/// carry no text.
fn fetch_texts(
    ids: &[brain_core::MemoryId],
    ctx: &RetrievalExecutorContext,
) -> Result<Vec<RerankCandidate>, String> {
    let stores = ctx.read_stores();
    let mut out: Vec<RerankCandidate> = Vec::with_capacity(ids.len());
    // Each candidate's text is read from the store holding its row: one per
    // space for a namespace-wide read. Order follows `ids`.
    let mut by_store: Vec<Vec<(usize, brain_core::MemoryId)>> = vec![Vec::new(); stores.len()];
    for (position, id) in ids.iter().enumerate() {
        let store = crate::retrieval::filters::store_holding(&RankedItemId::Memory(*id), &stores);
        by_store[store].push((position, *id));
    }
    let mut found: Vec<(usize, RerankCandidate)> = Vec::new();
    for (store, members) in stores.iter().zip(by_store) {
        if members.is_empty() {
            continue;
        }
        let member_ids: Vec<brain_core::MemoryId> = members.iter().map(|(_, id)| *id).collect();
        let texts = fetch_texts_in(&member_ids, store, ctx)?;
        for candidate in texts {
            let RankedItemId::Memory(id) = candidate.id else {
                continue;
            };
            if let Some((position, _)) = members.iter().find(|(_, m)| *m == id) {
                found.push((*position, candidate));
            }
        }
    }
    found.sort_by_key(|(position, _)| *position);
    out.extend(found.into_iter().map(|(_, candidate)| candidate));
    Ok(out)
}

/// The rerank texts of `ids`, all held by `store`.
fn fetch_texts_in(
    ids: &[brain_core::MemoryId],
    store: &MetadataDb,
    ctx: &RetrievalExecutorContext,
) -> Result<Vec<RerankCandidate>, String> {
    let rtxn = store
        .read_txn()
        .map_err(|e| format!("rerank read_txn: {e}"))?;
    let texts = brain_metadata::TextReader::open(&rtxn, store.subject_keys(), ctx.caller_scope())
        .map_err(|e| format!("rerank open texts: {e}"))?;
    // The tenant wall is applied here rather than inherited from the payload
    // reader's own scope, because namespace-wide RECALL admits rows from
    // several of the caller's spaces (`scope_mode`). It is also a wall this
    // path did not have: the text was read by global id with no scope check
    // at all, so a foreign candidate's text was readable.
    let memories = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .map_err(|e| format!("rerank open MEMORIES_TABLE: {e}"))?;

    let mut out: Vec<RerankCandidate> = Vec::with_capacity(ids.len());
    for id in ids {
        let Some(row) = memories
            .get(&id.to_be_bytes())
            .map_err(|e| format!("rerank MEMORIES_TABLE get: {e}"))?
            .map(|g| g.value())
            .filter(|row| ctx.admits_row(row.namespace_id, &row.space_id_bytes))
        else {
            continue;
        };
        let Some(text) = texts
            .get_string_of_row(&row)
            .map_err(|e| format!("rerank text unreadable for {id:?}: {e}"))?
        else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        out.push(RerankCandidate {
            id: RankedItemId::Memory(*id),
            text,
        });
    }
    Ok(out)
}

/// Run the merge / diversity (MMR) stage over the head of `items`.
///
/// Fetches text for the windowed memory hits, tokenizes it for the
/// Jaccard redundancy term, and reorders in place via
/// [`mmr_reorder`]. Best-effort: a text-fetch error or a non-memory /
/// text-less hit just yields an empty token set (treated as maximally
/// novel), so diversity degrades to relevance order rather than failing
/// the read.
fn apply_diversity(items: &mut Vec<FusedItem>, ctx: &RetrievalExecutorContext) {
    let window = items.len().min(MMR_WINDOW);
    if window <= 2 {
        return;
    }

    let mem_ids: Vec<brain_core::MemoryId> = items
        .iter()
        .take(window)
        .filter_map(|it| match it.id {
            RankedItemId::Memory(m) => Some(m),
            _ => None,
        })
        .collect();

    let text_by_id: std::collections::HashMap<brain_core::MemoryId, String> =
        match fetch_texts(&mem_ids, ctx) {
            Ok(cands) => cands
                .into_iter()
                .filter_map(|c| match c.id {
                    RankedItemId::Memory(m) => Some((m, c.text)),
                    _ => None,
                })
                .collect(),
            Err(e) => {
                tracing::warn!(
                    target: "brain_planner::executor",
                    error = %e,
                    "diversity text fetch failed; returning relevance order",
                );
                return;
            }
        };

    let token_sets: Vec<std::collections::HashSet<String>> = items
        .iter()
        .take(window)
        .map(|it| match it.id {
            RankedItemId::Memory(m) => text_by_id.get(&m).map(|t| tokenize(t)).unwrap_or_default(),
            _ => std::collections::HashSet::new(),
        })
        .collect();

    mmr_reorder(items, &token_sets, MMR_LAMBDA_LIST);
}

// ---------------------------------------------------------------------------
// Per-retriever invocation.
// ---------------------------------------------------------------------------

enum RetrieverInvocationError {
    Skipped(&'static str),
    Failure(String),
}

/// Each planned lane run once more against the namespace knowledge base:
/// the same plan with its space wall moved to the KB, under a context whose
/// caller space is the KB. A lane that fails or skips contributes nothing,
/// exactly as on the space side.
fn kb_lane_outputs(
    plan: &QueryPlan,
    request: &QueryRequest,
    ctx: &RetrievalExecutorContext,
    kb: &KbScope,
    include_statements: bool,
) -> Vec<(Retriever, Vec<RankedItem>)> {
    let mut kb_ctx = ctx.clone();
    kb_ctx.metadata = Arc::clone(&kb.store);
    kb_ctx.stores = Vec::new();
    kb_ctx.caller_space = brain_core::SpaceId::KB;
    kb_ctx.scope_mode = brain_metadata::ScopeMode::Space;
    kb_ctx.kb = None;
    let mut kb_plan = plan.clone();
    for planned in &mut kb_plan.retrievers {
        planned.pre_filter.space_ids = vec![brain_core::SpaceId::KB];
    }
    // A graph lane seeded from semantic hits walks from the KB's own.
    let kb_semantic = kb_plan
        .retrievers
        .iter()
        .find(|r| r.retriever == Retriever::Semantic)
        .and_then(|r| invoke_retriever(r, request, &kb_ctx, None, include_statements).ok());
    kb_plan
        .retrievers
        .iter()
        .filter_map(|planned| {
            let items = if planned.retriever == Retriever::Semantic {
                kb_semantic.clone()?
            } else {
                invoke_retriever(
                    planned,
                    request,
                    &kb_ctx,
                    kb_semantic.as_deref(),
                    include_statements,
                )
                .ok()?
            };
            Some((planned.retriever, items))
        })
        .collect()
}

/// One fused list from two: the scores of an item both lists hold add, as
/// RRF adds a lane's contributions, and the result is re-sorted.
fn merge_fused(a: Vec<FusedItem>, b: Vec<FusedItem>) -> Vec<FusedItem> {
    let mut by_id: std::collections::HashMap<RankedItemId, FusedItem> =
        a.into_iter().map(|f| (f.id, f)).collect();
    for item in b {
        match by_id.entry(item.id) {
            std::collections::hash_map::Entry::Occupied(mut found) => {
                let found = found.get_mut();
                found.fused_score += item.fused_score;
                found.contributing.extend(item.contributing);
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(item);
            }
        }
    }
    let mut out: Vec<FusedItem> = by_id.into_values().collect();
    crate::retrieval::fusion::sort_by_fused_score(&mut out);
    out
}

fn invoke_retriever(
    planned: &crate::retrieval::planner::PlannedRetriever,
    req: &QueryRequest,
    ctx: &RetrievalExecutorContext,
    pre_anchors: Option<&[RankedItem]>,
    include_statements: bool,
) -> Result<Vec<RankedItem>, RetrieverInvocationError> {
    match planned.retriever {
        Retriever::Semantic => invoke_semantic(planned, req, ctx, include_statements),
        Retriever::Lexical => invoke_lexical(planned, req, ctx, include_statements, &[]),
        Retriever::Graph => invoke_graph(planned, req, ctx, pre_anchors),
    }
}

fn invoke_semantic(
    planned: &crate::retrieval::planner::PlannedRetriever,
    req: &QueryRequest,
    ctx: &RetrievalExecutorContext,
    include_statements: bool,
) -> Result<Vec<RankedItem>, RetrieverInvocationError> {
    let handle = &ctx.semantic;
    if req.text.is_none() {
        return Err(RetrieverInvocationError::Skipped("no query text"));
    }
    let RetrieverConfig::Semantic {
        ef_search,
        similarity_threshold,
        timeout_ms,
    } = planned.config
    else {
        return Err(RetrieverInvocationError::Failure(
            "config mismatch (expected Semantic)".into(),
        ));
    };

    // Tenant wall: the vector lane admits only rows in the caller's namespace.
    let mut filters = SemanticFilters {
        namespace_id: ctx.caller_namespace,
        ..SemanticFilters::default()
    };
    apply_pre_filter_to_semantic(&planned.pre_filter, &mut filters);
    // Space wall: a single-space read stays in the caller's space whatever
    // the planner chose as its pre-filter. Namespace-wide reads leave it
    // open (the namespace wall above still holds).
    if filters.space_ids.is_empty() && ctx.scope_mode == brain_metadata::ScopeMode::Space {
        filters.space_ids = vec![ctx.caller_space];
    }
    // Tombstone gate: mirror the request's include_tombstoned into the vector
    // lane. A soft-forgotten row's HNSW node lingers until the next rebuild,
    // so without this the HNSW top-k fills with tombstoned candidates the
    // downstream filter chain then drops — starving the live matches that sat
    // just below them in the ef window. Excluding at source keeps the semantic
    // lane consistent with the graph/lexical lanes and preserves recall.
    filters.include_tombstoned = req.include_tombstoned;
    // Front-gate scope: when the caller specified a context filter,
    // restrict every HNSW visit to that context set. The semantic
    // closure already reads MemoryMetadata per visit, so adding the
    // check is free; cost stays bounded by HNSW visits, not corpus N.
    filters.session_ids = req.session_filter.clone();

    // Adaptive `ef` for filtered ANN. When a structural filter is
    // active the graph traversal can land on ineligible nodes and
    // exhaust the default beam before finding `k` eligible
    // neighbours. Widen `ef` modestly (4×) so the beam escapes
    // sparsity without over-expanding the candidate set (which would
    // cause graph rider hits to outrank semantic on near-ties). 500
    // is the spec-range hard ceiling for `ef_search`, so clamp.
    const FILTERED_EF_CEILING: usize = 500;
    let ef_search_effective = if filters.session_ids.is_empty() {
        ef_search
    } else {
        ef_search.saturating_mul(4).min(FILTERED_EF_CEILING)
    };

    // Scope: search the statement corpus alongside memories when the
    // caller is a typed-graph QUERY (`include_statements`) or anchored
    // an entity. RECALL stays memory-only — its projector drops
    // non-memory hits, so statement candidates there are pure overhead.
    // (Statement HNSW may be empty → silent Ok([]).)
    let scope = if include_statements || req.entity_anchor.is_some() {
        SemanticScope::Both
    } else {
        SemanticScope::Memory
    };

    let config = SemanticRetrieverConfig {
        top_k: planned.top_n,
        ef_search: ef_search_effective,
        similarity_threshold,
        timeout_ms,
        filters: SemanticFiltersConfigSlot(filters),
    };

    let Some(query) = ctx.semantic_query.as_ref().cloned() else {
        return Err(RetrieverInvocationError::Skipped(
            "semantic query not prepared",
        ));
    };
    handle
        .retrieve(&query, scope, &config, ctx.space_vectors.as_deref())
        .map_err(|e| RetrieverInvocationError::Failure(e.to_string()))
}

/// Push the vector lane's share of the plan's pre-filter set into the HNSW
/// probe. Every axis the probe ranks on is written from the projection, so
/// [`PreFilterSet::project`] is the only place that decides what this target
/// receives; an axis the projection withholds arrives unset here and is
/// enforced by the post-fusion chain.
///
/// An empty space scope never replaces a scope already set: the projection
/// narrows a lane's universe and can never widen it.
fn apply_pre_filter_to_semantic(pre: &PreFilterSet, filters: &mut SemanticFilters) {
    let pre = pre.project(PushdownTarget::SemanticVectors);
    if !pre.space_ids.is_empty() {
        filters.space_ids = pre.space_ids;
    }
    filters.statement_kind = pre.statement_kinds.first().copied();
    filters.predicate_id = pre.predicate_ids.first().copied();
    filters.created_at_ms = pre
        .temporal
        .and_then(|range| range_to_inclusive(range.from_unix_ms, range.to_unix_ms));
}

/// English stopwords plus interrogatives, dropped from the BM25 term
/// set. A raw cue like "When did Caroline go to the LGBTQ support
/// group?" otherwise dilutes BM25 toward high-document-frequency
/// function words; ranking on the content words ({caroline, go, lgbtq,
/// support, group}) lets the lexical signal land on what the question
/// is actually about. Kept lowercase so the comparison can be done on
/// already-lowercased tokens.
static LEXICAL_STOPWORDS: &[&str] = &[
    // interrogatives
    "when", "what", "where", "who", "whom", "whose", "why", "how", "which",
    // auxiliaries / copulas
    "did", "does", "do", "is", "are", "was", "were", "be", "been", "being", "am", "has", "have",
    "had", "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    // articles / determiners
    "the", "a", "an", "this", "that", "these", "those", "some", "any", "no",
    // prepositions / conjunctions
    "of", "to", "in", "on", "at", "for", "and", "or", "with", "about", "from", "as", "by", "into",
    "over", "after", "before", "between", "out", "up", "down", "off", "than", "then", "so", "but",
    "if", "because", // pronouns
    "it", "its", "i", "you", "he", "she", "they", "we", "his", "her", "hers", "their", "theirs",
    "your", "yours", "my", "mine", "our", "ours", "me", "him", "them", "us",
];

/// Strip ASCII leading/trailing punctuation from a token, preserving
/// inner apostrophes/hyphens (so "caroline's", "co-worker" survive).
fn trim_token_punct(tok: &str) -> &str {
    tok.trim_matches(|c: char| c.is_ascii_punctuation())
}

/// Build the BM25 term set from content words only: lowercase, strip
/// surrounding punctuation, drop stopwords/question-words, dedup
/// preserving first-seen order. If filtering empties the set (a cue
/// made entirely of stopwords), fall back to the raw whitespace split
/// so the lexical query is never empty.
fn lexical_content_terms(text: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut terms: Vec<String> = Vec::new();
    for raw in text.split_whitespace() {
        let trimmed = trim_token_punct(raw);
        if trimmed.is_empty() {
            continue;
        }
        let lowered = trimmed.to_lowercase();
        if LEXICAL_STOPWORDS.contains(&lowered.as_str()) {
            continue;
        }
        if seen.insert(lowered.clone()) {
            terms.push(lowered);
        }
    }
    if terms.is_empty() {
        // Degenerate guard: an all-stopword question keeps the raw
        // split so BM25 still has something to match.
        return text.split_whitespace().map(str::to_owned).collect();
    }
    terms
}

// ---------------------------------------------------------------------------
// Pseudo-relevance feedback (RM3-lite) — non-LLM read-time expansion.
// ---------------------------------------------------------------------------

/// Only queries with at most this many content terms get a PRF pass. A
/// rich query already pins the topic, so expanding it risks drift; a
/// thin one ("Where did Caroline move from?" → {caroline, move}) is
/// exactly where corpus terms bridge the phrasing gap.
const PRF_MAX_QUERY_TERMS: usize = 3;

/// How many top hits form the relevance-feedback set we harvest terms
/// from. The top of the bare ranking is our best guess at on-topic text.
const PRF_FEEDBACK_DOCS: usize = 5;

/// How many harvested terms to append to the lexical query. Bounded so
/// the expanded BM25 query stays focused and the re-probe stays cheap.
const PRF_EXPANSION_TERMS: usize = 5;

/// Minimum length in code points for a harvested term — drops 1–2
/// character noise that survives stopword filtering ("ok", "id", stray
/// initials). Counted in code points, not bytes, so the floor means the
/// same thing in every script: a two-character CJK token is two
/// characters here, not six.
const PRF_MIN_TERM_LEN: usize = 3;

/// Run pseudo-relevance feedback on the lexical lane when the query is
/// low-specificity. Mutates `outputs` in place, unioning the
/// expanded-query hits into the lexical entry (recall-additive). No-op
/// on any gate miss, empty harvest, or retriever error.
fn maybe_apply_lexical_prf(
    outputs: &mut [(Retriever, Vec<RankedItem>)],
    plan: &QueryPlan,
    request: &QueryRequest,
    ctx: &RetrievalExecutorContext,
    include_statements: bool,
) {
    let Some(text) = request.text.as_deref() else {
        return;
    };
    // Gate: low-specificity queries only.
    let content = lexical_content_terms(text);
    if content.len() > PRF_MAX_QUERY_TERMS {
        return;
    }
    // Need a planned lexical retriever to re-probe with.
    let Some(lex_planned) = plan
        .retrievers
        .iter()
        .find(|r| r.retriever == Retriever::Lexical)
    else {
        return;
    };

    // Feedback set: the top memory hits we already have. Prefer the
    // semantic lane (cosine-ranked, the strongest recall signal); fall
    // back to the bare lexical hits when semantic is empty.
    let feedback = prf_feedback_ids(outputs);
    if feedback.is_empty() {
        return;
    }
    let candidates = match fetch_texts(&feedback, ctx) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(
                target: "brain_planner::executor",
                error = %e,
                "PRF feedback text fetch failed; skipping expansion",
            );
            return;
        }
    };
    if candidates.is_empty() {
        return;
    }
    let feedback_texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
    let expansion = prf_expansion_terms(&feedback_texts, &content);
    if expansion.is_empty() {
        return;
    }

    let expanded = match invoke_lexical(lex_planned, request, ctx, include_statements, &expansion) {
        Ok(hits) => hits,
        Err(_) => return,
    };
    if expanded.is_empty() {
        return;
    }

    if let Some((_, lex_out)) = outputs.iter_mut().find(|(r, _)| *r == Retriever::Lexical) {
        let before = lex_out.len();
        merge_lexical_hits(lex_out, expanded, lex_planned.top_n);
        tracing::debug!(
            target: "brain_planner::executor",
            query = text,
            expansion = ?expansion,
            lexical_before = before,
            lexical_after = lex_out.len(),
            "PRF expansion applied",
        );
    }
}

/// Correct the lexical provenance of fused items after the PRF pass, so
/// corroboration/abstention keys only on INDEPENDENT evidence.
///
/// A `Lexical` contribution is independent only when the query's OWN terms
/// matched the doc (`id ∈ orig_lex_ids` — the bare BM25 pass). Any other
/// `Lexical` tag is a PRF-only hit: the semantic top-hits' terms echoed
/// back, so its lexical tag is dropped — counting a semantic echo as an
/// independent lane is circular and is exactly what let an off-topic cue
/// dodge abstention.
///
/// Graph-expansion hits need no handling here: they are routed into the
/// GRAPH lane upstream (`maybe_apply_graph_expansion`), so fusion already
/// tags them `Graph`. Dropping a PRF-echo `Lexical` tag never strips that
/// independent `Graph` tag.
///
/// Only `contributing` (the provenance used for corroboration, consensus,
/// and display) is edited; `fused_score` is left intact, so PRF and
/// graph-expansion keep boosting recall/ranking unchanged.
fn correct_derived_lexical(
    fused: &mut [FusedItem],
    orig_lex_ids: &std::collections::HashSet<RankedItemId>,
) {
    for f in fused.iter_mut() {
        if orig_lex_ids.contains(&f.id) {
            continue; // genuine query-term lexical hit — independent, keep it
        }
        // Any remaining Lexical tag is a PRF echo — not independent evidence.
        // Other lanes (Semantic, Graph) are untouched.
        f.contributing.retain(|c| c.retriever != Retriever::Lexical);
    }
}

// ---------------------------------------------------------------------------
// Graph query expansion — the read-side multi-hop mechanism.
// ---------------------------------------------------------------------------

/// Max BFS depth for graph query expansion. N-hop, not a fixed 2: complex
/// memories chain several relations deep ("X's manager's former employer's
/// city"), so the walk follows the relation graph to this depth over the raw
/// relation tables. Bounded together with the name / fan-out caps so a dense
/// hub can't blow up the probe.
const GRAPH_EXPANSION_MAX_HOPS: usize = 4;

/// Total connected-entity names harvested across the whole BFS. BFS order means
/// nearer entities are collected first; the budget caps the expanded query so a
/// hub's transitive closure stays a bounded term set.
const GRAPH_EXPANSION_MAX_NAMES: usize = 24;

/// Per-node branching cap so one highly-connected entity can't dominate the
/// frontier (and the term budget).
const GRAPH_EXPANSION_FANOUT: usize = 8;

/// Graph query expansion — how the DB answers multi-hop reads with no read-side
/// LLM and no client knowledge of the graph.
///
/// The client sends only text. A multi-hop cue — "Where did Niraj's manager
/// work before?" — names neither the bridge entity ("Meera") nor the answer
/// entity ("Infosys"), so the bare lexical/semantic probes can't reach the
/// answer doc. But both are reachable from the cue's anchor by walking the typed
/// graph: this resolves the anchor entities named in the cue, BFS-walks their
/// relations up to [`GRAPH_EXPANSION_MAX_HOPS`] over the raw relation tables,
/// and injects the connected entities' canonical names as extra terms into the
/// lexical (tantivy) probe. BM25 then matches the answer doc on the resolved
/// name, the semantic lane still matches the relation phrasing, and RRF fuses
/// them. Going N-hop (not a fixed 2) is the point — deep chains
/// ("…sister's husband's job") resolve because the BFS reaches the answer
/// entity however many edges away it sits.
///
/// Recall-additive, mirroring [`maybe_apply_lexical_prf`]: the expanded hits are
/// unioned into the lexical lane (or added as one if lexical produced none —
/// e.g. a possessive cue the bare BM25 parse choked on), never dropping a bare
/// hit. Fail-open on any miss (no anchor, empty graph, retriever error).
fn maybe_apply_graph_expansion(
    outputs: &mut Vec<(Retriever, Vec<RankedItem>)>,
    plan: &QueryPlan,
    request: &QueryRequest,
    ctx: &RetrievalExecutorContext,
    include_statements: bool,
) -> bool {
    use std::collections::HashSet;

    let Some(text) = request.text.as_deref() else {
        return false;
    };
    let Some(lex_planned) = plan
        .retrievers
        .iter()
        .find(|r| r.retriever == Retriever::Lexical)
    else {
        return false;
    };
    let Ok(rtxn) = ctx.metadata.read_txn() else {
        return false;
    };

    // Anchor entities named in the cue. Use the scored resolver, not
    // canonical-only: a cue says "Niraj" while the entity is stored as "Niraj
    // Georgian", so we need exact + alias + the resolver's partial-name tier
    // (an unambiguous token-subset → the full entity at 0.9) — otherwise the
    // whole expansion never fires. Take score >= ANCHOR_FLOOR; trigram-fuzzy
    // anchors are too loose to seed a multi-hop walk.
    const ANCHOR_FLOOR: f32 = 0.9;
    let mut anchors: Vec<EntityId> = Vec::new();
    let mut visited: HashSet<EntityId> = HashSet::new();
    let Ok(keys) = ctx.metadata.entity_keys() else {
        return false;
    };
    for cue in crate::retrieval::router::entity_cue_candidates(text) {
        if let Ok(scored) =
            brain_metadata::entity_resolve_scored(&rtxn, keys, ctx.caller_scope(), &cue, 5)
        {
            for (id, score) in scored {
                if score >= ANCHOR_FLOOR && visited.insert(id) {
                    anchors.push(id);
                }
            }
        }
    }
    if anchors.is_empty() {
        return false;
    }

    // BFS the relation graph N hops, collecting connected entity canonical
    // names (the anchors themselves are already in the cue, so they're seeded
    // into `visited` and not re-collected).
    let filter = brain_metadata::RelationListFilter {
        relation_type: None,
        current_only: true,
        limit: 0,
    };
    let mut frontier = anchors;
    let mut names: Vec<String> = Vec::new();
    'bfs: for _hop in 0..GRAPH_EXPANSION_MAX_HOPS {
        let mut next: Vec<EntityId> = Vec::new();
        for &node in &frontier {
            let mut neighbors: Vec<EntityId> = Vec::new();
            if let Ok(out) =
                brain_metadata::relation_list_from(&rtxn, ctx.caller_scope(), node, &filter)
            {
                neighbors.extend(out.iter().map(|r| r.to_entity));
            }
            if let Ok(inc) =
                brain_metadata::relation_list_to(&rtxn, ctx.caller_scope(), node, &filter)
            {
                neighbors.extend(inc.iter().map(|r| r.from_entity));
            }
            for other in neighbors.into_iter().take(GRAPH_EXPANSION_FANOUT) {
                if !visited.insert(other) {
                    continue;
                }
                // An unnamed entity contributes no expansion term; a named
                // one whose spelling is only whitespace contributes none
                // either.
                if let Ok(Some(e)) = brain_metadata::entity_get(&rtxn, keys, other) {
                    if let Some(name) = e.canonical_name.filter(|n| !n.trim().is_empty()) {
                        names.push(name);
                    }
                }
                next.push(other);
                if names.len() >= GRAPH_EXPANSION_MAX_NAMES {
                    break 'bfs;
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    drop(rtxn);
    if names.is_empty() {
        return false;
    }

    // Tokenize the collected names into content terms not already in the query.
    let original: HashSet<String> = lexical_content_terms(text).into_iter().collect();
    let mut terms: Vec<String> = Vec::new();
    let mut seen_term: HashSet<String> = HashSet::new();
    for nm in &names {
        for raw in nm.split_whitespace() {
            let t = trim_token_punct(raw).to_lowercase();
            if t.chars().count() < PRF_MIN_TERM_LEN
                || LEXICAL_STOPWORDS.contains(&t.as_str())
                || original.contains(&t)
            {
                continue;
            }
            if seen_term.insert(t.clone()) {
                terms.push(t);
            }
        }
    }
    if terms.is_empty() {
        return false;
    }

    let expanded = match invoke_lexical(lex_planned, request, ctx, include_statements, &terms) {
        Ok(hits) => hits,
        Err(_) => return false,
    };
    if expanded.is_empty() {
        return false;
    }

    // Route the expanded hits into the GRAPH lane, not the lexical lane. The
    // expansion is a graph-derived signal, and — crucially for ranking — a
    // separate lane gives the multi-hop answer its OWN RRF contribution. If it
    // were merged into the lexical lane it would compete there at a single mid
    // rank and lose fusion to the anchor's own memories, which appear in BOTH
    // semantic and lexical (two RRF terms). As its own lane, the answer doc —
    // top-ranked among the name-matched hits — gets an independent term and
    // surfaces. Merge into an existing graph lane (BFS proximity) or add one.
    let mut hits = expanded;
    hits.truncate(lex_planned.top_n);
    for (i, it) in hits.iter_mut().enumerate() {
        it.rank = (i as u32) + 1;
    }
    if let Some((_, graph_out)) = outputs.iter_mut().find(|(r, _)| *r == Retriever::Graph) {
        merge_lexical_hits(graph_out, hits, lex_planned.top_n);
    } else {
        outputs.push((Retriever::Graph, hits));
    }
    true
}

/// Pick the relevance-feedback memory ids from the per-retriever
/// outputs: the semantic lane's top hits if present, else the lexical
/// lane's. Capped at [`PRF_FEEDBACK_DOCS`]; only `Memory` variants
/// (statement/entity hits carry no rerank text).
fn prf_feedback_ids(outputs: &[(Retriever, Vec<RankedItem>)]) -> Vec<brain_core::MemoryId> {
    let lane = outputs
        .iter()
        .find(|(r, items)| *r == Retriever::Semantic && !items.is_empty())
        .or_else(|| outputs.iter().find(|(r, _)| *r == Retriever::Lexical));
    let Some((_, items)) = lane else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|it| match it.id {
            RankedItemId::Memory(m) => Some(m),
            _ => None,
        })
        .take(PRF_FEEDBACK_DOCS)
        .collect()
}

/// Harvest expansion terms from the feedback texts. A term is a content
/// word (lowercased, punctuation-stripped, non-stopword, length ≥
/// [`PRF_MIN_TERM_LEN`]) that is **not** already in the query. Candidates
/// are scored by feedback-document frequency, then total frequency, then
/// the term itself for determinism; only terms recurring across ≥2
/// feedback docs survive (a term unique to one hit is per-doc noise, not
/// a topical signal). Returns at most [`PRF_EXPANSION_TERMS`].
fn prf_expansion_terms(feedback_texts: &[&str], query_terms: &[String]) -> Vec<String> {
    let original: std::collections::HashSet<&str> =
        query_terms.iter().map(String::as_str).collect();
    // term -> (doc_freq, total_freq)
    let mut stats: std::collections::HashMap<String, (u32, u32)> = std::collections::HashMap::new();
    for text in feedback_texts {
        let mut seen_in_doc: std::collections::HashSet<String> = std::collections::HashSet::new();
        for raw in text.split_whitespace() {
            let trimmed = trim_token_punct(raw);
            if trimmed.chars().count() < PRF_MIN_TERM_LEN {
                continue;
            }
            let lowered = trimmed.to_lowercase();
            if lowered.chars().count() < PRF_MIN_TERM_LEN
                || LEXICAL_STOPWORDS.contains(&lowered.as_str())
                || original.contains(lowered.as_str())
            {
                continue;
            }
            let entry = stats.entry(lowered.clone()).or_insert((0, 0));
            entry.1 += 1;
            if seen_in_doc.insert(lowered) {
                entry.0 += 1;
            }
        }
    }

    let mut ranked: Vec<(String, u32, u32)> = stats
        .into_iter()
        .filter(|(_, (doc_freq, _))| *doc_freq >= 2)
        .map(|(term, (doc_freq, total))| (term, doc_freq, total))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1) // doc_freq desc
            .then(b.2.cmp(&a.2)) // total_freq desc
            .then(a.0.cmp(&b.0)) // term asc (deterministic)
    });
    ranked.truncate(PRF_EXPANSION_TERMS);
    ranked.into_iter().map(|(term, _, _)| term).collect()
}

/// Union the expanded-query hits into the existing lexical hits,
/// recall-additively: keep every original hit, add any new id, and on a
/// collision keep the higher BM25 score. The merged set is re-sorted by
/// score and given dense 1-based ranks, then truncated to `top_n`. By
/// never dropping an original hit, PRF can only add recall, never trade
/// it away.
fn merge_lexical_hits(existing: &mut Vec<RankedItem>, expanded: Vec<RankedItem>, top_n: usize) {
    let mut by_id: std::collections::HashMap<RankedItemId, RankedItem> =
        std::collections::HashMap::new();
    for item in existing.drain(..).chain(expanded) {
        by_id
            .entry(item.id)
            .and_modify(|cur| {
                if item.score > cur.score {
                    cur.score = item.score;
                }
            })
            .or_insert(item);
    }
    let mut merged: Vec<RankedItem> = by_id.into_values().collect();
    merged.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| rank_item_sort_key(&a.id).cmp(&rank_item_sort_key(&b.id)))
    });
    if top_n > 0 {
        merged.truncate(top_n);
    }
    for (i, item) in merged.iter_mut().enumerate() {
        item.rank = (i as u32) + 1;
    }
    *existing = merged;
}

/// Deterministic 17-byte tie-break key for a `RankedItemId`, mirroring
/// the fusion stage's `id_sort_key` so equal-score merges order the same
/// way the rest of the pipeline does.
fn rank_item_sort_key(id: &RankedItemId) -> [u8; 17] {
    let mut key = [0u8; 17];
    match id {
        RankedItemId::Memory(m) => {
            key[0] = 0;
            key[1..].copy_from_slice(&m.raw().to_be_bytes());
        }
        RankedItemId::Statement(s) => {
            key[0] = 1;
            key[1..].copy_from_slice(&s.to_bytes());
        }
        RankedItemId::Entity(e) => {
            key[0] = 2;
            key[1..].copy_from_slice(&e.to_bytes());
        }
        RankedItemId::Relation(r) => {
            key[0] = 3;
            key[1..].copy_from_slice(&r.to_bytes());
        }
    }
    key
}

/// `extra_terms` are appended to the content-word term set (deduped,
/// preserving order). Empty for the normal fan-out; the pseudo-relevance
/// feedback pass passes corpus-harvested expansion terms here to widen
/// the BM25 net on a low-specificity query.
fn invoke_lexical(
    planned: &crate::retrieval::planner::PlannedRetriever,
    req: &QueryRequest,
    ctx: &RetrievalExecutorContext,
    include_statements: bool,
    extra_terms: &[String],
) -> Result<Vec<RankedItem>, RetrieverInvocationError> {
    let handle = &ctx.lexical;
    let Some(text) = req.text.as_ref() else {
        return Err(RetrieverInvocationError::Skipped("no query text"));
    };
    let RetrieverConfig::Lexical {
        bm25_k1,
        bm25_b,
        min_score,
        timeout_ms,
    } = planned.config
    else {
        return Err(RetrieverInvocationError::Failure(
            "config mismatch (expected Lexical)".into(),
        ));
    };

    let mut filters = LexicalFilters::default();
    apply_pre_filter_to_lexical_scope(
        &planned.pre_filter,
        PushdownTarget::LexicalMemoryText,
        &mut filters,
    );
    // Same front gate as the semantic invocation — BM25 ranks within
    // the requested context universe only.
    filters.session_ids = req.session_filter.clone();

    let mut terms = lexical_content_terms(text);
    for extra in extra_terms {
        if !terms.iter().any(|t| t == extra) {
            terms.push(extra.clone());
        }
    }
    let query = LexicalQuery {
        terms,
        phrase_clauses: Vec::new(),
        filters,
    };

    let config = LexicalRetrieverConfig {
        top_k: planned.top_n,
        bm25_k1,
        bm25_b,
        min_score,
        timeout_ms,
    };

    // The namespace is the authenticated caller's and the spaces are the ones
    // this read covers, so the probe reaches those spaces' indexes and no
    // other space's documents are on its path.
    let namespace = brain_core::NamespaceId::from(ctx.caller_namespace);
    let space_ords = lexical_space_ords(ctx, &query.filters.space_ids)?;
    let mut hits = handle
        .retrieve(
            namespace,
            &space_ords,
            &query,
            LexicalScope::MemoryText,
            &config,
        )
        .map_err(|e| RetrieverInvocationError::Failure(e.to_string()))?;

    // Typed-graph QUERY also searches the statement-text index. The probe
    // ranks statements, so it carries the space wall, the statement kind and
    // predicate axes and the shared session scope, and never the memory-only
    // axes the scope refuses. The two corpora return disjoint id variants
    // (Memory vs Statement), so fusion merges them without collision.
    if include_statements {
        let mut stmt_filters = LexicalFilters {
            session_ids: req.session_filter.clone(),
            ..Default::default()
        };
        apply_pre_filter_to_lexical_scope(
            &planned.pre_filter,
            PushdownTarget::LexicalStatementText,
            &mut stmt_filters,
        );
        // A single-space read ranks inside the caller's space whatever the
        // planner chose as its pre-filter; another of the caller's own spaces
        // would otherwise fill top-k and only be dropped (unlabelled)
        // afterwards. Namespace-wide reads leave it open, like the semantic
        // lane. The wall is the set of space indexes read, not this filter.
        if stmt_filters.space_ids.is_empty() && ctx.scope_mode == brain_metadata::ScopeMode::Space {
            stmt_filters.space_ids = vec![ctx.caller_space];
        }
        let stmt_space_ords = lexical_space_ords(ctx, &stmt_filters.space_ids)?;
        let stmt_query = LexicalQuery {
            terms: query.terms.clone(),
            phrase_clauses: Vec::new(),
            filters: stmt_filters,
        };
        let stmt_hits = handle
            .retrieve(
                namespace,
                &stmt_space_ords,
                &stmt_query,
                LexicalScope::StatementText,
                &config,
            )
            .map_err(|e| RetrieverInvocationError::Failure(e.to_string()))?;
        hits.extend(stmt_hits);
    }

    Ok(hits)
}

/// The ordinals of the spaces whose lexical indexes a probe reads: the
/// caller's own space for a space-scoped read whatever the filter names;
/// for a namespace-wide read, the spaces the filter names or, with none named,
/// every space of the caller's namespace. Each space's index holds that
/// space's documents alone, so this list is the probe's wall. A named space
/// the namespace has never assigned holds no rows and is skipped. Ordinals are read from the namespace's `ns.meta`, which the
/// caller's space store carries; a store without one (a store that holds every
/// table, as unit fixtures build) has no spaces to fan out over and reads none.
fn lexical_space_ords(
    ctx: &RetrievalExecutorContext,
    filter: &[brain_core::SpaceId],
) -> Result<Vec<u16>, RetrieverInvocationError> {
    let Some(ns_meta) = ctx.metadata.namespace_meta() else {
        return Ok(Vec::new());
    };
    let ordinals = ns_meta
        .space_ordinals(ctx.caller_namespace)
        .map_err(|e| RetrieverInvocationError::Failure(format!("space ordinals: {e}")))?;
    let wanted: Vec<[u8; 16]> = match ctx.scope_mode {
        brain_metadata::ScopeMode::Space => vec![ctx.caller_space.into()],
        brain_metadata::ScopeMode::Namespace if filter.is_empty() => {
            return Ok(ordinals.into_iter().map(|(_, ord)| ord).collect());
        }
        brain_metadata::ScopeMode::Namespace => {
            filter.iter().map(|space| (*space).into()).collect()
        }
    };
    Ok(ordinals
        .into_iter()
        .filter(|(space, _)| wanted.contains(space))
        .map(|(_, ord)| ord)
        .collect())
}

/// Push one lexical probe's share of the plan's pre-filter set into its BM25
/// query. Both probes go through this one function with their own target, so
/// the memory-text and statement-text probes differ in exactly one place —
/// [`PreFilterSet::project`] — and a probe is never handed an axis its scope
/// refuses. An axis the projection withholds arrives unset and is enforced by
/// the post-fusion chain.
///
/// An empty space scope never replaces a scope already set: the projection
/// narrows a probe's universe and can never widen it.
fn apply_pre_filter_to_lexical_scope(
    pre: &PreFilterSet,
    target: PushdownTarget,
    filters: &mut LexicalFilters,
) {
    let pre = pre.project(target);
    if !pre.space_ids.is_empty() {
        filters.space_ids = pre.space_ids;
    }
    filters.statement_kind = pre.statement_kinds.first().copied();
    filters.predicate_id = pre.predicate_ids.first().map(|p| p.raw());
    filters.created_at_ms = pre
        .temporal
        .and_then(|range| range_to_inclusive(range.from_unix_ms, range.to_unix_ms));
}

fn invoke_graph(
    planned: &crate::retrieval::planner::PlannedRetriever,
    req: &QueryRequest,
    ctx: &RetrievalExecutorContext,
    pre_anchors: Option<&[RankedItem]>,
) -> Result<Vec<RankedItem>, RetrieverInvocationError> {
    let handle = &ctx.graph;
    let RetrieverConfig::Graph {
        max_depth,
        max_branching,
        direction,
        relation_types,
        include_statements,
        timeout_ms,
        anchor_mode,
        anchor_top_k,
    } = &planned.config
    else {
        return Err(RetrieverInvocationError::Failure(
            "config mismatch (expected Graph)".into(),
        ));
    };

    // Space scope the walk must enforce. A `GraphRetrieverConfig` names one
    // space — the caller's own — or, namespace-wide, every space the caller
    // owns; it cannot name a set. The lane therefore walks exactly the scope
    // the request asked for, or refuses: a request naming any space set
    // other than the caller's own single space is answered by no graph
    // results rather than by results from a space nobody asked for.
    let walk_pre_filter = planned.pre_filter.project(PushdownTarget::GraphWalk);
    let requested_spaces: &[brain_core::SpaceId] = &walk_pre_filter.space_ids;
    if !requested_spaces.is_empty() && requested_spaces != [ctx.caller_space] {
        return Err(RetrieverInvocationError::Failure(format!(
            "graph lane walks one space; request named {}",
            requested_spaces.len()
        )));
    }

    let config = GraphRetrieverConfig {
        top_k: planned.top_n,
        max_depth: *max_depth,
        max_branching: *max_branching,
        timeout_ms: *timeout_ms,
        // Tenant wall: the graph lane walks only the caller's namespace.
        // Space is pinned whenever the scope names one — the request's own
        // space set when it has one, the caller's space under a single-space
        // read — and is relaxed across the caller's own spaces only when a
        // namespace-wide read names no space at all. The namespace half is
        // never relaxed.
        caller_namespace: ctx.caller_namespace,
        caller_space_bytes: ctx.caller_space.into(),
        namespace_wide: requested_spaces.is_empty()
            && matches!(ctx.scope_mode, brain_metadata::ScopeMode::Namespace),
        // Session narrowing: the same front gate the semantic and lexical
        // lanes apply. Empty admits every session; non-empty narrows the walk
        // to the listed sessions, so a request scoped to one conversation
        // receives a typed graph built only from that conversation's evidence.
        session_ids: req.session_filter.clone(),
    };

    match anchor_mode {
        GraphAnchorMode::Entity => {
            let Some(anchor) = req.entity_anchor else {
                return Err(RetrieverInvocationError::Skipped("no entity anchor"));
            };
            let query = GraphQuery::Star {
                anchor: GraphAnchor::Entity(anchor),
                depth: *max_depth,
                direction: *direction,
                relation_types: relation_types.clone(),
                include_statements: *include_statements,
            };
            handle
                .retrieve(&query, &config)
                .map_err(|e| RetrieverInvocationError::Failure(e.to_string()))
        }
        GraphAnchorMode::MemoryFromSemantic => {
            // Materialise anchors from semantic top-K. The
            // executor runs semantic before us and stashes its
            // output; `pre_anchors` is `None` if semantic was
            // skipped or failed.
            let Some(semantic_items) = pre_anchors else {
                return Err(RetrieverInvocationError::Skipped(
                    "memory-anchor graph requires semantic output",
                ));
            };
            let cap = (*anchor_top_k) as usize;
            let anchors: Vec<brain_core::MemoryId> = semantic_items
                .iter()
                .filter_map(|item| match item.id {
                    RankedItemId::Memory(m) => Some(m),
                    _ => None,
                })
                .take(cap)
                .collect();
            if anchors.is_empty() {
                return Err(RetrieverInvocationError::Skipped(
                    "no memory hits from semantic to anchor graph walk",
                ));
            }
            // One walk per anchor; merged into a single Vec.
            // Per-anchor rank stays meaningful because all hits
            // are scored by `proximity_score(hop) * edge.weight`
            // — no cross-anchor normalisation needed for RRF
            // (fusion only cares about the per-retriever rank).
            let mut merged: Vec<RankedItem> = Vec::new();
            for anchor in anchors {
                // The memory-anchor rider surfaces only DIRECT
                // similar/causal neighbours of the semantic top hits.
                // We tried depth=2 to pivot Memory → Entity → Memory,
                // but on a topically diverse corpus the entity table
                // densely connects everything ("Sarah", "Aurora",
                // "Phoenix" appear in many memories), and a depth-2
                // walk from a high-mention seed memory floods fusion
                // with query-independent neighbours that then take
                // rank 1 with arbitrary inter-tie scores. Until
                // cue→anchor resolution lets us seed the entity-mode
                // walk from the actual subject in the query, keep the
                // memory-anchor walk at depth 1: a quiet graph lane
                // beats a noisy one.
                const MEMORY_ANCHOR_GRAPH_DEPTH: u8 = 1;
                let query = GraphQuery::Star {
                    anchor: GraphAnchor::Memory(anchor),
                    depth: MEMORY_ANCHOR_GRAPH_DEPTH,
                    direction: *direction,
                    relation_types: None,
                    include_statements: false,
                };
                match handle.retrieve(&query, &config) {
                    Ok(items) => merged.extend(items),
                    Err(brain_index::GraphError::MemoryAnchorNotFound(_)) => {
                        // The semantic anchor was tombstoned
                        // between the HNSW hit and the graph
                        // walk. Drop this one and continue —
                        // other anchors may still produce hits.
                        continue;
                    }
                    Err(e) => {
                        tracing::warn!(
                            target: "brain_planner::executor",
                            anchor = ?anchor,
                            error = %e,
                            "memory-anchor graph walk failed; continuing",
                        );
                    }
                }
            }
            // The memory-anchor rider exists to surface MEMORY
            // candidates similar to the semantic top-K. Entity nodes
            // reached during the walk (via `Mentions` edges) are
            // useful for enrichment but not for the recall result —
            // they'd otherwise dominate the fused top-K with high
            // proximity scores and then get dropped at projection,
            // leaving the user with `(no results)`. Keep only Memory
            // variants here.
            merged.retain(|item| matches!(item.id, RankedItemId::Memory(_)));
            // Re-sort + re-rank the merged set so the per-
            // retriever rank-1 spot is the strongest hit
            // overall.
            merged.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            merged.truncate(planned.top_n);
            for (i, item) in merged.iter_mut().enumerate() {
                item.rank = (i as u32) + 1;
            }
            Ok(merged)
        }
        GraphAnchorMode::MemoryFromEntityCue(entity_id) => {
            // The executor resolved the query's named subject to this
            // entity. Walk one hop in both directions with no relation
            // filter so the `Mentions` edges (Memory → Entity) traverse
            // in reverse — the neighbours are exactly the memories that
            // name the subject. Depth stays at 1: the direct mentions
            // are the answer to "tell me about X"; deeper hops pull in
            // query-independent neighbours that flood fusion (the same
            // noise that keeps the memory-from-semantic walk shallow).
            let query = GraphQuery::Star {
                anchor: GraphAnchor::Entity(*entity_id),
                depth: 1,
                direction: brain_index::Direction::Both,
                relation_types: None,
                include_statements: false,
            };
            let mut items = handle
                .retrieve(&query, &config)
                .map_err(|e| RetrieverInvocationError::Failure(e.to_string()))?;
            // Entity / relation nodes reached during the walk are not
            // recall results — keep only the mentioning memories, same
            // as the memory-from-semantic lane.
            items.retain(|item| matches!(item.id, RankedItemId::Memory(_)));
            items.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            items.truncate(planned.top_n);
            for (i, item) in items.iter_mut().enumerate() {
                item.rank = (i as u32) + 1;
            }
            Ok(items)
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn timeout_ms(config: &RetrieverConfig) -> u32 {
    match config {
        RetrieverConfig::Semantic { timeout_ms, .. }
        | RetrieverConfig::Lexical { timeout_ms, .. }
        | RetrieverConfig::Graph { timeout_ms, .. } => *timeout_ms,
    }
}

fn range_to_inclusive(from: Option<u64>, to: Option<u64>) -> Option<std::ops::RangeInclusive<u64>> {
    let lo = from.unwrap_or(0);
    let hi = to.unwrap_or(u64::MAX);
    if from.is_none() && to.is_none() {
        None
    } else {
        Some(lo..=hi)
    }
}

// ---------------------------------------------------------------------------
// Concurrent fan-out helper.
// ---------------------------------------------------------------------------

/// Drive a small heterogeneous set of futures to completion
/// concurrently, returning their outputs in submission order.
/// Polls every still-pending future on each wakeup — fine for
/// the planner's bounded fan-out (at most three retrievers per
/// query) but not a substitute for a real `join_all` if
/// `futures` grows large.
///
/// Lives here instead of in a shared util because the planner
/// is the only caller and the helper deliberately stays
/// runtime-agnostic (no `spawn_local` — the caller's executor
/// already runs us inside one task).
async fn join_all_local<T>(mut futures: Vec<Pin<Box<dyn Future<Output = T> + '_>>>) -> Vec<T> {
    if futures.is_empty() {
        return Vec::new();
    }
    let mut results: Vec<Option<T>> = (0..futures.len()).map(|_| None).collect();
    let mut remaining = futures.len();
    poll_fn(move |cx: &mut Context<'_>| {
        for (slot, fut) in results.iter_mut().zip(futures.iter_mut()) {
            if slot.is_some() {
                continue;
            }
            if let Poll::Ready(v) = fut.as_mut().poll(cx) {
                *slot = Some(v);
                remaining -= 1;
            }
        }
        if remaining == 0 {
            // All futures resolved — drain results in submission
            // order. `take()` is safe because each slot was
            // marked ready exactly once.
            let out: Vec<T> = results
                .iter_mut()
                .map(|s| s.take().expect("invariant: slot resolved"))
                .collect();
            Poll::Ready(out)
        } else {
            Poll::Pending
        }
    })
    .await
}

/// Wall-clock now in unix nanoseconds. Used as the recency-decay
/// reference point when the query carries no explicit `as_of` anchor.
/// A clock before the epoch (impossible in practice) reads as 0, which
/// makes every memory look future-dated and saturate at full freshness
/// — harmless for a soft ranking term.
fn now_unix_nanos() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
