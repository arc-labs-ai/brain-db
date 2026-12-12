//! Query planner.
//!
//! Takes a `QueryRequest`, calls the router, expands the routing
//! decision into a concrete plan DAG (which retrievers run, with what
//! pre-filters and configs; which filters land post-fusion;
//! what `k` and weights feed RRF; what limit and cost estimate
//! the executor should respect).
//!
//! The plan is immutable, serialisable-shaped, and consumed by
//! both:
//!
//! - The executor — runs each retriever in parallel, then fuses,
//!   then applies the filter chain, then truncates to `limit`.
//! - EXPLAIN / TRACE — renders the plan without executing.

use brain_core::StatementKind;
use brain_core::{PredicateId, RelationTypeId, SpaceId};
use brain_index::Direction as GraphDirection;

use crate::retrieval::filters::FilterChain;
use crate::retrieval::fusion::DEFAULT_K;
use crate::retrieval::router::{
    route, GraphAnchorMode, PerRetrieverWeights, QueryRequest, RetrievalProfile, Retriever,
    RoutingDecision, TimeRange,
};

// ---------------------------------------------------------------------------
// Defaults.
// ---------------------------------------------------------------------------

/// Default top_k returned to the caller if `req.limit == 0`.
pub const DEFAULT_RESULT_LIMIT: u32 = 20;

/// Minimum per-retriever `top_n` — guarantees fusion has
/// candidates to work with even when one retriever's top-K
/// overlaps poorly with another's.
pub const MIN_TOP_N: usize = 100;

/// Hard cap on per-retriever `top_n` — `top_n_per_retriever ≤ 200`.
pub const MAX_TOP_N: usize = 200;

/// Raised per-retriever `top_n` ceiling for detected list/aggregation
/// intent. Wider pool = deeply-ranked set members reach fusion; still
/// bounded so a single retriever's per-query work stays predictable.
pub const LIST_MAX_TOP_N: usize = 400;

// Retriever-config defaults:

const SEMANTIC_DEFAULT_EF_SEARCH: usize = 64;
const SEMANTIC_DEFAULT_SIM_THRESHOLD: f32 = 0.0;
const LEXICAL_DEFAULT_BM25_K1: f32 = 1.2;
const LEXICAL_DEFAULT_BM25_B: f32 = 0.75;
const GRAPH_DEFAULT_MAX_DEPTH: u8 = 3;
const GRAPH_DEFAULT_MAX_BRANCHING: u32 = 200;
// Soft timeout per retriever — emits a WARN and treats the
// retriever's outcome as Timeout when exceeded, but does NOT
// kill in-flight work; results still flow through fusion if
// they arrive late. 50 ms is fine for HNSW + tantivy lookups
// in isolation, but the semantic retriever includes an embedding
// endpoint round trip. 1 s gives the whole
// pipeline headroom without making genuinely stuck retrievers
// invisible.
const PER_RETRIEVER_TIMEOUT_MS: u32 = 1_000;

// Cost-model coefficients for `estimate_cost`, in milliseconds. Calibrated
// against measured retrieval traces: a ~400-candidate pool over a few hundred
// memories, HNSW pages warm, `ef_search` 64 and `top_n` 200 on both lanes.
//
// Only the LEVEL is calibrated. Every plan the router builds probes at the same
// `ef_search` and `top_n`, so the measurements fix one point per lane and say
// nothing about the slopes; a caller reading a plan whose lanes were selected
// explicitly with other probe widths is reading an extrapolation. The estimate
// is a plan-time figure for comparing plans, never a latency guarantee —
// `RecallTrace::total_latency_ms` is what a run actually cost.
const SEMANTIC_FIXED_MS: f32 = 7.1;
const SEMANTIC_PER_EF_SEARCH_MS: f32 = 0.05;
const LEXICAL_FIXED_MS: f32 = 0.1;
const LEXICAL_PER_CANDIDATE_MS: f32 = 0.0002;
/// Graph-lane cost per unit of squared depth. Uncalibrated: the router did not
/// select the graph lane in any measured plan.
const GRAPH_PER_DEPTH_SQUARED_MS: f32 = 5.0;
const FUSION_PER_LANE_MS: f32 = 0.1;
/// Filter-chain cost per CANDIDATE the lanes surface, not per result returned:
/// the chain walks the fused pool, so the result limit does not drive it.
const FILTER_CHAIN_PER_CANDIDATE_MS: f32 = 0.002;
/// Memory-from-semantic anchor count. Small budget for the
/// per-anchor walk fan-out so total graph cost stays sub-ms.
const GRAPH_DEFAULT_MEMORY_ANCHOR_TOP_K: u8 = 3;

// ---------------------------------------------------------------------------
// Public types.
// ---------------------------------------------------------------------------

/// The output of [`plan`]. Immutable; passed to the executor and
/// surfaced verbatim by EXPLAIN.
#[derive(Debug, Clone)]
pub struct QueryPlan {
    pub routing: RoutingDecision,
    /// Session scope every retriever in this plan searches within. Empty
    /// admits every session in the space. Non-empty admits only rows whose
    /// `session_id` is in the set, and `0` is the space's default session,
    /// counted like any other.
    ///
    /// The vector and text lanes test each candidate's own `session_id`.
    /// The graph walk tests the memory, the typed edge and the statement it
    /// reaches; an entity carries no session of its own — the same person
    /// appears across many sessions — so an entity is admitted by whichever
    /// gated row reached it. The scope narrows what a lane may return, never
    /// which tenant it may read: the `(namespace, space)` wall applies first
    /// and unconditionally.
    pub session_scope: Vec<u64>,
    pub retrievers: Vec<PlannedRetriever>,
    pub fusion: FusionStep,
    pub post_filters: FilterChain,
    pub limit: u32,
    pub estimated_cost_ms: f32,
    /// Retrieval profile picked from `routing.query_class`. The
    /// executor uses `weights` for RRF and `final_top_k` after the
    /// rerank stage; the planner already baked `per_retriever_top_n`
    /// into each [`PlannedRetriever::top_n`].
    pub profile: RetrievalProfile,
}

/// Per-retriever invocation. Richer than the router's
/// `RetrieverInvocation` (which only carries discriminant +
/// weight); the planner expands it with a config and the set of
/// pre-filters its lane may push into an index.
#[derive(Debug, Clone)]
pub struct PlannedRetriever {
    pub retriever: Retriever,
    pub weight: f32,
    pub top_n: usize,
    pub config: RetrieverConfig,
    /// Every constraint the request places on this lane's candidate
    /// universe. The lane projects it onto each index probe it issues
    /// ([`PreFilterSet::project`]); a member no probe admits is enforced
    /// by [`QueryPlan::post_filters`].
    pub pre_filter: PreFilterSet,
}

/// Per-retriever knobs. Variants match the semantic / lexical / graph
/// retriever configs.
#[derive(Debug, Clone)]
pub enum RetrieverConfig {
    Semantic {
        ef_search: usize,
        similarity_threshold: f32,
        timeout_ms: u32,
    },
    Lexical {
        bm25_k1: f32,
        bm25_b: f32,
        min_score: Option<f32>,
        timeout_ms: u32,
    },
    Graph {
        max_depth: u8,
        max_branching: u32,
        direction: GraphDirection,
        relation_types: Option<Vec<RelationTypeId>>,
        include_statements: bool,
        timeout_ms: u32,
        /// How the executor anchors the walk. Carried through
        /// from `RoutingDecision::graph_anchor_mode`.
        anchor_mode: GraphAnchorMode,
        /// When `anchor_mode == MemoryFromSemantic`, the
        /// executor walks from this many top semantic hits in
        /// parallel. Defaults to 3 — small enough to keep
        /// graph latency under a millisecond, large enough that
        /// at least one anchor will have rich neighbourhood.
        anchor_top_k: u8,
    },
}

/// The constraints the request places on one retriever's candidate
/// universe. Independent axes, all carried together: a lane receives
/// every member the request named, and projects them onto the probes it
/// issues. Each member is also carried by [`FilterChain`], so a member no
/// probe admits is still enforced before results reach the caller.
///
/// An absent member is **no constraint on that axis** — never a wildcard
/// that reaches rows the caller may not see. The `(namespace, space)`
/// tenant wall is enforced by the executor and by every target
/// independently of this set.
#[derive(Debug, Clone, Default)]
pub struct PreFilterSet {
    /// Spaces whose rows a target may rank. Empty names no space: a
    /// single-space read is pinned to the caller's own space by the
    /// executor, and a namespace-wide read admits every space the caller
    /// owns within its own namespace.
    pub space_ids: Vec<SpaceId>,
    /// Creation-time window. A memory axis: the statement corpora carry
    /// extraction time, not creation time.
    pub temporal: Option<TimeRange>,
    /// Statement kinds a target may rank. A statement axis: a memory, an
    /// entity and a relation carry no kind.
    pub statement_kinds: Vec<StatementKind>,
    /// Statement predicates a target may rank. A statement axis.
    pub predicate_ids: Vec<PredicateId>,
}

/// One index probe the executor issues. A lane that probes two corpora is
/// two targets, each admitting its own members, so the filters one probe
/// refuses never travel on the other probe's query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushdownTarget {
    /// The vector lane's HNSW probe. One filter set serves the memory and
    /// statement vector corpora together, so it admits only the axes both
    /// corpora carry.
    SemanticVectors,
    /// BM25 over memory text. Refuses the statement axes.
    LexicalMemoryText,
    /// BM25 over statement text. Refuses the memory creation-time window.
    LexicalStatementText,
    /// The typed-graph walk. Admits the space scope and nothing else.
    GraphWalk,
}

impl PushdownTarget {
    /// Short name EXPLAIN uses to say which of a lane's probes took a
    /// member the lane as a whole does not push everywhere.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::SemanticVectors => "vectors",
            Self::LexicalMemoryText => "memory_text",
            Self::LexicalStatementText => "statement_text",
            Self::GraphWalk => "walk",
        }
    }
}

/// The probes a lane issues, in the order the executor issues them. The
/// lexical lane's statement probe runs only for a request that searches
/// statements; it is listed here because the lane may issue it, and the
/// filters it would carry are decided here either way.
#[must_use]
pub fn pushdown_targets(retriever: Retriever) -> &'static [PushdownTarget] {
    match retriever {
        Retriever::Semantic => &[PushdownTarget::SemanticVectors],
        Retriever::Lexical => &[
            PushdownTarget::LexicalMemoryText,
            PushdownTarget::LexicalStatementText,
        ],
        Retriever::Graph => &[PushdownTarget::GraphWalk],
        Retriever::Statement => &[],
    }
}

impl PreFilterSet {
    /// The members `target` admits. Every other member is dropped here and
    /// enforced by [`FilterChain`] after fusion.
    ///
    /// - Every target admits the space scope: it is the axis that decides
    ///   which rows the caller may see at all, and the post-fusion chain
    ///   does not re-check it.
    /// - The creation-time window reaches the vector lane and the
    ///   memory-text probe. The statement-text probe refuses it and the
    ///   walk has no field for it.
    /// - The statement kind and predicate axes reach the statement-text
    ///   probe only. The memory-text probe refuses them; the vector lane
    ///   ranks memories in the same probe as statements, so a statement
    ///   axis there would gate memory rows that carry no such axis; the
    ///   walk has no field for either.
    #[must_use]
    pub fn project(&self, target: PushdownTarget) -> PreFilterSet {
        match target {
            PushdownTarget::SemanticVectors => PreFilterSet {
                space_ids: self.space_ids.clone(),
                temporal: self.temporal,
                statement_kinds: Vec::new(),
                predicate_ids: Vec::new(),
            },
            PushdownTarget::LexicalMemoryText => PreFilterSet {
                space_ids: self.space_ids.clone(),
                temporal: self.temporal,
                statement_kinds: Vec::new(),
                predicate_ids: Vec::new(),
            },
            PushdownTarget::LexicalStatementText => PreFilterSet {
                space_ids: self.space_ids.clone(),
                temporal: None,
                statement_kinds: self.statement_kinds.clone(),
                predicate_ids: self.predicate_ids.clone(),
            },
            PushdownTarget::GraphWalk => PreFilterSet {
                space_ids: self.space_ids.clone(),
                temporal: None,
                statement_kinds: Vec::new(),
                predicate_ids: Vec::new(),
            },
        }
    }
}

/// RRF step.
#[derive(Debug, Clone)]
pub struct FusionStep {
    pub k: u32,
    pub weights: PerRetrieverWeights,
}

#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error("query has no retrievable signal (no text, no entity anchor)")]
    NoSignal,
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------

/// Build a [`QueryPlan`] from a [`QueryRequest`].
///
/// Returns [`PlanError::NoSignal`] if the request has neither
/// text nor an entity anchor — without one of those, no
/// retriever would match (v1 limitation; filter-only mode
/// post-v1).
pub fn plan(req: &QueryRequest) -> Result<QueryPlan, PlanError> {
    let routing = route(req);

    if routing.retrievers.is_empty() {
        return Err(PlanError::NoSignal);
    }

    let limit = if req.limit == 0 {
        DEFAULT_RESULT_LIMIT
    } else {
        req.limit
    };
    let profile = RetrievalProfile::for_class(routing.query_class, limit as usize);
    let top_n = top_n_for(limit, profile.per_retriever_top_n, routing.list_intent);

    let retrievers: Vec<PlannedRetriever> = routing
        .retrievers
        .iter()
        .map(|inv| PlannedRetriever {
            retriever: inv.retriever,
            weight: inv.weight,
            top_n,
            config: retriever_config_for(inv.retriever, req, &routing),
            pre_filter: pre_filter_set_for(req, &routing),
        })
        .collect();

    let fusion = build_fusion_step(req, &retrievers, &profile);
    let post_filters = build_post_filters(req);
    let estimated_cost_ms = estimate_cost(&retrievers);

    Ok(QueryPlan {
        routing,
        session_scope: req.session_filter.clone(),
        retrievers,
        fusion,
        post_filters,
        limit,
        estimated_cost_ms,
        profile,
    })
}

// ---------------------------------------------------------------------------
// Builders.
// ---------------------------------------------------------------------------

/// Combine the caller's `limit` (× 3 oversample) with the
/// retrieval profile's `per_retriever_top_n` hint, then clamp into
/// [`MIN_TOP_N`, `MAX_TOP_N`]. The max keeps any one retriever's
/// per-query work bounded; the min guarantees fusion has enough
/// candidates even on small `top_k` requests where the user's
/// `× 3` value would otherwise undershoot.
///
/// `list_intent` raises the ceiling to [`LIST_MAX_TOP_N`]: a set
/// question's members are often individually weak matches that rank
/// deep, so the pool must be wide enough for them to reach fusion
/// before the merge/diversity stage spreads them. This is the coverage
/// half of list handling — entirely internal; the caller's `top_k`
/// still bounds what's returned.
fn top_n_for(limit: u32, profile_hint: usize, list_intent: bool) -> usize {
    let from_limit = (limit as usize).saturating_mul(3);
    let raw = from_limit.max(profile_hint);
    let ceiling = if list_intent {
        LIST_MAX_TOP_N
    } else {
        MAX_TOP_N
    };
    raw.clamp(MIN_TOP_N, ceiling)
}

fn retriever_config_for(
    retriever: Retriever,
    req: &QueryRequest,
    routing: &RoutingDecision,
) -> RetrieverConfig {
    let timeout_ms = PER_RETRIEVER_TIMEOUT_MS;
    match retriever {
        Retriever::Semantic => RetrieverConfig::Semantic {
            ef_search: SEMANTIC_DEFAULT_EF_SEARCH,
            similarity_threshold: SEMANTIC_DEFAULT_SIM_THRESHOLD,
            timeout_ms,
        },
        Retriever::Lexical => RetrieverConfig::Lexical {
            bm25_k1: LEXICAL_DEFAULT_BM25_K1,
            bm25_b: LEXICAL_DEFAULT_BM25_B,
            min_score: None,
            timeout_ms,
        },
        Retriever::Statement => unreachable!("statement postings belong to exact recall"),
        Retriever::Graph => {
            let _ = req;
            // Default Outgoing for entity mode (typed relations
            // are directional); Both for memory mode (substrate
            // edges include symmetric SimilarTo / Contradicts).
            let anchor_mode = routing.graph_anchor_mode.unwrap_or(GraphAnchorMode::Entity);
            let direction = match anchor_mode {
                GraphAnchorMode::Entity => GraphDirection::Outgoing,
                // Memory modes traverse symmetric substrate / Mentions
                // edges, so both directions. The cue mode is never set at
                // plan time (the executor injects it post-plan); the arm
                // exists for exhaustiveness.
                GraphAnchorMode::MemoryFromSemantic | GraphAnchorMode::MemoryFromEntityCue(_) => {
                    GraphDirection::Both
                }
            };
            // Memory-anchor walks include_statements is moot —
            // there are no statements on the substrate edge
            // table. Keep the field for entity mode.
            let include_statements = matches!(anchor_mode, GraphAnchorMode::Entity);
            RetrieverConfig::Graph {
                max_depth: GRAPH_DEFAULT_MAX_DEPTH,
                max_branching: GRAPH_DEFAULT_MAX_BRANCHING,
                direction,
                relation_types: None,
                include_statements,
                timeout_ms,
                anchor_mode,
                anchor_top_k: GRAPH_DEFAULT_MEMORY_ANCHOR_TOP_K,
            }
        }
    }
}

/// Collect every constraint the request places on a lane's candidate
/// universe. The axes are independent: naming one never suppresses
/// another, and each lane decides per probe which of them it can push
/// into an index ([`PreFilterSet::project`]).
///
/// The temporal axis is pushed only when the router judged the window
/// selective enough to be worth narrowing a candidate pool with
/// (`routing.temporal_pushdown`); the window is enforced post-fusion
/// either way.
fn pre_filter_set_for(req: &QueryRequest, routing: &RoutingDecision) -> PreFilterSet {
    PreFilterSet {
        space_ids: req.space_filter.clone(),
        temporal: if routing.temporal_pushdown {
            req.time_filter
        } else {
            None
        },
        statement_kinds: req.kind_filter.clone(),
        predicate_ids: req.predicate_filter.clone(),
    }
}

fn build_fusion_step(
    req: &QueryRequest,
    retrievers: &[PlannedRetriever],
    profile: &RetrievalProfile,
) -> FusionStep {
    // k: per-query override if present, else default.
    let k = req.fusion_config.as_ref().map(|c| c.k).unwrap_or(DEFAULT_K);

    // Three weight sources, layered per priority:
    //   1. caller-supplied `fusion_config.weights` (explicit override)
    //   2. router-derived weights (per-rule signal strength)
    //   3. profile weights (adaptive defaults from QueryClass)
    // We max across all three so the strongest signal wins per retriever.
    let request_weights = req.fusion_config.as_ref().map(|c| c.weights.clone());
    let router_weights = router_weights_from(retrievers);
    let profile_weights = &profile.weights;

    let weights = match request_weights {
        Some(rw) => PerRetrieverWeights {
            semantic: rw
                .semantic
                .max(router_weights.semantic)
                .max(profile_weights.semantic),
            lexical: rw
                .lexical
                .max(router_weights.lexical)
                .max(profile_weights.lexical),
            graph: rw
                .graph
                .max(router_weights.graph)
                .max(profile_weights.graph),
            temporal: rw.temporal.max(profile_weights.temporal),
        },
        None => PerRetrieverWeights {
            semantic: router_weights.semantic.max(profile_weights.semantic),
            lexical: router_weights.lexical.max(profile_weights.lexical),
            graph: router_weights.graph.max(profile_weights.graph),
            temporal: profile_weights.temporal,
        },
    };

    FusionStep { k, weights }
}

fn router_weights_from(retrievers: &[PlannedRetriever]) -> PerRetrieverWeights {
    let mut w = PerRetrieverWeights {
        semantic: 0.0,
        lexical: 0.0,
        graph: 0.0,
        temporal: 0.0,
    };
    for r in retrievers {
        match r.retriever {
            Retriever::Semantic => w.semantic = w.semantic.max(r.weight),
            Retriever::Lexical => w.lexical = w.lexical.max(r.weight),
            Retriever::Graph => w.graph = w.graph.max(r.weight),
            Retriever::Statement => {}
        }
    }
    w
}

fn build_post_filters(req: &QueryRequest) -> FilterChain {
    FilterChain {
        kind_filter: req.kind_filter.clone(),
        predicate_filter: req.predicate_filter.clone(),
        time_filter: req.time_filter,
        confidence_min: req.confidence_min,
        include_tombstoned: req.include_tombstoned,
        include_superseded: req.include_superseded,
        as_of_record_time_unix_nanos: req.as_of_record_time_unix_nanos,
    }
}

// ---------------------------------------------------------------------------
// Cost estimate (linear-sum, ms units).
// ---------------------------------------------------------------------------

/// Plan-time cost estimate in milliseconds: each lane's probe, fusion over the
/// lanes, and the filter chain's walk of the candidate pool.
///
/// The pool is the sum of the lanes' `top_n`, which is what the filter chain
/// walks. The caller's result limit truncates the answer after that walk and so
/// does not enter the estimate.
fn estimate_cost(retrievers: &[PlannedRetriever]) -> f32 {
    let mut cost = 0.0_f32;
    let mut candidates = 0.0_f32;
    for r in retrievers {
        candidates += r.top_n as f32;
        cost += match &r.config {
            RetrieverConfig::Semantic { ef_search, .. } => {
                SEMANTIC_FIXED_MS + (*ef_search as f32) * SEMANTIC_PER_EF_SEARCH_MS
            }
            RetrieverConfig::Lexical { .. } => {
                LEXICAL_FIXED_MS + (r.top_n as f32) * LEXICAL_PER_CANDIDATE_MS
            }
            RetrieverConfig::Graph { max_depth, .. } => {
                let d = f32::from(*max_depth);
                GRAPH_PER_DEPTH_SQUARED_MS * d * d
            }
        };
    }
    cost += FUSION_PER_LANE_MS * retrievers.len() as f32;
    cost += candidates * FILTER_CHAIN_PER_CANDIDATE_MS;
    cost
}

// ---------------------------------------------------------------------------
// Plan accessors / utilities (used by EXPLAIN and tests).
// ---------------------------------------------------------------------------

impl QueryPlan {
    /// Was the retriever set chosen by the router or by the
    /// caller's `RetrieverSelection::Explicit(...)`?
    #[must_use]
    pub fn is_explicit(&self) -> bool {
        matches!(
            self.routing.override_kind,
            crate::retrieval::router::OverrideKind::Explicit
        )
    }

    /// True when at least one index probe in this plan ranks inside the
    /// request's creation-time window. The window is enforced post-fusion
    /// by [`QueryPlan::post_filters`] whether or not a probe admits it.
    #[must_use]
    pub fn temporal_pushed_down(&self) -> bool {
        self.retrievers.iter().any(|r| {
            pushdown_targets(r.retriever)
                .iter()
                .any(|t| r.pre_filter.project(*t).temporal.is_some())
        })
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
