//! Rule-based query router.
//!
//! Given a [`QueryRequest`], selects retrievers and weights from what the
//! caller declared: the answer shape (`want`), the time window, an entity
//! anchor and the filters. The cue text's words never change a weight, so a
//! cue in any language or domain routes the same for the same declaration.
//! Output is a [`RoutingDecision`] consumed by the planner.

use std::collections::HashMap;

use brain_core::StatementKind;
use brain_core::{EntityId, PredicateId, SpaceId};

use crate::resolution::Want;

// ---------------------------------------------------------------------------
// Constants.
// ---------------------------------------------------------------------------

/// Max retrievers selected by the auto router.
pub const MAX_RETRIEVERS: usize = 3;

/// Longest word span, in words, offered to entity resolution as a cue.
const CUE_SPAN_MAX_WORDS: usize = 4;

/// Most cue spans one query offers to entity resolution; bounds the resolver
/// lookups a single query can cost.
const CUE_SPANS_MAX: usize = 64;

// ---------------------------------------------------------------------------
// Public types.
// ---------------------------------------------------------------------------

/// Structured query request.
#[derive(Debug, Clone, Default)]
pub struct QueryRequest {
    pub text: Option<String>,
    pub entity_anchor: Option<EntityId>,
    pub kind_filter: Vec<StatementKind>,
    pub predicate_filter: Vec<PredicateId>,
    pub time_filter: Option<TimeRange>,
    pub confidence_min: Option<f32>,
    pub include_tombstoned: bool,
    pub include_superseded: bool,
    /// Memory-context scope. When non-empty the front gate restricts
    /// every retriever to memories with `session_id` in this set —
    /// pushed into the semantic closure and the lexical query's
    /// boolean MUST clause so the filter scopes the search universe
    /// before any expensive stage, not as a post-projection prune.
    pub session_filter: Vec<u64>,
    /// Space-scope filter. When non-empty the front gate restricts
    /// every retriever to memories whose `space_id` is in this set.
    /// The recall handler defaults this to `[caller_space]` so each
    /// space sees only its own memories without any explicit flag —
    /// `--include-other-spaces` on the wire side empties the list to
    /// recover the across-spaces view.
    pub space_filter: Vec<SpaceId>,
    /// Bi-temporal time-travel — return only statements the substrate
    /// believed at this record-time unix-nanos. `None` is the default
    /// "current state" query. The retrieval query API and admin tooling
    /// expose this selector.
    pub as_of_record_time_unix_nanos: Option<u64>,
    /// The answer shape the caller declared. A set-shaped `want` (`Set`,
    /// `Contested`, `Scalar`) widens each retriever's pool and spreads
    /// near-duplicates; `None`, `Singular` and `Passages` route alike.
    pub want: Option<Want>,
    pub limit: u32,
    pub retrievers: RetrieverSelection,
    pub fusion_config: Option<FusionConfig>,
}

/// Inclusive-start / inclusive-end window. `None` bounds mean
/// open-ended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimeRange {
    pub from_unix_ms: Option<u64>,
    pub to_unix_ms: Option<u64>,
}

/// Either the router picks retrievers (`Auto`) or the client
/// names them (`Explicit`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum RetrieverSelection {
    #[default]
    Auto,
    Explicit(Vec<Retriever>),
}

/// Per-query fusion config that the planner reads.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionConfig {
    pub k: u32,
    pub weights: PerRetrieverWeights,
}

/// Per-retriever RRF weight. Semantic / lexical / graph default to 1.0
/// and are the three weights fusion reads — there are exactly three
/// retrievers.
///
/// `temporal` is not a retriever weight. It scales the post-fusion
/// recency boost ([`crate::retrieval::recency::apply_recency_boost`]),
/// and at its 0.5 default a brand-new memory earns at most half of one
/// top-rank vote. A non-positive value disables the boost.
#[derive(Debug, Clone, PartialEq)]
pub struct PerRetrieverWeights {
    pub semantic: f32,
    pub lexical: f32,
    pub graph: f32,
    pub temporal: f32,
}

impl Default for PerRetrieverWeights {
    fn default() -> Self {
        Self {
            semantic: 1.0,
            lexical: 1.0,
            graph: 1.0,
            temporal: 0.5,
        }
    }
}

/// Coarse query class used to pick a [`RetrievalProfile`]. The
/// router derives this from the request's declarations; the planner
/// reads it to pick adaptive top-K and per-retriever weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryClass {
    /// Caller supplied an `EntityId` anchor. The graph retriever is the
    /// precision driver and carries this class's heaviest weight.
    EntityAnchored,
    /// Cue text with no anchor and a single-answer or passage `want`.
    /// Semantic embedding carries the weight.
    Paraphrase,
    /// Cue text with no anchor and a set-shaped `want`. Weighted like
    /// Paraphrase, but the per-retriever pool ceiling rises from
    /// `MAX_TOP_N` to `LIST_MAX_TOP_N`, so set members that rank deep
    /// still reach fusion.
    ListAggregation,
    /// Everything else — used when no other class fits and as the
    /// fallback for empty / filter-only queries.
    Default,
}

/// What the planner plugs into the per-query fusion config, based on the
/// [`QueryClass`]. The weights tune which retriever's rank-1 hit
/// dominates fusion. A profile never lowers a weight the caller or the
/// router asked for: the planner takes the maximum of all three.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalProfile {
    pub weights: PerRetrieverWeights,
    /// Per-retriever pool-width hint. It is only a hint: the planner
    /// takes `max(limit * 3, hint)` and clamps that into
    /// `[MIN_TOP_N, ceiling]`, so the hint changes the pool width only
    /// for the narrow band of `limit` where `limit * 3` falls below it.
    /// A pool is widened past `MAX_TOP_N` by list intent alone, never by
    /// this hint.
    pub per_retriever_top_n: usize,
    pub final_top_k: usize,
}

impl RetrievalProfile {
    /// Build a profile for the given class. `requested_top_k` is
    /// the caller's `limit` (or the planner's default when
    /// unspecified) and rides through unchanged so the user's
    /// `top_k` request always wins.
    #[must_use]
    pub fn for_class(class: QueryClass, requested_top_k: usize) -> Self {
        match class {
            QueryClass::EntityAnchored => Self {
                weights: PerRetrieverWeights {
                    semantic: 1.0,
                    lexical: 0.7,
                    graph: 2.0,
                    temporal: 0.5,
                },
                per_retriever_top_n: 50,
                final_top_k: requested_top_k,
            },
            QueryClass::Paraphrase => Self {
                weights: PerRetrieverWeights {
                    semantic: 1.5,
                    // Lexical ranks within its own lane without displacing the
                    // semantic ordering, and stays non-zero because it reaches
                    // rows the semantic pool does not. A cue whose own terms
                    // reach only a small slice of the corpus is served worse by
                    // this weighting, and the router has no corpus signal to
                    // tell the two apart: one weight serves both shapes.
                    lexical: 0.5,
                    // The unanchored memory-rider is a weak,
                    // lower-precision signal; keep it from swaying the
                    // semantic-led ordering on free-text queries.
                    graph: 0.5,
                    temporal: 0.5,
                },
                per_retriever_top_n: 200,
                final_top_k: requested_top_k,
            },
            // Semantic-led like Paraphrase, but a much wider per-retriever
            // pool so deeply-ranked set members enter fusion. Diversity
            // can't surface a member that never made the pool — the
            // coverage gap that made an earlier diversity-only attempt
            // ineffective. `final_top_k` still rides the caller's request.
            QueryClass::ListAggregation => Self {
                weights: PerRetrieverWeights {
                    semantic: 1.5,
                    lexical: 0.5,
                    graph: 0.5,
                    temporal: 0.5,
                },
                per_retriever_top_n: 400,
                final_top_k: requested_top_k,
            },
            QueryClass::Default => Self {
                weights: PerRetrieverWeights::default(),
                per_retriever_top_n: 100,
                final_top_k: requested_top_k,
            },
        }
    }
}

/// Classify a request into a single [`QueryClass`]. The priority
/// is: entity anchor → `EntityAnchored`; cue text with a set-shaped
/// `want` → `ListAggregation`; other cue text → `Paraphrase`; no text
/// and no anchor → `Default`. Filter-only requests fall to `Default`
/// because no retriever signal is left to weight.
#[must_use]
pub fn classify_query(features: &ClassificationFeatures) -> QueryClass {
    if features.has_entity_anchor {
        // An anchored set request keeps the graph-led profile; the
        // coverage + merge ride the orthogonal `list_intent` flag, not
        // the class.
        QueryClass::EntityAnchored
    } else if features.has_text {
        if features.wants_set {
            QueryClass::ListAggregation
        } else {
            QueryClass::Paraphrase
        }
    } else {
        QueryClass::Default
    }
}

/// Retriever discriminant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Retriever {
    Semantic,
    Lexical,
    Graph,
    Statement,
}

/// What the router decided. Consumed by the planner to build the
/// executable plan DAG.
#[derive(Debug, Clone)]
pub struct RoutingDecision {
    pub features: ClassificationFeatures,
    pub retrievers: Vec<RetrieverInvocation>,
    pub override_kind: OverrideKind,
    /// The filter chain sees this — if true, push the temporal
    /// predicate into the retrievers as a pre-filter rather than
    /// applying it post-fusion.
    pub temporal_pushdown: bool,
    /// How the graph retriever (if any) anchors its walk.
    /// `Entity` is the typed-typed-graph mode (relations table);
    /// `MemoryFromSemantic` tells the executor to materialise
    /// the anchor set from semantic top-K and walk the substrate
    /// edge tables. `None` when graph isn't selected.
    pub graph_anchor_mode: Option<GraphAnchorMode>,
    /// Coarse classification used downstream to pick adaptive
    /// top-K and per-retriever weights via [`RetrievalProfile`].
    pub query_class: QueryClass,
    /// The caller declared a set-shaped `want`. Orthogonal to
    /// `query_class` so it also holds on entity-anchored set requests.
    /// The planner widens each pool for it and the executor runs the
    /// merge/diversity stage.
    pub list_intent: bool,
}

/// Where the graph retriever gets its starting nodes. The
/// router picks the mode; the executor reads `graph_anchor_mode`
/// to dispatch the right walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphAnchorMode {
    /// Caller supplied an entity in `QueryRequest.entity_anchor`.
    /// The graph walks the typed relations table from that
    /// entity.
    Entity,
    /// No entity anchor but the request carries cue text. The
    /// executor runs semantic first, takes its top-K memory
    /// hits, and walks substrate edges from each. This keeps
    /// graph contributing on schemaless deployments where no
    /// `EntityId` is ever known.
    MemoryFromSemantic,
    /// The router left a blind [`Self::MemoryFromSemantic`] lane, but the
    /// executor resolved the query's named subject to this entity
    /// against the canonical-name index. It walks one hop from the
    /// entity over `Mentions` edges so the memories that name the
    /// subject enter fusion directly — a sharper anchor than the
    /// semantic top-K guess. Never produced by the router (it has no
    /// DB access); injected by the executor post-plan.
    MemoryFromEntityCue(EntityId),
}

/// Every contiguous span of up to [`CUE_SPAN_MAX_WORDS`] whitespace-separated
/// words in the cue, longest first, each word trimmed of leading and trailing
/// non-alphanumeric characters, without duplicates and at most
/// [`CUE_SPANS_MAX`] of them. A span is only a candidate: the executor resolves
/// each against the space's stored entity names, and a span that names no
/// stored entity resolves to nothing. The stored names are the precision gate;
/// the span's spelling, casing and language decide nothing.
#[must_use]
pub fn entity_cue_candidates(text: &str) -> Vec<String> {
    let words: Vec<&str> = text
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .collect();
    let mut out: Vec<String> = Vec::new();
    for len in (1..=CUE_SPAN_MAX_WORDS.min(words.len())).rev() {
        for window in words.windows(len) {
            let span = window.join(" ");
            if !out.contains(&span) {
                out.push(span);
                if out.len() == CUE_SPANS_MAX {
                    return out;
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub struct RetrieverInvocation {
    pub retriever: Retriever,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverrideKind {
    Auto,
    Explicit,
}

/// The request's declarations — the router's decision input. Every
/// field comes from a request field; none is read from the cue's words.
/// EXPLAIN reports each one that is set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClassificationFeatures {
    pub has_text: bool,
    pub has_entity_anchor: bool,
    pub has_time_filter: bool,
    pub has_type_filter: bool,
    pub has_predicate_filter: bool,
    /// The caller declared a set-shaped `want` (`Set`, `Contested` or
    /// `Scalar`).
    pub wants_set: bool,
}

// ---------------------------------------------------------------------------
// Routing entry point.
// ---------------------------------------------------------------------------

/// Route a [`QueryRequest`] into a [`RoutingDecision`].
#[must_use]
pub fn route(req: &QueryRequest) -> RoutingDecision {
    let features = classify(req);

    // Explicit override — honour client choice verbatim, flat
    // weight 1.0 per retriever (per-retriever weight tuning
    // rides in fusion_config).
    //
    // Max retrievers per query: 3 (all of semantic, lexical, graph
    // if matched). The cap applies uniformly — the explicit override does NOT
    // bypass it. The client already enforces this at construction
    // (`RetrieverSelection::explicit()`), but a raw wire caller
    // or another-language client could submit a longer list. We
    // dedup + truncate here so the planner's downstream
    // assumptions (per-retriever slot count, fusion config arity)
    // hold regardless of caller.
    if let RetrieverSelection::Explicit(list) = &req.retrievers {
        tracing::info!(
            target: "brain_planner::router",
            count = list.len(),
            "retriever override accepted",
        );
        // Preserve the caller's order on dedup so trace output is
        // predictable.
        let mut seen: Vec<Retriever> = Vec::with_capacity(list.len().min(MAX_RETRIEVERS));
        for r in list {
            if !seen.contains(r) {
                seen.push(*r);
                if seen.len() == MAX_RETRIEVERS {
                    if list.len() > MAX_RETRIEVERS {
                        tracing::warn!(
                            target: "brain_planner::router",
                            requested = list.len(),
                            cap = MAX_RETRIEVERS,
                            "explicit retriever list exceeded cap; truncating",
                        );
                    }
                    break;
                }
            }
        }
        let retrievers: Vec<RetrieverInvocation> = seen
            .into_iter()
            .map(|retriever| RetrieverInvocation {
                retriever,
                weight: 1.0,
            })
            .collect();
        let temporal_pushdown = features.has_time_filter;
        let graph_anchor_mode = pick_graph_anchor_mode(&retrievers, &features);
        let query_class = classify_query(&features);
        let list_intent = features.wants_set;
        return RoutingDecision {
            features,
            retrievers,
            override_kind: OverrideKind::Explicit,
            temporal_pushdown,
            graph_anchor_mode,
            query_class,
            list_intent,
        };
    }

    // Auto routing — union of matching rules with max-weight.
    let mut weights: HashMap<Retriever, f32> = HashMap::new();

    // Rule 1: entity-anchored. The graph lane walks the entity graph from
    // the caller's entity id, so it fires only on a declared anchor.
    if features.has_entity_anchor {
        upsert_max(&mut weights, Retriever::Graph, 2.0);
        upsert_max(&mut weights, Retriever::Semantic, 1.0);
        if features.has_text {
            upsert_max(&mut weights, Retriever::Lexical, 0.5);
        }
    }

    // Rule 2: default free-text — semantic + lexical only, no graph lane.
    // Similar-memory recall is the semantic retriever's job.
    //
    // A cue that reached this rule carries no anchor. Lexical ranks within
    // its own lane without displacing the semantic ordering, and stays
    // non-zero because it still reaches rows the semantic pool does not. The
    // `Paraphrase` and `ListAggregation` profiles carry the same weight: the planner takes the
    // MAXIMUM of the rule's weight and the profile's, so raising either one
    // alone raises the lane.
    if weights.is_empty() && features.has_text {
        upsert_max(&mut weights, Retriever::Semantic, 1.0);
        upsert_max(&mut weights, Retriever::Lexical, 0.5);
    }

    // The time window and the type filter add no retrievers — they signal
    // the filter chain. Only a declared time window pushes the temporal
    // predicate.
    let temporal_pushdown = features.has_time_filter;

    // Cap at MAX_RETRIEVERS by weight descending; stable
    // tie-break by retriever discriminant order.
    let mut sorted: Vec<(Retriever, f32)> = weights.into_iter().collect();
    sorted.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| discriminant_order(a.0).cmp(&discriminant_order(b.0)))
    });
    sorted.truncate(MAX_RETRIEVERS);

    let retrievers: Vec<RetrieverInvocation> = sorted
        .into_iter()
        .map(|(retriever, weight)| RetrieverInvocation { retriever, weight })
        .collect();

    let graph_anchor_mode = pick_graph_anchor_mode(&retrievers, &features);
    let query_class = classify_query(&features);
    let list_intent = features.wants_set;
    RoutingDecision {
        features,
        retrievers,
        override_kind: OverrideKind::Auto,
        temporal_pushdown,
        graph_anchor_mode,
        query_class,
        list_intent,
    }
}

/// Decide which graph mode the executor should run. Entity mode
/// when the request carried an entity anchor; memory-from-
/// semantic when graph is selected without an anchor but with
/// text (the schemaless retrieval path). `None` when graph isn't in
/// the retriever set at all.
fn pick_graph_anchor_mode(
    retrievers: &[RetrieverInvocation],
    features: &ClassificationFeatures,
) -> Option<GraphAnchorMode> {
    let has_graph = retrievers.iter().any(|r| r.retriever == Retriever::Graph);
    if !has_graph {
        return None;
    }
    if features.has_entity_anchor {
        Some(GraphAnchorMode::Entity)
    } else if features.has_text {
        Some(GraphAnchorMode::MemoryFromSemantic)
    } else {
        // Graph selected with neither entity anchor nor text —
        // shouldn't reach here under the current rules, but if
        // it does the executor's Graph invocation will simply
        // skip with "no anchor" rather than panic.
        None
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn classify(req: &QueryRequest) -> ClassificationFeatures {
    ClassificationFeatures {
        has_text: req.text.is_some(),
        has_entity_anchor: req.entity_anchor.is_some(),
        has_time_filter: req.time_filter.is_some(),
        has_type_filter: !req.kind_filter.is_empty(),
        has_predicate_filter: !req.predicate_filter.is_empty(),
        wants_set: matches!(req.want, Some(Want::Set | Want::Contested | Want::Scalar)),
    }
}

fn upsert_max(weights: &mut HashMap<Retriever, f32>, r: Retriever, w: f32) {
    weights
        .entry(r)
        .and_modify(|cur| {
            if w > *cur {
                *cur = w;
            }
        })
        .or_insert(w);
}

fn discriminant_order(r: Retriever) -> u8 {
    match r {
        Retriever::Semantic => 0,
        Retriever::Lexical => 1,
        Retriever::Graph => 2,
        Retriever::Statement => 3,
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
