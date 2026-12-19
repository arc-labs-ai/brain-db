//! EXPLAIN + TRACE renderers.
//!
//! The plan-structure diagnostic format.
//!
//! - [`render_plan`] takes a `QueryPlan` and the `QueryRequest`
//!   it was planned from, and returns a human-readable text
//!   report — no execution.
//! - [`render_trace`] takes the plan + the request + a
//!   `QueryMetadata` and appends an EXECUTION block with
//!   per-retriever latency / status / result count,
//!   filter-chain survivor counts, and total wall-time.
//!
//! Both carry the request because the plan does not: the cue text
//! the report echoes on its `QUERY:` line is a property of the
//! request, and a report that cannot name the query it explains
//! cannot be matched to the query that produced it.
//!
//! Format is plain text, monospace-friendly, designed for
//! `tracing`-style logs or wire-text frames. JSON serialisation
//! lives in the wire layer.

use std::fmt::Write;

use crate::retrieval::executor::{QueryMetadata, RetrieverStatus};
use crate::retrieval::filters::FilterChainStats;
use crate::retrieval::planner::{
    pushdown_targets, PreFilterSet, PushdownTarget, QueryPlan, RetrieverConfig,
};
use crate::retrieval::router::{OverrideKind, QueryRequest, Retriever};

/// Longest cue text the `QUERY:` line prints, in bytes.
///
/// The wire layer bounds a request's text at 16 KiB, which is not a line. Past
/// this bound the line prints the prefix and the count of bytes it did not
/// print, so one report stays one screen and a long query is still identifiable.
const QUERY_ECHO_MAX_BYTES: usize = 512;

/// Render a `QueryPlan` as a human-readable EXPLAIN report.
///
/// EXPLAIN does not execute, so for RRF the effective smoothing constant
/// (derived adaptively from the candidate-pool size at execution) is not
/// yet known; the fusion line reports `k=adaptive`. TRACE, which executes,
/// renders the concrete effective k via [`render_trace`].
#[must_use]
pub fn render_plan(plan: &QueryPlan, request: &QueryRequest) -> String {
    render_plan_inner(plan, request, None)
}

/// Shared plan renderer. `effective_k` is the RRF constant execution
/// actually used (from [`QueryMetadata::effective_fusion_k`]); `None`
/// means the plan-only EXPLAIN path where no execution has happened.
fn render_plan_inner(plan: &QueryPlan, request: &QueryRequest, effective_k: Option<u32>) -> String {
    let mut s = String::new();
    render_query(&mut s, request);
    let _ = writeln!(s, "PLAN:");
    render_routing(&mut s, plan);
    render_pre_filters(&mut s, plan);
    render_retrievers(&mut s, plan);
    render_fusion(&mut s, plan, effective_k);
    render_post_filters(&mut s, plan);
    let _ = writeln!(s, "  LIMIT: {}", plan.limit);
    let _ = writeln!(s, "  ESTIMATED COST: {:.1}ms", plan.estimated_cost_ms);
    s
}

/// Render plan + execution metadata as a TRACE report.
///
/// The fusion line reports the effective k the engine fused at
/// ([`QueryMetadata::effective_fusion_k`]), so EXPLAIN/TRACE and execution
/// agree rather than always printing the plan's nominal k.
#[must_use]
pub fn render_trace(plan: &QueryPlan, request: &QueryRequest, metadata: &QueryMetadata) -> String {
    let mut s = render_plan_inner(plan, request, Some(metadata.effective_fusion_k));
    let _ = writeln!(s, "EXECUTION:");
    render_per_retriever(&mut s, metadata);
    render_filter_stats(&mut s, &metadata.filter_stats);
    let _ = writeln!(s, "  TOTAL LATENCY: {:.1}ms", metadata.total_latency_ms);
    s
}

/// The cue text this plan was built for, as the caller sent it.
///
/// Printed in its escaped form: the report is line-oriented and read by line
/// prefix, and the text is caller-supplied, so a query carrying a newline
/// cannot forge a second line of the report. A request with no cue text — a
/// bare entity anchor is a real plan — prints `<none>`. Text past
/// [`QUERY_ECHO_MAX_BYTES`] is cut at a character boundary and the bytes not
/// printed are counted.
fn render_query(s: &mut String, request: &QueryRequest) {
    let Some(text) = request.text.as_deref() else {
        let _ = writeln!(s, "QUERY: <none>");
        return;
    };
    if text.len() <= QUERY_ECHO_MAX_BYTES {
        let _ = writeln!(s, "QUERY: {text:?}");
        return;
    }
    let mut cut = QUERY_ECHO_MAX_BYTES;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    let _ = writeln!(
        s,
        "QUERY: {:?} (+{} more bytes)",
        &text[..cut],
        text.len() - cut,
    );
}

// ---------------------------------------------------------------------------
// Section renderers.
// ---------------------------------------------------------------------------

fn render_routing(s: &mut String, plan: &QueryPlan) {
    let kind = match plan.routing.override_kind {
        OverrideKind::Auto => "auto",
        OverrideKind::Explicit => "explicit-override",
    };
    let mut features: Vec<&'static str> = Vec::new();
    let f = &plan.routing.features;
    if f.has_text {
        features.push("text");
    }
    if f.has_entity_anchor {
        features.push("entity-anchor");
    }
    if f.contains_exact_id {
        features.push("exact-id");
    }
    if f.is_all_caps_tokens {
        features.push("all-caps");
    }
    if f.is_question {
        features.push("question");
    }
    if f.contains_entity_mention_heuristic {
        features.push("entity-mention");
    }
    if f.contains_temporal_expression {
        features.push("temporal-expr");
    }
    if f.has_time_filter {
        features.push("time-filter");
    }
    if f.has_type_filter {
        features.push("type-filter");
    }
    if f.has_predicate_filter {
        features.push("predicate-filter");
    }
    let _ = writeln!(s, "  ROUTING: {kind}, features=[{}]", features.join(", "));
}

/// What each lane pushes into an index, and nothing else.
///
/// A member is listed only when some probe of that lane admits it, so a
/// member on a lane's line reached an index. When only part of the lane
/// admits it, the probe that takes it is named as `@probe` — a lane whose
/// probes differ never reads as if both took the same filter. A member no
/// probe admits is absent here and appears on the POST_FILTERS line, which
/// is where it is enforced.
fn render_pre_filters(s: &mut String, plan: &QueryPlan) {
    let _ = writeln!(s, "  PRE_FILTERS:");
    for r in &plan.retrievers {
        let label = retriever_label(r.retriever);
        let targets = pushdown_targets(r.retriever);
        let mut parts: Vec<String> = Vec::new();
        for member in pre_filter_members(&r.pre_filter) {
            let admitting: Vec<PushdownTarget> = targets
                .iter()
                .copied()
                .filter(|t| member.admitted_by(&r.pre_filter.project(*t)))
                .collect();
            if admitting.is_empty() {
                continue;
            }
            if admitting.len() == targets.len() {
                parts.push(member.rendered);
            } else {
                let probes: Vec<&str> = admitting.iter().map(|t| t.label()).collect();
                parts.push(format!("{}@{}", member.rendered, probes.join("+")));
            }
        }
        let pf = if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(", ")
        };
        let scope = render_session_scope(&plan.session_scope);
        let _ = writeln!(s, "    {label}: {pf} | {scope}");
    }
}

/// One rendered member of a pre-filter set, paired with the test that says
/// whether a projection of that set still carries it.
struct RenderedMember {
    rendered: String,
    axis: PreFilterAxis,
}

#[derive(Clone, Copy)]
enum PreFilterAxis {
    SpaceIds,
    Temporal,
    StatementKinds,
    PredicateIds,
}

impl RenderedMember {
    fn admitted_by(&self, projected: &PreFilterSet) -> bool {
        match self.axis {
            PreFilterAxis::SpaceIds => !projected.space_ids.is_empty(),
            PreFilterAxis::Temporal => projected.temporal.is_some(),
            PreFilterAxis::StatementKinds => !projected.statement_kinds.is_empty(),
            PreFilterAxis::PredicateIds => !projected.predicate_ids.is_empty(),
        }
    }
}

/// The members the request actually constrained, in a stable order.
fn pre_filter_members(set: &PreFilterSet) -> Vec<RenderedMember> {
    let mut out: Vec<RenderedMember> = Vec::new();
    if !set.space_ids.is_empty() {
        out.push(RenderedMember {
            rendered: format!("space_ids({} items)", set.space_ids.len()),
            axis: PreFilterAxis::SpaceIds,
        });
    }
    if let Some(range) = set.temporal {
        out.push(RenderedMember {
            rendered: format!(
                "temporal({:?}..={:?})",
                range.from_unix_ms, range.to_unix_ms,
            ),
            axis: PreFilterAxis::Temporal,
        });
    }
    if !set.statement_kinds.is_empty() {
        out.push(RenderedMember {
            rendered: format!("statement_kind({:?})", set.statement_kinds),
            axis: PreFilterAxis::StatementKinds,
        });
    }
    if !set.predicate_ids.is_empty() {
        out.push(RenderedMember {
            rendered: format!("predicate_id({:?})", set.predicate_ids),
            axis: PreFilterAxis::PredicateIds,
        });
    }
    out
}

/// The session scope this lane searched within.
///
/// Every lane gates on the plan's session scope, so each lane line reports
/// the same scope and `sessions=all` names a request that narrowed to no
/// session at all. A named scope prints its size and its ids, so the default
/// session reads as `sessions(1)=[0]` and is never confused with the
/// unscoped form. Long scopes print the first ids and the count of the
/// remainder, keeping the line readable at the 1024-session bound.
fn render_session_scope(scope: &[u64]) -> String {
    const PREVIEW: usize = 8;
    if scope.is_empty() {
        return "sessions=all".to_string();
    }
    let shown: Vec<String> = scope.iter().take(PREVIEW).map(u64::to_string).collect();
    let remainder = scope.len().saturating_sub(shown.len());
    if remainder == 0 {
        format!("sessions({})=[{}]", scope.len(), shown.join(", "))
    } else {
        format!(
            "sessions({})=[{}, +{remainder} more]",
            scope.len(),
            shown.join(", "),
        )
    }
}

fn render_retrievers(s: &mut String, plan: &QueryPlan) {
    let _ = writeln!(s, "  RETRIEVERS:");
    for r in &plan.retrievers {
        match &r.config {
            RetrieverConfig::Semantic {
                ef_search,
                similarity_threshold,
                timeout_ms,
            } => {
                let _ = writeln!(
                    s,
                    "    SemanticRetriever(weight={:.3}, top_n={}, ef_search={}, threshold={:.2}, timeout={}ms)",
                    r.weight, r.top_n, ef_search, similarity_threshold, timeout_ms,
                );
            }
            RetrieverConfig::Lexical {
                bm25_k1,
                bm25_b,
                min_score,
                timeout_ms,
            } => {
                let _ = writeln!(
                    s,
                    "    LexicalRetriever(weight={:.3}, top_n={}, bm25_k1={:.2}, bm25_b={:.2}, min_score={:?}, timeout={}ms)",
                    r.weight, r.top_n, bm25_k1, bm25_b, min_score, timeout_ms,
                );
            }
            RetrieverConfig::Graph {
                max_depth,
                max_branching,
                direction,
                include_statements,
                timeout_ms,
                ..
            } => {
                let _ = writeln!(
                    s,
                    "    GraphRetriever(weight={:.3}, top_n={}, depth={}, branching={}, direction={:?}, include_statements={}, timeout={}ms)",
                    r.weight,
                    r.top_n,
                    max_depth,
                    max_branching,
                    direction,
                    include_statements,
                    timeout_ms,
                );
            }
        }
    }
}

fn render_fusion(s: &mut String, plan: &QueryPlan, effective_k: Option<u32>) {
    let w = &plan.fusion.weights;
    // Report the k execution actually fused at. When unknown, RRF picks k
    // adaptively from the pool size at run time.
    let k_display = match effective_k {
        Some(k) => k.to_string(),
        None => "adaptive".to_string(),
    };
    let _ = writeln!(
        s,
        "  FUSION: RRF(k={k_display}, weights={{sem={:.2}, lex={:.2}, gr={:.2}}})",
        w.semantic, w.lexical, w.graph,
    );
}

/// Everything the request runs after fusion, in the order it runs: the
/// filter-chain predicates, then the reorder stages the plan selects.
///
/// The `!tombstoned` / `!superseded` guards run on every request and are named
/// on every request. `recency` is named whenever the query carries a temporal
/// signal — a temporal expression, an explicit time filter, or an `as_of`
/// anchor; `diversity(mmr)` whenever the router detected list intent. Both
/// reorder the fused list without dropping a row, and the pair
/// `rerank_before_order` / `rerank_after_order` in a full-detail TRACE shows
/// what they moved.
///
/// The cross-encoder rerank stage is not named here: whether it runs is a
/// property of the shard, not of the plan, and TRACE reports it as `rerank`.
/// `none` names a request that filters on nothing, admits tombstoned and
/// superseded rows, and carries neither a temporal nor a list signal.
fn render_post_filters(s: &mut String, plan: &QueryPlan) {
    let chain = &plan.post_filters;
    let mut parts: Vec<String> = Vec::new();
    if !chain.kind_filter.is_empty() {
        parts.push(format!("kind in {:?}", chain.kind_filter));
    }
    if !chain.predicate_filter.is_empty() {
        parts.push(format!("predicate in {:?}", chain.predicate_filter));
    }
    if let Some(t) = chain.time_filter {
        parts.push(format!("time={:?}..={:?}", t.from_unix_ms, t.to_unix_ms));
    }
    if let Some(c) = chain.confidence_min {
        parts.push(format!("confidence >= {c:.2}"));
    }
    if !chain.include_tombstoned {
        parts.push("!tombstoned".into());
    }
    if !chain.include_superseded {
        parts.push("!superseded".into());
    }
    if plan.routing.temporal_pushdown || chain.as_of_record_time_unix_nanos.is_some() {
        parts.push("recency".into());
    }
    if plan.routing.list_intent {
        parts.push("diversity(mmr)".into());
    }
    let summary = if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join(", ")
    };
    let _ = writeln!(s, "  POST_FILTERS: {summary}");
}

fn render_per_retriever(s: &mut String, metadata: &QueryMetadata) {
    for outcome in &metadata.retriever_outcomes {
        let ms = metadata
            .retriever_latencies_ms
            .iter()
            .find(|(r, _)| *r == outcome.retriever)
            .map(|(_, ms)| *ms)
            .unwrap_or(0.0);
        let count = metadata
            .retriever_total_results
            .iter()
            .find(|(r, _)| *r == outcome.retriever)
            .map(|(_, c)| *c)
            .unwrap_or(0);
        let status = match &outcome.status {
            RetrieverStatus::Success => "ok".to_string(),
            RetrieverStatus::Skipped(reason) => format!("skipped({reason})"),
            RetrieverStatus::Timeout => "timeout".to_string(),
            RetrieverStatus::Failure(msg) => format!("failed({msg})"),
        };
        let _ = writeln!(
            s,
            "    {} latency={ms:.1}ms results={count} status={status}",
            retriever_label(outcome.retriever),
        );
    }
}

fn render_filter_stats(s: &mut String, stats: &FilterChainStats) {
    let _ = writeln!(
        s,
        "    Filter chain: {} → type {} → temporal {} → confidence {} → tombstone {} → supersession {} → limit {}",
        stats.before,
        stats.after_type,
        stats.after_temporal,
        stats.after_confidence,
        stats.after_tombstone,
        stats.after_supersession,
        stats.after_limit,
    );
}

fn retriever_label(r: Retriever) -> &'static str {
    match r {
        Retriever::Semantic => "Semantic",
        Retriever::Lexical => "Lexical",
        Retriever::Graph => "Graph",
        Retriever::Statement => "Statement",
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
