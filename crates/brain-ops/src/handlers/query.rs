//! Retrieval query introspection handlers.
//!
//! Wire entry points for the two retrieval-query introspection opcodes:
//!
//! - `QueryExplain`  (0x0161 / 0x01E1) — plan only; return rendered plan text.
//! - `QueryTrace`    (0x0162 / 0x01E2) — plan + execute; return rendered
//!   plan-with-execution text.
//!
//! EXPLAIN plans against the admitted generation's statistics, read in one
//! snapshot without executing. TRACE uses the shard retrievers.

use brain_core::StatementKind;
use brain_core::{EntityId, PredicateId};
use brain_index::SemanticQuery;
use brain_metadata::schema::predicate::predicate_lookup_by_qname;
use brain_metadata::schema::store::schema_active;
use brain_metadata::DeclScope;
use brain_planner::retrieval::executor::{execute, ExecutionError, RetrievalExecutorContext};
use brain_planner::retrieval::explain::render_trace;
use brain_planner::retrieval::filters::FilterError;
use brain_planner::retrieval::planner::{plan, PlanError};
use brain_planner::retrieval::router::{
    FusionConfig, PerRetrieverWeights, QueryRequest as PlannerQueryRequest, Retriever,
    RetrieverSelection, TimeRange,
};
use brain_protocol::{
    FusionConfigWire, QueryExplainRequest, QueryExplainResponse, QueryRequest as WireQueryRequest,
    QueryTraceRequest, QueryTraceResponse, RecallRequest, RetrieverSelectionWire, RetrieverWire,
    TimeRangeWire,
};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::limits::{check_byte_len, QUERY_TEXT_MAX_BYTES};

// ---------------------------------------------------------------------------
// Limits.
// ---------------------------------------------------------------------------

/// Max entries in `RetrieverSelectionWire::Explicit(_)`. Matches
/// the router's `MAX_RETRIEVERS = 3`.
pub const MAX_EXPLICIT_RETRIEVERS: usize = 3;

/// Max entries in a `predicate_filter`. Each entry costs a registry
/// lookup, so cap the count to bound per-request I/O against a crafted
/// payload.
pub const MAX_PREDICATE_FILTER: usize = 256;

/// Max entries in a `kind_filter`. Statement kinds are a small fixed
/// enum, so any honest filter is tiny; the cap rejects a crafted
/// oversized list with a clear error rather than mapping every byte.
pub const MAX_KIND_FILTER: usize = 256;

/// Max entries in a `session_filter`. The list is rescanned for every HNSW
/// node the vector lane visits and expands into one term query per id in the
/// lexical lane, so its length multiplies the cost of the whole read. Matches
/// the bound RECALL applies to the same field.
pub const MAX_SESSION_FILTER: usize = 1024;

// ---------------------------------------------------------------------------
// Handlers.
// ---------------------------------------------------------------------------

/// Outcome of resolving a `Vec<String>` predicate filter against the
/// registry: either we got the requested PredicateIds (possibly an
/// empty vector when the schemaless caller named no predicates we
/// know yet) or we short-circuited with an empty response because at
/// least one qname is unknown in schemaless mode.
enum PredicateResolution {
    Ok(Vec<PredicateId>),
    EmptyResultSet,
}

/// Lower the exact passage plan for the admitted generation against the
/// statistics RECALL plans with, the cue's term document frequency included. The
/// plan carries row estimates and its cost, and a plan RECALL would refuse is
/// refused with the same error. `keys(None)` opens the space key.
pub fn handle_query_explain<K: brain_metadata::SubjectDataKeys>(
    req: QueryExplainRequest,
    resident: &brain_planner::executor::ResidentSpaceRead,
    deadline: std::time::Instant,
    keys: impl FnOnce(Option<brain_core::SubjectId>) -> Result<K, brain_metadata::GenerationKeyError>,
) -> Result<QueryExplainResponse, OpError> {
    let query = req.query;
    if let RetrieverSelectionWire::Explicit(lanes) = &query.retrievers {
        if lanes.len() > MAX_EXPLICIT_RETRIEVERS {
            return Err(OpError::InvalidRequest(format!(
                "explicit retriever list exceeds {MAX_EXPLICIT_RETRIEVERS} entries",
            )));
        }
        return Err(OpError::InvalidRequest(
            "QUERY_EXPLAIN requires Auto retriever selection".into(),
        ));
    }
    if !query.kind_filter.is_empty()
        || !query.predicate_filter.is_empty()
        || query.time_filter.is_some()
        || query.as_of_record_time_unix_nanos.is_some()
        || query.confidence_min.is_some()
        || query.include_tombstoned
        || query.include_superseded
        || query.fusion_config.is_some()
    {
        return Err(OpError::InvalidRequest(
            "QUERY_EXPLAIN requires exact passage options without statement filters or fusion overrides"
                .into(),
        ));
    }
    let recall = RecallRequest {
        cue_text: query.text,
        subject_name: String::new(),
        max_results: query.limit,
        confidence_threshold: 0.0,
        session_filter: query.session_filter,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kind_filter: None,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: query.entity_anchor.is_some(),
        include_text: true,
        request_id: Some(query.request_id),
        txn_id: None,
        trace: false,
        act_as: None,
        scope: Default::default(),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
    };
    let stats = crate::handlers::recall::resident_recall_stats(resident, &recall.cue_text, keys)?;
    crate::handlers::recall::explain_resident_recall(recall, resident.identity(), stats, deadline)
}

/// TRACE — plan + execute, return rendered plan-with-execution text.
pub async fn handle_query_trace(
    req: QueryTraceRequest,
    ctx: &OpsContext,
) -> Result<QueryTraceResponse, OpError> {
    validate_text_length(&req.query.text)?;
    let predicate_ids = match resolve_predicate_filter(&req.query.predicate_filter, ctx)? {
        PredicateResolution::Ok(v) => v,
        PredicateResolution::EmptyResultSet => {
            return Ok(QueryTraceResponse {
                trace_text: "PLAN: skipped (predicate filter contains an unknown qname; \
                             schemaless mode short-circuits to empty result set)"
                    .into(),
                total_latency_ms: 0.0,
            });
        }
    };
    let planner_req = wire_to_planner_request(req.query, predicate_ids, ctx)?;
    let qp = plan(&planner_req).map_err(map_plan_error)?;
    // Prepare the semantic lane's query vector here, off the shard executor,
    // so the synchronous retriever trait never runs a model forward pass on
    // the reactor.
    //
    // A plan can carry a semantic lane with no query text: the router adds
    // `Semantic` on a bare entity anchor, gating only `Lexical` behind text.
    // The executor owns that case — `invoke_semantic` reports
    // `Skipped("no query text")` and the remaining lanes answer the query — so
    // an absent cue leaves the slot empty rather than failing the request.
    let plan_has_semantic_lane = qp
        .retrievers
        .iter()
        .any(|r| matches!(r.retriever, Retriever::Semantic));
    let semantic_query = match planner_req.text.as_deref() {
        Some(text) if plan_has_semantic_lane => {
            // The query vector embeds on the credential the caller's namespace
            // registered, at the narrowest scope holding one; a namespace with
            // none embeds on the operator's key. A plan with no semantic lane
            // resolves nothing, so a trace that will not embed takes no
            // credential read.
            let embedder = crate::handlers::embed_credential::embedder_for(
                ctx,
                &crate::handlers::embed_credential::caller_namespace_name(ctx),
                ctx.executor.caller_space.into(),
            );
            Some(SemanticQuery::Vector(Box::new(
                crate::embedding::embed_query_reactor_safe(&embedder, text)
                    .await
                    .map_err(|e| OpError::ExecError(brain_planner::ExecError::EmbedFailed(e)))?,
            )))
        }
        _ => None,
    };
    let exec_ctx = build_executor_context(ctx, semantic_query)?;
    // TRACE executes the full retrieval, statement corpus included.
    // `trace_detail = false`: QUERY_TRACE renders text from the always-on
    // count/latency fields already on `QueryMetadata`; it doesn't build a
    // wire `RecallTrace`, so it has no use for the opt-in per-item detail.
    let result = execute(&qp, &planner_req, true, false, &exec_ctx)
        .await
        .map_err(map_executor_error)?;
    Ok(QueryTraceResponse {
        trace_text: render_trace(&qp, &planner_req, &result.metadata),
        total_latency_ms: result.metadata.total_latency_ms,
    })
}

/// Resolve a wire `Vec<String>` predicate filter (canonical qnames)
/// to the planner's `Vec<PredicateId>`. Behavior:
///
/// - Empty input → empty output. No DB hit.
/// - Each qname is validated for `"namespace:name"` shape.
/// - Unknown qname in schemaless mode → return
///   [`PredicateResolution::EmptyResultSet`] so the handler can
///   short-circuit (no matching rows are possible).
/// - Unknown qname in schema-strict mode → `PredicateNotInSchema`.
fn resolve_predicate_filter(
    qnames: &[String],
    ctx: &OpsContext,
) -> Result<PredicateResolution, OpError> {
    if qnames.is_empty() {
        return Ok(PredicateResolution::Ok(Vec::new()));
    }
    if qnames.len() > MAX_PREDICATE_FILTER {
        return Err(OpError::InvalidRequest(format!(
            "predicate_filter has {} entries; max is {MAX_PREDICATE_FILTER}",
            qnames.len()
        )));
    }
    // The filter resolves in the scope the caller reads in: its space's own
    // declarations when it has them, otherwise the namespace's.
    let caller_space: [u8; 16] = ctx.executor.caller_space.into();
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    let mut out = Vec::with_capacity(qnames.len());
    for q in qnames {
        if q.is_empty() || !q.contains(':') {
            return Err(OpError::InvalidRequest(format!(
                "predicate filter qname {q:?} must be \"namespace:name\""
            )));
        }
        let (ns, name) = q
            .split_once(':')
            .ok_or_else(|| OpError::InvalidRequest("predicate qname missing ':'".into()))?;
        let active_version = schema_active(&rtxn, DeclScope::space(ns, caller_space))
            .map_err(|e| OpError::Internal(format!("schema_active: {e}")))?;
        match predicate_lookup_by_qname(&rtxn, DeclScope::space(ns, caller_space), name)
            .map_err(|e| OpError::InvalidRequest(format!("predicate lookup ({q:?}): {e}")))?
        {
            Some(p) => out.push(p.id),
            None => {
                if let Some(version) = active_version {
                    return Err(OpError::PredicateNotInSchema {
                        predicate: q.clone(),
                        namespace: ns.to_string(),
                        version,
                    });
                }
                return Ok(PredicateResolution::EmptyResultSet);
            }
        }
    }
    Ok(PredicateResolution::Ok(out))
}

// ---------------------------------------------------------------------------
// Validation / translation helpers.
// ---------------------------------------------------------------------------

fn validate_text_length(text: &str) -> Result<(), OpError> {
    check_byte_len("query text", text.len(), QUERY_TEXT_MAX_BYTES)
}

fn wire_to_planner_request(
    req: WireQueryRequest,
    predicate_filter: Vec<PredicateId>,
    ctx: &OpsContext,
) -> Result<PlannerQueryRequest, OpError> {
    let text = if req.text.is_empty() {
        None
    } else {
        Some(req.text)
    };
    let entity_anchor = req.entity_anchor.map(EntityId::from_bytes);
    if req.kind_filter.len() > MAX_KIND_FILTER {
        return Err(OpError::InvalidRequest(format!(
            "kind_filter has {} entries; max is {MAX_KIND_FILTER}",
            req.kind_filter.len()
        )));
    }
    if req
        .session_filter
        .as_ref()
        .is_some_and(|s| s.len() > MAX_SESSION_FILTER)
    {
        return Err(OpError::InvalidRequest(format!(
            "session_filter has {} entries; max is {MAX_SESSION_FILTER}",
            req.session_filter.as_ref().map_or(0, Vec::len)
        )));
    }
    let kind_filter = req
        .kind_filter
        .iter()
        .copied()
        .map(statement_kind_from_byte)
        .collect::<Result<Vec<_>, OpError>>()?;
    let time_filter = req.time_filter.map(time_range_from_wire);
    let retrievers = retriever_selection_from_wire(req.retrievers)?;
    let fusion_config = req.fusion_config.map(fusion_config_from_wire);
    Ok(PlannerQueryRequest {
        text,
        entity_anchor,
        kind_filter,
        predicate_filter,
        time_filter,
        // Optional per-session scoping, mirroring RECALL. `None` or an
        // empty set means no session restriction.
        session_filter: req.session_filter.clone().unwrap_or_default(),
        // Strict per-space isolation: every row belongs to exactly one space,
        // so QUERY is scoped to the caller's own space (from the key), never
        // widened by a client field.
        space_filter: vec![ctx.executor.caller_space],
        confidence_min: req.confidence_min,
        include_tombstoned: req.include_tombstoned,
        include_superseded: req.include_superseded,
        as_of_record_time_unix_nanos: req.as_of_record_time_unix_nanos,
        limit: req.limit,
        retrievers,
        fusion_config,
    })
}

fn statement_kind_from_byte(b: u8) -> Result<StatementKind, OpError> {
    // 0-based kind byte (matches `StatementKind::as_u8`). Every byte is a
    // valid kind now (builtin 0..=5, else Custom).
    Ok(StatementKind::from_u8(b))
}

fn time_range_from_wire(w: TimeRangeWire) -> TimeRange {
    TimeRange {
        from_unix_ms: w.from_unix_ms,
        to_unix_ms: w.to_unix_ms,
    }
}

fn retriever_selection_from_wire(w: RetrieverSelectionWire) -> Result<RetrieverSelection, OpError> {
    match w {
        RetrieverSelectionWire::Auto => Ok(RetrieverSelection::Auto),
        RetrieverSelectionWire::Explicit(list) => {
            if list.len() > MAX_EXPLICIT_RETRIEVERS {
                return Err(OpError::InvalidRequest(format!(
                    "explicit retriever list exceeds {MAX_EXPLICIT_RETRIEVERS} entries",
                )));
            }
            let list = list.into_iter().map(retriever_from_wire).collect();
            Ok(RetrieverSelection::Explicit(list))
        }
    }
}

fn retriever_from_wire(w: RetrieverWire) -> Retriever {
    match w {
        RetrieverWire::Semantic => Retriever::Semantic,
        RetrieverWire::Lexical => Retriever::Lexical,
        RetrieverWire::Graph => Retriever::Graph,
    }
}

fn fusion_config_from_wire(w: FusionConfigWire) -> FusionConfig {
    FusionConfig {
        k: w.k,
        weights: PerRetrieverWeights {
            semantic: w.semantic_weight,
            lexical: w.lexical_weight,
            graph: w.graph_weight,
            temporal: 0.5,
        },
    }
}

// ---------------------------------------------------------------------------
// Executor context assembly.
// ---------------------------------------------------------------------------

fn build_executor_context(
    ctx: &OpsContext,
    semantic_query: Option<SemanticQuery>,
) -> Result<RetrievalExecutorContext, OpError> {
    Ok(RetrievalExecutorContext {
        semantic: ctx.semantic_retriever.clone(),
        lexical: ctx.lexical_retriever.clone(),
        graph: ctx.graph_retriever.clone(),
        metadata: ctx.executor.tenant_store()?.clone(),
        caller_namespace: ctx.executor.caller_namespace.raw(),
        caller_space: ctx.executor.caller_space,
        // QUERY is always single-space scoped — namespace-wide is a
        // RECALL-only capability.
        scope_mode: brain_metadata::ScopeMode::Space,
        // Rerank is always-on for QUERY just as for RECALL: the
        // executor reranks whenever the cross-encoder is loaded. When
        // the operator disabled the load this is `None` and the query
        // returns RRF-only.
        cross_encoder: ctx.cross_encoder.as_arc().cloned(),
        space_vectors: ctx.executor.space_vectors.clone(),
        // QUERY_TRACE prepares the asymmetric query vector before execution;
        // a missing vector leaves the semantic lane explicitly skipped.
        semantic_query,
    })
}

// (The above mirrors the analogous block in `handle_recall`; the
// retrievers are now mandatory Arcs so each `clone()` is just an
// Arc bump.)

// ---------------------------------------------------------------------------
// Error mapping.
// ---------------------------------------------------------------------------

fn map_plan_error(e: PlanError) -> OpError {
    match e {
        PlanError::NoSignal => {
            OpError::InvalidRequest("query has neither text nor entity anchor".into())
        }
    }
}

fn map_executor_error(e: ExecutionError) -> OpError {
    match e {
        // A filter that refuses the request is the caller's to fix, not a
        // fault: it must not reach them as an internal error.
        ExecutionError::Filter(FilterError::InvalidRequest { field, message }) => {
            OpError::InvalidRequest(format!("{field}: {message}"))
        }
        ExecutionError::Filter(inner) => OpError::Internal(format!("filter chain: {inner}")),
        ExecutionError::Recency(inner) => OpError::Internal(format!("recency ranking: {inner}")),
    }
}
