//! RECALL handler.
//!
//! RECALL is one verb, one code path: every request walks the same
//! plan → fan-out → fuse → filter → enrich → project pipeline, and then
//! hands the pool to `brain_planner::resolution::resolve`. A space recall
//! plans a semantic lane and a lexical lane, plus a one-hop graph lane when
//! the caller sets `include_graph`; memories only the graph reaches rank
//! behind every direct hit and are listed in the trace's `graph_only_demoted`.
//! Claim options (`subject_name`, `resolved_cell`, `claims_cursor`) and
//! `scope=Namespace` are refused with the field named. A schema upload does
//! not gate retrieval; it only narrows what STATEMENT_CREATE / RELATION_CREATE
//! / predicate filters accept.
//!
//! **Retrieval produces candidates; it does not produce an answer.** Nothing
//! in this file decides a shape. The pool reaches
//! `brain_planner::resolution::resolve` as ids in fused-rank order — no score,
//! nothing to re-sort — and the shape comes back from the cell index. The
//! RECALL wire carries no predicate, so no RECALL can declare a cell: the
//! shape is `PASSAGES`, bounded by `passage_limit`, and the plan records that
//! it was not DECLARED rather than that nothing matched.
//!
//! A filter, an `exclude`, the budget, the diversity penalty and a declining
//! lane each change the EVIDENCE and none of them changes the SHAPE. A
//! retrieval shortfall therefore cannot answer "there is no such fact".
//!
//! **Attribution is one of those filters.** Retrieval answers what is
//! topically near the cue; it does not answer whose fact a candidate carries,
//! and the two come apart whenever two people share a topic. When the caller
//! declares a subject that resolves to a PERSON, each candidate's recorded
//! roles are read and a candidate the store says is about someone else is
//! dropped from the membership set, with the drop ledgered so
//! `evidence_complete` goes false. The gate FAILS OPEN — an unresolvable
//! name, a non-person anchor, an un-extracted store and a candidate with no
//! recorded roles all ADMIT — so the guarantee is BEST-EFFORT: it reduces
//! misattribution and does not eliminate it. It is not the tenant wall:
//! scope decides which rows the caller may read at all and comes from the
//! key, while attribution decides which subject WITHIN that scope a readable
//! row is about.
//!
//! In-txn reads: when the caller passes `req.txn_id`, the transaction's
//! pending writes are overlaid on the committed result, so RECALL inside a
//! transaction sees its own writes (read-your-writes) and never a row the
//! transaction deleted.

use redb::ReadableTable;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{EntityId, MemoryId, SessionId};
use brain_index::RankedItemId;
use brain_index::SemanticQuery;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::TextReader;
use brain_planner::executor::{
    ExactRecallInputs, ExactRecallMetrics, QueryDeadline, QueryExecutionError, RecallLaneMetrics,
    ResidentSpaceRead, ResidentSpaceRecordsError,
};
use brain_planner::query::{
    AnnTopK, BoundQuery, ClaimCell, ClaimLookup, Estimate, Filter, Fuse, GraphExpand, Hydrate,
    LexicalTopK, Limit, LogicalPlan, LogicalPlanError, OperatorMetrics, PhysicalPlan,
    PlannedRecall, QueryScope, RowPredicateSummary, ScopeScan, SpacePlanContext, SpaceStats,
    EXACT_RECALL_BUDGET,
};
use brain_planner::retrieval::executor::{
    execute as retrieval_execute, ExecutionError, QueryMetadata, QueryResult, RerankOutcome,
    RetrievalExecutorContext, RetrieverStatus,
};
use brain_planner::retrieval::filters::FilterError;
use brain_planner::retrieval::fusion::{FusedItem, RecallRank};
use brain_planner::retrieval::planner::{plan as retrieval_plan, PlanError};
use brain_planner::retrieval::router::{
    QueryRequest as PlannerQueryRequest, Retriever, RetrieverSelection,
};
use brain_planner::PlannerConfig;
use brain_protocol::envelope::request::{MemoryKindWire, RecallRequest, RecallScopeWire};
use brain_protocol::envelope::response::{
    AnswerShapeWire, ClaimStateWire, ClaimView, EmptyReasonWire, MemoryResult, RankedItemKindWire,
    RecallResponseFrame, RecallTrace, RecallTraceAssembly, RecallTraceCandidate,
    RecallTraceCoverage, RecallTraceDropReason, RecallTraceDroppedId, RecallTraceEmbed,
    RecallTraceFilterChain, RecallTraceFusion, RecallTraceFusionItem, RecallTraceGap,
    RecallTraceProjectorDrop, RecallTraceProjectorDropCause, RecallTraceReadStrategy,
    RecallTraceRerank, RecallTraceResolution, RecallTraceResolutionOutcome, RecallTraceRetriever,
    RecallTraceRetrieverStatus, RecallTraceSpaceRead, RecallTraceStatementSource,
};
use brain_protocol::RetrieverNameWire;

use brain_metadata::attribution::{
    attribution_admits, memory_binding, person_anchors, AttributionVerdict, MemoryBinding,
};
use brain_planner::resolution::{
    CellReading, DisplacingState, DropReason, EmptyReason, EvidenceGap, Shape, ShapeOutcome, Want,
};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::graph_enrichment::fetch_enrichment_for;
use crate::handlers::limits;
use crate::metrics::{QueryOutcome, RetrieverKind};
use crate::metrics::{RecallStage, RecallStageMetrics, RefusalMetrics, RefusalOp, RefusalReason};
use crate::txn::BufferedEncode;

/// Candidates removed after fusion, with why — an evidence gap each.
type PostFusionDrops = Vec<(RankedItemId, DropReason)>;

/// Upper bound on the safety cap for returned items (`max_results`).
/// Bounds the fan-out + result-buffer allocation so a crafted request
/// can't drive an unbounded allocation. Matches the statement/relation
/// list cap (`LIST_LIMIT_MAX`).
pub const MAX_RECALL_RESULTS: u32 = 1000;

/// Server default applied when `max_results == 0`. A safety bound, never a
/// response size: the engine's own `passage_limit` bounds the `PASSAGES`
/// shape, and `max_results` can only narrow it. A value above
/// `passage_limit` therefore never binds.
pub const DEFAULT_RECALL_RESULTS: u32 = 50;

/// Candidate-pool budget fed to the retrieval executor and the projection
/// loop, decoupled from `max_results` (the caller's safety cap).
///
/// `candidate_limit` and `passage_limit` are two quantities and never one:
/// this bounds how deep CANDIDATE GENERATION runs, and it never appears in a
/// response. The pool is still bounded in practice — the per-lane `top_n`
/// clamps cap the fused set well under this ceiling — and this value is the
/// hard allocation guard, so the executor never truncates a realistic
/// per-space fused pool.
pub const RECALL_CANDIDATE_POOL: u32 = MAX_RECALL_RESULTS;

/// Upper bound on the entry count of any one recall filter list
/// (`session_filter`, `kind_filter`). These are only bounded by the 16 MiB
/// payload cap otherwise; an explicit cap turns a crafted oversized filter
/// into a clear `InvalidRequest` instead of silently building a large
/// `HashSet` for the post-filter pass. The bound is generous — far above any
/// legitimate scoping need.
pub const MAX_RECALL_FILTER_ENTRIES: usize = 1024;

/// The read-scope width this request runs under, as the centralized
/// [`brain_metadata::ScopeMode`] the `admits` predicate takes.
///
/// A space-scoped RECALL reads the caller's own space FUSED WITH the
/// namespace's reserved knowledge space ([`brain_metadata::knowledge_space`]):
/// a fact true for the whole tenant answers from every space in it, including
/// one that holds nothing of its own. No other sibling space is reached.
/// `Namespace` widens the space half across the caller's whole namespace, and
/// reaches a shard only through the cross-shard gather
/// ([`recall_gather_namespace`]) — `handle_recall` refuses that wire value
/// because one shard sees only its own spaces.
///
/// This is the single point that maps the wire scope onto the retrieval mode.
fn recall_scope_mode(req: &RecallRequest) -> brain_metadata::ScopeMode {
    match req.scope {
        RecallScopeWire::Namespace => brain_metadata::ScopeMode::Namespace,
        RecallScopeWire::Space => brain_metadata::ScopeMode::SpaceAndKnowledge,
    }
}

/// The spaces a RECALL probes, narrowest first.
///
/// The order is the precedence the answer carries: the caller's own space is
/// the specific answer and the knowledge space is the general one, so a row
/// from the caller's own space outranks a knowledge-space row that fused
/// alongside it. Empty means "every space the caller owns", which only a
/// namespace-wide read asks for.
///
/// The knowledge space is named only once the namespace HAS one. Its registry
/// row is its existence proof, so a namespace that never had a knowledge-space
/// write probes exactly the one space it always did. This narrows what the
/// lanes probe and never what the answer admits: the projector re-checks every
/// row against [`brain_metadata::RowScope::admits`], which is what makes the
/// widening safe.
///
/// A store or registry read that fails names the knowledge space anyway — a
/// read that cannot prove a space empty must not answer as though it were.
fn recall_spaces(req: &RecallRequest, ctx: &OpsContext) -> Vec<brain_core::SpaceId> {
    let caller_space = ctx.executor.caller_space;
    match recall_scope_mode(req) {
        brain_metadata::ScopeMode::Space => vec![caller_space],
        brain_metadata::ScopeMode::SpaceAndKnowledge => {
            let namespace_id = ctx.executor.caller_namespace.raw();
            let knowledge = brain_metadata::knowledge_space(namespace_id);
            let provisioned = ctx
                .executor
                .tenant_store()
                .ok()
                .and_then(|store| store.read_txn().ok())
                .and_then(|rtxn| brain_metadata::space_get(&rtxn, namespace_id, knowledge).ok())
                .is_none_or(|row| row.is_some());
            // A caller acting IN the knowledge space names it once: it is its
            // own space, and the fused read adds nothing to it.
            if provisioned && <[u8; 16]>::from(caller_space) != knowledge {
                vec![caller_space, brain_core::SpaceId::from(knowledge)]
            } else {
                vec![caller_space]
            }
        }
        brain_metadata::ScopeMode::Namespace => Vec::new(),
    }
}

pub async fn handle_recall(
    mut req: RecallRequest,
    ctx: &OpsContext,
) -> Result<RecallResponseFrame, OpError> {
    // Namespace-wide recall (scope = Namespace) requires cross-shard fan-out +
    // global merge at the connection layer. A single shard's handler cannot
    // serve it — it would see only this shard's spaces — so it is refused here
    // until that fan-out path lands.
    if matches!(req.scope, RecallScopeWire::Namespace) {
        return Err(OpError::InvalidRequest(
            "namespace-wide recall (scope=Namespace) is not yet supported".into(),
        ));
    }

    // End-to-end wall clock for the query metric family, covering the whole
    // read and not just the executor's fan-out window.
    let recall_started = Instant::now();
    normalize_recall_request(&mut req)?;

    // RECALL names a cue and never a cell. The wire carries `cue_text` and a
    // subject NAME; it carries no predicate, so no RECALL request can declare
    // the `(subject, predicate)` a claim shape is a claim about. The engine
    // does not supply the missing half: matching a cue against predicate
    // embeddings puts the right predicate top-1 3.1% of the time, and a
    // confident answer about the wrong predicate is worse than the list it
    // replaces. So a RECALL resolves to PASSAGES, and the plan records that
    // the shape was not DECLARED rather than that nothing matched.
    //
    // The read runs in two composable stages so namespace-wide RECALL reuses
    // the same resolution as single-space RECALL: `gather_recall` produces a
    // candidate pool, `resolve_gathered` resolves one.
    let gathered = gather_recall(&req, ctx).await?;
    resolve_gathered(gathered, &req, ctx, recall_started)
}

// Graph expansion walks one hop and reads at most this many edges per seed.
const GRAPH_DEPTH: usize = 1;
const GRAPH_FANOUT: usize = 200;

/// A claim request: the caller-declared cell, the claim shape asked for and,
/// for a paged `SET`, where the previous page ended.
#[derive(Debug)]
struct ClaimRequest {
    cell: ClaimCell,
    want: Want,
    after: Option<ClaimCursor>,
}

/// Position in a paged `SET` answer, bound to the generation that issued it.
///
/// Wire form: one version byte, the generation uuid, then the last statement id
/// of the previous page. Statement ids are ordered, so a position survives
/// writes between two pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClaimCursor {
    generation: uuid::Uuid,
    last: [u8; 16],
}

impl ClaimCursor {
    const VERSION: u8 = 1;
    const LEN: usize = 1 + 16 + 16;

    fn new(generation: uuid::Uuid, last: [u8; 16]) -> Self {
        Self { generation, last }
    }

    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::LEN);
        bytes.push(Self::VERSION);
        bytes.extend_from_slice(self.generation.as_bytes());
        bytes.extend_from_slice(&self.last);
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, OpError> {
        let malformed = || OpError::InvalidRequest("recall: claims_cursor is malformed".into());
        if bytes.len() != Self::LEN || bytes[0] != Self::VERSION {
            return Err(malformed());
        }
        let generation = <[u8; 16]>::try_from(&bytes[1..17]).map_err(|_| malformed())?;
        let last = <[u8; 16]>::try_from(&bytes[17..]).map_err(|_| malformed())?;
        Ok(Self {
            generation: uuid::Uuid::from_bytes(generation),
            last,
        })
    }

    fn require_generation(&self, identity: brain_storage::SpaceIdentity) -> Result<(), OpError> {
        if self.generation == identity.generation() {
            return Ok(());
        }
        Err(OpError::InvalidRequest(
            "recall: claims_cursor belongs to another generation of this space".into(),
        ))
    }
}

/// Validates the exact-space shape of a recall and extracts its claim request.
///
/// A claim request is addressed only by `resolved_cell`; the cue and
/// `subject_name` never name a cell. `want` omitted or `Passages` is a passage
/// recall; `Singular` and `Set` need an addressed cell; `claims_cursor` pages a
/// `Set`. Every other combination is refused naming the field.
fn refuse_unsupported_resident_recall(
    req: &mut RecallRequest,
) -> Result<Option<ClaimRequest>, OpError> {
    if req.scope != RecallScopeWire::Space {
        return Err(OpError::InvalidRequest(
            "recall requires exactly one space".into(),
        ));
    }
    req.session_filter = req
        .session_filter
        .take()
        .filter(|sessions| !sessions.is_empty());
    if !req.subject_name.is_empty() {
        return Err(OpError::InvalidRequest(
            "recall: subject_name needs claim recall, which space recall does not serve".into(),
        ));
    }
    let addressed = req
        .resolved_cell
        .as_ref()
        .is_some_and(brain_protocol::ResolvedCell::addresses_a_cell);
    normalize_recall(req, addressed)?;
    let want = match req.want {
        None | Some(brain_protocol::WantWire::Passages) => None,
        Some(brain_protocol::WantWire::Singular) => Some(Want::Singular),
        Some(brain_protocol::WantWire::Set) => Some(Want::Set),
        Some(other) => {
            return Err(OpError::InvalidRequest(format!(
                "recall: want {other:?} is not served by space recall; \
                 ask Singular or Set with resolved_cell, or Passages"
            )));
        }
    };
    let Some(want) = want else {
        if req.resolved_cell.is_some() {
            return Err(OpError::InvalidRequest(
                "recall: resolved_cell needs want Singular or Set".into(),
            ));
        }
        if !req.claims_cursor.is_empty() {
            return Err(OpError::InvalidRequest(
                "recall: claims_cursor needs want Set".into(),
            ));
        }
        return Ok(None);
    };
    let Some(cell) = req.resolved_cell.as_ref().filter(|_| addressed) else {
        return Err(OpError::InvalidRequest(format!(
            "recall: resolved_cell must address a cell (subject and predicate) for want {want:?}"
        )));
    };
    let cell = ClaimCell::new(cell.subject, &cell.predicate)
        .map_err(|error| OpError::InvalidRequest(format!("recall: resolved_cell {error}")))?;
    let after = if req.claims_cursor.is_empty() {
        None
    } else if want == Want::Set {
        Some(ClaimCursor::decode(&req.claims_cursor)?)
    } else {
        return Err(OpError::InvalidRequest(
            "recall: claims_cursor needs want Set".into(),
        ));
    };
    Ok(Some(ClaimRequest { cell, want, after }))
}

fn bind_resident_recall(
    req: &RecallRequest,
    vector_dimension: Option<usize>,
    identity: brain_storage::SpaceIdentity,
    deadline: Instant,
) -> Result<(BoundQuery, LogicalPlan), OpError> {
    let row_predicate = if req.salience_floor > 0.0
        || req.age_bound_unix_nanos.is_some()
        || req.as_of_record_time_unix_nanos.is_some()
        || req.session_filter.is_some()
        || req.kind_filter.is_some()
    {
        RowPredicateSummary::Filtered
    } else {
        RowPredicateSummary::Unfiltered
    };
    let bound = BoundQuery::new(
        QueryScope::from_authorized(identity),
        (!req.cue_text.is_empty()).then_some(req.cue_text.as_str()),
        vector_dimension,
        row_predicate,
        req.max_results as usize,
        deadline,
    )
    .map_err(|error| OpError::InvalidRequest(error.to_string()))?;

    let plan = resident_recall_plan(
        &bound,
        req.include_edges,
        req.include_graph,
        req.txn_id.is_some(),
    )
    .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
    Ok((bound, plan))
}

fn resident_recall_plan(
    bound: &BoundQuery,
    include_edges: bool,
    include_graph: bool,
    include_txn_overlay: bool,
) -> Result<LogicalPlan, LogicalPlanError> {
    let limit = bound.limit().get();
    let filter_lane = |lane| {
        if bound.row_predicate() == RowPredicateSummary::Filtered {
            Filter::new(lane, bound.row_predicate()).map(LogicalPlan::Filter)
        } else {
            Ok(lane)
        }
    };
    let direct_lanes = || -> Result<Vec<LogicalPlan>, LogicalPlanError> {
        let mut lanes = Vec::new();
        if let Some(dimension) = bound.vector_dimension() {
            let ann = AnnTopK::new(bound, dimension, limit)?;
            lanes.push(filter_lane(LogicalPlan::AnnTopK(ann))?);
        }
        if bound.has_cue() {
            let lexical = LexicalTopK::new(bound, limit)?;
            lanes.push(filter_lane(LogicalPlan::LexicalTopK(lexical))?);
        }
        Ok(lanes)
    };
    let mut lanes = direct_lanes()?;
    if lanes.is_empty() {
        // Without a retrieval lane, no row can enter the candidate set.
        let scan = LogicalPlan::ScopeScan(ScopeScan::new(bound)?);
        let empty = Filter::new(scan, RowPredicateSummary::Contradictory)?;
        return Ok(LogicalPlan::Filter(empty).rewrite(std::num::NonZeroUsize::MIN));
    }

    if include_graph {
        // The graph lane expands from the direct lanes' fused hits, one hop.
        let seeds = LogicalPlan::Fuse(Fuse::new(direct_lanes()?)?);
        let graph = GraphExpand::new(seeds, GRAPH_DEPTH, GRAPH_FANOUT)?;
        lanes.push(LogicalPlan::GraphExpand(graph));
    }
    let fused = LogicalPlan::Fuse(Fuse::new(lanes)?);
    let ranked = if include_txn_overlay {
        LogicalPlan::TxnOverlay(brain_planner::query::TxnOverlay::new(fused)?)
    } else {
        fused
    };
    let limited = LogicalPlan::Limit(Limit::new(ranked, limit)?);
    Ok(LogicalPlan::Hydrate(Hydrate::new(limited, include_edges)?))
}

/// A passage query normalized for the exact space read owner.
pub struct ResidentRecall {
    request: RecallRequest,
    claim: Option<ClaimRequest>,
    query_vector: Option<([u8; 16], [f32; brain_embed::VECTOR_DIM])>,
    embed_ms: f64,
    stage_metrics: Option<Arc<RecallStageMetrics>>,
    refusal_metrics: Option<Arc<RefusalMetrics>>,
}

#[derive(Clone, Copy)]
enum SemanticInput {
    Present,
    Absent,
    Deferred,
}

fn exact_resident_recall_plan(
    req: &RecallRequest,
    claim: Option<&ClaimRequest>,
    semantic: SemanticInput,
    identity: brain_storage::SpaceIdentity,
    context: &SpacePlanContext<'_>,
    deadline: Instant,
) -> Result<(std::num::NonZeroUsize, PlannedRecall), OpError> {
    let dimension = match semantic {
        SemanticInput::Present | SemanticInput::Deferred => Some(brain_embed::VECTOR_DIM),
        SemanticInput::Absent => None,
    };
    let (bound, logical) = bind_resident_recall(req, dimension, identity, deadline)?;
    if let Some(after) = claim.and_then(|claim| claim.after.as_ref()) {
        after.require_generation(identity)?;
    }
    let lookup = claim
        .map(|claim| {
            ClaimLookup::new(&bound, claim.cell.clone())
                .map_err(|error| OpError::InvalidRequest(format!("recall: {error}")))
        })
        .transpose()?;
    Ok((
        bound.limit(),
        lower_resident_recall(&bound, &logical, lookup.as_ref(), context)?,
    ))
}

/// Inspect exact passage RECALL against the generation's statistics: the plan shows
/// row estimates and its cost, and a plan RECALL would refuse as over budget is
/// refused here with the same error.
pub fn explain_resident_recall(
    mut req: RecallRequest,
    identity: brain_storage::SpaceIdentity,
    stats: SpaceStats,
    deadline: Instant,
) -> Result<brain_protocol::QueryExplainResponse, OpError> {
    let claim = refuse_unsupported_resident_recall(&mut req)?;
    let config = PlannerConfig::default();
    let context = recall_plan_context(&config, stats);
    let (limit, known) = exact_resident_recall_plan(
        &req,
        claim.as_ref(),
        SemanticInput::Absent,
        identity,
        &context,
        deadline,
    )?;
    let if_embedded = if req.cue_text.is_empty() {
        None
    } else {
        let (_, plan) = exact_resident_recall_plan(
            &req,
            claim.as_ref(),
            SemanticInput::Deferred,
            identity,
            &context,
            deadline,
        )?;
        Some(plan)
    };
    let if_embedded = if_embedded.as_ref().map(PlannedRecall::plan);
    Ok(brain_protocol::QueryExplainResponse {
        plan_text: known.plan().explain(limit, if_embedded, &stats),
        estimated_cost_ms: known.estimated_cost_ms(),
    })
}

/// The statistics RECALL plans with and EXPLAIN shows: the admitted generation's
/// counts and the summed document frequency of `cue`'s terms, read in one snapshot.
/// `keys(None)` opens the space key the term key is sealed under; a key that does
/// not open leaves the lexical estimate at every row.
pub fn resident_recall_stats<K: brain_metadata::SubjectDataKeys>(
    resident: &ResidentSpaceRead,
    cue: &str,
    keys: impl FnOnce(Option<brain_core::SubjectId>) -> Result<K, brain_metadata::GenerationKeyError>,
) -> Result<SpaceStats, OpError> {
    resident
        .stats_for(cue, keys)
        .map_err(|cause| OpError::space_records(cause, OpError::RecallRecords))
}

/// What planning one exact recall reads: the planner's cost budget, the space's
/// statistics and the exact-recall envelope.
fn recall_plan_context(config: &PlannerConfig, stats: SpaceStats) -> SpacePlanContext<'_> {
    SpacePlanContext::new(config, stats, EXACT_RECALL_BUDGET)
}

/// Authorized transaction context used to attach its bounded read overlay.
pub struct RecallTxnContext {
    txn_id: [u8; 16],
    authority: crate::handlers::txn::TxnAuthority,
    store: Arc<crate::TxnStore>,
}

impl RecallTxnContext {
    #[must_use]
    pub fn new(
        txn_id: [u8; 16],
        authority: crate::handlers::txn::TxnAuthority,
        store: Arc<crate::TxnStore>,
    ) -> Self {
        Self {
            txn_id,
            authority,
            store,
        }
    }
}

fn lower_resident_recall(
    bound: &BoundQuery,
    logical: &LogicalPlan,
    claim: Option<&ClaimLookup>,
    context: &SpacePlanContext<'_>,
) -> Result<PlannedRecall, OpError> {
    PhysicalPlan::lower_exact_recall_planned(bound, logical, claim, context).map_err(OpError::from)
}

fn resident_recall_execution_error(
    scope: brain_storage::SpaceIdentity,
    error: QueryExecutionError,
    refusal_metrics: Option<&RefusalMetrics>,
) -> OpError {
    match error {
        QueryExecutionError::Interrupted(cause) => OpError::RecallInterrupted(cause),
        QueryExecutionError::ScopeMismatch => OpError::RecallInvariant {
            scope: Box::new(scope),
            source: error,
        },
        QueryExecutionError::InvalidRecallPlan | QueryExecutionError::Budget(_) => {
            OpError::RecallPlan(error)
        }
        QueryExecutionError::Records(cause @ ResidentSpaceRecordsError::SearchBudget { .. }) => {
            if let Some(metrics) = refusal_metrics {
                metrics.record(RefusalReason::ScanBudget, RefusalOp::Recall);
            }
            OpError::RecallQuota(cause)
        }
        QueryExecutionError::Records(cause) => {
            OpError::space_records(cause, OpError::RecallRecords)
        }
    }
}

impl ResidentRecall {
    pub async fn prepare(
        mut req: RecallRequest,
        caller: &crate::RequestCaller,
        ctx: &OpsContext,
    ) -> Result<Self, OpError> {
        let claim = refuse_unsupported_resident_recall(&mut req)?;
        let embedder = crate::handlers::embed_credential::embedder_for(
            ctx,
            &caller.namespace,
            caller.space_id.into(),
        );
        let embed_timer = ctx
            .recall_stage_metrics()
            .map(|metrics| metrics.start(RecallStage::Embed));
        let embed_started = (req.trace && !req.cue_text.is_empty()).then(Instant::now);
        let query_vector = if !req.cue_text.is_empty() {
            embed_or_report(&embedder, &req.cue_text, EmbedStage::Query)
                .await
                .map(|vector| (embedder.fingerprint(), vector))
        } else {
            None
        };
        drop(embed_timer);
        Ok(Self {
            request: req,
            claim,
            query_vector,
            embed_ms: elapsed_ms(embed_started),
            stage_metrics: ctx.recall_stage_metrics().cloned(),
            refusal_metrics: ctx.refusal_metrics().cloned(),
        })
    }

    /// Plans this recall against [`resident_recall_stats`] of its cue, refusing a
    /// plan over the cost budget or the exact scan cap before any row is read.
    fn plan<K: brain_metadata::SubjectDataKeys>(
        &self,
        resident: &ResidentSpaceRead,
        deadline: &QueryDeadline,
        keys: impl FnOnce(
            Option<brain_core::SubjectId>,
        ) -> Result<K, brain_metadata::GenerationKeyError>,
    ) -> Result<(std::num::NonZeroUsize, PlannedRecall), OpError> {
        let semantic = if self.query_vector.is_some() {
            SemanticInput::Present
        } else {
            SemanticInput::Absent
        };
        let stats = resident_recall_stats(resident, &self.request.cue_text, keys)?;
        let config = PlannerConfig::default();
        let (limit, planned) = exact_resident_recall_plan(
            &self.request,
            self.claim.as_ref(),
            semantic,
            resident.identity(),
            &recall_plan_context(&config, stats),
            deadline.expires_at(),
        )?;
        tracing::debug!(
            estimated_cost_ms = planned.estimated_cost_ms(),
            rows = stats.rows(),
            lexical_postings = stats.lexical_postings(),
            "recall planned"
        );
        Ok((limit, planned))
    }

    pub fn execute<K: brain_metadata::SubjectDataKeys>(
        self,
        resident: &ResidentSpaceRead,
        deadline: QueryDeadline,
        txn_context: Option<RecallTxnContext>,
        mut keys: impl FnMut(
            Option<brain_core::SubjectId>,
        ) -> Result<K, brain_metadata::GenerationKeyError>,
    ) -> Result<RecallResponseFrame, OpError> {
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let bind_timer = self
            .stage_metrics
            .as_deref()
            .map(|metrics| metrics.start(RecallStage::Bind));
        let (limit, planned) = self
            .plan(resident, &deadline, &mut keys)
            .inspect_err(|error| {
                if let (
                    OpError::RecallQuota(ResidentSpaceRecordsError::SearchBudget { .. }),
                    Some(metrics),
                ) = (error, self.refusal_metrics.as_deref())
                {
                    metrics.record(RefusalReason::ScanBudget, RefusalOp::Recall);
                }
            })?;
        let plan = planned.plan();
        let identity = plan.scope().identity();
        drop(bind_timer);
        let req = self.request;
        let now = crate::clock::now_unix_nanos();
        let mut inputs = ExactRecallInputs::new(
            &req.cue_text,
            self.query_vector
                .as_ref()
                .map(|(model, vector)| (*model, vector)),
            req.confidence_threshold,
        )
        .read_at(now)
        .with_salience_floor(req.salience_floor);
        if let Some(txn) = txn_context {
            crate::state::txn_lens::attach_recall_overlay(
                &txn.store,
                &txn.authority,
                txn.txn_id,
                &mut inputs,
            )?;
        }
        let mut output = resident
            .execute_exact_recall(
                plan,
                deadline.clone(),
                inputs,
                |row| {
                    passes_age_bound(
                        req.age_bound_unix_nanos,
                        row.occurred_at_unix_nanos,
                        row.created_at_unix_nanos,
                    ) && req
                        .as_of_record_time_unix_nanos
                        .is_none_or(|at| row.created_at_unix_nanos <= at)
                        && req
                            .session_filter
                            .as_ref()
                            .is_none_or(|filter| filter.contains(&row.session_id))
                        && req.kind_filter.as_ref().is_none_or(|filter| {
                            row.kind()
                                .is_ok_and(|kind| filter.contains(&MemoryKindWire::from(kind)))
                        })
                },
                keys,
                req.trace,
            )
            .inspect(|output| {
                if let Some(metrics) = self.stage_metrics.as_deref() {
                    let timings = &output.timings;
                    if brain_telemetry::at_least(brain_telemetry::Level::Timers) {
                        for (stage, elapsed) in [
                            (RecallStage::Postings, timings.postings),
                            (RecallStage::Lexical, timings.lexical),
                            (RecallStage::Semantic, timings.semantic),
                            (RecallStage::Fuse, timings.fuse),
                            (RecallStage::Hydrate, timings.hydrate),
                        ] {
                            if let Some(elapsed) = elapsed {
                                metrics.record(stage, elapsed);
                            }
                        }
                    }
                    metrics.record_rows_scanned(timings.rows_scanned);
                }
            })
            .map_err(|error| {
                resident_recall_execution_error(identity, error, self.refusal_metrics.as_deref())
            })?;
        let claim_outcome = output.take_claim();
        let (matches, metrics) = output.into_parts();
        let _answer_timer = self
            .stage_metrics
            .as_deref()
            .map(|metrics| metrics.start(RecallStage::Answer));
        let mut ids = Vec::with_capacity(matches.len());
        let mut memories = Vec::with_capacity(matches.len());
        for hit in matches {
            let weight = hit.weight();
            let (row, text, ranking, edges) = hit.into_parts();
            let kind = row
                .kind()
                .map_err(|_| OpError::Internal("invalid memory kind".into()))?;
            let similarity = ranking
                .contributing
                .iter()
                .find(|entry| entry.retriever == Retriever::Semantic)
                .map_or(0.0, |entry| entry.raw_score);
            ids.push(ranking.id);
            memories.push(MemoryResult {
                memory_id: row.memory_id().raw(),
                text,
                similarity_score: similarity,
                confidence: similarity,
                salience: weight.salience_now(),
                kind: kind.into(),
                space_id: row.space_id_bytes,
                session_id: row.session_id,
                created_at_unix_nanos: row.created_at_unix_nanos,
                last_accessed_at_unix_nanos: row.last_accessed_at_unix_nanos,
                edges: edges.map(|page| {
                    page.rows
                        .into_iter()
                        .map(
                            |(kind, peer, data)| brain_protocol::envelope::response::EdgeView {
                                target: peer.into(),
                                kind: kind.into(),
                                weight: data.weight,
                            },
                        )
                        .collect()
                }),
                graph: None,
                contributing_retrievers: ranking
                    .contributing
                    .iter()
                    .map(|entry| retriever_to_wire_name(entry.retriever))
                    .collect(),
                fused_score: ranking.fused_score as f32,
                rerank_score: None,
                salience_initial: row.salience_initial,
                access_count: weight.usage().recalled,
                lsn: row.encoded_at_lsn,
                flags: stale_evidence_flag(row.flags, weight.is_stale()),
                consolidated_at_unix_nanos: row.consolidated_at_unix_nanos,
                occurred_at_unix_nanos: row.occurred_at_unix_nanos,
                edges_out_count: row.edges_out_count,
                edges_in_count: row.edges_in_count,
            });
        }
        let answer = match (&self.claim, &claim_outcome) {
            (Some(claim), Some(outcome)) => {
                if let Some(lane) = metrics.as_ref().and_then(ExactRecallMetrics::claim) {
                    tracing::debug!(
                        rows_visited = lane.rows_visited(),
                        row_limit = lane.limit().rows(),
                        dead_rows = lane.dead_rows(),
                        dropped_forgotten = outcome.dropped_forgotten(),
                        "claim lane read"
                    );
                }
                let mut answer = crate::resolution::resolve_cell(
                    outcome.reading(),
                    claim.want,
                    &ids,
                    Some(limit.get()),
                    now,
                )?;
                page_claims(
                    &mut answer,
                    outcome.reading(),
                    claim.after.as_ref(),
                    identity,
                    limit.get(),
                );
                answer
            }
            _ => crate::resolution::resolve_passages(&ids, Some(limit.get()), now, &[])?,
        };
        let trace = resident_recall_trace(
            metrics.as_ref().map(ResidentTraceStages::from),
            identity.space(),
            self.embed_ms,
            &ids,
            &answer,
        );
        let declared_cell = self.claim.as_ref().and(req.resolved_cell.clone());
        let mut frame = recall_frame(memories, &answer, declared_cell, trace);
        if let Some(outcome) = &claim_outcome {
            attach_claim_evidence(&mut frame, outcome.reading());
        }
        deadline.check().map_err(OpError::RecallInterrupted)?;
        Ok(frame)
    }
}

/// The wire flags of a recalled memory: its stored flags, with `STALE` set
/// exactly when every claim it evidences was withdrawn by an operation.
fn stale_evidence_flag(stored: u32, stale: bool) -> u32 {
    use brain_metadata::tables::memory::flags::STALE;
    if stale {
        stored | STALE
    } else {
        stored & !STALE
    }
}

/// Cuts a `SET` answer to the page after `after`, in statement-id order, and
/// issues the cursor for the next page when claims remain. The answer's
/// evidence, completeness and gaps then describe only the claims on the page.
fn page_claims(
    answer: &mut brain_planner::resolution::Answer,
    reading: &CellReading,
    after: Option<&ClaimCursor>,
    identity: brain_storage::SpaceIdentity,
    page: usize,
) {
    let Shape::Set { claims, cursor } = &mut answer.shape else {
        return;
    };
    claims.sort_by_key(|claim| claim.id.to_bytes());
    if let Some(after) = after {
        claims.retain(|claim| claim.id.to_bytes() > after.last);
    }
    if claims.len() > page {
        claims.truncate(page);
        *cursor = claims
            .last()
            .map(|last| ClaimCursor::new(identity.generation(), last.id.to_bytes()).encode());
    }
    brain_planner::resolution::narrow_evidence(answer, reading);
}

/// Fills each returned claim's evidence from the memories the cell cites and
/// records which returned memory each claim surfaced.
fn attach_claim_evidence(frame: &mut RecallResponseFrame, reading: &CellReading) {
    let mut sourced = Vec::new();
    for view in &mut frame.claims {
        let Some(cell_claim) = reading
            .claims
            .iter()
            .chain(&reading.contesting)
            .find(|claim| claim.statement.id.to_bytes() == view.statement_id)
        else {
            continue;
        };
        view.evidence = cell_claim.cites.iter().map(|id| id.raw()).collect();
        let surfaced = view.evidence.iter().find_map(|cited| {
            frame
                .memories
                .iter()
                .position(|memory| memory.memory_id == *cited)
        });
        if let Some(rank) = surfaced {
            sourced.push(RecallTraceStatementSource {
                memory_id: frame.memories[rank].memory_id,
                statement_id: view.statement_id,
                fused_rank: u32::try_from(rank).unwrap_or(u32::MAX),
                fused_score: frame.memories[rank].fused_score,
            });
        }
    }
    if let Some(trace) = frame.trace.as_mut() {
        trace.assembly.statement_sourced = sourced;
    }
}

struct ResidentTraceLane<'a> {
    operator: OperatorMetrics,
    candidate_limit: u64,
    candidates: &'a [brain_index::RankedItem],
    predicate_evaluations: u64,
    predicate_rejections: u64,
    confidence_rejections: u64,
    frame_opens: u64,
    rows_scored: u64,
    dead_rows: u64,
    source_rows: u64,
    posting_entries: u64,
}

impl<'a> From<&'a RecallLaneMetrics> for ResidentTraceLane<'a> {
    fn from(lane: &'a RecallLaneMetrics) -> Self {
        Self {
            operator: lane.operator(),
            candidate_limit: lane.limit().candidates(),
            candidates: lane.candidates(),
            predicate_evaluations: lane.predicate_evaluations(),
            predicate_rejections: lane.predicate_rejections(),
            confidence_rejections: lane.confidence_rejections(),
            frame_opens: lane.frame_opens(),
            rows_scored: lane.rows_scored(),
            dead_rows: lane.dead_rows(),
            source_rows: lane.rows_visited(),
            posting_entries: lane.posting_entries(),
        }
    }
}

struct ResidentTraceStages<'a> {
    lexical: Option<ResidentTraceLane<'a>>,
    semantic: Option<ResidentTraceLane<'a>>,
    graph: Option<ResidentTraceLane<'a>>,
    graph_only: &'a [RankedItemId],
    fusion: Option<OperatorMetrics>,
    limit: Option<OperatorMetrics>,
    fusion_details: &'a [FusedItem],
    dropped_by_limit: &'a [RankedItemId],
    operators: String,
    elapsed: Duration,
}

impl<'a> From<&'a ExactRecallMetrics> for ResidentTraceStages<'a> {
    fn from(metrics: &'a ExactRecallMetrics) -> Self {
        let graph = metrics
            .lanes()
            .find(|(retriever, _)| *retriever == Retriever::Graph)
            .map(|(_, lane)| ResidentTraceLane::from(lane));
        Self {
            lexical: metrics.lexical().map(ResidentTraceLane::from),
            semantic: metrics.semantic().map(ResidentTraceLane::from),
            graph,
            graph_only: metrics.graph_only(),
            fusion: metrics.fusion(),
            limit: metrics.limit(),
            fusion_details: metrics.fusion_details(),
            dropped_by_limit: metrics.dropped_by_limit(),
            operators: resident_operator_detail(metrics.observations()),
            elapsed: metrics.elapsed(),
        }
    }
}

fn resident_operator_detail(
    operators: impl IntoIterator<Item = (&'static str, Estimate, Option<OperatorMetrics>)>,
) -> String {
    let mut detail = String::from("operators=v1");
    for (name, estimate, measured) in operators {
        write!(detail, " {name}:").expect("writing to String");
        match estimate {
            Estimate::Exact(rows) => write!(detail, "exact({rows})"),
            Estimate::Estimated(rows) => write!(detail, "estimated({rows})"),
            Estimate::Unknown => write!(detail, "unknown"),
        }
        .expect("writing to String");
        if let Some(metrics) = measured {
            let counts = metrics.counts();
            let micros = u64::try_from(metrics.elapsed().as_micros()).unwrap_or(u64::MAX);
            write!(
                detail,
                ":{},{},{},{},{}",
                counts.rows(),
                counts.candidates(),
                micros,
                counts.bytes(),
                counts.fanout(),
            )
            .expect("writing to String");
        } else {
            detail.push_str(":skipped");
        }
    }
    detail
}

fn resident_wire_count(count: u64) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

fn resident_trace_retriever(
    retriever: Retriever,
    lane: Option<&ResidentTraceLane<'_>>,
) -> RecallTraceRetriever {
    let name = retriever_to_wire_name(retriever);
    let Some(lane) = lane else {
        return RecallTraceRetriever {
            name,
            status: RecallTraceRetrieverStatus::Skipped,
            status_detail: "no query signal".into(),
            latency_ms: 0.0,
            candidate_count: 0,
            candidates: Vec::new(),
        };
    };
    let status_detail = match retriever {
        Retriever::Graph => format!(
            "limit={} edge_entries_read={}",
            lane.candidate_limit, lane.source_rows,
        ),
        Retriever::Semantic => format!(
            "predicate_evaluations={} predicate_rejections={} confidence_rejections={}",
            lane.predicate_evaluations, lane.predicate_rejections, lane.confidence_rejections,
        ),
        Retriever::Lexical => format!(
            "predicate_evaluations={} predicate_rejections={} source_rows={} posting_entries={}",
            lane.predicate_evaluations,
            lane.predicate_rejections,
            lane.source_rows,
            lane.posting_entries,
        ),
    };
    RecallTraceRetriever {
        name,
        status: RecallTraceRetrieverStatus::Success,
        status_detail,
        latency_ms: lane.operator.elapsed().as_secs_f64() * 1000.0,
        candidate_count: resident_wire_count(lane.operator.counts().candidates()),
        candidates: lane
            .candidates
            .iter()
            .filter_map(|candidate| {
                let RankedItemId::Memory(id) = candidate.id else {
                    return None;
                };
                Some(RecallTraceCandidate {
                    item_id: id.raw(),
                    kind: brain_protocol::ops::memory::RecallCandidateKind::Memory,
                    text: String::new(),
                    score: candidate.score,
                })
            })
            .collect(),
    }
}

fn resident_recall_trace(
    stages: Option<ResidentTraceStages<'_>>,
    space: brain_core::SpaceId,
    embed_ms: f64,
    ids: &[RankedItemId],
    answer: &brain_planner::resolution::Answer,
) -> Option<Box<RecallTrace>> {
    let stages = stages?;
    let before = stages.fusion.map_or(0, |operator| {
        resident_wire_count(operator.counts().candidates())
    });
    let after_limit = stages.limit.map_or(0, |operator| {
        resident_wire_count(operator.counts().candidates())
    });
    let fusion = (!stages.fusion_details.is_empty()).then(|| RecallTraceFusion {
        items: stages
            .fusion_details
            .iter()
            .filter_map(|item| {
                let RankedItemId::Memory(id) = item.id else {
                    return None;
                };
                Some(RecallTraceFusionItem {
                    memory_id: id.raw(),
                    rrf_score: item.fused_score as f32,
                    lane_scores: item
                        .contributing
                        .iter()
                        .map(|entry| (retriever_name_wire(entry.retriever), entry.raw_score))
                        .collect(),
                })
            })
            .collect(),
    });
    let mut lexical = resident_trace_retriever(Retriever::Lexical, stages.lexical.as_ref());
    lexical.status_detail.push_str(" | ");
    lexical.status_detail.push_str(&stages.operators);
    let mut retrievers = vec![
        lexical,
        resident_trace_retriever(Retriever::Semantic, stages.semantic.as_ref()),
    ];
    if stages.graph.is_some() {
        retrievers.push(resident_trace_retriever(
            Retriever::Graph,
            stages.graph.as_ref(),
        ));
    }
    Some(Box::new(RecallTrace {
        retrievers,
        space_reads: stages
            .semantic
            .iter()
            .map(|lane| RecallTraceSpaceRead {
                space: *space.0.as_bytes(),
                tip: None,
                coverage: RecallTraceCoverage::Unknown,
                strategy: RecallTraceReadStrategy::Rescore,
                frames_opened: Some(lane.frame_opens),
                rows_scored: Some(lane.rows_scored),
                rows_dropped_dead: Some(lane.dead_rows),
                hits: lane.operator.counts().candidates(),
                latency_micros: u64::try_from(lane.operator.elapsed().as_micros())
                    .unwrap_or(u64::MAX),
            })
            .collect(),
        filter_chain: RecallTraceFilterChain {
            before,
            after_type: before,
            after_temporal: before,
            after_confidence: before,
            after_tombstone: before,
            after_supersession: before,
            after_as_of: before,
            after_limit,
            dropped_by_type: Vec::new(),
            dropped_by_temporal: Vec::new(),
            dropped_by_confidence: Vec::new(),
            dropped_by_tombstone: Vec::new(),
            dropped_by_supersession: Vec::new(),
            dropped_by_as_of: Vec::new(),
            dropped_by_limit: dropped_ids_wire(stages.dropped_by_limit),
        },
        rerank: Some(RecallTraceRerank {
            applied: false,
            candidates: 0,
            latency_ms: 0.0,
            before_order: Vec::new(),
            after_order: Vec::new(),
        }),
        total_latency_ms: stages.elapsed.as_secs_f64() * 1000.0 + embed_ms,
        fusion,
        assembly: RecallTraceAssembly {
            graph_only_demoted: memory_ids_wire(stages.graph_only),
            statement_sourced: Vec::new(),
            projector_dropped: Vec::new(),
            order_into_resolution: memory_ids_wire(ids),
        },
        resolution: RecallTraceResolution {
            outcome: resolution_outcome_wire(answer.reason.outcome),
            gaps: answer.gaps.iter().map(gap_wire).collect(),
        },
        embed: RecallTraceEmbed {
            cue_latency_ms: 0.0,
            query_latency_ms: embed_ms,
            query_reused_cue: false,
        },
    }))
}

/// The raw candidate pool a single shard produced for a recall.
///
/// It carries candidates and nothing that decides an answer. A pool is a
/// retrieval artifact: merging two shards' pools must not be able to change a
/// shape, which is why there is nothing here to merge but candidates.
struct RecallGathered {
    memories: Vec<MemoryResult>,
    /// Candidates removed after fusion, with the stage that removed
    /// them. A drop changes what the answer cites, so it travels with the
    /// pool: resolution turns each entry into an evidence gap and that is
    /// what makes `evidence_complete` false. Dropping a candidate without
    /// recording it here would report a complete answer over a thinned set.
    post_fusion_drops: PostFusionDrops,
    trace: Option<Box<RecallTrace>>,
    metric_sample: RecallMetricSample,
}

/// Stage 1 — the associative (semantic + lexical) + typed-graph fan-out over
/// the caller's read scope, RRF-fused and reranked into a raw candidate pool.
async fn gather_recall(req: &RecallRequest, ctx: &OpsContext) -> Result<RecallGathered, OpError> {
    // The cue embeds on the credential the caller's namespace registered, at
    // the narrowest scope holding one. A namespace with none embeds on the
    // operator's key whatever the no-credential policy says about writes: a
    // read refused for a missing credential would deny a tenant the memories
    // it already stored.
    let embedder = crate::handlers::embed_credential::embedder_for(
        ctx,
        &crate::handlers::embed_credential::caller_namespace_name(ctx),
        ctx.executor.caller_space.into(),
    );
    // The embed stage is timed only for a traced recall; an untraced one takes
    // no clock reading.
    let cue_started = req.trace.then(Instant::now);
    let cue_vec = embed_or_report(&embedder, &req.cue_text, EmbedStage::Cue).await;
    let cue_latency_ms = elapsed_ms(cue_started);
    // A provider that embeds both sides of a text alike answers one vector
    // for the cue and the query, so the cue's vector IS the query's and the
    // second embed is not issued. One that marks its query side answers
    // false and both sides are embedded.
    let query_reused_cue = embedder.query_is_symmetric();
    let query_started = (req.trace && !query_reused_cue).then(Instant::now);
    let query_vec = if query_reused_cue {
        cue_vec
    } else {
        embed_or_report(&embedder, &req.cue_text, EmbedStage::Query).await
    };
    let embed = RecallTraceEmbed {
        cue_latency_ms,
        query_latency_ms: elapsed_ms(query_started),
        query_reused_cue,
    };
    // The anchors THIS handler hands the planner are the subject the caller
    // DECLARED, never one mined from the cue: an unanchored structural walk
    // re-introduces the subject-dump flood. They seed two rank-side stages and
    // nothing else: the entity-graph traversal lane, which `retrieve_memories`
    // cue-conditions, and the attribution gate, which decides which subject
    // within the caller's scope a candidate is about.
    //
    // The executor's graph expansion resolves anchors of its own from the cue
    // text and is not bound by this; what it finds reaches fusion without
    // passing through here.
    let anchors = resolve_cue_anchors(req, ctx);
    retrieve_memories(req, ctx, &anchors, cue_vec.as_ref(), query_vec, embed).await
}

/// Milliseconds since a stage's start reading. A stage with no reading was not
/// timed, which only a traced recall takes, and reports zero.
fn elapsed_ms(started: Option<Instant>) -> f64 {
    started.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0)
}

/// Which of a recall's two embeds a refusal came from.
#[derive(Debug, Clone, Copy)]
enum EmbedStage {
    /// The cue vector, which probes the memory and statement vector indexes.
    Cue,
    /// The separately embedded query side, issued only by a provider whose
    /// query vectors are not its document vectors.
    Query,
}

impl EmbedStage {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Cue => "cue",
            Self::Query => "query",
        }
    }
}

/// Embed one side of a recall, recording a refusal instead of discarding it.
///
/// A cue the embedder refuses leaves the vector lanes with no probe, so the
/// recall is answered by the term lanes alone — a narrower candidate set than
/// the plan asked for, carrying none of the paraphrase reach the vector lanes
/// provide. The refusal is recorded at WARN with the provider's own message,
/// because nothing in the response separates an answer assembled without the
/// vector lanes from one whose vector lanes ran and matched nothing: the
/// shape, the memories and `evidence_complete` read the same either way.
async fn embed_or_report(
    embedder: &std::sync::Arc<dyn brain_embed::Dispatcher>,
    text: &str,
    stage: EmbedStage,
) -> Option<[f32; brain_embed::VECTOR_DIM]> {
    let embedded = match stage {
        EmbedStage::Cue => crate::embedding::embed_reactor_safe(embedder, text).await,
        EmbedStage::Query => crate::embedding::embed_query_reactor_safe(embedder, text).await,
    };
    match embedded {
        Ok(vector) => Some(vector),
        Err(e) => {
            tracing::warn!(
                target: "brain_ops::recall",
                stage = stage.as_str(),
                error = %e,
                "cue embedding refused; recall answers from the term lanes alone",
            );
            None
        }
    }
}

/// Stage 2 — resolve a candidate pool (this shard's, or the cross-shard merge)
/// into a shaped answer.
///
/// Resolution is `brain_planner::resolution::resolve` and nothing else. The
/// pool reaches it as ids in fused-rank order: no score, nothing to re-sort,
/// and no local decision that could move the shape. With no declared cell the
/// shape is `PASSAGES` bounded by `passage_limit`, and `max_results` can only
/// narrow that bound — it is a caller cap, never a response size the caller
/// sets.
fn resolve_gathered(
    gathered: RecallGathered,
    req: &RecallRequest,
    ctx: &OpsContext,
    recall_started: Instant,
) -> Result<RecallResponseFrame, OpError> {
    let RecallGathered {
        memories,
        post_fusion_drops,
        mut trace,
        metric_sample,
    } = gathered;

    let candidates: Vec<RankedItemId> = memories
        .iter()
        .map(|m| RankedItemId::Memory(MemoryId::from_raw(m.memory_id)))
        .collect();
    // No `want` and no cell on the wire. An omitted `want` resolves to
    // PASSAGES and the plan says the shape was NOT DECLARED — which is the one
    // thing a caller can act on that "nothing matched" does not tell it.
    //
    // Post-fusion drops ride in as upstream drops. For PASSAGES the
    // candidate set IS the evidence, so one drop makes `evidence_complete`
    // false and the gap names the stage that caused it. The shape does not
    // move: a thinned candidate set changes what is CITED and never what is
    // TRUE (I10).
    let answer = crate::resolution::resolve_passages(
        &candidates,
        Some(req.max_results as usize),
        crate::clock::now_unix_nanos(),
        &post_fusion_drops,
    )?;

    // The returned rows are the resolution's rows, in the resolution's order.
    // Taking the order from the pool instead would let a member the resolution
    // dropped come back, which is the whole point of resolving.
    let answered: Vec<u128> = match &answer.shape {
        Shape::Passages(items) => items
            .iter()
            .filter_map(|i| match i {
                RankedItemId::Memory(m) => Some(m.raw()),
                _ => None,
            })
            .collect(),
        // Every other shape is a claim about a cell, and RECALL declares none.
        _ => Vec::new(),
    };
    let mut by_id: HashMap<u128, MemoryResult> =
        memories.into_iter().map(|m| (m.memory_id, m)).collect();
    let out: Vec<MemoryResult> = answered
        .into_iter()
        .filter_map(|id| by_id.remove(&id))
        .collect();

    // The order resolution was handed, and what resolution did with it. A
    // traced recall carries both: `order_into_resolution` is the order the
    // returned rows are drawn from, and the gap ledger is what explains
    // `evidence_complete` on the frame.
    if let Some(trace) = trace.as_mut() {
        trace.assembly.order_into_resolution = memory_ids_wire(&candidates);
        trace.resolution = RecallTraceResolution {
            outcome: resolution_outcome_wire(answer.reason.outcome),
            gaps: answer.gaps.iter().map(gap_wire).collect(),
        };
    }

    // An untraced recall still accounts for a short answer, in the log: the
    // frame says THAT the evidence is short and the ledger that says which
    // rows and which stage reaches a caller only through `trace = true`.
    if !answer.evidence_complete {
        tracing::debug!(
            target: "brain_ops::recall_trace",
            gaps = answer.gaps.len(),
            post_fusion_drops = post_fusion_drops.len(),
            outcome = ?answer.reason.outcome,
            "recall evidence is short of what the answer cites",
        );
    }

    let frame = recall_frame(out, &answer, req.resolved_cell.clone(), trace);
    record_recall_metrics(ctx, recall_started, &metric_sample, &answer.shape);
    Ok(frame)
}

/// Reject a gate value that is not a probability.
///
/// `max_results` is clamped rather than refused because `0` is its documented
/// "use the server default" sentinel and the cap is a safety bound. A
/// threshold has no such sentinel: every value in `[0, 1]` is meaningful, so
/// anything outside it is a mistake rather than a shorthand.
fn validate_probability(field: &str, value: f32) -> Result<(), OpError> {
    if value.is_nan() || !(0.0..=1.0).contains(&value) {
        return Err(OpError::InvalidRequest(format!(
            "recall: {field} {value} is not a probability in [0, 1]"
        )));
    }
    Ok(())
}

/// Normalise a recall request in place: clamp the safety cap into
/// `[DEFAULT, MAX]` (`0` = server default), force `include_text` on (a memory
/// without its text is useless), and bound the filter list sizes. Shared by the
/// single-space handler and the namespace-wide fan-out entry points so both
/// apply identical bounds. Capture `client_requested_count = req.max_results
/// != 0` BEFORE calling this — it overwrites a `0` cap.
fn normalize_recall_request(req: &mut RecallRequest) -> Result<(), OpError> {
    // The legacy single-space path resolves no declared cell, so it serves
    // `PASSAGES` only and refuses the claim-side wants.
    if let Some(want) = req.want {
        if want != brain_protocol::WantWire::Passages {
            return Err(OpError::InvalidRequest(format!(
                "recall: want {want:?} needs a cell resolution this build does not run; \
                 omit want (or ask Passages) for bounded memories"
            )));
        }
    }
    normalize_recall(req, false)
}

/// The bounds every recall shares. `claim_addressed` marks a request whose
/// declared cell is its anchor, so an empty cue is admitted.
fn normalize_recall(req: &mut RecallRequest, claim_addressed: bool) -> Result<(), OpError> {
    // Both of these gate results by a probability, so a value outside [0, 1]
    // cannot express an intent: above 1 nothing can ever pass and the caller
    // gets an empty answer that looks exactly like "nothing matched", below 0
    // it admits everything the floor was meant to exclude. Refusing names the
    // caller's mistake instead of answering a question they did not ask.
    validate_probability("confidence_threshold", req.confidence_threshold)?;
    validate_probability("salience_floor", req.salience_floor)?;

    limits::check_byte_len("cue_text", req.cue_text.len(), limits::RECALL_CUE_MAX_BYTES)?;

    // Retrieval uses the same trimmed cue across all lanes.
    let trimmed = req.cue_text.trim();
    if trimmed.is_empty()
        && req.subject_name.trim().is_empty()
        && req.session_filter.is_none()
        && req.kind_filter.is_none()
        && req.age_bound_unix_nanos.is_none()
        && req.as_of_record_time_unix_nanos.is_none()
        && !claim_addressed
    {
        return Err(OpError::InvalidField {
            field: "cue_text".into(),
            expected: None,
            actual: None,
            reason: "an empty cue needs an anchor or a filter".into(),
        });
    }
    if trimmed.len() != req.cue_text.len() {
        req.cue_text = trimmed.to_owned();
    }

    if req.max_results == 0 {
        req.max_results = DEFAULT_RECALL_RESULTS;
    }
    if req.max_results > MAX_RECALL_RESULTS {
        req.max_results = MAX_RECALL_RESULTS;
    }
    req.include_text = true;
    if let Some(ref ctxs) = req.session_filter {
        if ctxs.len() > MAX_RECALL_FILTER_ENTRIES {
            return Err(OpError::InvalidRequest(format!(
                "recall: session_filter must have <= {MAX_RECALL_FILTER_ENTRIES} entries"
            )));
        }
    }
    if let Some(ref kinds) = req.kind_filter {
        if kinds.len() > MAX_RECALL_FILTER_ENTRIES {
            return Err(OpError::InvalidRequest(format!(
                "recall: kind_filter must have <= {MAX_RECALL_FILTER_ENTRIES} entries"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Namespace-wide fan-out (cross-shard) — Phase C.
//
// A namespace's spaces are spread across shards, so a namespace-wide RECALL
// must run on EVERY shard and merge. The connection layer orchestrates it:
//   1. `recall_gather_namespace` on each shard → that shard's raw candidate
//      pool (its own spaces, widened by Phase B's namespace read scope).
//   2. `merge_recall_pools` at the connection layer → one global pool (RRF by
//      within-shard rank, deduped, bounded).
//   3. `recall_resolve_namespace` on the bound (coordinator) shard → the one
//      global resolution pass over the merged pool, reusing the identical
//      `resolve_gathered` single-space RECALL uses.
// The per-shard gather never resolves, so no shard decides a shape over a
// partial view; the shape is decided once, globally. The `handle_recall`
// door still refuses `scope = Namespace` — a single shard cannot serve it — so
// this path is only ever reached through the connection-layer fan-out.
// ---------------------------------------------------------------------------

/// RRF smoothing constant for the cross-shard merge.
///
/// This is a second, UNWEIGHTED pass, distinct from the planner's
/// per-retriever fusion: every hit scores `1 / (k + rank)` on its
/// within-shard rank, so a rank-1 hit counts the same whichever shard
/// produced it. The planner's own `k` is adaptive in the pool size, so
/// this value coincides with it only on the largest pools.
const CROSS_SHARD_RRF_K: f32 = 60.0;

/// One shard's namespace-wide gather partial: its raw candidate pool, and
/// nothing else.
///
/// A pool is a retrieval artifact and a shape is a truth assertion, so there
/// is nothing here to merge but candidates — which is what keeps the shard
/// that happens to hold a subject's rows from deciding the answer's shape.
pub struct NamespaceRecallPartial {
    memories: Vec<MemoryResult>,
    /// This shard's post-fusion drops. They travel with the partial because
    /// the coordinator shard resolves the merged pool and never projects this
    /// shard's rows, so a drop left behind here would be a drop the answer
    /// never reports.
    post_fusion_drops: PostFusionDrops,
}

/// The merged cross-shard candidate pool for a namespace-wide recall, fed to
/// [`recall_resolve_namespace`] for the single global resolution pass. Opaque
/// to brain-server.
pub struct MergedNamespaceRecall {
    memories: Vec<MemoryResult>,
    /// Every shard's post-fusion drops, concatenated. A drop is a fact about
    /// one row, so the union is the answer's drop ledger — there is nothing
    /// here to rank or to bound.
    post_fusion_drops: PostFusionDrops,
}

/// Stage 1 (per shard): produce this shard's namespace-wide gather partial.
/// Normalises the request and forces the widened read scope, then runs the
/// shared `gather_recall`.
pub async fn recall_gather_namespace(
    mut req: RecallRequest,
    ctx: &OpsContext,
) -> Result<NamespaceRecallPartial, OpError> {
    normalize_recall_request(&mut req)?;
    // Force the widened read scope regardless of the wire value that reached
    // this shard — this entry point IS the namespace fan-out.
    req.scope = RecallScopeWire::Namespace;
    let gathered = gather_recall(&req, ctx).await?;
    Ok(NamespaceRecallPartial {
        memories: gathered.memories,
        post_fusion_drops: gathered.post_fusion_drops,
    })
}

/// Merge every shard's gather partial into one global candidate pool
/// ([`merge_recall_pools`]: RRF by within-shard rank, deduped, bounded).
///
/// The drop ledgers concatenate rather than merge: the merge ranks and bounds
/// CANDIDATES, and a drop is not a candidate.
pub fn merge_namespace_partials(partials: Vec<NamespaceRecallPartial>) -> MergedNamespaceRecall {
    let mut post_fusion_drops: PostFusionDrops = Vec::new();
    let mut pools: Vec<Vec<MemoryResult>> = Vec::with_capacity(partials.len());
    for partial in partials {
        post_fusion_drops.extend(partial.post_fusion_drops);
        pools.push(partial.memories);
    }
    MergedNamespaceRecall {
        memories: merge_recall_pools(pools),
        post_fusion_drops,
    }
}

/// Stage 3 (coordinator shard): resolve the MERGED cross-shard pool, through
/// the identical `resolve_gathered` single-space RECALL uses.
pub async fn recall_resolve_namespace(
    merged: MergedNamespaceRecall,
    mut req: RecallRequest,
    ctx: &OpsContext,
) -> Result<RecallResponseFrame, OpError> {
    let recall_started = Instant::now();
    normalize_recall_request(&mut req)?;
    req.scope = RecallScopeWire::Namespace;
    let gathered = RecallGathered {
        memories: merged.memories,
        post_fusion_drops: merged.post_fusion_drops,
        // Per-shard trace/metrics don't compose across a fan-out; the merged
        // answer records a minimal sample.
        trace: None,
        metric_sample: RecallMetricSample::empty(),
    };
    resolve_gathered(gathered, &req, ctx, recall_started)
}

/// Merge per-shard candidate pools into one global pool for namespace-wide
/// recall. Each pool is that shard's fan-out result, best-first. A memory is
/// owned by exactly one shard, so there are normally no cross-shard duplicates;
/// this dedups defensively by id (keeping the higher RRF score) and orders the
/// union by Reciprocal-Rank-Fusion over each hit's WITHIN-SHARD rank — the one
/// cross-shard-comparable signal (raw fused scores are normalised per pool and
/// are not comparable across shards). The result is truncated to the candidate
/// pool budget so the downstream shaping pass stays bounded regardless of the
/// shard count.
///
/// This ordering bounds and assembles the pool. It is a rank, so it decides
/// which candidates are CONSIDERED and never which value is returned.
pub fn merge_recall_pools(pools: Vec<Vec<MemoryResult>>) -> Vec<MemoryResult> {
    let mut best: HashMap<u128, (MemoryResult, f32)> = HashMap::new();
    for pool in pools {
        for (rank0, m) in pool.into_iter().enumerate() {
            let rrf = 1.0 / (CROSS_SHARD_RRF_K + (rank0 as f32) + 1.0);
            match best.get_mut(&m.memory_id) {
                Some((_, score)) => {
                    // Same memory from two shards (should not happen — one owner
                    // — but be defensive): keep the higher-ranked appearance.
                    if rrf > *score {
                        *score = rrf;
                    }
                }
                None => {
                    best.insert(m.memory_id, (m, rrf));
                }
            }
        }
    }
    let mut merged: Vec<(MemoryResult, f32)> = best.into_values().collect();
    // Descending RRF, in `RecallRank` order, so the merge is deterministic
    // across runs and shard-arrival order.
    merged
        .sort_by(|a, b| hit_rank(&a.0, f64::from(a.1)).best_first(&hit_rank(&b.0, f64::from(b.1))));
    merged.truncate(RECALL_CANDIDATE_POOL as usize);
    merged.into_iter().map(|(m, _)| m).collect()
}

/// Lightweight always-on read-path stats the executor already MEASURED,
/// extracted from `QueryMetadata` so the RECALL handler can RECORD them
/// into the retriever / query metric families after the answer is
/// shaped. Kept small (one `Vec` of at most three lanes, no per-item
/// detail) so surfacing it up the call adds no hot-path allocation of
/// consequence — the fan-out loop itself is untouched.
struct RecallMetricSample {
    /// One entry per retriever lane that was actually invoked (skipped
    /// lanes are omitted — they never ran): `(kind, elapsed_ms,
    /// candidates)`.
    per_lane: Vec<(RetrieverKind, f64, u64)>,
    /// The effective fusion `k` the engine fused at this execution.
    effective_fusion_k: u32,
    /// Whether the cross-encoder rerank stage actually reordered the
    /// fused list (loaded and applied — not merely present).
    rerank_invoked: bool,
}

impl RecallMetricSample {
    /// A no-signal sample for the namespace-wide merged-shape path, where the
    /// per-shard executor metadata does not compose across the fan-out. Records
    /// the query outcome (latency + answer kind) with no per-lane detail.
    fn empty() -> Self {
        Self {
            per_lane: Vec::new(),
            effective_fusion_k: 0,
            rerank_invoked: false,
        }
    }

    /// Extract the always-on stats from the executor's returned
    /// metadata. Populated on every recall (not gated on `trace_detail`)
    /// — the per-lane latency / total / outcome vectors and the
    /// `effective_fusion_k` / `rerank` fields are always filled.
    fn from_metadata(meta: &QueryMetadata) -> Self {
        let mut per_lane = Vec::with_capacity(meta.retriever_outcomes.len());
        for outcome in &meta.retriever_outcomes {
            // A skipped lane never ran, so it isn't an invocation.
            if matches!(outcome.status, RetrieverStatus::Skipped(_)) {
                continue;
            }
            let elapsed_ms = meta
                .retriever_latencies_ms
                .iter()
                .find(|(r, _)| *r == outcome.retriever)
                .map(|(_, ms)| *ms)
                .unwrap_or(0.0);
            let candidates = meta
                .retriever_total_results
                .iter()
                .find(|(r, _)| *r == outcome.retriever)
                .map(|(_, c)| *c as u64)
                .unwrap_or(0);
            per_lane.push((retriever_kind(outcome.retriever), elapsed_ms, candidates));
        }
        let rerank_invoked = matches!(meta.rerank, Some(RerankOutcome::Applied { .. }));
        Self {
            per_lane,
            effective_fusion_k: meta.effective_fusion_k,
            rerank_invoked,
        }
    }
}

/// Map the planner's retriever discriminant onto the metric-family
/// label enum. Total — the planner has exactly these three lanes.
fn retriever_kind(retriever: Retriever) -> RetrieverKind {
    match retriever {
        Retriever::Semantic => RetrieverKind::Semantic,
        Retriever::Lexical => RetrieverKind::Lexical,
        Retriever::Graph => RetrieverKind::Graph,
    }
}

/// Record the read-path metrics for one served recall. Runs on EVERY
/// recall (both return paths), post-hoc: a handful of atomic adds plus
/// a per-lane and two query histogram observes. No lock, no allocation
/// beyond the already-built `per_lane` sample.
fn record_recall_metrics(
    ctx: &OpsContext,
    started: Instant,
    sample: &RecallMetricSample,
    shape: &Shape,
) {
    for &(kind, elapsed_ms, candidates) in &sample.per_lane {
        ctx.retriever_metrics.record(kind, elapsed_ms, candidates);
    }
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    ctx.query_metrics.record(
        latency_ms,
        sample.effective_fusion_k,
        sample.rerank_invoked,
        query_outcome(shape),
    );
}

/// Map a resolved shape onto the three-valued query-metric outcome label.
///
/// The metric family has one label per cardinality and the shapes do not fit
/// it: `EMPTY` and an empty `PASSAGES` both land on `none` although only the
/// first is a statement about the store, and `CONTESTED` has no label at all
/// and is counted as `many`. §13 asks for how often the engine says "nothing"
/// and how often it was right, which this family cannot answer and which is
/// why the shape is carried this far rather than a count.
fn query_outcome(shape: &Shape) -> QueryOutcome {
    match shape {
        Shape::Empty(_) => QueryOutcome::None,
        Shape::Singular(_) | Shape::Scalar { .. } => QueryOutcome::Single,
        Shape::Contested(_) => QueryOutcome::Many,
        Shape::Set { claims, .. } => match claims.len() {
            0 => QueryOutcome::None,
            1 => QueryOutcome::Single,
            _ => QueryOutcome::Many,
        },
        Shape::Passages(items) => match items.len() {
            0 => QueryOutcome::None,
            1 => QueryOutcome::Single,
            _ => QueryOutcome::Many,
        },
    }
}

/// Whether a memory passes the `age_bound` filter. `age_bound` is an
/// event-time lower bound: a memory passes iff its event time
/// (`occurred_at`, falling back to `created_at` when unset) is at or after
/// the bound. A `None` bound admits everything.
fn passes_age_bound(bound: Option<u64>, occurred_at: Option<u64>, created_at: u64) -> bool {
    match bound {
        None => true,
        Some(b) => occurred_at.unwrap_or(created_at) >= b,
    }
}

/// Build the response frame from a resolved answer.
///
/// **The frame carries the shape, not a cardinality.** `claims` is the answer
/// the resolution ladder read out of a cell and `memories` is the evidence for
/// it; a `PASSAGES` answer has no claim and its memories ARE the answer. The
/// three distinctions a count cannot carry — `EMPTY` against an empty
/// `PASSAGES`, `CONTESTED` against a `SET`, and why a cell is empty — each have
/// their own field here.
///
/// `cell` is `None` because RECALL's wire carries no `want` and no cell, so
/// every answer on this path is `PASSAGES` with the outcome `NotDeclared`:
/// the shape is the omission rule's, never something the engine worked out
/// about the cue (§5b measured that derivation and it does not work). The
/// claim arms below are the encoding for a declared cell, which this request
/// type cannot yet declare.
fn recall_frame(
    memories: Vec<MemoryResult>,
    answer: &brain_planner::resolution::Answer,
    declared_cell: Option<brain_protocol::envelope::response::ResolvedCell>,
    trace: Option<Box<RecallTrace>>,
) -> RecallResponseFrame {
    let shape = &answer.shape;
    let (claims, claims_next_cursor) = match shape {
        Shape::Singular(claim) => (vec![claim_view(claim)], Vec::new()),
        Shape::Set { claims, cursor } => (
            claims.iter().map(claim_view).collect(),
            cursor.clone().unwrap_or_default(),
        ),
        Shape::Contested(claims) => (claims.iter().map(claim_view).collect(), Vec::new()),
        // A scalar is a number over a filter set and an empty cell has no
        // claim to report; passages are memories and carry no claim at all.
        Shape::Scalar { .. } | Shape::Empty(_) | Shape::Passages(_) => (Vec::new(), Vec::new()),
    };
    let empty_reason = match shape {
        Shape::Empty(EmptyReason::NoSuchCell) => Some(EmptyReasonWire::NoCell),
        Shape::Empty(EmptyReason::State(_)) => Some(EmptyReasonWire::NoCurrentClaim),
        Shape::Empty(EmptyReason::NotInForce) => Some(EmptyReasonWire::NotInForce),
        _ => None,
    };
    // Only `NoCurrentClaim` names a state: nothing was ever claimed in a cell
    // that does not exist, and time eligibility is not a stored state (I7).
    let emptied_by_state = match shape {
        Shape::Empty(EmptyReason::State(currency)) => Some(ClaimStateWire::from(*currency)),
        _ => None,
    };
    let cumulative_count = u32::try_from(memories.len()).unwrap_or(u32::MAX);
    RecallResponseFrame {
        shape: shape_wire(shape),
        shape_disposition: disposition_wire(answer.reason.outcome),
        empty_reason,
        emptied_by_state,
        // The caller's own pair, echoed. A cell this handler invented would
        // read as one the engine chose, and §5b measured that derivation and
        // found it does not work.
        cell: declared_cell,
        claims,
        claims_next_cursor,
        evidence_complete: answer.evidence_complete,
        memories,
        is_final: true,
        cumulative_count,
        estimated_remaining: None,
        trace,
    }
}

/// The resolved shape, one for one. A shape is never widened to a neighbouring
/// one: `CONTESTED` reported as `SET` is what makes §6c unreachable from a
/// read.
fn shape_wire(shape: &Shape) -> AnswerShapeWire {
    match shape {
        Shape::Singular(_) => AnswerShapeWire::Singular,
        Shape::Set { .. } => AnswerShapeWire::Set,
        Shape::Contested(_) => AnswerShapeWire::Contested,
        Shape::Scalar { .. } => AnswerShapeWire::Scalar,
        Shape::Empty(_) => AnswerShapeWire::Empty,
        Shape::Passages(_) => AnswerShapeWire::Passages,
    }
}

/// Whether the caller asked for this shape, and whether the truth state
/// displaced what it asked for. `Displaced` names the state through `shape`
/// itself, so the state carried in the planner's outcome needs no second slot.
fn disposition_wire(
    outcome: ShapeOutcome,
) -> brain_protocol::envelope::response::ShapeDispositionWire {
    use brain_protocol::envelope::response::ShapeDispositionWire as D;
    match outcome {
        ShapeOutcome::NotDeclared => D::NotDeclared,
        ShapeOutcome::Honoured => D::Honoured,
        ShapeOutcome::Displaced(_) => D::Displaced,
    }
}

/// Project one claim onto the wire.
///
/// `object_entity_id` is carried separately from `object_label` because a
/// label alone cannot answer "is this an entity?", and guessing from the text
/// invents a link for every literal whose text equals an entity's name. An
/// entity object's canonical NAME is not rendered here: a name lives on a
/// mention sealed under the writing subject's key, so reading one is a keyed
/// store read that this projection does not take, and inventing a label from
/// the id would be worse than an empty one.
fn claim_view(claim: &brain_core::Statement) -> ClaimView {
    use brain_core::{StatementObject, StatementValue};
    let (object_label, object_entity_id) = match &claim.object {
        StatementObject::Entity(id) => (String::new(), Some(id.to_bytes())),
        StatementObject::Value(value) => (
            match value {
                StatementValue::Text(t) => t.clone(),
                StatementValue::Integer(i) => i.to_string(),
                StatementValue::Float(f) => f.to_string(),
                StatementValue::Bool(b) => b.to_string(),
                StatementValue::UnixNanos(n) => n.to_string(),
                // Opaque by definition: its length is the only thing a reader
                // can be told without claiming to have decoded it.
                StatementValue::Blob(bytes) => format!("<{} bytes>", bytes.len()),
            },
            None,
        ),
        StatementObject::Memory(_) => (String::new(), None),
        StatementObject::Statement(_) => (String::new(), None),
    };
    ClaimView {
        statement_id: claim.id.to_bytes(),
        object_label,
        object_entity_id,
        state: ClaimStateWire::from(claim.currency),
        tier: claim.tier as u8,
        confidence: claim.confidence,
        valid_from_unix_nanos: claim.valid_from_unix_nanos.unwrap_or(0),
        valid_to_unix_nanos: claim.valid_to_unix_nanos.unwrap_or(0),
        evidence: Vec::new(),
    }
}

/// What the cue's DECLARED subject name resolved to, in the two roles a
/// resolved name may legally play.
///
/// Both roles are rank-side. A declared NAME may seed a lane and may never
/// address a cell: two entities can share a name, so a name that reached the
/// cell index would resolve to one of them silently.
///
/// The cue TEXT is not read for either role. A subject is an id, so one
/// inferred from prose may seed a walk — or anchor an attribution judgement —
/// on a different subject than the question is about. A caller that names no
/// subject gets no graph seed and no anchors, and the graph lane contributes
/// whatever its other inputs reach while the attribution gate stays inactive.
///
/// Resolution is the exact tier only (`score >= 0.9`: exact, alias, or an
/// unambiguous partial name — never trigram-fuzzy), and the space self-entity
/// is refused in both roles: everything the space ever said connects to it, so
/// it is not a selector, and a cue naming the caller carries no second person.
///
/// **Both roles still resolve a NAME.** The wire carries
/// `subject_name: String` and no subject id, so the caller cannot hand over
/// the id §5b says it declares; the engine closes that gap with a lookup it can
/// get wrong when two entities share a name. The honest fix is a subject id on
/// the request, which is brain-protocol's to add — and until it lands the
/// attribution gate's anchor set is exactly as good as that lookup and no
/// better, which is one of the reasons its guarantee is best-effort.
struct CueAnchors {
    /// The best-resolved entity, seeding the entity-graph traversal lane.
    graph: Option<EntityId>,
    /// Every resolved entity the store types as a PERSON — the anchor set the
    /// attribution gate compares a candidate's recorded roles against. An
    /// anchor that is a place, an event or a concept is excluded because it
    /// offers no second person to be confused with, and an empty set leaves
    /// the gate inactive, which ADMITS every candidate.
    attribution: std::collections::HashSet<EntityId>,
}

/// Resolve the declared subject name once, for both anchor roles.
///
/// Every failure — no declared name, an unopenable store, a resolution that
/// clears nothing, an entity row that will not decode — yields an empty
/// attribution set, which leaves the attribution gate inactive. A name the
/// engine could not resolve must widen what a recall returns, never narrow it.
///
/// A name that resolves to SEVERAL people above the floor anchors on all of
/// them. Resolution that cannot decide is a conflict and not a choice, so the
/// gate admits a candidate bound to any of the candidates rather than picking
/// one and refusing the rest.
///
/// The caller's own space-self entity is never an anchor: a cue naming the
/// caller carries no second person, and excluding it leaves the gate inactive.
///
/// Resolution reads the caller's own space and NOT the namespace's reserved
/// knowledge space, matching the graph lane an anchor seeds: a name only the
/// knowledge space holds resolves to nothing, which leaves the attribution
/// gate inactive — the fail-open direction.
fn resolve_cue_anchors(req: &RecallRequest, ctx: &OpsContext) -> CueAnchors {
    let inactive = CueAnchors {
        graph: None,
        attribution: std::collections::HashSet::new(),
    };
    let declared = req.subject_name.trim();
    if declared.is_empty() {
        return inactive;
    }
    let Ok(store) = ctx.executor.tenant_store() else {
        return inactive;
    };
    let Ok(keys) = store.entity_keys() else {
        return inactive;
    };
    let Ok(rtxn) = store.read_txn() else {
        return inactive;
    };
    let self_id = EntityId::from(ctx.executor.caller_space.0.into_bytes());
    let scope =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    let Ok(scored) = brain_metadata::entity_resolve_scored(&rtxn, keys, scope, declared, 5) else {
        return inactive;
    };
    let resolved: Vec<EntityId> = scored
        .into_iter()
        .filter(|(_, score)| *score >= DECLARED_SUBJECT_RESOLVE_FLOOR)
        .map(|(id, _)| id)
        .filter(|id| *id != self_id)
        .collect();
    let all: std::collections::HashSet<EntityId> = resolved.iter().copied().collect();
    CueAnchors {
        graph: resolved.first().copied(),
        attribution: person_anchors(&rtxn, &all),
    }
}

/// Whether the attribution gate removes this candidate from the membership set.
///
/// `Some` only when the store KNOWS whom the memory is about and it is not one
/// of the cue's anchors. Every other verdict ADMITS, and the arms are written
/// out rather than collapsed to [`AttributionVerdict::admits`] so the fail-open
/// direction is on the page: an unanchored cue admits, a binding that names an
/// anchor admits, and a binding the store has not recorded yet admits.
///
/// The reason is `Filter` because this is a post-fusion filter step: it removes
/// a row from the EVIDENCE and can never move the SHAPE (I10).
fn attribution_drop(
    anchors: &std::collections::HashSet<EntityId>,
    binding: &MemoryBinding,
) -> Option<DropReason> {
    match attribution_admits(binding, anchors) {
        AttributionVerdict::MisAttributed => Some(DropReason::Filter),
        AttributionVerdict::NoAnchor
        | AttributionVerdict::BoundToAnchor
        | AttributionVerdict::UnknownBinding => None,
    }
}

/// The resolve score a declared subject name must clear to seed the graph
/// lane: exact, alias, or an unambiguous partial name. Trigram-fuzzy sits
/// below it, deliberately — a loosely matched seed walks a neighbourhood the
/// caller did not name.
const DECLARED_SUBJECT_RESOLVE_FLOOR: f32 = 0.9;

/// Move every candidate no cue-driven lane surfaced behind every candidate one
/// did, scaling its score by the cue's relevance to it.
///
/// `demoted` collects the candidates that moved, in the order they were
/// reached. `None` collects nothing, which is what an untraced recall asks
/// for.
fn demote_graph_only(
    items: Vec<FusedItem>,
    relevance_of: &impl Fn(MemoryId) -> f32,
    mut demoted: Option<&mut Vec<MemoryId>>,
) -> Vec<FusedItem> {
    let mut flagged: Vec<(bool, FusedItem)> = Vec::with_capacity(items.len());
    for mut item in items {
        let RankedItemId::Memory(mid) = item.id else {
            flagged.push((false, item));
            continue;
        };
        let graph_only = !item.contributing.is_empty()
            && item
                .contributing
                .iter()
                .all(|c| matches!(c.retriever, Retriever::Graph));
        if !graph_only {
            flagged.push((false, item));
            continue;
        }
        item.fused_score *= f64::from(relevance_of(mid));
        if let Some(demoted) = demoted.as_deref_mut() {
            demoted.push(mid);
        }
        flagged.push((true, item));
    }
    // Stable: within "kept" and within "demoted" the pipeline order holds.
    flagged.sort_by_key(|(demoted, _)| *demoted);
    flagged.into_iter().map(|(_, item)| item).collect()
}

/// The retrieval engine — plan → fan-out (semantic / lexical / graph) →
/// fuse → filter → enrich → project, with in-txn read-your-writes overlay.
/// Returns the ranked candidate memories. This is INTERNAL plumbing the
/// router uses to find answering memories; the lanes it fuses are never
/// surfaced to the caller (there is no "episodic" answer or mode).
async fn retrieve_memories(
    req: &RecallRequest,
    ctx: &OpsContext,
    anchors: &CueAnchors,
    cue_vec: Option<&[f32; brain_embed::VECTOR_DIM]>,
    query_vec: Option<[f32; brain_embed::VECTOR_DIM]>,
    embed: RecallTraceEmbed,
) -> Result<RecallGathered, OpError> {
    let planner_req = build_planner_request(req, ctx, anchors.graph);

    let plan = retrieval_plan(&planner_req).map_err(map_plan_error)?;
    let exec_ctx = RetrievalExecutorContext {
        semantic: ctx.semantic_retriever.clone(),
        lexical: ctx.lexical_retriever.clone(),
        graph: ctx.graph_retriever.clone(),
        metadata: ctx.executor.tenant_store()?.clone(),
        caller_namespace: ctx.executor.caller_namespace.raw(),
        caller_space: ctx.executor.caller_space,
        scope_mode: recall_scope_mode(req),
        cross_encoder: ctx.cross_encoder.as_arc().cloned(),
        space_vectors: ctx.executor.space_vectors.clone(),
        semantic_query: query_vec.map(|v| SemanticQuery::Vector(Box::new(v))),
    };
    // The statement corpus (statement HNSW + statements.tantivy) is ALWAYS
    // searched — it is a cue-driven lane like memory semantic/lexical (it
    // matches statement text against the query), so there is no reason to
    // ever gate it off. RECALL stays memory-centric: a statement hit surfaces
    // its SOURCE memory (the projector maps `Statement` items back through
    // evidence). The flooding risk was only ever the subject-anchored graph
    // walk, never these cue-conditioned statement lanes.
    // `trace_detail` mirrors `req.trace` exactly: `trace: true` is the one
    // opt-in knob for full per-stage observability, so the caller that asked
    // for a `RecallTrace` at all is the same caller who wants the per-item
    // detail inside it. The fast (untraced) default pays nothing extra.
    let (result, space_reads) = crate::read_capture::capture(
        req.trace,
        retrieval_execute(&plan, &planner_req, true, req.trace, &exec_ctx),
    )
    .await;
    let mut result = result.map_err(map_execution_error)?;

    // Cue-condition the entity-graph lane. A candidate reached ONLY by the
    // structural graph walk (not also by the semantic/lexical lanes) is kept
    // only insofar as it is relevant to the query: its score is scaled by the
    // cosine of the cue to that memory's own embedding. An off-topic neighbour
    // of the anchor collapses to ~0 and drops out; a memory that is BOTH
    // graph-connected AND on-topic survives and rises. This is precisely what
    // lets the entity-graph lane be always-on without the subject-dump flood —
    // items the semantic/lexical lanes also surfaced are already cue-relevant,
    // so they are left untouched. Skipped only when the cue failed to embed.
    //
    // The demotion is applied as a STABLE PARTITION, not a re-sort, and that
    // distinction is the whole point. `result.items` arrives in the order the
    // retrieval pipeline decided — fusion, then the MMR diversity pass. With
    // no cross-encoder loaded (the shipped default), MMR's relevance term is
    // `normalize(fused_score)` and nothing else, so re-sorting by
    // `fused_score` here recovers exactly the order MMR was handed and throws
    // its spread away. The stage computed a spread and the next line undid it:
    // for a set question ("what pottery did they make") that is the difference
    // between returning distinct members and returning paraphrases of the most
    // salient one.
    //
    // Partitioning keeps the pipeline's order inside each group and still puts
    // every demoted graph-only item behind every surviving one, which is what
    // the flood guard is for. It trades the old graded demotion — score scaled
    // by cue cosine, then globally re-sorted — for a binary one. That is the
    // deliberate half of the change: the guard's stated job is keeping
    // graph-only noise out of the head, and a demoted item that lands at the
    // tail satisfies it as well as one that merely sinks.
    // The candidates the guard moved, for a traced recall. They are removed
    // from the head of the answer and nothing else in the trace accounts for
    // it: the demotion happens past the post-fusion capture.
    let mut graph_only_demoted: Vec<MemoryId> = Vec::new();
    if let Some(cue) = cue_vec {
        // Three answers, and each is handled where the demotion is decided
        // rather than collapsed inside the retriever. An absent embedding and
        // one that will not open both leave the candidate with no
        // cue-relevance signal, so both demote — but the refusal is
        // ATTRIBUTED here, as a refusal, instead of arriving as a missing
        // value the caller has to guess the meaning of.
        let relevance_of = |mid| match ctx.semantic_retriever.vector_for(mid) {
            Ok(Some(v)) => cosine(cue, &v).max(0.0),
            // Nothing stored and nothing to reconstruct one from: the
            // candidate carries no relevance signal and is demoted on the
            // same terms as an off-topic neighbour.
            Ok(None) => 0.0,
            // Present and would not open — what a destroyed subject key
            // looks like from a read. The candidate is demoted on a refusal
            // the caller saw, not on an absence it inferred.
            Err(error) => {
                tracing::warn!(
                    target: "brain_ops::recall",
                    memory_id = ?mid,
                    %error,
                    "a graph-only candidate's stored embedding did not open; demoted on a \
                     refusal rather than on an absence",
                );
                0.0
            }
        };
        result.items = demote_graph_only(
            std::mem::take(&mut result.items),
            &relevance_of,
            req.trace.then_some(&mut graph_only_demoted),
        );
    }

    // Per-lane contribution trace: how many fused items each retriever lane
    // contributed, and the kind of each fused item (memory vs statement vs
    // entity/relation). This is the single most useful "where is matching
    // off" signal — it shows whether the graph/statement lanes are flooding
    // the top-K with non-semantic hits.
    if tracing::enabled!(target: "brain_ops::recall_trace", tracing::Level::DEBUG) {
        let mut lane: std::collections::HashMap<&'static str, usize> =
            std::collections::HashMap::new();
        let (mut n_mem, mut n_stmt, mut n_other) = (0usize, 0usize, 0usize);
        for f in &result.items {
            match f.id {
                RankedItemId::Memory(_) => n_mem += 1,
                RankedItemId::Statement(_) => n_stmt += 1,
                _ => n_other += 1,
            }
            for c in &f.contributing {
                *lane
                    .entry(match c.retriever {
                        Retriever::Semantic => "semantic",
                        Retriever::Lexical => "lexical",
                        Retriever::Graph => "graph",
                    })
                    .or_default() += 1;
            }
        }
        tracing::debug!(
            target: "brain_ops::recall_trace",
            cue_bytes = req.cue_text.len(),
            statements_searched = true,
            anchor = ?anchors.graph,
            fused_total = result.items.len(),
            items_memory = n_mem,
            items_statement = n_stmt,
            items_other = n_other,
            lane_semantic = lane.get("semantic").copied().unwrap_or(0),
            lane_lexical = lane.get("lexical").copied().unwrap_or(0),
            lane_graph = lane.get("graph").copied().unwrap_or(0),
            "recall fan-out: per-lane contribution"
        );
    }

    // Structured per-stage trace, opt-in. The executor already computed
    // `result.metadata` (per-lane latencies/outcomes/counts, filter-chain
    // survivor counts, rerank outcome, total wall-time) for its own
    // observability; without `req.trace` we drop it exactly as before, so the
    // common path pays nothing. When asked, we hand it to the final frame.
    let mut trace = if req.trace {
        Some(Box::new(build_recall_trace(
            &result.metadata,
            ctx,
            recall_scope_mode(req),
            req.session_filter.as_deref(),
            &graph_only_demoted,
            embed,
        )?))
    } else {
        None
    };

    if let Some(trace) = trace.as_mut() {
        trace.space_reads = space_reads;
    }

    // Always-on read-path metric sample. Extracted from the same
    // `result.metadata` the executor already produced (per-lane
    // latency / totals / outcomes, effective fusion k, rerank flag) —
    // populated on every recall, not just `req.trace`. The RECALL
    // handler records it into the retriever / query metric families
    // once the answer shape is known.
    let metric_sample = RecallMetricSample::from_metadata(&result.metadata);

    let (memory_results, post_fusion_drops) = project_memory_results(
        &result,
        req,
        ctx,
        &anchors.attribution,
        trace.as_mut().map(|t| &mut t.assembly),
    )?;

    // In-txn read-your-writes: overlay the txn's pending ENCODE
    // buffer on top of the committed retrieval result. Without this,
    // an in-txn RECALL would never see writes the same transaction
    // has buffered but not yet committed.
    //
    // A buffered ENCODE has not been extracted, so it carries no roles and no
    // mentions: the attribution gate would admit it unjudged, and the overlay
    // therefore adds rows the gate never sees without changing what the gate
    // would have decided.
    let memory_results = if let Some(txn_id) = req.txn_id {
        overlay_txn_buffer(memory_results, txn_id, req, ctx).await?
    } else {
        memory_results
    };

    for r in &memory_results {
        ctx.access_buffer.record(MemoryId::from_raw(r.memory_id));
    }

    Ok(RecallGathered {
        memories: memory_results,
        post_fusion_drops,
        trace,
        metric_sample,
    })
}

/// Structure the executor's `QueryMetadata` into the wire `RecallTrace` the
/// `trace = true` caller receives. Pure re-shape — the same per-lane
/// latencies/outcomes/counts, filter-chain survivor counts, rerank outcome,
/// and total wall-time the read pipeline already produced, surfaced as data
/// instead of the rendered text `QUERY_TRACE` emits.
///
/// `trace = true` also means full-detail mode (there is no third knob — see
/// the module doc on [`RecallRequest::trace`]), so this additionally
/// surfaces the per-item fields: each lane's raw candidates (with text,
/// mirroring the `include_text` final-result fetch), which specific memory
/// id each filter step dropped, the per-fused-item lane-score breakdown, and
/// the rerank stage's before/after order. `meta`'s full-detail fields are
/// empty `Vec`s when the executor ran with `trace_detail = false`, so this
/// degrades to the count-only shape automatically — it never has to guess
/// which mode produced `meta`.
///
/// `session_filter` is the request's session scope, carried here because the
/// trace renders candidate CONTENT. A candidate a lane admitted is always
/// listed — the trace is an account of what the engine considered, so its
/// candidate list matches the count beside it — but a candidate's text is
/// disclosed only within the caller's `(namespace, space)` scope and, for
/// statements, only within the sessions the caller asked for. `None` (no
/// session filter) discloses every session inside the caller's own scope.
/// `graph_only_demoted` is what the cue-relevance guard moved to the tail
/// after the executor returned, and `embed` is what the cue cost to vectorise
/// before any lane ran. Both happen outside the executor, so neither is in
/// `meta`.
///
/// The assembly block's remaining fields and the resolution block are filled
/// by the stages that produce them: the projector records what it dropped and
/// what a statement hit surfaced, and `resolve_gathered` records the order
/// resolution received and the outcome and gap ledger it produced.
fn build_recall_trace(
    meta: &QueryMetadata,
    ctx: &OpsContext,
    mode: brain_metadata::ScopeMode,
    session_filter: Option<&[u64]>,
    graph_only_demoted: &[MemoryId],
    embed: RecallTraceEmbed,
) -> Result<RecallTrace, OpError> {
    let latency_of = |r: Retriever| -> f64 {
        meta.retriever_latencies_ms
            .iter()
            .find(|(rr, _)| *rr == r)
            .map(|(_, ms)| *ms)
            .unwrap_or(0.0)
    };
    let count_of = |r: Retriever| -> u32 {
        meta.retriever_total_results
            .iter()
            .find(|(rr, _)| *rr == r)
            .map(|(_, c)| u32::try_from(*c).unwrap_or(u32::MAX))
            .unwrap_or(0)
    };

    // Full-detail mode only: one batched text fetch for every memory id any
    // retriever lane surfaced pre-fusion, mirroring the existing
    // `include_text` per-final-result fetch (`project_memory_results`)
    // applied here to the (larger) per-stage candidate set. `meta
    // .retriever_candidates` stays empty when `trace_detail = false`, so
    // this is a no-op (no read txn opened) on the fast path.
    let candidate_ids: HashSet<MemoryId> = meta
        .retriever_candidates
        .iter()
        .flat_map(|(_, cands)| cands.iter())
        .filter_map(|(id, _)| match id {
            RankedItemId::Memory(mid) => Some(*mid),
            _ => None,
        })
        .collect();
    // Tenant wall for the diagnostic surface. The lexical / graph / statement-
    // semantic lanes don't push the `(namespace, space)` scope down, so their
    // pre-fusion candidate sets can carry foreign-tenant ids. The trace must not
    // render another tenant's content: every candidate id is re-verified against
    // the caller's scope BEFORE its text / label is fetched — a foreign or
    // missing candidate surfaces as an opaque id with no content, mirroring the
    // answer path's per-row `(namespace_id, space_id)` re-check.
    let caller_scope =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    let candidate_texts = fetch_candidate_texts(&candidate_ids, caller_scope, mode, ctx)?;

    // The graph lane surfaces typed items (entities / relations), not memories —
    // resolving those to display labels needs the metadata tables. Open one read
    // txn for the whole trace build, but only when a non-memory candidate is
    // actually present (so the memory-only fast case opens nothing extra).
    let has_typed = meta.retriever_candidates.iter().any(|(_, cands)| {
        cands
            .iter()
            .any(|(id, _)| !matches!(id, RankedItemId::Memory(_)))
    });
    // The store is bound first: the entity keys borrow from it, and a typed
    // candidate's label is what a mention spells — there is no name column.
    let typed_store = if has_typed {
        ctx.executor.tenant_store().ok()
    } else {
        None
    };
    let typed_rtxn = typed_store.as_ref().and_then(|s| s.read_txn().ok());
    let typed_keys: Option<&dyn brain_metadata::tables::entity_mention::EntityKeys> = typed_store
        .as_ref()
        .and_then(|s| s.entity_keys().ok())
        .map(|k| k as _);

    let retrievers = meta
        .retriever_outcomes
        .iter()
        .map(|o| {
            let (status, status_detail) = match &o.status {
                RetrieverStatus::Success => (RecallTraceRetrieverStatus::Success, String::new()),
                RetrieverStatus::Skipped(reason) => {
                    (RecallTraceRetrieverStatus::Skipped, (*reason).to_string())
                }
                RetrieverStatus::Timeout => (RecallTraceRetrieverStatus::Timeout, String::new()),
                RetrieverStatus::Failure(msg) => (RecallTraceRetrieverStatus::Failure, msg.clone()),
            };
            let candidates = meta
                .retriever_candidates
                .iter()
                .find(|(rr, _)| *rr == o.retriever)
                .map(|(_, cands)| {
                    cands
                        .iter()
                        .map(|(id, score)| {
                            candidate_from_ranked(
                                typed_rtxn.as_ref(),
                                typed_keys,
                                caller_scope,
                                session_filter,
                                id,
                                *score,
                                &candidate_texts,
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            RecallTraceRetriever {
                name: retriever_name_wire(o.retriever),
                status,
                status_detail,
                latency_ms: latency_of(o.retriever),
                candidate_count: count_of(o.retriever),
                candidates,
            }
        })
        .collect();

    let s = &meta.filter_stats;
    let filter_chain = RecallTraceFilterChain {
        before: s.before,
        after_type: s.after_type,
        after_temporal: s.after_temporal,
        after_confidence: s.after_confidence,
        after_tombstone: s.after_tombstone,
        after_supersession: s.after_supersession,
        after_as_of: s.after_as_of,
        after_limit: s.after_limit,
        dropped_by_type: memory_ids_wire(&s.dropped_by_type),
        dropped_by_temporal: memory_ids_wire(&s.dropped_by_temporal),
        dropped_by_confidence: memory_ids_wire(&s.dropped_by_confidence),
        dropped_by_tombstone: memory_ids_wire(&s.dropped_by_tombstone),
        dropped_by_supersession: dropped_ids_wire(&s.dropped_by_supersession),
        dropped_by_as_of: dropped_ids_wire(&s.dropped_by_as_of),
        dropped_by_limit: dropped_ids_wire(&s.dropped_by_limit),
    };

    // The post-fusion reorder report, emitted on every traced recall.
    //
    // `before_order` / `after_order` bracket the whole post-fusion region —
    // recency, cross-encoder rerank, diversity — so a shard that loads no
    // cross-encoder still has a reorder to account for, and the block carries
    // it. Any difference between the two vectors is a reorder the fused ranks
    // alone cannot explain.
    //
    // `applied` is the cross-encoder's own verdict and nothing wider: `true`
    // only when it re-sorted the fused list. It does not distinguish a shard
    // that loads no cross-encoder from one that loaded it and found no
    // candidate with fetchable text — both moved nothing and cost nothing.
    // `GET /v1/capabilities` reports `rerank` for whether the shard loads one.
    let (applied, candidates, latency_ms) = match meta.rerank.as_ref() {
        Some(RerankOutcome::Applied {
            candidates,
            latency_ms,
        }) => (
            true,
            u32::try_from(*candidates).unwrap_or(u32::MAX),
            *latency_ms,
        ),
        Some(RerankOutcome::SkippedNoCandidates) | None => (false, 0, 0.0),
    };
    let rerank = Some(RecallTraceRerank {
        applied,
        candidates,
        latency_ms,
        before_order: memory_ids_wire(&meta.rerank_before_order),
        after_order: memory_ids_wire(&meta.rerank_after_order),
    });

    // Full-detail mode only: per-fused-item lane-score breakdown. `None`
    // when `trace_detail` wasn't requested (empty `fusion_breakdown`) or
    // fusion produced nothing.
    let fusion = if meta.fusion_breakdown.is_empty() {
        None
    } else {
        Some(RecallTraceFusion {
            items: meta
                .fusion_breakdown
                .iter()
                .filter_map(|(id, rrf_score, lane_scores)| match id {
                    RankedItemId::Memory(mid) => Some(RecallTraceFusionItem {
                        memory_id: mid.raw(),
                        #[allow(clippy::cast_possible_truncation)]
                        rrf_score: *rrf_score as f32,
                        lane_scores: lane_scores
                            .iter()
                            .map(|(r, score)| (retriever_name_wire(*r), *score))
                            .collect(),
                    }),
                    _ => None,
                })
                .collect(),
        })
    };

    Ok(RecallTrace {
        retrievers,
        space_reads: Vec::new(),
        filter_chain,
        rerank,
        total_latency_ms: meta.total_latency_ms,
        fusion,
        assembly: RecallTraceAssembly {
            graph_only_demoted: graph_only_demoted
                .iter()
                .copied()
                .map(MemoryId::raw)
                .collect(),
            statement_sourced: Vec::new(),
            projector_dropped: Vec::new(),
            order_into_resolution: Vec::new(),
        },
        resolution: RecallTraceResolution {
            outcome: RecallTraceResolutionOutcome::NotDeclared,
            gaps: Vec::new(),
        },
        embed,
    })
}

/// How the requested shape fared, on the wire. Unlike the frame's
/// `shape_disposition`, a displacement names the state that caused it.
fn resolution_outcome_wire(outcome: ShapeOutcome) -> RecallTraceResolutionOutcome {
    use RecallTraceResolutionOutcome as O;
    match outcome {
        ShapeOutcome::NotDeclared => O::NotDeclared,
        ShapeOutcome::Honoured => O::Honoured,
        ShapeOutcome::Displaced(DisplacingState::Contested) => O::DisplacedContested,
        ShapeOutcome::Displaced(DisplacingState::Empty(EmptyReason::NoSuchCell)) => {
            O::DisplacedEmptyNoCell
        }
        ShapeOutcome::Displaced(DisplacingState::Empty(EmptyReason::State(_))) => {
            O::DisplacedEmptyNoCurrentClaim
        }
        ShapeOutcome::Displaced(DisplacingState::Empty(EmptyReason::NotInForce)) => {
            O::DisplacedEmptyNotInForce
        }
        ShapeOutcome::Displaced(DisplacingState::OneCurrentClaim) => O::DisplacedOneCurrentClaim,
        ShapeOutcome::Displaced(DisplacingState::MultiValued) => O::DisplacedMultiValued,
    }
}

/// One evidence gap on the wire. A gap with no reason is a row no stage
/// recorded removing — the lanes never surfaced it — and stays reasonless
/// here.
fn gap_wire(gap: &EvidenceGap) -> RecallTraceGap {
    RecallTraceGap {
        item: dropped_id_wire(gap.item),
        reason: gap.reason.map(|reason| match reason {
            DropReason::Filter => RecallTraceDropReason::Filter,
            DropReason::Exclude => RecallTraceDropReason::Exclude,
            DropReason::Budget => RecallTraceDropReason::Budget,
            DropReason::Diversity => RecallTraceDropReason::Diversity,
            DropReason::LaneDeclined => RecallTraceDropReason::LaneDeclined,
        }),
    }
}

/// Filter a filter-chain / rerank-order list of the union `RankedItemId`
/// down to memory ids only, mapped to their `u128` wire form. This trace
/// path only ever needs to bridge the executor's cross-kind id union
/// (memory / statement / entity / relation, since the same executor also
/// serves the typed-graph QUERY path) down to RECALL's memory-only wire
/// shape — non-`Memory` variants are silently dropped here exactly as
/// `project_memory_results` already drops them from the answer set.
fn memory_ids_wire(ids: &[RankedItemId]) -> Vec<u128> {
    ids.iter()
        .filter_map(|id| match id {
            RankedItemId::Memory(mid) => Some(mid.raw()),
            _ => None,
        })
        .collect()
}

/// Kind-preserving counterpart to [`memory_ids_wire`] for filter steps that
/// can drop non-`Memory` items (supersession, as-of, and the final limit
/// truncation all operate on the fused `RankedItemId` set, which includes
/// `Statement`/`Entity`/`Relation` alongside `Memory`). Unlike
/// `memory_ids_wire`, nothing is discarded here — every variant maps to a
/// tagged `RecallTraceDroppedId` so the wire trace can tell a dropped
/// statement from a dropped memory.
fn dropped_ids_wire(ids: &[RankedItemId]) -> Vec<RecallTraceDroppedId> {
    ids.iter().copied().map(dropped_id_wire).collect()
}

/// One ranked item as its kind-tagged wire id.
fn dropped_id_wire(id: RankedItemId) -> RecallTraceDroppedId {
    match id {
        RankedItemId::Memory(mid) => RecallTraceDroppedId {
            kind: RankedItemKindWire::Memory,
            id: mid.raw(),
        },
        RankedItemId::Statement(sid) => RecallTraceDroppedId {
            kind: RankedItemKindWire::Statement,
            id: sid.0.as_u128(),
        },
        RankedItemId::Entity(eid) => RecallTraceDroppedId {
            kind: RankedItemKindWire::Entity,
            id: eid.0.as_u128(),
        },
        RankedItemId::Relation(rid) => RecallTraceDroppedId {
            kind: RankedItemKindWire::Relation,
            id: rid.0.as_u128(),
        },
    }
}

/// Fetch stored text for a set of memory ids in one batched redb read,
/// mirroring the `include_text` final-result fetch in
/// `project_memory_results` — applied here to the (larger, opt-in)
/// full-detail trace candidate set. A missing/tombstoned-since-fusion row
/// maps to an empty string rather than a fatal error: an observability
/// payload losing one candidate's text is not the same failure class as a
/// missing final answer row.
/// Turn one ranked retriever candidate into its wire trace form, resolving a
/// display label per item kind. Memory labels come from the batched
/// `memory_texts`; the graph lane's typed items (entity / relation / statement)
/// are resolved against `typed_rtxn` (opened once by the caller, `None` on the
/// memory-only fast path). Every lookup is best-effort — a missing row degrades
/// to an empty/partial label rather than dropping the candidate, so the count
/// shown in the pipeline always matches the list.
///
/// A statement's label additionally requires the statement's own session to be
/// one the caller asked for: a session-scoped recall sees the statement ids its
/// lanes admitted, and the text of none but its own sessions'. An absent
/// `session_filter` asks for every session in the caller's scope.
fn candidate_from_ranked(
    typed_rtxn: Option<&redb::ReadTransaction>,
    typed_keys: Option<&dyn brain_metadata::tables::entity_mention::EntityKeys>,
    caller_scope: brain_metadata::RowScope,
    session_filter: Option<&[u64]>,
    id: &RankedItemId,
    score: f32,
    memory_texts: &HashMap<MemoryId, String>,
) -> RecallTraceCandidate {
    use brain_protocol::ops::memory::RecallCandidateKind;
    match id {
        // Memory scope is enforced upstream: `fetch_candidate_texts` only
        // populates `memory_texts` for in-scope rows, so a foreign / missing
        // memory falls back to an empty (contentless) label here.
        RankedItemId::Memory(mid) => RecallTraceCandidate {
            item_id: mid.raw(),
            kind: RecallCandidateKind::Memory,
            text: memory_texts.get(mid).cloned().unwrap_or_default(),
            score,
        },
        // Typed items are re-scoped here before their label is rendered: an
        // out-of-scope (or missing) row yields an empty label, so a foreign
        // tenant's entity name / relation / statement never reaches the trace.
        RankedItemId::Entity(eid) => RecallTraceCandidate {
            item_id: u128::from_be_bytes(eid.to_bytes()),
            kind: RecallCandidateKind::Entity,
            text: typed_rtxn
                .filter(|r| entity_in_caller_scope(r, *eid, caller_scope))
                .zip(typed_keys)
                .and_then(|(r, k)| brain_metadata::entity_get(r, k, *eid).ok().flatten())
                .map(|e| entity_display_name(e.canonical_name))
                .unwrap_or_default(),
            score,
        },
        RankedItemId::Relation(rid) => RecallTraceCandidate {
            item_id: u128::from_be_bytes(rid.to_bytes()),
            kind: RecallCandidateKind::Relation,
            text: typed_rtxn
                .filter(|r| relation_in_caller_scope(r, *rid, caller_scope))
                .and_then(|r| typed_keys.map(|k| render_relation_label(r, k, *rid)))
                .unwrap_or_default(),
            score,
        },
        RankedItemId::Statement(sid) => RecallTraceCandidate {
            item_id: u128::from_be_bytes(sid.to_bytes()),
            kind: RecallCandidateKind::Statement,
            text: typed_rtxn
                .filter(|r| statement_label_in_caller_view(r, *sid, caller_scope, session_filter))
                .and_then(|r| typed_keys.map(|k| render_statement_label(r, k, *sid)))
                .unwrap_or_default(),
            score,
        },
    }
}

/// Whether statement `sid`'s text may be rendered into the trace for this
/// caller: its row must carry the caller's `(namespace, space)` scope and,
/// when the request named sessions, one of those sessions. `None` asks for
/// every session in the caller's own scope; session `0` is the selectable
/// "carries no session" value, disclosed only when a filter names it.
/// Fail-closed: a missing row or read error denies, so a foreign / vanished
/// statement never renders its text into the trace.
fn statement_label_in_caller_view(
    rtxn: &redb::ReadTransaction,
    sid: brain_core::StatementId,
    caller_scope: brain_metadata::RowScope,
    session_filter: Option<&[u64]>,
) -> bool {
    use brain_metadata::tables::statement::STATEMENTS_TABLE;
    let Ok(table) = rtxn.open_table(STATEMENTS_TABLE) else {
        return false;
    };
    let Some(guard) = table.get(&sid.to_bytes()).ok().flatten() else {
        return false;
    };
    let row = guard.value();
    if row.scope() != caller_scope {
        return false;
    }
    match session_filter {
        None => true,
        Some(sessions) => sessions.contains(&row.session_id),
    }
}

/// Whether entity `eid`'s row belongs to the caller's `(namespace, space)`
/// scope, read on the shared trace txn. Fail-closed: a missing row or read
/// error denies, so a foreign / vanished entity never renders its canonical
/// name into the trace. Mirrors [`statement_in_caller_view`] for the graph
/// lane's entity candidates.
fn entity_in_caller_scope(
    rtxn: &redb::ReadTransaction,
    eid: EntityId,
    caller_scope: brain_metadata::RowScope,
) -> bool {
    use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
    let Ok(t) = rtxn.open_table(ENTITIES_TABLE) else {
        return false;
    };
    let row: Option<EntityMetadata> = t.get(&eid.to_bytes()).ok().flatten().map(|g| g.value());
    matches!(row, Some(m) if m.scope() == caller_scope)
}

/// Whether relation `rid`'s sidecar row belongs to the caller's `(namespace,
/// space)` scope, read on the shared trace txn. Fail-closed: a missing row or
/// read error denies. Mirrors [`entity_in_caller_scope`] for the graph lane's
/// relation candidates.
fn relation_in_caller_scope(
    rtxn: &redb::ReadTransaction,
    rid: brain_core::RelationId,
    caller_scope: brain_metadata::RowScope,
) -> bool {
    use brain_metadata::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
    let Ok(t) = rtxn.open_table(RELATION_METADATA_TABLE) else {
        return false;
    };
    let row: Option<RelationMetadata> = t.get(&rid.to_bytes()).ok().flatten().map(|g| g.value());
    matches!(row, Some(m) if m.scope() == caller_scope)
}

/// "From —namespace:name→ To" for a relation candidate; partial when a lookup
/// misses.
fn render_relation_label(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
    rid: brain_core::RelationId,
) -> String {
    let Ok(Some(rel)) = brain_metadata::relation_get(rtxn, rid) else {
        return String::new();
    };
    let name = |eid| {
        brain_metadata::entity_get(rtxn, keys, eid)
            .ok()
            .flatten()
            .map(|e| entity_display_name(e.canonical_name))
            .unwrap_or_default()
    };
    let pred = brain_metadata::relation_type_get(rtxn, rel.relation_type)
        .ok()
        .flatten()
        .map(|rt| format!("{}:{}", rt.namespace, rt.name))
        .unwrap_or_else(|| "related_to".to_string());
    format!(
        "{} —{}→ {}",
        name(rel.from_entity),
        pred,
        name(rel.to_entity)
    )
}

/// How these trace labels show an entity's rendered name. An unnamed entity
/// (`None`) shows as `(unnamed)`: a placeholder chosen here, at the display
/// boundary, in the style of this file's `(memory)` and `(blob)`. The
/// projection itself carries the absence, never a stand-in. A missing row is
/// a different case, and each label below keeps it as an empty part.
fn entity_display_name(name: Option<String>) -> String {
    name.unwrap_or_else(|| "(unnamed)".to_owned())
}

/// "Subject predicate Object" for a statement candidate; partial when a lookup
/// misses.
fn render_statement_label(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
    sid: brain_core::StatementId,
) -> String {
    use brain_core::nodes::statement::{StatementObject, StatementValue, SubjectRef};
    let Ok(Some(st)) = brain_metadata::statement_get(rtxn, sid) else {
        return String::new();
    };
    let ent_name = |eid| {
        brain_metadata::entity_get(rtxn, keys, eid)
            .ok()
            .flatten()
            .map(|e| entity_display_name(e.canonical_name))
            .unwrap_or_default()
    };
    let subject = match st.subject {
        SubjectRef::Entity(e) => ent_name(e),
        SubjectRef::Memory(_) => "(memory)".to_string(),
        _ => String::new(),
    };
    let predicate = brain_metadata::predicate_get(rtxn, st.predicate)
        .ok()
        .flatten()
        .map(|p| format!("{}:{}", p.namespace, p.name))
        .unwrap_or_default();
    let object = match st.object {
        StatementObject::Entity(e) => ent_name(e),
        StatementObject::Value(v) => match v {
            StatementValue::Text(s) => s,
            StatementValue::Integer(i) => i.to_string(),
            StatementValue::Float(f) => f.to_string(),
            StatementValue::Bool(b) => b.to_string(),
            StatementValue::UnixNanos(n) => n.to_string(),
            StatementValue::Blob(_) => "(blob)".to_string(),
        },
        StatementObject::Memory(_) => "(memory)".to_string(),
        StatementObject::Statement(_) => "(statement)".to_string(),
    };
    format!("{subject} {predicate} {object}").trim().to_string()
}

fn fetch_candidate_texts(
    ids: &HashSet<MemoryId>,
    caller_scope: brain_metadata::RowScope,
    mode: brain_metadata::ScopeMode,
    ctx: &OpsContext,
) -> Result<HashMap<MemoryId, String>, OpError> {
    if ids.is_empty() {
        return Ok(HashMap::new());
    }
    let store = ctx.executor.tenant_store()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("recall trace read_txn: {e}")))?;
    // Each text is sealed under its memory's own subject's data key, and
    // namespace-wide RECALL admits rows from several of the caller's spaces —
    // so the tenant wall is `caller_scope.admits` below and the payload is
    // keyed by the row's own scope, which is the one it was sealed under.
    let texts = TextReader::open(&rtxn, store.subject_keys(), caller_scope)
        .map_err(|e| OpError::Internal(format!("recall trace open texts: {e}")))?;
    // The memory table carries each row's owner scope; the text table is keyed
    // by global id with no scope, so text is fetched only after the row's
    // `(namespace, space)` clears the caller's scope. A foreign / missing row
    // is left out of the map entirely, so its trace candidate renders with no
    // text — mirroring `project_memory_results`' per-row re-check.
    let memories_table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| OpError::Internal(format!("recall trace open MEMORIES_TABLE: {e}")))?;

    let mut out = HashMap::with_capacity(ids.len());
    for &id in ids {
        let row = match memories_table.get(&id.to_be_bytes()) {
            Ok(Some(guard)) => {
                let row = guard.value();
                if caller_scope.admits(row.namespace_id, &row.space_id_bytes, mode) {
                    Some(row)
                } else {
                    None
                }
            }
            Ok(None) => None,
            Err(e) => {
                return Err(OpError::Internal(format!(
                    "recall trace MEMORIES_TABLE get: {e}"
                )));
            }
        };
        let Some(row) = row else { continue };
        // A memory with no text renders empty, as before. A text that exists
        // and does not open fails the trace rather than rendering blank.
        let text = texts
            .get_string_of_row(&row)
            .map_err(|e| {
                OpError::Internal(format!("recall trace text unreadable for {id:?}: {e}"))
            })?
            .unwrap_or_default();
        out.insert(id, text);
    }
    Ok(out)
}

/// Map the planner's internal `Retriever` discriminant to the wire lane name.
fn retriever_name_wire(r: Retriever) -> RetrieverNameWire {
    match r {
        Retriever::Semantic => RetrieverNameWire::Semantic,
        Retriever::Lexical => RetrieverNameWire::Lexical,
        Retriever::Graph => RetrieverNameWire::Graph,
    }
}

/// Merge the txn's pending writes into the committed retrieval result.
/// Drops tombstoned ids on the committed side, scores each pending
/// encode against the cue, applies the post-filters (kind, context,
/// salience, age), then re-sorts by score and trims to `top_k`.
async fn overlay_txn_buffer(
    committed: Vec<MemoryResult>,
    txn_id: [u8; 16],
    req: &RecallRequest,
    ctx: &OpsContext,
) -> Result<Vec<MemoryResult>, OpError> {
    ctx.validate_transaction_active(txn_id)?;
    let (pending, tombstoned) = ctx.with_transaction_buffer(txn_id, |buf| {
        Ok::<_, OpError>((buf.encodes.clone(), buf.tombstoned.clone()))
    })?;

    // Drop tombstoned committed hits first — a tombstone in the
    // buffer wins over a committed row for in-txn reads.
    let mut merged: Vec<MemoryResult> = committed
        .into_iter()
        .filter(|m| !tombstoned.contains(&MemoryId::from_raw(m.memory_id)))
        .collect();

    if pending.is_empty() {
        // No buffered writes to overlay — committed result (minus
        // tombstoned) feeds membership. Bound by the candidate pool, not the
        // answer cap; resolution bounds the answer afterwards.
        merged.truncate(RECALL_CANDIDATE_POOL as usize);
        return Ok(merged);
    }

    let embedder = crate::handlers::embed_credential::embedder_for(
        ctx,
        &crate::handlers::embed_credential::caller_namespace_name(ctx),
        ctx.executor.caller_space.into(),
    );
    let cue_vec = crate::embedding::embed_query_reactor_safe(&embedder, &req.cue_text)
        .await
        .map_err(|e| OpError::ExecError(brain_planner::ExecError::EmbedFailed(e)))?;

    let kind_filter: Option<HashSet<MemoryKindWire>> = req
        .kind_filter
        .as_ref()
        .map(|v| v.iter().copied().collect());
    let session_filter: Option<HashSet<u64>> = req
        .session_filter
        .as_ref()
        .map(|v| v.iter().copied().collect());

    // Where the committed pool ends. Everything pushed after this is a
    // buffered write, and the two are ordered differently below.
    let committed_len = merged.len();
    for p in &pending {
        if tombstoned.contains(&p.memory_id) {
            continue;
        }
        let wire_kind = MemoryKindWire::from(p.kind);
        if let Some(ref kinds) = kind_filter {
            if !kinds.contains(&wire_kind) {
                continue;
            }
        }
        if let Some(ref sessions) = session_filter {
            if !sessions.contains(&p.session_id.raw()) {
                continue;
            }
        }
        if p.salience_initial < req.salience_floor {
            continue;
        }
        if !passes_age_bound(
            req.age_bound_unix_nanos,
            p.occurred_at_unix_nanos,
            p.created_at_unix_nanos,
        ) {
            continue;
        }
        // `confidence_threshold` is a SALIENCE floor on the committed path
        // (brain-planner `filter_confidence` gates memory hits by
        // `salience >= confidence_min`, deliberately — see the owner note there;
        // the surfaced `confidence` field remains cosine). Apply the SAME
        // semantic to buffered hits so read-your-writes is consistent: filter by
        // the pending item's salience, never by cosine. A fresh buffered write
        // has no decay, so `salience_initial` is its current salience.
        if !pending_clears_confidence(p.salience_initial, req.confidence_threshold) {
            continue;
        }
        let score = cosine(&cue_vec, &p.vector);
        merged.push(pending_to_memory_result(p, req, score));
    }

    order_overlay(&mut merged, committed_len);
    // Candidate pool for membership, not the answer cap (applied downstream).
    merged.truncate(RECALL_CANDIDATE_POOL as usize);
    Ok(merged)
}

/// Whether a buffered (pending) hit clears the `confidence_threshold` gate,
/// using the SAME semantic as the committed path.
///
/// On the committed path `confidence_threshold` becomes `FilterChain::confidence_min`
/// and gates memory hits as a SALIENCE floor (`salience >= min`), NOT a cosine
/// floor (intentional; the surfaced `confidence` field is cosine but the FILTER
/// is salience). The overlay historically applied it as a cosine floor, so the
/// one wire field filtered committed vs pending on different quantities and
/// read-your-writes was inconsistent. This makes the pending gate salience-based
/// too. A zero threshold admits everything (committed leaves `confidence_min`
/// unset at `0.0`), which `salience >= 0.0` reproduces.
fn pending_clears_confidence(salience: f32, confidence_threshold: f32) -> bool {
    salience >= confidence_threshold
}

/// Order the overlay: the committed pool keeps the fused order it arrived in,
/// and each buffered write takes the place its cosine earns among the committed
/// rows the semantic lane actually scored.
///
/// The committed pool is NOT re-ranked. `similarity_score` carries the semantic
/// lane's own score, which is 0.0 for any hit that lane did not contribute, so
/// sorting the whole pool by it puts every lexical-only and graph-only
/// committed hit behind every semantic one whatever its fused rank. The overlay
/// inserts writes; it does not re-rank what fusion already ranked.
///
/// A write whose cosine no committed row can be compared against — every
/// committed row scoring 0.0 — goes after the committed pool rather than ahead
/// of rows it was never measured against.
fn order_overlay(merged: &mut Vec<MemoryResult>, committed_len: usize) {
    if merged.len() <= committed_len {
        return;
    }
    let committed: Vec<f32> = merged[..committed_len]
        .iter()
        .map(|m| m.similarity_score)
        .collect();
    let mut keyed: Vec<(f32, MemoryResult)> = merged
        .drain(..)
        .enumerate()
        .map(|(i, m)| {
            let key = if i < committed_len {
                // A committed row keeps its arrival rank.
                i as f32
            } else {
                // A write lands just ahead of the first committed row its
                // cosine beats, among the rows carrying a comparable cosine.
                committed
                    .iter()
                    .position(|cos| *cos > 0.0 && *cos <= m.similarity_score)
                    .map_or(committed_len as f32, |at| at as f32 - 0.5)
            };
            (key, m)
        })
        .collect();
    // Ascending key; writes sharing a slot follow `RecallRank` order.
    keyed.sort_by(|a, b| {
        hit_rank(&a.1, -f64::from(a.0)).best_first(&hit_rank(&b.1, -f64::from(b.0)))
    });
    *merged = keyed.into_iter().map(|(_, m)| m).collect();
}

/// A recall hit's place in a best-first order keyed on `score`.
///
/// A buffered write is scored by cosine alone and names no retriever; a
/// committed hit carries a cosine only when the semantic lane scored it.
fn hit_rank(m: &MemoryResult, score: f64) -> RecallRank<u128> {
    let scored = m.contributing_retrievers.is_empty()
        || m.contributing_retrievers
            .contains(&RetrieverNameWire::Semantic);
    RecallRank::new(score, scored.then_some(m.similarity_score), m.memory_id)
}

fn pending_to_memory_result(p: &BufferedEncode, req: &RecallRequest, score: f32) -> MemoryResult {
    MemoryResult {
        memory_id: p.memory_id.raw(),
        text: if req.include_text {
            p.text.clone()
        } else {
            String::new()
        },
        similarity_score: score,
        // Within a txn the buffered hit has no fused score (no
        // retrievers contributed); surface the same value as
        // similarity so threshold reasoning on `confidence` works
        // uniformly across both code paths.
        confidence: score,
        salience: p.salience_initial,
        kind: MemoryKindWire::from(p.kind),
        space_id: p.space_id.into(),
        session_id: p.session_id.into(),
        created_at_unix_nanos: p.created_at_unix_nanos,
        last_accessed_at_unix_nanos: p.created_at_unix_nanos,
        // Edges and graph enrichment from buffered writes aren't
        // visible until commit — the typed-graph tables they'd
        // resolve against don't have the buffered rows yet.
        edges: if req.include_edges {
            Some(Vec::new())
        } else {
            None
        },
        graph: None,
        contributing_retrievers: Vec::new(),
        fused_score: score,
        // Buffered txn writes never go through the retrieval rerank stage.
        rerank_score: None,
        salience_initial: p.salience_initial,
        access_count: 0,
        // Buffered writes haven't been WAL'd yet; LSN is assigned
        // at TXN_COMMIT.
        lsn: 0,
        flags: 0,
        consolidated_at_unix_nanos: None,
        occurred_at_unix_nanos: p.occurred_at_unix_nanos,
        edges_out_count: 0,
        edges_in_count: 0,
    }
}

/// Cosine similarity between two equal-length f32 vectors. Both are
/// expected L2-normalised (the embedder normalises by construction);
/// no norm correction needed.
fn cosine(a: &[f32; brain_embed::VECTOR_DIM], b: &[f32; brain_embed::VECTOR_DIM]) -> f32 {
    let mut sum = 0.0_f32;
    for i in 0..brain_embed::VECTOR_DIM {
        sum += a[i] * b[i];
    }
    sum
}

fn build_planner_request(
    req: &RecallRequest,
    ctx: &OpsContext,
    entity_anchor: Option<EntityId>,
) -> PlannerQueryRequest {
    // Space scope of the front-gate prefilter. In the default (space-scoped)
    // recall this pins retrieval to the calling space and the namespace's
    // reserved knowledge space — every row belongs to exactly one space and
    // there is no client-supplied space filter on the wire, so a key can
    // never reach another space's memories. Under a namespace-wide recall the
    // space filter is left EMPTY, which the retrievers read as "any space";
    // the namespace wall is enforced separately and unconditionally on every
    // lane (semantic `namespace_id`, graph `admits`, and the projector
    // post-filters), so an empty space filter widens across the caller's own
    // spaces without ever crossing namespaces.
    let space_filter = recall_spaces(req, ctx);

    PlannerQueryRequest {
        text: Some(req.cue_text.clone()),
        entity_anchor,
        // RECALL doesn't filter by statement kind; the retrieval
        // planner uses an empty filter to mean "any kind". Substrate
        // post-filters (kind / context / salience) re-apply below.
        kind_filter: Vec::new(),
        predicate_filter: Vec::new(),
        time_filter: None,
        // Push the memory-context scope into the front gate so the
        // retrievers run on the eligible universe instead of pruning
        // post-projection (the historical gap this turn closes).
        session_filter: req.session_filter.as_ref().cloned().unwrap_or_default(),
        space_filter,
        confidence_min: if req.confidence_threshold > 0.0 {
            Some(req.confidence_threshold)
        } else {
            None
        },
        include_tombstoned: false,
        include_superseded: false,
        as_of_record_time_unix_nanos: req.as_of_record_time_unix_nanos,
        // Candidate budget, NOT the answer cap: `candidate_limit` and
        // `passage_limit` are two quantities. Feed the full pool so a genuine
        // answer ranked below the caller's cap is still CONSIDERED;
        // resolution bounds what is RETURNED.
        limit: RECALL_CANDIDATE_POOL,
        retrievers: RetrieverSelection::Auto,
        fusion_config: None,
    }
}

/// Hydrate the fused candidates into wire rows, applying the per-candidate
/// post-filters, and return the survivors alongside the post-fusion drop
/// ledger.
///
/// `attribution_anchors` is the cue's PERSON anchors. An empty set leaves the
/// gate inactive and every candidate is admitted.
///
/// `assembly` collects what this stage did to the fused order: which
/// candidates it removed and why, and which returned rows a statement hit
/// surfaced rather than a memory lane. `None` collects nothing, which is what
/// an untraced recall asks for.
fn project_memory_results(
    result: &QueryResult,
    req: &RecallRequest,
    ctx: &OpsContext,
    attribution_anchors: &HashSet<EntityId>,
    mut assembly: Option<&mut RecallTraceAssembly>,
) -> Result<(Vec<MemoryResult>, PostFusionDrops), OpError> {
    // Pre-extract substrate post-filters from the request — the
    // fused list is small (≤ planner top_n), so we iterate once
    // collecting only Memory hits.
    let kind_filter: Option<HashSet<MemoryKindWire>> = req
        .kind_filter
        .as_ref()
        .map(|v| v.iter().copied().collect());
    let session_filter: Option<HashSet<u64>> = req
        .session_filter
        .as_ref()
        .map(|v| v.iter().copied().collect());

    let store = ctx.executor.tenant_store()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("retrieval recall read_txn: {e}")))?;
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| OpError::Internal(format!("retrieval recall open MEMORIES_TABLE: {e}")))?;
    // Opening the texts table costs a redb seek; only do it when the
    // caller asked for text, so the common ids-only path stays cheap. Each
    // text is sealed under its memory's own subject's data key, so this is
    // also where the key source is required: a store with none returns no
    // text rather than returning it in the clear.
    let texts = if req.include_text {
        Some(
            brain_metadata::TextReader::open(
                &rtxn,
                store.subject_keys(),
                brain_metadata::RowScope::new(
                    ctx.executor.caller_namespace,
                    ctx.executor.caller_space,
                ),
            )
            .map_err(|e| OpError::Internal(format!("retrieval recall open texts: {e}")))?,
        )
    } else {
        None
    };

    // Pre-fetch opaque-body enrichment in one pass if requested.
    // The retrieval path already holds a read txn open for the row hydration
    // below; the helper reuses it so we don't open a second redb snapshot.
    let graph_per_memory: Option<
        std::collections::HashMap<MemoryId, brain_protocol::envelope::response::GraphEnrichment>,
    > = if req.include_graph {
        let ids: Vec<MemoryId> = result
            .items
            .iter()
            .filter_map(|fused| match fused.id {
                RankedItemId::Memory(mid) => Some(mid),
                _ => None,
            })
            .collect();
        let scope =
            brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
        let enrich_store = ctx.executor.tenant_store()?;
        let enrich_keys = enrich_store.entity_keys()?;
        let enriched =
            fetch_enrichment_for(&ids, scope, session_filter.as_ref(), &rtxn, enrich_keys)?;
        Some(ids.into_iter().zip(enriched).collect())
    } else {
        None
    };

    let mut out: Vec<MemoryResult> = Vec::with_capacity(result.items.len());
    // A post-fusion drop must reach the answer's gap list, or the answer
    // claims completeness over evidence it no longer includes.
    let mut post_fusion_drops: PostFusionDrops = Vec::new();
    // A memory may be reached directly AND via a statement that cites it;
    // keep only its first (highest-ranked) appearance so the answer set has
    // no duplicate memories.
    let mut seen: HashSet<MemoryId> = HashSet::new();
    for (fused_rank, fused) in result.items.iter().enumerate() {
        // Resolve the fused item to the memory it answers with. A memory hit
        // is itself; a statement hit surfaces its first evidence memory (the
        // memory-DB contract — a statement is provenance, the memory is the
        // answer). Entity / relation hits carry no memory and are dropped.
        let memory_id = match fused.id {
            RankedItemId::Memory(mid) => mid,
            // Statement lanes are always searched; a statement hit surfaces its
            // first evidence memory (RECALL is memory-centric — the statement is
            // provenance, the memory is the answer). Entity / relation hits
            // carry no memory and are dropped.
            RankedItemId::Statement(sid) => match statement_evidence_memory(&rtxn, sid)? {
                Some(mid) => {
                    // The memory inherits the statement's fused position, so a
                    // traced recall records which statement put it there.
                    if let Some(assembly) = assembly.as_deref_mut() {
                        assembly.statement_sourced.push(RecallTraceStatementSource {
                            memory_id: mid.raw(),
                            statement_id: sid.to_bytes(),
                            fused_rank: u32::try_from(fused_rank).unwrap_or(u32::MAX),
                            #[allow(clippy::cast_possible_truncation)]
                            fused_score: fused.fused_score as f32,
                        });
                    }
                    mid
                }
                None => {
                    record_projector_drop(
                        assembly.as_deref_mut(),
                        fused.id,
                        RecallTraceProjectorDropCause::StatementHasNoEvidenceMemory,
                    );
                    continue;
                }
            },
            _ => {
                record_projector_drop(
                    assembly.as_deref_mut(),
                    fused.id,
                    RecallTraceProjectorDropCause::NotMemoryBacked,
                );
                continue;
            }
        };
        if !seen.insert(memory_id) {
            record_projector_drop(
                assembly.as_deref_mut(),
                RankedItemId::Memory(memory_id),
                RecallTraceProjectorDropCause::DuplicateMemory,
            );
            continue;
        }

        let row = match table.get(&memory_id.to_be_bytes()) {
            Ok(Some(guard)) => guard.value(),
            // A deleted row no longer exists as evidence and leaves no gap.
            Ok(None) => {
                record_projector_drop(
                    assembly.as_deref_mut(),
                    RankedItemId::Memory(memory_id),
                    RecallTraceProjectorDropCause::MemoryRowMissing,
                );
                continue;
            }
            Err(e) => {
                return Err(OpError::Internal(format!(
                    "retrieval recall MEMORIES_TABLE get: {e}",
                )));
            }
        };

        if row.is_tombstoned() {
            // A deleted row no longer exists as evidence and leaves no gap.
            record_projector_drop(
                assembly.as_deref_mut(),
                RankedItemId::Memory(memory_id),
                RecallTraceProjectorDropCause::MemoryTombstoned,
            );
            continue;
        }

        // Tenant wall — the authoritative, defense-in-depth scope gate at the
        // projector. The semantic (and per-space brute-force) lane scopes at
        // the index, but the lexical and graph lanes do NOT push the scope
        // down (the tantivy query carries no namespace clause), so a fused hit
        // could otherwise carry a foreign-tenant OR foreign-space memory into
        // the answer. Re-check the row's own owner scope here via the one
        // centralized `admits` predicate: the **namespace half is always
        // enforced** (the tenant wall, never relaxed), while the space half is
        // relaxed only under a namespace-wide recall — so a namespace-wide
        // read spans the caller's own spaces yet can never cross namespaces,
        // even though the lexical lane over-returns when its space filter is
        // dropped. This projector is what makes that widening safe.
        let caller_scope =
            brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
        if !caller_scope.admits(
            row.namespace_id,
            &row.space_id_bytes,
            recall_scope_mode(req),
        ) {
            // Rows outside the caller's scope are not their missing evidence;
            // the gap list must not disclose their ids. The trace accounts for
            // the refusal as an opaque id with no content, which is the same
            // boundary its candidate rendering holds.
            record_projector_drop(
                assembly.as_deref_mut(),
                RankedItemId::Memory(memory_id),
                RecallTraceProjectorDropCause::OutOfCallerScope,
            );
            continue;
        }

        let kind = match row.kind() {
            Ok(k) => k,
            Err(_) => {
                post_fusion_drops.push((RankedItemId::Memory(memory_id), DropReason::Filter));
                continue;
            }
        };
        let wire_kind: MemoryKindWire = kind.into();
        if let Some(allowed) = &kind_filter {
            if !allowed.contains(&wire_kind) {
                post_fusion_drops.push((RankedItemId::Memory(memory_id), DropReason::Filter));
                continue;
            }
        }
        if let Some(allowed) = &session_filter {
            if !allowed.contains(&row.session().raw()) {
                post_fusion_drops.push((RankedItemId::Memory(memory_id), DropReason::Filter));
                continue;
            }
        }
        if row.salience < req.salience_floor {
            post_fusion_drops.push((RankedItemId::Memory(memory_id), DropReason::Filter));
            continue;
        }
        if !passes_age_bound(
            req.age_bound_unix_nanos,
            row.occurred_at_unix_nanos,
            row.created_at_unix_nanos,
        ) {
            post_fusion_drops.push((RankedItemId::Memory(memory_id), DropReason::Filter));
            continue;
        }

        // Attribution — whose fact this is. A cue's anchors name the subject
        // the question is about; the typed roles the extractor wrote name the
        // subject each candidate is about. Where the store knows both and they
        // disagree, the candidate is not this caller's answer and is removed
        // from the membership set. A MENTION is not aboutness: across the
        // evidence turns behind 404 twin-pair questions, 30.2% also name the
        // other party as a vocative or an aside, so a mention cannot overrule
        // a role that says otherwise.
        //
        // This is NOT the tenant wall above. Scope decides which rows the
        // caller may read at all and comes from the key; attribution decides
        // which SUBJECT WITHIN that scope a readable row is about. A drop here
        // is never an authorisation failure and is never reported as one.
        //
        // The gate FAILS OPEN, and the guarantee it offers is therefore
        // BEST-EFFORT: it reduces misattribution and does not eliminate it.
        // An anchor set with no person in it, a store whose extractor has not
        // run and a candidate whose roles are unknown all ADMIT. A gate that
        // refused on absent evidence would make an un-extracted store answer
        // nothing, which is worse than the leak it prevents.
        if !attribution_anchors.is_empty() {
            // The binding is read in the ROW's own scope, not the caller's:
            // under a namespace-wide recall the row may sit in a sibling space
            // of the same namespace, and reading its statements under the
            // caller's space would find none and admit it unjudged.
            let binding = memory_binding(
                &rtxn,
                brain_metadata::RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
                memory_id,
            );
            if let Some(reason) = attribution_drop(attribution_anchors, &binding) {
                tracing::debug!(
                    target: "brain_ops::recall_trace",
                    memory_id = ?memory_id,
                    "a candidate's recorded roles name a different subject than the cue's \
                     declared one; removed from the membership set",
                );
                post_fusion_drops.push((RankedItemId::Memory(memory_id), reason));
                continue;
            }
        }

        // A memory with no text answers empty. A text that exists and does
        // not open refuses the recall: returning the row with a blank body
        // would report an erased subject's memory as present and contentless.
        let text = match texts.as_ref() {
            Some(texts) => texts
                .get_string_of_row(&row)
                .map_err(|e| {
                    OpError::Internal(format!(
                        "retrieval recall text unreadable for {memory_id:?}: {e}"
                    ))
                })?
                .unwrap_or_default(),
            None => String::new(),
        };

        // similarity_score on the retrieval path is the semantic
        // retriever's raw cosine — the same quantity the substrate
        // path returns in this field. This keeps the field's meaning
        // stable across paths so the client-side cluster-warning
        // heuristic and any user-facing threshold reasoning don't
        // need to know which path produced the row. If the semantic
        // retriever didn't contribute (lexical-only or graph-only
        // hit), report 0.0 — the contributing_retrievers list tells
        // the renderer which retrievers actually ran.
        let semantic_score = fused
            .contributing
            .iter()
            .find(|c| matches!(c.retriever, Retriever::Semantic))
            .map(|c| c.raw_score)
            .unwrap_or(0.0);
        // Per-hit outgoing-edge projection — only builtin substrate
        // edges. typed-graph edges (Mentions / Typed) belong to
        // entity/relation ops, not RECALL. The rtxn opened above
        // serves every hit; one prefix scan per memory.
        let edges = if req.include_edges {
            use brain_core::NodeRef;
            let rows = brain_metadata::tables::edge::walk_outgoing(
                &rtxn,
                NodeRef::Memory(memory_id),
                None,
            )
            .map_err(|e| OpError::Internal(format!("retrieval recall walk_outgoing: {e}")))?;
            Some(
                rows.into_iter()
                    .filter_map(|(kind, to, _disamb, data)| {
                        let builtin = match kind {
                            brain_core::EdgeKindRef::Builtin(k) => k,
                            _ => return None,
                        };
                        let target = match to {
                            NodeRef::Memory(mid) => mid,
                            _ => return None,
                        };
                        Some(brain_protocol::envelope::response::EdgeView {
                            target: target.into(),
                            kind: builtin.into(),
                            weight: data.weight,
                        })
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        out.push(MemoryResult {
            memory_id: memory_id.raw(),
            text,
            similarity_score: semantic_score,
            // `confidence` is the cosine similarity of the hit — a [0,1]
            // quantity, identical to `similarity_score`, consistent across
            // the retrieval and substrate paths. The raw RRF rank-fusion sum
            // is unbounded (it grows with the number of contributing
            // retrievers) and is exposed separately as `fused_score`; it is
            // a ranking diagnostic, not a confidence.
            confidence: semantic_score,
            salience: row.salience,
            kind: wire_kind,
            space_id: row.space_id_bytes,
            session_id: SessionId(row.session_id).into(),
            created_at_unix_nanos: row.created_at_unix_nanos,
            last_accessed_at_unix_nanos: row.last_accessed_at_unix_nanos,
            edges,
            graph: graph_per_memory
                .as_ref()
                .and_then(|m| m.get(&memory_id).cloned()),
            contributing_retrievers: fused
                .contributing
                .iter()
                .map(|c| retriever_to_wire_name(c.retriever))
                .collect(),
            fused_score: fused.fused_score as f32,
            // Present iff the always-on rerank stage scored this hit.
            // When set, the result list is ordered by this score, not
            // `fused_score`; the recall card surfaces it as `rr=`.
            rerank_score: fused.rerank_score,
            salience_initial: row.salience_initial,
            access_count: row.access_count,
            // WAL position the row was originally encoded at.
            lsn: row.encoded_at_lsn,
            flags: row.flags,
            consolidated_at_unix_nanos: row.consolidated_at_unix_nanos,
            occurred_at_unix_nanos: row.occurred_at_unix_nanos,
            edges_out_count: row.edges_out_count,
            edges_in_count: row.edges_in_count,
        });

        // Bound the projected pool by the candidate budget, NOT the answer cap:
        // membership shaping downstream needs the full filtered pool to run its
        // relevance band over; `max_results` is applied after the band.
        if out.len() == RECALL_CANDIDATE_POOL as usize {
            break;
        }
    }

    rank_own_space_first(
        &mut out,
        recall_scope_mode(req),
        ctx.executor.caller_space.into(),
    );
    Ok((out, post_fusion_drops))
}

/// Record a candidate the projector removed on a traced recall. These are the
/// removals the answer's gap ledger does not carry: none of them is evidence
/// the caller is missing.
fn record_projector_drop(
    assembly: Option<&mut RecallTraceAssembly>,
    item: RankedItemId,
    cause: RecallTraceProjectorDropCause,
) {
    if let Some(assembly) = assembly {
        assembly.projector_dropped.push(RecallTraceProjectorDrop {
            item: dropped_id_wire(item),
            cause,
        });
    }
}

/// PRECEDENCE: where the caller's own space and the namespace's knowledge
/// space both answer, the caller's own space wins.
///
/// A knowledge-space row states what is true for the whole tenant; a row in
/// the caller's own space states what is true for this app. The specific
/// beats the general, so every row the caller's own space contributed
/// outranks every knowledge-space row, whatever the fused or reranked score
/// said — the two spaces answer different questions and their scores are not
/// comparable as a single ranking.
///
/// Within each of the two groups the retrieval order is preserved, so this
/// decides precedence and nothing else. It is a no-op outside
/// [`brain_metadata::ScopeMode::SpaceAndKnowledge`]: a single-space read has
/// one space and a namespace-wide read has no precedence to express.
fn rank_own_space_first(
    out: &mut [MemoryResult],
    mode: brain_metadata::ScopeMode,
    caller_space: [u8; 16],
) {
    if mode != brain_metadata::ScopeMode::SpaceAndKnowledge {
        return;
    }
    // Stable, so the fused / reranked order inside each group is untouched.
    out.sort_by_key(|m| u8::from(m.space_id != caller_space));
}

/// Resolve a statement hit to the memory that is its answer: the first
/// inline evidence memory of a non-tombstoned statement, even if superseded.
/// Returns `None` when the statement is gone, tombstoned, or carries no
/// inline evidence — in which case the statement hit contributes no memory.
fn statement_evidence_memory(
    rtxn: &redb::ReadTransaction,
    sid: brain_core::StatementId,
) -> Result<Option<MemoryId>, OpError> {
    let Some(stmt) = brain_metadata::statement::statement_get(rtxn, sid)
        .map_err(|e| OpError::Internal(format!("recall statement_get: {e}")))?
    else {
        return Ok(None);
    };
    if stmt.tombstoned {
        return Ok(None);
    }
    Ok(match &stmt.evidence {
        brain_core::EvidenceRef::Inline(v) => v.first().map(|e| e.memory_id),
        brain_core::EvidenceRef::Overflow(_) => None,
    })
}

fn map_plan_error(e: PlanError) -> OpError {
    match e {
        PlanError::NoSignal => {
            // RECALL always provides cue_text, so this branch is
            // unreachable in practice. Still: surface a clear error
            // rather than panicking.
            OpError::InvalidRequest("recall: cue produced no retrievable signal".into())
        }
    }
}

fn map_execution_error(e: ExecutionError) -> OpError {
    match e {
        // A filter that refuses the request is the caller's to fix, not a
        // fault: it must not reach them as an internal error.
        ExecutionError::Filter(FilterError::InvalidRequest { field, message }) => {
            OpError::InvalidRequest(format!("{field}: {message}"))
        }
        ExecutionError::Filter(inner) => OpError::Internal(format!("retrieval filter: {inner}")),
        ExecutionError::Recency(inner) => OpError::Internal(format!("recency ranking: {inner}")),
    }
}

/// Translate the planner's `Retriever` directly to the substrate
/// `RetrieverNameWire`. Avoids round-tripping through the typed-graph
/// namespace's wire enum (which would require chained `From`s on
/// foreign types, an orphan-rule violation).
fn retriever_to_wire_name(r: brain_planner::retrieval::router::Retriever) -> RetrieverNameWire {
    use brain_planner::retrieval::router::Retriever as R;
    match r {
        R::Semantic => RetrieverNameWire::Semantic,
        R::Lexical => RetrieverNameWire::Lexical,
        R::Graph => RetrieverNameWire::Graph,
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
pub mod tests {
    use super::*;
    use brain_metadata::DeclScope;
    use brain_planner::query::{LexicalState, SpaceCounts, VectorResidency};
    use brain_planner::retrieval::router::Retriever;
    use brain_storage::wal::Lsn;

    struct StageTestDispatcher;
    impl brain_embed::Dispatcher for StageTestDispatcher {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0; brain_embed::VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                Ok(texts
                    .iter()
                    .map(|_| [0.0; brain_embed::VECTOR_DIM])
                    .collect())
            })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn occupies_calling_thread(&self) -> bool {
            false
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0xAB; 16]
        }
    }

    #[test]
    fn resident_recall_lowering_keeps_typed_cause() {
        use crate::error::ErrorCode;
        use brain_planner::query::{ExactRecallLoweringError, UnsupportedShape};
        use std::error::Error as _;

        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity");
        let mut req = req_with_max(0);
        refuse_unsupported_resident_recall(&mut req).expect("supported recall");
        let (bound, _) = bind_resident_recall(
            &req,
            None,
            identity,
            Instant::now() + Duration::from_secs(30),
        )
        .expect("valid recall plan");
        let bare_lane = LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 1).unwrap());

        let error = lower_resident_recall(&bound, &bare_lane, None, &unread_context())
            .expect_err("bare lane must refuse");
        let expected = ExactRecallLoweringError::InvalidShape {
            operator: "LexicalTopK",
            cause: UnsupportedShape::ExpectedHydrate,
        };
        assert!(matches!(
            &error,
            OpError::RecallLowering(cause) if *cause == expected
        ));
        assert_eq!(error.error_code(), ErrorCode::InternalError);
        assert_eq!(error.to_string(), format!("internal error: {expected}"));
        assert_eq!(error.source().unwrap().downcast_ref(), Some(&expected));
    }

    #[test]
    fn resident_recall_execution_errors_keep_their_codes() {
        use crate::error::ErrorCode;
        use brain_planner::executor::QueryInterrupted;
        use brain_planner::query::QueryBudgetError;
        use std::error::Error as _;

        let scope = recall_error_test_scope();
        let cases = [
            (
                QueryInterrupted::Deadline.into(),
                ErrorCode::QueryTimeout,
                "query deadline has elapsed",
            ),
            (
                QueryInterrupted::Cancelled.into(),
                ErrorCode::Cancelled,
                "query was cancelled",
            ),
            (
                QueryExecutionError::ScopeMismatch,
                ErrorCode::InternalError,
                "internal error: resident RECALL invariant failed: resident generation does not match the authorized query scope",
            ),
            (
                QueryExecutionError::InvalidRecallPlan,
                ErrorCode::InternalError,
                "internal error: physical plan does not match exact recall inputs",
            ),
            (
                QueryBudgetError::CeilingExceeded.into(),
                ErrorCode::InternalError,
                "internal error: operator resources exceed the budget ceiling",
            ),
            (
                QueryBudgetError::Overflow.into(),
                ErrorCode::InternalError,
                "internal error: query operator budget sum overflows",
            ),
            (
                ResidentSpaceRecordsError::SearchBudget {
                    resource: "candidates",
                    limit: 17,
                }
                .into(),
                ErrorCode::QuotaExceeded,
                "quota exceeded: space search exceeds its candidates budget of 17",
            ),
            (
                ResidentSpaceRecordsError::SearchBudget {
                    resource: "postings lookup step",
                    limit: 262_144,
                }
                .into(),
                ErrorCode::QuotaExceeded,
                "quota exceeded: space search exceeds its postings lookup step budget of 262144",
            ),
            (
                ResidentSpaceRecordsError::SearchBudget {
                    resource: "edge index entry",
                    limit: 16_384,
                }
                .into(),
                ErrorCode::QuotaExceeded,
                "quota exceeded: space search exceeds its edge index entry budget of 16384",
            ),
            (
                ResidentSpaceRecordsError::MemoryTable(redb::TableError::TableDoesNotExist(
                    "memories".into(),
                ))
                .into(),
                ErrorCode::InternalError,
                "storage for this namespace is temporarily unavailable; retry",
            ),
            (
                ResidentSpaceRecordsError::Access(
                    brain_planner::executor::SpaceAccessError::WriterHeld,
                )
                .into(),
                ErrorCode::Overloaded,
                "overloaded: space owner is busy",
            ),
        ];

        for (cause, code, message) in cases {
            let source_message = cause.to_string();
            let error = resident_recall_execution_error(scope, cause, None);
            assert_eq!(error.error_code(), code);
            assert_eq!(error.to_string(), message);
            if let OpError::SpaceWriteBackpressure {
                cause,
                retry_after_ms,
            } = &error
            {
                assert_eq!(*cause, crate::error::BackpressureCause::Busy);
                assert_eq!(retry_after_ms.get(), 1000);
                assert!(error.source().is_none());
                continue;
            }
            assert_eq!(error.source().unwrap().to_string(), source_message);
            match &error {
                OpError::RecallInterrupted(cause) => {
                    assert_eq!(error.source().unwrap().downcast_ref(), Some(cause));
                }
                OpError::RecallInvariant {
                    scope: actual,
                    source,
                } => {
                    assert_eq!(**actual, scope);
                    assert!(std::ptr::eq(
                        error
                            .source()
                            .unwrap()
                            .downcast_ref::<QueryExecutionError>()
                            .unwrap(),
                        source
                    ));
                }
                OpError::RecallPlan(cause) => {
                    assert!(std::ptr::eq(
                        error.source().unwrap().downcast_ref().unwrap(),
                        cause
                    ));
                }
                OpError::RecallQuota(cause) | OpError::RecallRecords(cause) => {
                    assert_eq!(
                        matches!(&error, OpError::RecallQuota(_)),
                        code == ErrorCode::QuotaExceeded
                    );
                    assert!(std::ptr::eq(
                        error.source().unwrap().downcast_ref().unwrap(),
                        cause
                    ));
                }
                other => panic!("expected a typed resident RECALL error, got {other:?}"),
            }
        }
    }

    fn recall_error_test_scope() -> brain_storage::SpaceIdentity {
        let (_root, _resident, permit) = recall_test_resident();
        permit.identity()
    }

    /// One published, empty generation held open, with one reader admitted on it.
    pub fn recall_test_resident() -> (
        tempfile::TempDir,
        brain_planner::executor::ResidentSpaceRecords,
        ResidentSpaceRead,
    ) {
        recall_test_resident_holding(0)
    }

    /// One published generation holding `rows` active memory rows, held open, with
    /// one reader admitted on it. The rows carry no text or vectors.
    pub fn recall_test_resident_holding(
        rows: u32,
    ) -> (
        tempfile::TempDir,
        brain_planner::executor::ResidentSpaceRecords,
        ResidentSpaceRead,
    ) {
        recall_test_resident_filed(rows, None)
    }

    /// The space key [`recall_test_resident_filed`] seals its term key under.
    fn recall_test_space_key(
        subject: Option<brain_core::SubjectId>,
    ) -> Result<brain_metadata::InMemoryEntityKeys, brain_metadata::GenerationKeyError> {
        assert!(subject.is_none(), "planning reads no subject key");
        Ok(brain_metadata::InMemoryEntityKeys::new([8; 32]))
    }

    /// [`recall_test_resident_holding`] with, when `text` is given, the lexical
    /// postings of `text(slot)` filed for each row under a term key sealed by
    /// [`recall_test_space_key`]. The rows still carry no text or vectors.
    fn recall_test_resident_filed(
        rows: u32,
        text: Option<fn(u64) -> &'static str>,
    ) -> (
        tempfile::TempDir,
        brain_planner::executor::ResidentSpaceRecords,
        ResidentSpaceRead,
    ) {
        use brain_core::{NamespaceId, SpaceId};
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_metadata::{
            GenerationKeyState, GenerationRootKeys, MetadataDb, PublishedSpaceRecords,
            SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
            StagedSpaceRegistration,
        };
        use brain_planner::executor::ResidentSpaceRecords;
        use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
        use std::num::{NonZeroU64, NonZeroUsize};

        let root = tempfile::tempdir().unwrap();
        let namespace = NamespaceId(7);
        let catalog =
            NamespaceCatalog::reconcile(root.path(), &[(namespace.raw(), "fixture".into())])
                .unwrap();
        let locator = catalog.lookup(namespace).unwrap();
        std::fs::create_dir_all(locator.root()).unwrap();
        let control = MetadataDb::open(locator.metadata_db()).unwrap();
        let limit = NonZeroU64::MIN;
        let cache = NonZeroUsize::new(1024 * 1024).unwrap();
        SpacePlacements::new(control.db(), locator.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let mut continuation = SpacePublicationContinuation::new(
            &control,
            &catalog,
            namespace,
            &mut custody,
            &ring,
            cache,
            limit,
        )
        .unwrap();
        let registration = StagedSpaceRegistration::new(
            locator.uuid(),
            SpaceId::from([7; 16]),
            [4; 16],
            19,
            "fixture".into(),
            None,
        )
        .unwrap();
        let SpaceProvisionOutcome::Published(receipt) =
            continuation.provision_first(registration).unwrap()
        else {
            panic!("fixture must publish its generation");
        };
        let active = continuation
            .active_after_publication(receipt)
            .unwrap()
            .placement();
        let scope = active.intent().identity();
        let paths = SpaceGenerationPaths::new(root.path(), &locator, scope).unwrap();
        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(scope, &mut custody, &ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("fixture generation must have a live key");
        };
        if rows > 0 {
            use brain_metadata::tables::memory::MemoryMetadata;
            let records = redb::Database::open(paths.records()).unwrap();
            let txn = records.begin_write().unwrap();
            {
                let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
                for slot in 1..=u64::from(rows) {
                    let id = MemoryId::pack(namespace.raw(), slot, 1);
                    let row = MemoryMetadata::new_active(
                        id,
                        namespace,
                        scope.space(),
                        SessionId(1),
                        slot,
                        1,
                        None,
                        brain_core::TrustTier::Observed,
                        brain_core::MemoryKind::Episodic,
                        [0; 16],
                        0.5,
                        0,
                        1,
                    );
                    memories.insert(id.to_be_bytes(), &row).unwrap();
                }
            }
            if let Some(text) = text {
                use brain_metadata::LexicalAnalyzer;
                use brain_planner::executor::ProcessLexicalAnalyzer;
                let keys = recall_test_space_key(None).unwrap();
                let key = brain_metadata::ensure_lexical_key(
                    &txn,
                    Some(&keys),
                    namespace.raw(),
                    scope.space(),
                    &ProcessLexicalAnalyzer.stamp(),
                )
                .unwrap();
                for slot in 1..=u64::from(rows) {
                    let mut terms = Vec::new();
                    ProcessLexicalAnalyzer.terms(text(slot), &mut terms);
                    let digests: Vec<_> = terms.iter().map(|term| key.digest(term)).collect();
                    brain_metadata::insert_terms(
                        &txn,
                        MemoryId::pack(namespace.raw(), slot, 1),
                        &digests,
                    )
                    .unwrap();
                }
            }
            txn.commit().unwrap();
        }
        let pin = PublishedSpaceRecords::pin(&paths, active, snapshot).unwrap();
        let resident = ResidentSpaceRecords::open(pin, namespace, &catalog, cache).unwrap();
        let permit = resident.try_read(scope).unwrap();
        (root, resident, permit)
    }

    /// Minimal `MemoryResult` for merge tests — only `memory_id` matters to the
    /// cross-shard merge (it ranks by within-shard position, dedups by id).
    fn mr_min(id: u128) -> MemoryResult {
        MemoryResult {
            memory_id: id,
            text: String::new(),
            similarity_score: 0.0,
            confidence: 0.0,
            salience: 0.0,
            kind: MemoryKindWire::Semantic,
            space_id: [0u8; 16],
            session_id: 0,
            created_at_unix_nanos: 0,
            last_accessed_at_unix_nanos: 0,
            edges: None,
            graph: None,
            contributing_retrievers: Vec::new(),
            fused_score: 0.0,
            rerank_score: None,
            salience_initial: 0.0,
            access_count: 0,
            lsn: 0,
            flags: 0,
            consolidated_at_unix_nanos: None,
            occurred_at_unix_nanos: None,
            edges_out_count: 0,
            edges_in_count: 0,
        }
    }

    fn ids(pool: &[MemoryResult]) -> Vec<u128> {
        pool.iter().map(|m| m.memory_id).collect()
    }

    /// A committed hit the semantic lane did not contribute to keeps its fused
    /// rank through the overlay.
    ///
    /// `similarity_score` carries the semantic lane's own score and is 0.0 for
    /// a lexical-only or graph-only hit, so ordering the pool by that field put
    /// such a hit behind every semantic one whatever its fused rank. The
    /// overlay inserts buffered writes; the committed pool arrived ranked and
    /// leaves in the same order.
    #[test]
    fn a_lexical_only_committed_hit_keeps_its_fused_rank_through_the_overlay() {
        let mut merged = vec![
            MemoryResult {
                similarity_score: 0.0,
                fused_score: 0.9,
                ..mr_min(1)
            },
            MemoryResult {
                similarity_score: 0.8,
                fused_score: 0.5,
                ..mr_min(2)
            },
        ];
        order_overlay(&mut merged, 2);
        assert_eq!(
            ids(&merged),
            vec![1, 2],
            "the committed pool arrived in fused order and must leave in it",
        );
    }

    /// A buffered write takes the place its cosine earns, and takes it WITHOUT
    /// reordering the committed rows around it.
    ///
    /// The write beats the semantic row's cosine so it goes ahead of that row.
    /// It carries no comparison against the lexical-only row at all, so that
    /// row keeps its fused lead rather than being overtaken by a score it was
    /// never measured against.
    #[test]
    fn a_buffered_write_is_inserted_without_re_ranking_the_committed_pool() {
        let mut merged = vec![
            MemoryResult {
                similarity_score: 0.0,
                fused_score: 0.9,
                ..mr_min(1)
            },
            MemoryResult {
                similarity_score: 0.8,
                fused_score: 0.5,
                ..mr_min(2)
            },
            MemoryResult {
                similarity_score: 0.95,
                fused_score: 0.0,
                ..mr_min(3)
            },
        ];
        order_overlay(&mut merged, 2);
        assert_eq!(ids(&merged), vec![1, 3, 2]);
    }

    // ── Precedence: the caller's own space beats the knowledge space ───────

    fn mr_in_space(id: u128, space: [u8; 16]) -> MemoryResult {
        MemoryResult {
            space_id: space,
            ..mr_min(id)
        }
    }

    const OWN_SPACE: [u8; 16] = [0x11; 16];

    #[test]
    fn the_callers_own_space_ranks_ahead_of_the_knowledge_space() {
        let kb = brain_metadata::knowledge_space(7);
        let mut pool = vec![
            mr_in_space(1, kb),
            mr_in_space(2, OWN_SPACE),
            mr_in_space(3, kb),
            mr_in_space(4, OWN_SPACE),
        ];
        rank_own_space_first(
            &mut pool,
            brain_metadata::ScopeMode::SpaceAndKnowledge,
            OWN_SPACE,
        );
        assert_eq!(
            ids(&pool),
            vec![2, 4, 1, 3],
            "own-space rows must lead, and each group must keep its retrieval order"
        );
    }

    #[test]
    fn precedence_is_a_no_op_outside_the_fused_mode() {
        let kb = brain_metadata::knowledge_space(7);
        for mode in [
            brain_metadata::ScopeMode::Space,
            brain_metadata::ScopeMode::Namespace,
        ] {
            let mut pool = vec![mr_in_space(1, kb), mr_in_space(2, OWN_SPACE)];
            rank_own_space_first(&mut pool, mode, OWN_SPACE);
            assert_eq!(ids(&pool), vec![1, 2], "mode {mode:?} reordered the pool");
        }
    }

    /// The wire's space scope is the FUSED read: a caller that asks for its
    /// own space is answered from its own space and the namespace's knowledge
    /// space, and from no other.
    #[test]
    fn the_space_wire_scope_maps_to_the_fused_mode() {
        let mut req = req_with_max(10);
        req.scope = RecallScopeWire::Space;
        assert_eq!(
            recall_scope_mode(&req),
            brain_metadata::ScopeMode::SpaceAndKnowledge
        );
        req.scope = RecallScopeWire::Namespace;
        assert_eq!(
            recall_scope_mode(&req),
            brain_metadata::ScopeMode::Namespace
        );
    }

    #[test]
    fn merge_pools_empty_is_empty() {
        assert!(merge_recall_pools(Vec::new()).is_empty());
        assert!(merge_recall_pools(vec![Vec::new(), Vec::new()]).is_empty());
    }

    #[test]
    fn merge_pools_single_pool_preserves_order() {
        let pool = vec![mr_min(10), mr_min(20), mr_min(30)];
        assert_eq!(ids(&merge_recall_pools(vec![pool])), vec![10, 20, 30]);
    }

    #[test]
    fn merge_pools_interleaves_by_within_shard_rank() {
        // Two shards. RRF by rank: both rank-1 hits outrank both rank-2 hits,
        // etc. Within an equal rank, ties break on ascending memory_id.
        let shard_a = vec![mr_min(1), mr_min(3), mr_min(5)];
        let shard_b = vec![mr_min(2), mr_min(4)];
        // rank1: {1,2} → 1,2 ; rank2: {3,4} → 3,4 ; rank3: {5} → 5
        assert_eq!(
            ids(&merge_recall_pools(vec![shard_a, shard_b])),
            vec![1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn merge_pools_dedups_by_id_keeping_best_rank() {
        // A defensive case: the same memory appears in two pools at different
        // ranks. It must appear ONCE, at its best (highest-RRF = lowest) rank.
        let shard_a = vec![mr_min(1), mr_min(9)]; // 9 at rank 2
        let shard_b = vec![mr_min(9), mr_min(2)]; // 9 at rank 1 (better)
        let out = ids(&merge_recall_pools(vec![shard_a, shard_b]));
        assert_eq!(out.iter().filter(|&&x| x == 9).count(), 1, "9 deduped");
        // 9's best rank is 1 (from shard_b), tying with 1 (rank 1 shard_a) →
        // ordered by id: 1, 9, then 2 (rank 2).
        assert_eq!(out, vec![1, 9, 2]);
    }

    /// Two shards' rank-1 hits tie on cross-shard RRF: the higher semantic
    /// cosine goes first whatever the ids, and a hit the semantic lane did
    /// not score goes after both.
    #[test]
    fn merge_pools_break_a_score_tie_by_semantic_cosine() {
        let hit = |id: u128, cosine: f32, lanes: Vec<RetrieverNameWire>| MemoryResult {
            similarity_score: cosine,
            contributing_retrievers: lanes,
            ..mr_min(id)
        };
        let shard_a = vec![hit(1, 0.841, vec![RetrieverNameWire::Semantic])];
        let shard_b = vec![hit(
            2,
            0.977,
            vec![RetrieverNameWire::Semantic, RetrieverNameWire::Lexical],
        )];
        let shard_c = vec![hit(0, 0.0, vec![RetrieverNameWire::Lexical])];
        assert_eq!(
            ids(&merge_recall_pools(vec![shard_a, shard_b, shard_c])),
            vec![2, 1, 0]
        );
    }

    /// A shard pool arrives in its reranked or diversity-adjusted order; the
    /// merge keeps that order even where the cosines run the other way.
    #[test]
    fn merge_pools_keep_a_reranked_order_against_the_cosines() {
        let hit = |id: u128, cosine: f32| MemoryResult {
            similarity_score: cosine,
            contributing_retrievers: vec![RetrieverNameWire::Semantic],
            ..mr_min(id)
        };
        let pool = vec![hit(3, 0.2), hit(1, 0.9), hit(2, 0.5)];
        assert_eq!(ids(&merge_recall_pools(vec![pool])), vec![3, 1, 2]);
    }

    /// Buffered writes that earn the same slot follow their cosines, not
    /// their ids.
    #[test]
    fn overlay_writes_sharing_a_slot_follow_their_cosines() {
        let mut merged = vec![
            MemoryResult {
                similarity_score: 0.5,
                ..mr_min(1)
            },
            MemoryResult {
                similarity_score: 0.841,
                ..mr_min(2)
            },
            MemoryResult {
                similarity_score: 0.977,
                ..mr_min(3)
            },
        ];
        order_overlay(&mut merged, 1);
        assert_eq!(ids(&merged), vec![3, 2, 1]);
    }

    #[test]
    fn merge_pools_truncates_to_candidate_budget() {
        let big: Vec<MemoryResult> = (0..(RECALL_CANDIDATE_POOL as u128 + 50))
            .map(mr_min)
            .collect();
        let out = merge_recall_pools(vec![big]);
        assert_eq!(out.len(), RECALL_CANDIDATE_POOL as usize);
    }

    // ---- merge_namespace_partials (Phase D: cross-shard grounded + HyPE) ----

    // ---- the attribution gate ----
    //
    // The gate decides WHOSE FACT a candidate carries. These tests assert the
    // mechanism and not the outcome: that a role disagreement is what drops a
    // candidate, that an absent binding admits one, and that a drop reaches
    // `evidence_complete`. The store-backed halves — `person_anchors` and
    // `memory_binding`, both of which need a redb transaction — are exercised
    // from the integration suite, not here.

    fn anchor_set(ids: &[EntityId]) -> HashSet<EntityId> {
        ids.iter().copied().collect()
    }

    /// A binding as the store would have recorded it. `had_statements` and
    /// `had_mentions` follow from the sets, because "nothing written yet" and
    /// "written and naming nobody relevant" are the two cases the gate treats
    /// differently.
    fn binding_of(
        subject: &[EntityId],
        object: &[EntityId],
        mentions: &[EntityId],
    ) -> MemoryBinding {
        MemoryBinding {
            subject_roles: subject.iter().copied().collect(),
            object_roles: object.iter().copied().collect(),
            mentions: mentions.iter().copied().collect(),
            had_statements: !subject.is_empty() || !object.is_empty(),
            had_mentions: !mentions.is_empty(),
        }
    }

    fn melanie() -> EntityId {
        EntityId::from_bytes([0xA1; 16])
    }

    fn caroline() -> EntityId {
        EntityId::from_bytes([0xC2; 16])
    }

    /// The property the gate exists for. One memory, two cues, opposite
    /// verdicts: the asymmetry IS the assertion, so both halves live in one
    /// test.
    ///
    /// The shape is the measured one — Caroline's bowl, in a turn that names
    /// Melanie as a vocative. 30.2% of the twin-pair evidence turns look like
    /// this, so a gate that let a mention overrule a role would admit the
    /// common case rather than the edge.
    #[test]
    fn a_cue_naming_one_person_does_not_return_the_others_fact() {
        let bowl = binding_of(&[caroline()], &[], &[caroline(), melanie()]);

        assert_eq!(
            attribution_drop(&anchor_set(&[caroline()]), &bowl),
            None,
            "the subject's own cue must keep her own fact"
        );
        assert_eq!(
            attribution_drop(&anchor_set(&[melanie()]), &bowl),
            Some(DropReason::Filter),
            "a cue naming the other party must not return this fact"
        );
    }

    /// An OBJECT role is involvement, not misattribution: "what did Caroline
    /// tell Melanie" must not lose its own evidence.
    #[test]
    fn an_object_role_is_not_a_misattribution() {
        let told = binding_of(&[caroline()], &[melanie()], &[]);
        assert_eq!(attribution_drop(&anchor_set(&[melanie()]), &told), None);
    }

    /// The fail-open direction, asserted explicitly rather than inferred from
    /// the absence of a drop elsewhere. Extraction is asynchronous, so a
    /// memory with no roles and no mentions is routine — and a store whose
    /// extractor has never run is every row. Refusing here would make an
    /// un-extracted store answer nothing.
    #[test]
    fn an_unknown_binding_is_admitted_not_refused() {
        let unknown = MemoryBinding::default();
        assert_eq!(
            attribution_admits(&unknown, &anchor_set(&[melanie()])),
            AttributionVerdict::UnknownBinding,
            "silence is not denial"
        );
        assert_eq!(attribution_drop(&anchor_set(&[melanie()]), &unknown), None);
    }

    /// The other fail-open direction: an empty anchor set. A cue that declared
    /// no subject, a name that resolved to nothing, a name that resolved only
    /// to things rather than to people, and a store that would not open all
    /// arrive here — and every one of them leaves the gate inactive.
    #[test]
    fn an_empty_anchor_set_leaves_the_gate_inactive() {
        let known = binding_of(&[melanie()], &[], &[melanie()]);
        assert_eq!(
            attribution_admits(&known, &HashSet::new()),
            AttributionVerdict::NoAnchor
        );
        assert_eq!(attribution_drop(&HashSet::new(), &known), None);
    }

    /// A name that resolves to two people anchors on BOTH. Resolution that
    /// cannot decide is a conflict and not a choice, so the gate admits a
    /// candidate bound to either rather than picking one and refusing the rest.
    #[test]
    fn an_ambiguous_name_anchors_on_every_candidate() {
        let hers = binding_of(&[caroline()], &[], &[caroline()]);
        assert_eq!(
            attribution_drop(&anchor_set(&[melanie(), caroline()]), &hers),
            None
        );
    }

    /// The gate drops exactly what the verdict refuses and nothing else. This
    /// pins the mapping itself, so a new verdict cannot quietly default to
    /// dropping.
    #[test]
    fn the_gate_drops_exactly_what_the_verdict_refuses() {
        let cases = [
            (HashSet::new(), binding_of(&[melanie()], &[], &[melanie()])),
            (
                anchor_set(&[melanie()]),
                binding_of(&[melanie()], &[], &[melanie()]),
            ),
            (anchor_set(&[melanie()]), MemoryBinding::default()),
            (
                anchor_set(&[melanie()]),
                binding_of(&[caroline()], &[], &[caroline()]),
            ),
            (
                anchor_set(&[melanie()]),
                binding_of(&[], &[], &[caroline()]),
            ),
        ];
        for (anchors, binding) in &cases {
            let verdict = attribution_admits(binding, anchors);
            assert_eq!(
                attribution_drop(anchors, binding).is_none(),
                verdict.admits(),
                "the gate disagreed with {verdict:?}"
            );
        }
    }

    /// A drop changes the answer, so the answer says so. `evidence_complete`
    /// goes false and the gap NAMES the stage, which is what makes a short
    /// answer diagnosable rather than merely short.
    ///
    /// The shape does not move: a thinned candidate set changes what is CITED
    /// and never what is TRUE (I10).
    #[test]
    fn an_attribution_drop_flips_evidence_complete() {
        let kept = RankedItemId::Memory(MemoryId::from_raw(11));
        let dropped = RankedItemId::Memory(MemoryId::from_raw(22));

        let whole = crate::resolution::resolve_passages(&[kept], Some(10), 0, &[])
            .expect("resolve with no drops");
        assert!(
            whole.evidence_complete,
            "nothing was dropped, so nothing is missing"
        );
        assert!(whole.gaps.is_empty());

        let short = crate::resolution::resolve_passages(
            &[kept],
            Some(10),
            0,
            &[(dropped, DropReason::Filter)],
        )
        .expect("resolve with one attribution drop");
        assert!(
            !short.evidence_complete,
            "a dropped candidate must make the evidence incomplete"
        );
        assert_eq!(short.gaps.len(), 1);
        assert_eq!(short.gaps[0].item, dropped);
        assert_eq!(
            short.gaps[0].reason,
            Some(DropReason::Filter),
            "the gap must attribute the drop, not merely count it"
        );
        match &short.shape {
            Shape::Passages(items) => {
                assert_eq!(items, &[kept], "the dropped candidate must not come back");
            }
            other => panic!("RECALL declares no cell, so the shape is PASSAGES: {other:?}"),
        }
    }

    // ---- the attribution functions that had no caller anywhere ----

    /// `statement_admits` reads a CLAIM's own roles, where the memory gate
    /// reads a memory's. Subject and object both bind; an unanchored cue
    /// admits everything, which is the same no-op direction the memory gate
    /// takes.
    ///
    /// Until this test it had no caller and no test in the tree, so nothing
    /// had ever exercised it from outside its own module.
    #[test]
    fn statement_admits_reads_the_claims_own_roles() {
        use brain_core::{
            EvidenceRef, ExtractorId, Polarity, PredicateId, Statement, StatementId, StatementKind,
            StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
        };
        use brain_metadata::attribution::statement_admits;

        let about_caroline = Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(caroline()),
            PredicateId::from(42),
            StatementObject::Value(StatementValue::Text("hand-painted bowl".into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::default(),
            ExtractorId::from(0),
            0,
            1,
        );
        assert!(statement_admits(
            &about_caroline,
            &anchor_set(&[caroline()])
        ));
        assert!(!statement_admits(
            &about_caroline,
            &anchor_set(&[melanie()])
        ));
        assert!(
            statement_admits(&about_caroline, &HashSet::new()),
            "an unanchored cue admits every claim"
        );

        let told_melanie = Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(caroline()),
            PredicateId::from(43),
            StatementObject::Entity(melanie()),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::default(),
            ExtractorId::from(0),
            0,
            1,
        );
        assert!(
            statement_admits(&told_melanie, &anchor_set(&[melanie()])),
            "an entity OBJECT is a role, so it binds"
        );
    }

    /// `subject_is_entity` separates a RESOLVED subject from one that is not an
    /// entity at all. Only a resolved subject can carry the aboutness
    /// comparison: a memory-subject claim is about its source memory, and a
    /// pending one is a resolution that could not decide.
    ///
    /// Until this test it had no caller and no test in the tree.
    #[test]
    fn subject_is_entity_separates_a_resolved_subject_from_one_that_is_not() {
        use brain_core::SubjectRef;
        use brain_metadata::attribution::subject_is_entity;

        assert!(subject_is_entity(SubjectRef::Entity(melanie())));
        assert!(!subject_is_entity(SubjectRef::Memory(MemoryId::from_raw(
            7
        ))));
    }

    /// Only a PERSON anchor can carry the comparison the gate makes. A place,
    /// an event or a concept offers no second person to be confused with, so
    /// `person_anchors` keeps person-typed anchors and nothing else — and an
    /// anchor set emptied that way leaves the gate inactive.
    #[test]
    fn only_a_person_anchor_can_carry_the_comparison() {
        use brain_core::nodes::entity::EntityType;
        use brain_core::EntityTypeId;
        use brain_metadata::attribution::type_is_person;

        assert!(type_is_person(EntityType::PERSON_ID));
        for not_a_person in [EntityTypeId(2), EntityTypeId(3), EntityTypeId(4)] {
            assert!(!type_is_person(not_a_person));
        }
    }

    // ---- merge_recall_pools property invariants (Phase E hardening) ----

    mod merge_property {
        use super::{mr_min, RECALL_CANDIDATE_POOL};
        use crate::handlers::recall::merge_recall_pools;
        use proptest::collection::vec as pvec;
        use proptest::prelude::*;
        use std::collections::HashSet;

        proptest! {
            #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

            /// The cross-shard merge is a pure set-and-order operation. Whatever
            /// the per-shard pools (any shard count, any sizes, overlapping ids
            /// included), the merge must never fabricate an id, never duplicate
            /// one, stay within the candidate budget, keep every id when the
            /// union fits the budget, and be deterministic.
            #[test]
            fn merge_pools_invariants(
                // Up to 8 shards, each up to 40 ids drawn from a small space so
                // cross-pool id collisions actually occur and exercise dedup.
                pools_ids in pvec(pvec(0u128..60, 0..40), 0..8),
            ) {
                let union: HashSet<u128> = pools_ids.iter().flatten().copied().collect();
                let pools: Vec<Vec<_>> = pools_ids
                    .iter()
                    .map(|ids| ids.iter().map(|&id| mr_min(id)).collect())
                    .collect();

                let out = merge_recall_pools(pools.clone());
                let out_ids: Vec<u128> = out.iter().map(|m| m.memory_id).collect();
                let out_set: HashSet<u128> = out_ids.iter().copied().collect();

                // No fabrication: every emitted id came from some input pool.
                prop_assert!(out_set.is_subset(&union));
                // No duplicates.
                prop_assert_eq!(out_ids.len(), out_set.len(), "merge must dedup by id");
                // Bounded by the candidate budget.
                prop_assert!(out_ids.len() <= RECALL_CANDIDATE_POOL as usize);
                // Completeness: when the whole union fits the budget, keep it all.
                if union.len() <= RECALL_CANDIDATE_POOL as usize {
                    prop_assert_eq!(out_set, union.clone());
                }
                // Deterministic across runs (same input → identical order).
                let out2: Vec<u128> = merge_recall_pools(pools).iter().map(|m| m.memory_id).collect();
                prop_assert_eq!(out_ids, out2);
            }
        }
    }

    #[test]
    fn age_bound_none_admits_everything() {
        assert!(passes_age_bound(None, Some(1), 2));
        assert!(passes_age_bound(None, None, 0));
    }

    #[test]
    fn age_bound_filters_on_event_time_not_ingest_time() {
        let bound = Some(2025);
        // Ingested in 2026 but the event occurred in 2020: excluded, because
        // its event time (2020) is before the bound.
        assert!(!passes_age_bound(bound, Some(2020), 2026));
        // Back-filled 2026 event with an old created_at: included, because
        // its event time (2026) is at/after the bound.
        assert!(passes_age_bound(bound, Some(2026), 1990));
        // No occurred_at: falls back to created_at.
        assert!(!passes_age_bound(bound, None, 2020));
        assert!(passes_age_bound(bound, None, 2025));
    }

    #[test]
    fn memory_ids_wire_keeps_only_memory_variants() {
        let mem = MemoryId::from_raw(0x42);
        let ids = vec![
            RankedItemId::Memory(mem),
            RankedItemId::Statement(brain_core::StatementId::new()),
            RankedItemId::Entity(EntityId::new()),
            RankedItemId::Relation(brain_core::RelationId::new()),
        ];
        assert_eq!(memory_ids_wire(&ids), vec![mem.raw()]);
    }

    #[test]
    fn memory_ids_wire_empty_input_is_empty_output() {
        assert!(memory_ids_wire(&[]).is_empty());
    }

    #[test]
    fn dropped_ids_wire_kind_tags_every_variant() {
        let mem = MemoryId::from_raw(0x42);
        let sid = brain_core::StatementId::new();
        let eid = EntityId::new();
        let rid = brain_core::RelationId::new();
        let ids = vec![
            RankedItemId::Memory(mem),
            RankedItemId::Statement(sid),
            RankedItemId::Entity(eid),
            RankedItemId::Relation(rid),
        ];
        let wire = dropped_ids_wire(&ids);
        assert_eq!(
            wire,
            vec![
                RecallTraceDroppedId {
                    kind: RankedItemKindWire::Memory,
                    id: mem.raw(),
                },
                RecallTraceDroppedId {
                    kind: RankedItemKindWire::Statement,
                    id: sid.0.as_u128(),
                },
                RecallTraceDroppedId {
                    kind: RankedItemKindWire::Entity,
                    id: eid.0.as_u128(),
                },
                RecallTraceDroppedId {
                    kind: RankedItemKindWire::Relation,
                    id: rid.0.as_u128(),
                },
            ]
        );
    }

    #[test]
    fn dropped_ids_wire_empty_input_is_empty_output() {
        assert!(dropped_ids_wire(&[]).is_empty());
    }

    /// Valid baseline for normalization tests.
    fn req_with_max(max_results: u32) -> RecallRequest {
        RecallRequest {
            scope: Default::default(),
            cue_text: "cue".into(),
            subject_name: String::new(),
            max_results,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kind_filter: None,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            request_id: None,
            txn_id: None,
            trace: false,
            act_as: None,
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
        }
    }

    #[test]
    fn recall_records_each_stage_once() {
        use brain_metadata::InMemoryEntityKeys;

        let (_root, _resident, reader) = recall_test_resident();
        let scope = reader.identity();
        let ops_root = tempfile::tempdir().unwrap();
        let metrics = Arc::new(RecallStageMetrics::new());
        let ctx = crate::test_support::keyed_ops_context_for_tests(
            Arc::new(StageTestDispatcher),
            ops_root.path(),
        )
        .ctx
        .with_recall_stage_metrics(Arc::clone(&metrics));
        let caller =
            crate::RequestCaller::from_scope(scope.space(), [0; 16], [0; 16], "fixture".into(), 0);
        let recall =
            futures_lite::future::block_on(ResidentRecall::prepare(req_with_max(5), &caller, &ctx))
                .unwrap();
        let deadline = QueryDeadline::new(
            Instant::now() + std::time::Duration::from_secs(30),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let response = recall
            .execute(&reader, deadline, None, |_| {
                Ok(InMemoryEntityKeys::new([0; 32]))
            })
            .unwrap();

        assert!(response.trace.is_none());
        let snapshot = metrics.snapshot();
        let recorded = u64::from(brain_telemetry::ENABLED);
        for stage in [
            RecallStage::Embed,
            RecallStage::Bind,
            RecallStage::Postings,
            RecallStage::Lexical,
            RecallStage::Semantic,
            RecallStage::Fuse,
            RecallStage::Hydrate,
            RecallStage::Answer,
        ] {
            assert_eq!(snapshot.count(stage), recorded, "{stage:?}");
        }
        assert_eq!(snapshot.count(RecallStage::OwnerWait), 0);
    }

    #[test]
    fn recall_budget_refusal_counts_scan_budget() {
        let metrics = RefusalMetrics::new();
        let cause = ResidentSpaceRecordsError::SearchBudget {
            resource: "row",
            limit: 17,
        };
        let error = resident_recall_execution_error(
            recall_error_test_scope(),
            cause.into(),
            Some(&metrics),
        );

        assert!(matches!(
            error,
            OpError::RecallQuota(ResidentSpaceRecordsError::SearchBudget {
                resource: "row",
                limit: 17,
            })
        ));
        let snapshot = metrics.snapshot();
        let recorded = u64::from(brain_telemetry::ENABLED);
        assert_eq!(
            snapshot.count(RefusalReason::ScanBudget, RefusalOp::Recall),
            recorded
        );
        assert_eq!(snapshot.totals.iter().flatten().sum::<u64>(), recorded);
    }

    #[test]
    fn resident_recall_trace_lists_graph_lane() {
        use brain_planner::query::OperatorBudget;

        let space = brain_core::SpaceId(uuid::Uuid::from_u128(7));
        let direct = RankedItemId::Memory(MemoryId::pack(1, 1, 1));
        let reached = RankedItemId::Memory(MemoryId::pack(1, 2, 1));
        let ids = [direct, reached];
        let answer = crate::resolution::resolve_passages(&ids, Some(2), 0, &[]).unwrap();
        let counts = OperatorBudget::new(5, 1, 0, 0);
        let operator = OperatorMetrics::new(counts, counts, Duration::from_millis(3)).unwrap();
        let candidates = [brain_index::RankedItem {
            id: reached,
            rank: 1,
            score: 0.5,
            snippet: None,
        }];
        let stages = ResidentTraceStages {
            lexical: None,
            semantic: None,
            graph: Some(ResidentTraceLane {
                operator,
                candidate_limit: 4096,
                candidates: &candidates,
                predicate_evaluations: 0,
                predicate_rejections: 0,
                confidence_rejections: 0,
                frame_opens: 0,
                rows_scored: 0,
                dead_rows: 0,
                source_rows: 5,
                posting_entries: 0,
            }),
            graph_only: &[reached],
            fusion: None,
            limit: None,
            fusion_details: &[],
            dropped_by_limit: &[],
            operators: String::new(),
            elapsed: Duration::from_millis(4),
        };
        let trace = resident_recall_trace(Some(stages), space, 0.0, &ids, &answer).unwrap();
        let [_, _, graph] = trace.retrievers.as_slice() else {
            panic!("expected lexical, semantic and graph retrievers");
        };
        assert_eq!(graph.name, RetrieverNameWire::Graph);
        assert_eq!(graph.status, RecallTraceRetrieverStatus::Success);
        assert_eq!(graph.status_detail, "limit=4096 edge_entries_read=5");
        assert_eq!(graph.candidate_count, 1);
        assert_eq!(graph.candidates[0].item_id, MemoryId::pack(1, 2, 1).raw());
        assert_eq!(
            trace.assembly.graph_only_demoted,
            vec![MemoryId::pack(1, 2, 1).raw()]
        );

        let untraced_graph = ResidentTraceStages {
            lexical: None,
            semantic: None,
            graph: None,
            graph_only: &[],
            fusion: None,
            limit: None,
            fusion_details: &[],
            dropped_by_limit: &[],
            operators: String::new(),
            elapsed: Duration::ZERO,
        };
        let trace = resident_recall_trace(Some(untraced_graph), space, 0.0, &ids, &answer).unwrap();
        assert_eq!(trace.retrievers.len(), 2);
        assert!(trace.assembly.graph_only_demoted.is_empty());
    }

    #[test]
    fn resident_recall_trace_projects_measured_stages() {
        use brain_planner::query::OperatorBudget;
        use brain_planner::retrieval::fusion::RetrieverContribution;

        let space = brain_core::SpaceId(uuid::Uuid::from_u128(7));
        let memory_ids: Vec<_> = (1..=80).map(|slot| MemoryId::pack(1, slot, 1)).collect();
        let expected: Vec<_> = memory_ids.iter().map(|id| id.raw()).collect();
        let fused_ids: Vec<_> = memory_ids.into_iter().map(RankedItemId::Memory).collect();
        let ids = &fused_ids[..1];
        let dropped = &fused_ids[1..];
        let answer = crate::resolution::resolve_passages(ids, Some(1), 0, &[]).unwrap();
        let measured = |rows, candidates, millis| {
            let counts = OperatorBudget::new(rows, candidates, 0, 0);
            OperatorMetrics::new(counts, counts, Duration::from_millis(millis)).unwrap()
        };
        let candidates: Vec<_> = fused_ids
            .iter()
            .take(64)
            .map(|&id| brain_index::RankedItem {
                id,
                rank: 1,
                score: 0.875,
                snippet: None,
            })
            .collect();
        let fusion_details: Vec<_> = fused_ids
            .iter()
            .map(|&id| FusedItem {
                id,
                fused_score: 0.125,
                contributing: vec![RetrieverContribution {
                    retriever: Retriever::Semantic,
                    rank: 1,
                    raw_score: 0.875,
                }],
                rerank_score: None,
            })
            .collect();
        let over_wire_count = u64::from(u32::MAX) + 1;
        let stages = ResidentTraceStages {
            lexical: None,
            graph: None,
            graph_only: &[],
            semantic: Some(ResidentTraceLane {
                operator: measured(84, over_wire_count, 4),
                candidate_limit: 80,
                candidates: &candidates,
                predicate_evaluations: 83,
                predicate_rejections: 1,
                confidence_rejections: 1,
                frame_opens: 81,
                rows_scored: 81,
                dead_rows: 1,
                source_rows: 84,
                posting_entries: 0,
            }),
            fusion: Some(measured(0, over_wire_count + 1, 1)),
            limit: Some(measured(0, 1, 0)),
            fusion_details: &fusion_details,
            dropped_by_limit: dropped,
            operators: resident_operator_detail([
                ("lexical-access", Estimate::Estimated(0), None),
                (
                    "semantic-access",
                    Estimate::Exact(84),
                    Some(measured(84, over_wire_count, 4)),
                ),
                (
                    "semantic-filter",
                    Estimate::Unknown,
                    Some(measured(82, 83, 1)),
                ),
                (
                    "single-lane-rrf",
                    Estimate::Unknown,
                    Some(measured(80, 80, 1)),
                ),
                ("limit", Estimate::Unknown, Some(measured(1, 80, 0))),
                ("hydrate", Estimate::Unknown, Some(measured(1, 1, u64::MAX))),
            ]),
            elapsed: Duration::from_millis(10),
        };

        use brain_protocol::ResponseBody;

        let untraced = resident_recall_trace(None, space, 2.0, ids, &answer);
        assert!(untraced.is_none());
        let payload =
            ResponseBody::Recall(recall_frame(Vec::new(), &answer, None, untraced)).encode();
        let fields: ciborium::Value = ciborium::from_reader(payload.as_slice()).unwrap();
        assert!(fields
            .as_map()
            .unwrap()
            .iter()
            .all(|(key, _)| key.as_text() != Some("trace")));

        let trace = resident_recall_trace(Some(stages), space, 2.0, ids, &answer);
        let payload = ResponseBody::Recall(recall_frame(Vec::new(), &answer, None, trace)).encode();
        let ResponseBody::Recall(decoded) =
            ResponseBody::decode(brain_protocol::Opcode::RecallResp, &payload).unwrap()
        else {
            panic!("expected a native RECALL response");
        };
        let trace = decoded.trace.unwrap();
        let [lexical, semantic] = trace.retrievers.as_slice() else {
            panic!("expected lexical and semantic retrievers");
        };
        assert_eq!(lexical.status, RecallTraceRetrieverStatus::Skipped);
        assert_eq!(
            lexical.status_detail,
            concat!(
                "no query signal | operators=v1 lexical-access:estimated(0):skipped",
                " semantic-access:exact(84):84,4294967296,4000,0,0",
                " semantic-filter:unknown:82,83,1000,0,0",
                " single-lane-rrf:unknown:80,80,1000,0,0",
                " limit:unknown:1,80,0,0,0",
                " hydrate:unknown:1,1,18446744073709551615,0,0",
            ),
        );
        assert_eq!(semantic.status, RecallTraceRetrieverStatus::Success);
        assert_eq!(
            semantic.status_detail,
            "predicate_evaluations=83 predicate_rejections=1 confidence_rejections=1",
        );
        assert_eq!(semantic.candidate_count, u32::MAX);
        assert_eq!(semantic.candidates[0].item_id, expected[0]);
        assert_eq!(semantic.candidates[0].score, 0.875);
        assert_eq!(semantic.latency_ms, 4.0);
        assert_eq!(
            trace.space_reads,
            vec![RecallTraceSpaceRead {
                space: *space.0.as_bytes(),
                tip: None,
                coverage: RecallTraceCoverage::Unknown,
                strategy: RecallTraceReadStrategy::Rescore,
                frames_opened: Some(81),
                rows_scored: Some(81),
                rows_dropped_dead: Some(1),
                hits: over_wire_count,
                latency_micros: 4000,
            }],
        );
        assert_eq!(trace.filter_chain.before, u32::MAX);
        assert_eq!(trace.filter_chain.after_type, u32::MAX);
        assert_eq!(trace.filter_chain.after_temporal, u32::MAX);
        assert_eq!(trace.filter_chain.after_confidence, u32::MAX);
        assert_eq!(trace.filter_chain.after_tombstone, u32::MAX);
        assert_eq!(trace.filter_chain.after_supersession, u32::MAX);
        assert!(trace.filter_chain.dropped_by_confidence.is_empty());
        assert_eq!(trace.filter_chain.after_as_of, u32::MAX);
        assert_eq!(trace.filter_chain.after_limit, 1);
        assert_eq!(
            trace.filter_chain.dropped_by_limit,
            expected[1..]
                .iter()
                .map(|&id| RecallTraceDroppedId {
                    kind: RankedItemKindWire::Memory,
                    id,
                })
                .collect::<Vec<_>>(),
        );
        assert_resident_trace_fits_native_response(&trace);
        let rerank = trace.rerank.unwrap();
        assert!(!rerank.applied);
        assert_eq!(rerank.candidates, 0);
        assert_eq!(rerank.latency_ms, 0.0);
        assert!(rerank.before_order.is_empty());
        assert!(rerank.after_order.is_empty());
        let fusion = trace.fusion.unwrap();
        assert_eq!(fusion.items.len(), expected.len());
        for (item, id) in fusion.items.iter().zip(expected) {
            assert_eq!(item.memory_id, id);
            assert_eq!(item.rrf_score, 0.125);
            assert_eq!(
                item.lane_scores,
                vec![(retriever_to_wire_name(Retriever::Semantic), 0.875)],
            );
        }
        assert_eq!(trace.embed.cue_latency_ms, 0.0);
        assert_eq!(trace.embed.query_latency_ms, 2.0);
        assert_eq!(trace.total_latency_ms, 12.0);
    }

    fn assert_resident_trace_fits_native_response(sample: &RecallTrace) {
        use brain_protocol::envelope::response::EdgeView;
        use brain_protocol::shared::primitives::EdgeKindWire;

        // Resident ceilings from brain-planner/src/executor/resident_exact_recall.rs:19–23.
        // The frame reserves space for all hydrated text and edges at MAX_RECALL_RESULTS.
        const FUSED_CEILING: usize = 65_536 + 4096;
        const TEXT_BUDGET: usize = 8 * 1024 * 1024;
        const EDGE_BUDGET: usize = 4096;
        const ENVELOPE_RESERVE: usize = 64 * 1024;
        let hit_count = MAX_RECALL_RESULTS as usize;
        let lanes = [
            retriever_to_wire_name(Retriever::Semantic),
            retriever_to_wire_name(Retriever::Lexical),
        ];
        let score = f32::from_bits(0x3f00_0001);
        let mut trace = sample.clone();
        trace.fusion = Some(RecallTraceFusion {
            items: vec![
                RecallTraceFusionItem {
                    memory_id: u128::MAX,
                    rrf_score: score,
                    lane_scores: lanes.into_iter().map(|lane| (lane, score)).collect(),
                };
                FUSED_CEILING
            ],
        });
        trace.filter_chain.dropped_by_limit = vec![
            RecallTraceDroppedId {
                kind: RankedItemKindWire::Memory,
                id: u128::MAX
            };
            FUSED_CEILING
        ];
        for lane in &mut trace.retrievers {
            lane.candidates = vec![
                RecallTraceCandidate {
                    item_id: u128::MAX,
                    kind: brain_protocol::ops::memory::RecallCandidateKind::Memory,
                    text: String::new(),
                    score,
                };
                64
            ];
        }
        trace.assembly.order_into_resolution = vec![u128::MAX; hit_count];

        let memories = (0..hit_count)
            .map(|index| MemoryResult {
                text: "x"
                    .repeat(TEXT_BUDGET / hit_count + usize::from(index < TEXT_BUDGET % hit_count)),
                similarity_score: score,
                confidence: score,
                salience: score,
                session_id: u64::MAX,
                created_at_unix_nanos: u64::MAX,
                last_accessed_at_unix_nanos: u64::MAX,
                edges: Some(if index == 0 {
                    vec![
                        EdgeView {
                            target: u128::MAX,
                            kind: EdgeKindWire::References,
                            weight: score
                        };
                        EDGE_BUDGET
                    ]
                } else {
                    Vec::new()
                }),
                contributing_retrievers: lanes.to_vec(),
                fused_score: score,
                salience_initial: score,
                access_count: u32::MAX,
                lsn: u64::MAX,
                flags: u32::MAX,
                consolidated_at_unix_nanos: Some(u64::MAX),
                occurred_at_unix_nanos: Some(u64::MAX),
                edges_out_count: u32::MAX,
                edges_in_count: u32::MAX,
                ..mr_min(u128::MAX)
            })
            .collect();
        let ids = [RankedItemId::Memory(MemoryId::pack(1, 1, 1))];
        let answer = crate::resolution::resolve_passages(&ids, Some(1), 0, &[]).unwrap();
        let response = recall_frame(memories, &answer, None, Some(Box::new(trace)));
        let encoded = brain_protocol::ResponseBody::Recall(response).encode();
        assert!(
            encoded.len() + ENVELOPE_RESERVE <= brain_protocol::MAX_PAYLOAD_BYTES,
            "resident RECALL ceiling encoded to {} bytes plus {ENVELOPE_RESERVE} bytes of reserve",
            encoded.len(),
        );
    }

    #[test]
    fn recall_binds_bound_query_for_supported_shape() {
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity");
        let mut req = req_with_max(0);
        refuse_unsupported_resident_recall(&mut req).expect("supported recall");
        let deadline = Instant::now() + Duration::from_secs(30);
        let (bound, plan) =
            bind_resident_recall(&req, Some(brain_embed::VECTOR_DIM), identity, deadline)
                .expect("valid recall plan");

        assert_eq!(bound.scope().identity(), identity);
        assert_eq!(plan.scope().identity(), identity);
        assert_eq!(bound.limit().get(), DEFAULT_RECALL_RESULTS as usize);
        assert_eq!(bound.deadline(), deadline);
        assert!(bound.has_cue());
        lower_resident_recall(&bound, &plan, None, &unread_context())
            .expect("ranked plan lowers to exact recall");

        req.cue_text.clear();
        req.age_bound_unix_nanos = Some(1);
        refuse_unsupported_resident_recall(&mut req).expect("supported filter-only recall");
        let (bound, plan) =
            bind_resident_recall(&req, None, identity, deadline).expect("valid empty plan");
        assert_eq!(bound.row_predicate(), RowPredicateSummary::Filtered);
        assert!(matches!(plan, LogicalPlan::Empty(_)));
    }

    fn unread_context() -> SpacePlanContext<'static> {
        static CONFIG: std::sync::LazyLock<PlannerConfig> =
            std::sync::LazyLock::new(PlannerConfig::default);
        recall_plan_context(&CONFIG, SpaceStats::unknown())
    }

    fn recall_test_identity() -> brain_storage::SpaceIdentity {
        brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity")
    }

    fn observed_stats(rows: u64) -> SpaceStats {
        SpaceStats::observed(
            SpaceCounts::new(rows, rows, 0, 0).unwrap(),
            LexicalState::Ready,
            VectorResidency::OnDisk,
            Lsn(rows),
            0,
        )
        .unwrap()
    }

    /// The plan rendered before the embedding-contingent outcome, and that outcome's
    /// operators after its header line.
    fn split_if_embedded(plan_text: &str) -> (&str, &str) {
        let (known, rest) = plan_text
            .split_once("  If embedding is available choice=estimated/deferred cost=")
            .expect("embedding-contingent outcome with its cost");
        let (_, conditional) = rest.split_once('\n').expect("outcome operators");
        (known, conditional)
    }

    /// The `cost=<ms>ms` value of a rendered plan's header.
    fn rendered_cost(plan_text: &str) -> f32 {
        let (_, after) = plan_text.split_once(" cost=").expect("cost in header");
        let (value, _) = after.split_once("ms").expect("cost in milliseconds");
        value.parse().expect("numeric cost")
    }

    #[test]
    fn exact_recall_explain_uses_shared_lowering() {
        let identity = recall_test_identity();
        let stats = observed_stats(1_000);
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut req = req_with_max(u32::MAX);
        let cue = "private cue and payload sentinel";
        req.cue_text = format!(" {cue} ");
        req.session_filter = Some(vec![19]);
        let rendered = explain_resident_recall(req.clone(), identity, stats, deadline).unwrap();
        refuse_unsupported_resident_recall(&mut req).unwrap();

        let config = PlannerConfig::default();
        let context = recall_plan_context(&config, stats);
        let (limit, lexical) = exact_resident_recall_plan(
            &req,
            None,
            SemanticInput::Absent,
            identity,
            &context,
            deadline,
        )
        .unwrap();
        let (embedded_limit, embedded) = exact_resident_recall_plan(
            &req,
            None,
            SemanticInput::Present,
            identity,
            &context,
            deadline,
        )
        .unwrap();
        assert_eq!(limit.get(), MAX_RECALL_RESULTS as usize);
        assert_eq!(limit, embedded_limit);
        assert_eq!(lexical.plan().scope().identity(), identity);
        assert_eq!(embedded.plan().scope().identity(), identity);
        assert!(rendered.estimated_cost_ms > 0.0);
        assert_eq!(rendered.estimated_cost_ms, lexical.estimated_cost_ms());
        assert!(!rendered.plan_text.contains(cue));

        let (known, conditional) = split_if_embedded(&rendered.plan_text);
        assert_eq!(known, lexical.plan().explain(limit, None, &stats));
        assert!(known.contains("effective_limit=1000 cost="));
        assert!(!known.contains("cost=unknown"));
        assert_eq!(rendered_cost(known), rendered.estimated_cost_ms);
        assert!(known.contains("SingleLaneRrf rrf_k="));
        assert!(known.contains("Access strategy=GenerationPostings"));
        assert!(known.contains("Filter predicate=filtered"));
        assert!(!known.contains("ExactVectorScan"));
        assert!(conditional.contains("Fuse rrf_k="));
        assert!(conditional.contains("ExactVectorScan row_cap="));
        assert_eq!(conditional.matches("choice=estimated/deferred").count(), 2);
        let conditional = conditional
            .lines()
            .map(|line| {
                line.strip_prefix("  ")
                    .unwrap()
                    .replace(" choice=estimated/deferred", "")
            })
            .collect::<Vec<_>>();
        let embedded_text = embedded.plan().explain(limit, None, &stats);
        assert_eq!(
            rendered_cost(&embedded_text),
            rendered_cost(
                rendered
                    .plan_text
                    .split_once("choice=estimated/deferred")
                    .unwrap()
                    .1
            ),
        );
        assert!(rendered_cost(&embedded_text) > rendered_cost(known));
        assert_eq!(
            conditional.iter().map(String::as_str).collect::<Vec<_>>(),
            embedded_text.lines().skip(2).collect::<Vec<_>>(),
        );

        req.cue_text.clear();
        req.max_results = 0;
        let filter_only = explain_resident_recall(req.clone(), identity, stats, deadline).unwrap();
        assert!(filter_only
            .plan_text
            .contains("effective_limit=50 cost=0.000ms"));
        assert_eq!(filter_only.estimated_cost_ms, 0.0);
        assert!(filter_only.plan_text.contains("Empty estimate=exact(0)"));
        assert!(!filter_only.plan_text.contains("estimated/deferred"));

        req.cue_text = cue.into();
        req.include_graph = true;
        req.txn_id = Some([1; 16]);
        let expanded = explain_resident_recall(req.clone(), identity, stats, deadline).unwrap();
        let (known, conditional) = split_if_embedded(&expanded.plan_text);
        for plan in [known, conditional] {
            assert!(plan.contains("TxnOverlay"));
            assert!(plan.contains("Fuse rrf_k="));
            assert!(plan.contains("Access strategy=Graph"));
            assert!(plan.contains("Access strategy=GenerationPostings"));
        }
        assert!(conditional.contains("ExactVectorScan row_cap="));

        req.subject_name = "subject".into();
        let expected = refuse_unsupported_resident_recall(&mut req).unwrap_err();
        let actual = explain_resident_recall(req, identity, stats, deadline).unwrap_err();
        assert!(matches!(&actual, OpError::InvalidRequest(_)));
        assert_eq!(actual.to_string(), expected.to_string());
    }

    #[test]
    fn over_budget_recall_is_refused_before_execution() {
        use crate::error::ErrorCode;
        use brain_planner::PlanError;

        let identity = recall_test_identity();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut req = req_with_max(10);
        req.cue_text = "cue".into();
        refuse_unsupported_resident_recall(&mut req).unwrap();
        let plan = |config: &PlannerConfig, stats, semantic| {
            let context = recall_plan_context(config, stats);
            exact_resident_recall_plan(&req, None, semantic, identity, &context, deadline)
        };
        let full_scan = observed_stats(4_096);
        let (_, admitted) = plan(&PlannerConfig::default(), full_scan, SemanticInput::Present)
            .expect("one full exact scan fits the default budget");
        let estimate = admitted.estimated_cost_ms();
        assert!(estimate > 0.0);

        let tight = PlannerConfig {
            cost_budget_ms: estimate / 2.0,
            ..PlannerConfig::default()
        };
        let refused =
            plan(&tight, full_scan, SemanticInput::Present).expect_err("plan over the cost budget");
        let OpError::PlanError(PlanError::QueryTooExpensive {
            estimated_ms,
            budget_ms,
        }) = &refused
        else {
            panic!("expected an over-budget plan refusal, got {refused:?}");
        };
        assert_eq!(*estimated_ms, estimate);
        assert_eq!(*budget_ms, tight.cost_budget_ms);
        assert_eq!(refused.error_code(), ErrorCode::InvalidRequest);
        assert!(refused.to_string().contains("budget"), "{refused}");

        let (_, unread) = plan(&tight, SpaceStats::unknown(), SemanticInput::Present)
            .expect("unknown statistics charge only the fixed part");
        assert!(unread.estimated_cost_ms() <= tight.cost_budget_ms);

        let oversized = observed_stats(4_097);
        let row_budget = plan(&PlannerConfig::default(), oversized, SemanticInput::Present)
            .expect_err("vector scan over the exact scan cap");
        assert_eq!(row_budget.error_code(), ErrorCode::QuotaExceeded);
        let explained = explain_resident_recall(req.clone(), identity, oversized, deadline)
            .expect_err("EXPLAIN refuses the plan RECALL refuses");
        assert_eq!(explained.to_string(), row_budget.to_string());
        plan(&PlannerConfig::default(), oversized, SemanticInput::Absent)
            .expect("the lexical lane alone has no scan cap");
    }

    /// RECALL plans against the generation's own statistics: a vector lane over a
    /// space holding more rows than one exact scan reads is refused with the row
    /// quota before any row, key or vector is read.
    #[test]
    fn recall_over_the_exact_scan_cap_is_refused_at_plan_time() {
        use crate::error::ErrorCode;

        let (_root, _resident, permit) = recall_test_resident_holding(4_097);
        let stats = resident_recall_stats(&permit, "cue", recall_test_space_key).unwrap();
        assert_eq!(stats.vector_rows(), Some(4_097));
        let mut request = req_with_max(10);
        request.cue_text = "cue".into();
        let claim = refuse_unsupported_resident_recall(&mut request).unwrap();
        // The executor refuses this threshold before its first read, so only a
        // refusal made while planning answers with the row quota.
        request.confidence_threshold = 2.0;
        let recall = ResidentRecall {
            request,
            claim,
            query_vector: Some(([1; 16], [0.5; brain_embed::VECTOR_DIM])),
            embed_ms: 0.0,
            stage_metrics: None,
            refusal_metrics: None,
        };
        let deadline = QueryDeadline::new(
            Instant::now() + Duration::from_secs(30),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let refused = recall
            .execute(
                &permit,
                deadline,
                None,
                |_| -> Result<brain_metadata::InMemoryEntityKeys, _> {
                    panic!("a refused plan reads no subject keys")
                },
            )
            .expect_err("vector scan over the exact scan cap");
        assert_eq!(refused.error_code(), ErrorCode::QuotaExceeded);
        assert!(
            matches!(
                &refused,
                OpError::RecallQuota(ResidentSpaceRecordsError::SearchBudget {
                    resource: "row",
                    limit: 4_096,
                })
            ),
            "{refused:?}"
        );
    }

    #[test]
    fn resident_space_stats_read_the_generation() {
        let (_root, _resident, permit) = recall_test_resident();
        let stats = resident_recall_stats(&permit, "cue", recall_test_space_key).unwrap();
        let frontier = permit
            .with_phase_snapshot(std::convert::identity, |snapshot| snapshot.frontier())
            .unwrap();
        assert!(stats.is_known());
        assert_eq!(stats.rows(), Some(frontier.memory_rows()));
        assert_eq!(stats.vector_rows(), stats.rows());
        assert_eq!(stats.edges(), Some(0));
        assert_eq!(stats.vectors(), Some(VectorResidency::OnDisk));
        assert_eq!(
            stats.applied_lsn(),
            Some(Lsn(frontier.next_lsn().saturating_sub(1)))
        );
    }

    /// Every row holds "common"; one row in a hundred also holds "needle".
    fn needle_every_hundredth(slot: u64) -> &'static str {
        if slot % 100 == 1 {
            "needle common"
        } else {
            "common"
        }
    }

    fn passage_recall(cue: &str) -> ResidentRecall {
        let mut request = req_with_max(10);
        request.cue_text = cue.into();
        let claim = refuse_unsupported_resident_recall(&mut request).unwrap();
        ResidentRecall {
            request,
            claim,
            query_vector: None,
            embed_ms: 0.0,
            stage_metrics: None,
            refusal_metrics: None,
        }
    }

    fn explain_request(cue: &str) -> brain_protocol::QueryExplainRequest {
        use brain_protocol::ops::query::{QueryRequest, RetrieverSelectionWire};
        brain_protocol::QueryExplainRequest {
            query: QueryRequest {
                text: cue.into(),
                entity_anchor: None,
                kind_filter: Vec::new(),
                predicate_filter: Vec::new(),
                session_filter: None,
                time_filter: None,
                as_of_record_time_unix_nanos: None,
                confidence_min: None,
                include_tombstoned: false,
                include_superseded: false,
                limit: 10,
                retrievers: RetrieverSelectionWire::Auto,
                fusion_config: None,
                request_id: [1; 16],
            },
            act_as: None,
        }
    }

    /// RECALL plans its lexical lane with the cue terms' document frequency, and
    /// EXPLAIN shows that same estimate and cost; without the cue every row is
    /// charged.
    #[test]
    fn recall_and_explain_plan_with_the_cue_document_frequency() {
        let (_root, _resident, permit) =
            recall_test_resident_filed(1_000, Some(needle_every_hundredth));
        let deadline = QueryDeadline::new(
            Instant::now() + Duration::from_secs(30),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let every_row = permit
            .with_phase_snapshot(std::convert::identity, |snapshot| snapshot.stats())
            .unwrap();
        assert_eq!(every_row.lexical_postings(), Some(1_000));
        for (cue, postings) in [
            ("needle", 10),
            ("common", 1_000),
            ("needle common", 1_000),
            ("absent", 0),
        ] {
            let stats = resident_recall_stats(&permit, cue, recall_test_space_key).unwrap();
            assert_eq!(stats.lexical_postings(), Some(postings), "{cue}");
        }

        let (_, needle) = passage_recall("needle")
            .plan(&permit, &deadline, recall_test_space_key)
            .unwrap();
        let (_, unfiltered) = exact_resident_recall_plan(
            &passage_recall("needle").request,
            None,
            SemanticInput::Absent,
            permit.identity(),
            &recall_plan_context(&PlannerConfig::default(), every_row),
            deadline.expires_at(),
        )
        .unwrap();
        assert!(
            needle.estimated_cost_ms() < unfiltered.estimated_cost_ms(),
            "{} !< {}",
            needle.estimated_cost_ms(),
            unfiltered.estimated_cost_ms()
        );

        let explained = crate::handlers::query::handle_query_explain(
            explain_request("needle"),
            &permit,
            deadline.expires_at(),
            recall_test_space_key,
        )
        .unwrap();
        assert_eq!(explained.estimated_cost_ms, needle.estimated_cost_ms());
        let postings = explained
            .plan_text
            .lines()
            .find(|line| line.contains("strategy=GenerationPostings"))
            .expect("a lexical lane");
        assert!(postings.ends_with("(10)"), "{postings}");
    }

    #[test]
    fn recall_unsupported_shapes_keep_their_refusal() {
        fn assert_refusal(mut req: RecallRequest, expected: &str) {
            let error = refuse_unsupported_resident_recall(&mut req).expect_err("must refuse");
            match error {
                OpError::InvalidRequest(message) => assert_eq!(message, expected),
                other => panic!("expected invalid request, got {other:?}"),
            }
        }

        let mut req = req_with_max(10);
        req.scope = RecallScopeWire::Namespace;
        assert_refusal(req, "recall requires exactly one space");

        let mut req = req_with_max(10);
        req.txn_id = Some([1; 16]);
        assert!(refuse_unsupported_resident_recall(&mut req).is_ok());

        let mut req = req_with_max(10);
        req.include_graph = true;
        assert!(refuse_unsupported_resident_recall(&mut req).is_ok());

        let mut req = req_with_max(10);
        req.subject_name = "subject".into();
        assert_refusal(
            req,
            "recall: subject_name needs claim recall, which space recall does not serve",
        );

        let declared = || brain_protocol::ResolvedCell {
            subject: [1; 16],
            predicate: "test:predicate".into(),
        };
        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Set);
        req.resolved_cell = Some(declared());
        let claim = refuse_unsupported_resident_recall(&mut req)
            .expect("a declared cell is served")
            .expect("a claim request");
        assert_eq!(claim.want, Want::Set);
        assert_eq!(claim.cell.subject(), &[1; 16]);
        assert_eq!(claim.cell.predicate(), "test:predicate");
        assert!(claim.after.is_none());

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Singular);
        req.resolved_cell = Some(declared());
        req.cue_text.clear();
        assert!(refuse_unsupported_resident_recall(&mut req)
            .expect("a declared cell anchors an empty cue")
            .is_some());

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Passages);
        assert!(refuse_unsupported_resident_recall(&mut req)
            .expect("passages")
            .is_none());

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Singular);
        assert_refusal(
            req,
            "recall: resolved_cell must address a cell (subject and predicate) for want Singular",
        );

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Set);
        req.resolved_cell = Some(brain_protocol::ResolvedCell {
            subject: [0; 16],
            predicate: "test:predicate".into(),
        });
        assert_refusal(
            req,
            "recall: resolved_cell must address a cell (subject and predicate) for want Set",
        );

        let mut req = req_with_max(10);
        req.resolved_cell = Some(declared());
        assert_refusal(req, "recall: resolved_cell needs want Singular or Set");

        let mut req = req_with_max(10);
        req.claims_cursor = vec![1];
        assert_refusal(req, "recall: claims_cursor needs want Set");

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Singular);
        req.resolved_cell = Some(declared());
        req.claims_cursor = vec![1];
        assert_refusal(req, "recall: claims_cursor needs want Set");

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Set);
        req.resolved_cell = Some(declared());
        req.claims_cursor = vec![1];
        assert_refusal(req, "recall: claims_cursor is malformed");

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Scalar);
        assert_refusal(
            req,
            "recall: want Scalar is not served by space recall; \
             ask Singular or Set with resolved_cell, or Passages",
        );
    }

    fn page_identity() -> brain_storage::SpaceIdentity {
        brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity")
    }

    /// Two claims in statement-id order, the first citing memory 1 and the
    /// second citing memory 2.
    fn two_claim_cell() -> CellReading {
        use brain_core::{
            EntityId, ExtractorId, KindCardinality, MemoryId, Polarity, PredicateId, Statement,
            StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
            WriterChannel,
        };
        let subject = EntityId::from_bytes([0x7A; 16]);
        let predicate = PredicateId::from(42);
        let mut ids = [StatementId::new(), StatementId::new()];
        ids.sort_by_key(|id| id.to_bytes());
        let claim = |id: StatementId, memory: u128| brain_planner::resolution::CellClaim {
            statement: Statement::new_root(
                id,
                StatementKind::Attribute,
                SubjectRef::Entity(subject),
                predicate,
                StatementObject::Value(StatementValue::Text(format!("value {memory}"))),
                Polarity::Affirmed,
                TrustTier::Asserted,
                WriterChannel::first_party(1),
                0.95,
                brain_core::EvidenceRef::default(),
                ExtractorId::from(0),
                1,
                1,
            ),
            cites: vec![MemoryId::from_raw(memory)],
        };
        CellReading {
            cell: brain_planner::resolution::DeclaredCell::new(subject, predicate),
            claims: vec![claim(ids[1], 2), claim(ids[0], 1)],
            contesting: Vec::new(),
            cardinality: Some(KindCardinality::Set),
            index_rows_visited: 2,
            truncated: false,
        }
    }

    fn paged_answer(
        reading: &CellReading,
        after: Option<&ClaimCursor>,
        candidates: &[brain_index::RankedItemId],
    ) -> brain_planner::resolution::Answer {
        let mut answer = crate::resolution::resolve_cell(reading, Want::Set, candidates, None, 1)
            .expect("set resolves");
        page_claims(&mut answer, reading, after, page_identity(), 1);
        answer
    }

    #[test]
    fn claim_page_evidence_ignores_later_pages() {
        let reading = two_claim_cell();
        // Only the first claim's memory was returned; the second page's claim
        // cites a memory no candidate carries.
        let candidates = [brain_index::RankedItemId::Memory(
            brain_core::MemoryId::from_raw(1),
        )];
        let answer = paged_answer(&reading, None, &candidates);
        let Shape::Set { claims, cursor } = &answer.shape else {
            panic!("a set stays a set");
        };
        assert_eq!(claims.len(), 1);
        assert!(cursor.is_some(), "a later page exists");
        assert!(answer.evidence_complete);
        assert!(answer.gaps.is_empty());
    }

    #[test]
    fn claim_page_evidence_reports_own_gap() {
        let reading = two_claim_cell();
        let candidates = [brain_index::RankedItemId::Memory(
            brain_core::MemoryId::from_raw(1),
        )];
        let first = paged_answer(&reading, None, &candidates);
        let Shape::Set { claims, .. } = &first.shape else {
            panic!("a set stays a set");
        };
        let after = ClaimCursor::new(page_identity().generation(), claims[0].id.to_bytes());
        let second = paged_answer(&reading, Some(&after), &candidates);
        let Shape::Set { claims, cursor } = &second.shape else {
            panic!("a set stays a set");
        };
        assert_eq!(claims.len(), 1);
        assert!(cursor.is_none());
        assert!(!second.evidence_complete);
        assert_eq!(second.gaps.len(), 1);
        assert_eq!(
            second.gaps[0].item,
            brain_index::RankedItemId::Memory(brain_core::MemoryId::from_raw(2))
        );
    }

    #[test]
    fn claims_cursor_binds_the_generation_that_issued_it() {
        let identity = |generation| {
            brain_storage::SpaceIdentity::new(
                brain_storage::NamespaceUuid::allocate(),
                brain_core::SpaceId(uuid::Uuid::from_u128(1)),
                uuid::Uuid::from_u128(generation),
            )
            .expect("valid test identity")
        };
        let issued = ClaimCursor::new(uuid::Uuid::from_u128(2), [7; 16]);
        let decoded = ClaimCursor::decode(&issued.encode()).expect("round trip");
        assert_eq!(decoded, issued);
        decoded
            .require_generation(identity(2))
            .expect("same generation");
        let error = decoded
            .require_generation(identity(3))
            .expect_err("another generation");
        assert!(matches!(
            error,
            OpError::InvalidRequest(ref message) if message.contains("another generation")
        ));
    }

    #[test]
    fn a_threshold_outside_zero_to_one_is_refused() {
        // Above 1 nothing can pass, so the caller would get an empty answer
        // indistinguishable from "nothing matched".
        for field_value in [1.5_f32, -0.1_f32, f32::NAN] {
            let mut req = req_with_max(10);
            req.confidence_threshold = field_value;
            let err = normalize_recall_request(&mut req).expect_err("must refuse");
            assert!(
                matches!(err, OpError::InvalidRequest(ref m) if m.contains("confidence_threshold")),
                "confidence_threshold {field_value} gave {err:?}"
            );

            let mut req = req_with_max(10);
            req.salience_floor = field_value;
            let err = normalize_recall_request(&mut req).expect_err("must refuse");
            assert!(
                matches!(err, OpError::InvalidRequest(ref m) if m.contains("salience_floor")),
                "salience_floor {field_value} gave {err:?}"
            );
        }
    }

    #[test]
    fn the_whole_probability_range_is_accepted() {
        for field_value in [0.0_f32, 0.5_f32, 1.0_f32] {
            let mut req = req_with_max(10);
            req.confidence_threshold = field_value;
            req.salience_floor = field_value;
            normalize_recall_request(&mut req)
                .unwrap_or_else(|e| panic!("{field_value} must be accepted: {e:?}"));
        }
    }

    #[test]
    fn max_results_is_clamped_not_refused() {
        // `0` is the documented "use the server default" sentinel and the cap
        // is a safety bound, so neither end is an error — unlike a threshold,
        // which has no sentinel and every valid value inside [0, 1].
        let mut req = req_with_max(0);
        normalize_recall_request(&mut req).expect("0 is the default sentinel");
        assert_eq!(req.max_results, DEFAULT_RECALL_RESULTS);

        let mut req = req_with_max(MAX_RECALL_RESULTS + 1);
        normalize_recall_request(&mut req).expect("over-cap clamps");
        assert_eq!(req.max_results, MAX_RECALL_RESULTS);
    }

    #[test]
    fn retriever_to_wire_name_matches_each_variant() {
        assert_eq!(
            retriever_to_wire_name(Retriever::Semantic),
            RetrieverNameWire::Semantic
        );
        assert_eq!(
            retriever_to_wire_name(Retriever::Lexical),
            RetrieverNameWire::Lexical
        );
        assert_eq!(
            retriever_to_wire_name(Retriever::Graph),
            RetrieverNameWire::Graph
        );
    }

    // ── Read-path belonging logic: consensus collapse + abstention ──────────
    // These cover the model-free membership-arbitration changes (A1/A4) and the
    // structural abstention gate — all pure, no server, fast.

    // `GroundedOutcome`, `MemoryResult`, `MemoryKindWire`, `RetrieverNameWire`
    // are all in scope via `use super::*`.

    // ── Kind-presence abstention (adversarial questions) ────────────────────

    // ── Attribution gate (whose fact is this) ───────────────────────────────
    // Verdicts are INJECTED rather than read from a live redb: the rule itself
    // (`attribution_admits`) has its own 8 tests in brain-metadata, so what is
    // under test here is the set surgery — what is dropped, what is exempt, and
    // what happens to `placed`.

    // ---- lead_belongs ------------------------------------------------------

    // ---- demote_graph_only -------------------------------------------------

    fn fi(id: u128, score: f64, lanes: &[Retriever]) -> FusedItem {
        use brain_planner::retrieval::fusion::RetrieverContribution;
        FusedItem {
            id: RankedItemId::Memory(MemoryId::from(id)),
            fused_score: score,
            contributing: lanes
                .iter()
                .map(|r| RetrieverContribution {
                    retriever: *r,
                    rank: 1,
                    raw_score: 1.0,
                })
                .collect(),
            rerank_score: None,
        }
    }

    fn fids(items: &[FusedItem]) -> Vec<u128> {
        items
            .iter()
            .map(|i| match i.id {
                RankedItemId::Memory(m) => u128::from(m),
                _ => 0,
            })
            .collect()
    }

    /// The regression lock for the ordering bug.
    ///
    /// The pipeline hands these over in MMR's order, which is deliberately NOT
    /// `fused_score` order — that is what a diversity spread IS. Re-sorting by
    /// `fused_score` here recovers the order MMR was given and discards its
    /// work, because with no cross-encoder loaded MMR's relevance term is
    /// `normalize(fused_score)` and nothing else.
    #[test]
    fn the_pipeline_order_survives_when_nothing_is_demoted() {
        use brain_planner::retrieval::router::Retriever as R;
        let items = vec![
            fi(1, 0.20, &[R::Semantic]),
            fi(2, 0.90, &[R::Lexical]),
            fi(3, 0.50, &[R::Semantic, R::Lexical]),
        ];
        let out = demote_graph_only(items, &|_| 1.0, None);
        assert_eq!(
            fids(&out),
            vec![1, 2, 3],
            "a spread that is not fused_score-ordered must survive intact"
        );
    }

    #[test]
    fn a_graph_only_item_is_demoted_behind_every_survivor() {
        use brain_planner::retrieval::router::Retriever as R;
        let items = vec![
            fi(1, 0.90, &[R::Graph]),
            fi(2, 0.20, &[R::Semantic]),
            fi(3, 0.10, &[R::Lexical]),
        ];
        // Cue does not reach the graph-only hit.
        let out = demote_graph_only(items, &|_| 0.0, None);
        assert_eq!(
            fids(&out),
            vec![2, 3, 1],
            "the graph-only hit goes behind the survivors, which keep their order"
        );
    }

    #[test]
    fn demoted_items_keep_their_relative_order() {
        use brain_planner::retrieval::router::Retriever as R;
        let items = vec![
            fi(1, 0.90, &[R::Graph]),
            fi(2, 0.50, &[R::Semantic]),
            fi(3, 0.80, &[R::Graph]),
        ];
        let out = demote_graph_only(items, &|_| 0.0, None);
        assert_eq!(fids(&out), vec![2, 1, 3], "stable within each group");
    }

    /// A traced recall is told WHICH candidates the guard moved, in the order
    /// it reached them. The returned order alone cannot say: a demoted item
    /// and an item that merely ranked low are in the same place.
    #[test]
    fn the_demoted_candidates_are_collected_for_a_trace() {
        use brain_planner::retrieval::router::Retriever as R;
        let items = vec![
            fi(1, 0.90, &[R::Graph]),
            fi(2, 0.50, &[R::Semantic]),
            fi(3, 0.80, &[R::Graph, R::Lexical]),
            fi(4, 0.70, &[R::Graph]),
        ];
        let mut demoted: Vec<MemoryId> = Vec::new();
        let out = demote_graph_only(items, &|_| 0.0, Some(&mut demoted));
        assert_eq!(fids(&out), vec![2, 3, 1, 4]);
        assert_eq!(
            demoted
                .iter()
                .copied()
                .map(MemoryId::raw)
                .collect::<Vec<_>>(),
            vec![1, 4],
            "every candidate the guard moved is named, and one a cue-driven \
             lane also surfaced is not",
        );
    }

    /// Documents the deliberate half of the change: demotion is now binary.
    /// A graph-only item the cue DOES reach still moves behind the survivors,
    /// where previously a high cosine could keep it near the head.
    #[test]
    fn a_graph_only_item_is_demoted_even_when_the_cue_reaches_it() {
        use brain_planner::retrieval::router::Retriever as R;
        let items = vec![fi(1, 0.90, &[R::Graph]), fi(2, 0.10, &[R::Semantic])];
        let out = demote_graph_only(items, &|_| 1.0, None);
        assert_eq!(fids(&out), vec![2, 1]);
        assert!(
            (out[1].fused_score - 0.90).abs() < 1e-9,
            "its score is still scaled by the cue cosine, only its slot changed"
        );
    }

    // ── T1: RECALL/QUERY trace cross-tenant leak wall ───────────────────────
    //
    // The answer path re-verifies `(namespace_id, space_id)` on every row, but
    // the opt-in `trace = true` diagnostic surface renders candidate text /
    // labels for the pre-fusion set of EVERY lane — and the lexical / graph /
    // statement-semantic lanes don't push scope down. Without a per-candidate
    // re-check, a caller in space A whose lanes surface space-B rows would read
    // B's memory text, statement subject-predicate-object, entity canonical
    // names, and relation labels inside its own trace. These pin the wall at the
    // exact rendering boundary: a foreign / missing candidate renders as an
    // opaque id with NO content, while same-space candidates render fully.

    #[allow(clippy::type_complexity)]
    fn scoped_trace_fixture() -> (
        tempfile::TempDir,
        brain_metadata::MetadataDb,
        brain_metadata::RowScope, // scope A (caller)
        brain_metadata::RowScope, // scope B (foreign)
        EntityId,                 // A's entity (Alice)
        EntityId,                 // B's entity (Bob)
        brain_core::StatementId,  // A's statement
        brain_core::StatementId,  // B's statement
        brain_core::RelationId,   // A's relation
        brain_core::RelationId,   // B's relation
    ) {
        use brain_core::{
            Entity, EntityType, EvidenceRef, Relation, Statement, StatementKind, StatementObject,
            StatementValue,
        };
        let dir = tempfile::tempdir().unwrap();
        let db = brain_metadata::MetadataDb::open(dir.path().join("m.redb")).unwrap();
        // Distinct in BOTH halves of the scope so the test exercises the
        // namespace wall and the space wall together.
        let scope_a =
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16]);
        let scope_b = brain_metadata::RowScope::from_bytes(2, [0xB2; 16]);
        let ent_a = EntityId::new();
        let ent_b = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        for (scope, id, name) in [(scope_a, ent_a, "Alice"), (scope_b, ent_b, "Bob")] {
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                scope,
                &Entity::new_active(id, EntityType::PERSON_ID, name.into(), name.into(), 1),
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
        }
        let pid = brain_metadata::schema::predicate::predicate_intern_or_get(
            &wtxn,
            DeclScope::base("test"),
            "plays",
            0,
            1,
        )
        .unwrap();
        let rtid = brain_metadata::relation::types::relation_type_intern_or_get(
            &wtxn,
            DeclScope::base("test"),
            "knows",
            0,
            1,
        )
        .unwrap();
        let mk_stmt = |subject: EntityId, obj: &str| {
            Statement::new_root(
                brain_core::StatementId::new(),
                StatementKind::Fact,
                brain_core::SubjectRef::Entity(subject),
                pid,
                StatementObject::Value(StatementValue::Text(obj.into())),
                brain_core::Polarity::Affirmed,
                brain_core::TrustTier::Asserted,
                brain_core::WriterChannel::first_party(1),
                0.9,
                EvidenceRef::default(),
                brain_core::ExtractorId::from(0),
                1,
                1,
            )
        };
        let s_a = mk_stmt(ent_a, "soccer");
        let s_b = mk_stmt(ent_b, "cricket");
        let (sid_a, sid_b) = (s_a.id, s_b.id);
        for (scope, s) in [(scope_a, &s_a), (scope_b, &s_b)] {
            brain_metadata::statement::crud::statement_create(
                &wtxn,
                scope,
                brain_core::SessionId::DEFAULT,
                s,
                1,
            )
            .unwrap();
        }
        let mk_rel = |from: EntityId| {
            Relation::new_root(
                brain_core::RelationId::new(),
                rtid,
                from,
                from, // self-edge keeps the fixture to one entity per scope
                0.9,
                Vec::new(),
                brain_core::ExtractorId::from(0),
                1,
                false,
            )
        };
        let r_a = mk_rel(ent_a);
        let r_b = mk_rel(ent_b);
        let (rid_a, rid_b) = (r_a.id, r_b.id);
        for (scope, r) in [(scope_a, &r_a), (scope_b, &r_b)] {
            brain_metadata::relation::ops::relation_create(
                &wtxn,
                scope,
                &brain_metadata::tables::relation::RelationAttribution::Unattributed,
                brain_core::SessionId::DEFAULT,
                r,
                1,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        (
            dir, db, scope_a, scope_b, ent_a, ent_b, sid_a, sid_b, rid_a, rid_b,
        )
    }

    #[test]
    fn entity_in_caller_scope_walls_foreign_and_missing() {
        let (_dir, db, scope_a, scope_b, ent_a, ent_b, ..) = scoped_trace_fixture();
        let rtxn = db.read_txn().unwrap();
        assert!(entity_in_caller_scope(&rtxn, ent_a, scope_a));
        assert!(!entity_in_caller_scope(&rtxn, ent_b, scope_a));
        assert!(entity_in_caller_scope(&rtxn, ent_b, scope_b));
        // A missing entity is out of scope — never renders a name.
        assert!(!entity_in_caller_scope(&rtxn, EntityId::new(), scope_a));
    }

    #[test]
    fn relation_in_caller_scope_walls_foreign_and_missing() {
        let (_dir, db, scope_a, scope_b, .., rid_a, rid_b) = scoped_trace_fixture();
        let rtxn = db.read_txn().unwrap();
        assert!(relation_in_caller_scope(&rtxn, rid_a, scope_a));
        assert!(!relation_in_caller_scope(&rtxn, rid_b, scope_a));
        assert!(relation_in_caller_scope(&rtxn, rid_b, scope_b));
        assert!(!relation_in_caller_scope(
            &rtxn,
            brain_core::RelationId::new(),
            scope_a
        ));
    }

    #[test]
    fn candidate_from_ranked_walls_foreign_typed_items() {
        let (_dir, db, scope_a, _scope_b, ent_a, ent_b, sid_a, sid_b, rid_a, rid_b) =
            scoped_trace_fixture();
        let rtxn = db.read_txn().unwrap();
        let empty_texts: HashMap<MemoryId, String> = HashMap::new();
        let render = |id: RankedItemId| {
            candidate_from_ranked(
                Some(&rtxn),
                Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
                scope_a,
                None,
                &id,
                0.5,
                &empty_texts,
            )
        };

        // Same-space typed items render their full label.
        let c_ea = render(RankedItemId::Entity(ent_a));
        assert_eq!(c_ea.text, "Alice", "same-space entity name must render");
        let c_sa = render(RankedItemId::Statement(sid_a));
        assert_eq!(
            c_sa.text, "Alice test:plays soccer",
            "same-space statement label must render"
        );
        let c_ra = render(RankedItemId::Relation(rid_a));
        assert_eq!(
            c_ra.text, "Alice —test:knows→ Alice",
            "same-space relation label must render"
        );

        // Foreign-space typed items render as opaque ids with NO content: the
        // id is preserved for observability, but B's name / label never leaks.
        let c_eb = render(RankedItemId::Entity(ent_b));
        assert_eq!(c_eb.item_id, u128::from_be_bytes(ent_b.to_bytes()));
        assert!(
            c_eb.text.is_empty(),
            "foreign entity name must be walled, got {:?}",
            c_eb.text
        );
        let c_sb = render(RankedItemId::Statement(sid_b));
        assert_eq!(c_sb.item_id, u128::from_be_bytes(sid_b.to_bytes()));
        assert!(
            c_sb.text.is_empty(),
            "foreign statement label must be walled, got {:?}",
            c_sb.text
        );
        // Specifically: none of B's subject / object appears anywhere.
        assert!(!c_sb.text.contains("Bob") && !c_sb.text.contains("cricket"));
        let c_rb = render(RankedItemId::Relation(rid_b));
        assert_eq!(c_rb.item_id, u128::from_be_bytes(rid_b.to_bytes()));
        assert!(
            c_rb.text.is_empty(),
            "foreign relation label must be walled, got {:?}",
            c_rb.text
        );
    }

    // ── T2: trace statement-text session wall ───────────────────────────────
    //
    // Session is a grouping column INSIDE the `(namespace, space)` tenant
    // wall, so two of a caller's own statements can belong to different
    // conversations. The trace renders a statement's full subject-predicate-
    // object text, and a lane that does not narrow on session puts its
    // tenant's other conversations into the pre-fusion set. These pin the
    // disclosure rule: the candidate stays listed (the trace is an honest
    // account of what the lane admitted) and only the text is withheld.

    /// Three statements in ONE scope, in sessions 7, 9 and the default (0),
    /// distinguishable only by their session column.
    #[allow(clippy::type_complexity)]
    fn sessioned_statement_trace_fixture() -> (
        tempfile::TempDir,
        brain_metadata::MetadataDb,
        brain_metadata::RowScope,
        brain_core::StatementId, // session 7
        brain_core::StatementId, // session 9
        brain_core::StatementId, // session 0 (carries no session)
    ) {
        use brain_core::{
            Entity, EntityType, EvidenceRef, SessionId, Statement, StatementKind, StatementObject,
            StatementValue,
        };
        let dir = tempfile::tempdir().unwrap();
        let db = brain_metadata::MetadataDb::open(dir.path().join("m.redb")).unwrap();
        let scope =
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16]);
        let subject = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &Entity::new_active(
                subject,
                EntityType::PERSON_ID,
                "Alice".into(),
                "Alice".into(),
                1,
            ),
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        let pid = brain_metadata::schema::predicate::predicate_intern_or_get(
            &wtxn,
            DeclScope::base("test"),
            "plays",
            0,
            1,
        )
        .unwrap();
        let mut ids = Vec::new();
        for (session, obj) in [(7u64, "soccer"), (9u64, "cricket"), (0u64, "chess")] {
            let st = Statement::new_root(
                brain_core::StatementId::new(),
                StatementKind::Fact,
                brain_core::SubjectRef::Entity(subject),
                pid,
                StatementObject::Value(StatementValue::Text(obj.into())),
                brain_core::Polarity::Affirmed,
                brain_core::TrustTier::Asserted,
                brain_core::WriterChannel::first_party(1),
                0.9,
                EvidenceRef::default(),
                brain_core::ExtractorId::from(0),
                1,
                1,
            );
            brain_metadata::statement::crud::statement_create(
                &wtxn,
                scope,
                SessionId::from(session),
                &st,
                1,
            )
            .unwrap();
            ids.push(st.id);
        }
        wtxn.commit().unwrap();
        (dir, db, scope, ids[0], ids[1], ids[2])
    }

    #[test]
    fn trace_statement_text_stays_inside_the_asked_session() {
        let (_dir, db, scope, s7, s9, s0) = sessioned_statement_trace_fixture();
        let rtxn = db.read_txn().unwrap();
        let empty_texts: HashMap<MemoryId, String> = HashMap::new();
        let render = |sessions: Option<&[u64]>, sid: brain_core::StatementId| {
            candidate_from_ranked(
                Some(&rtxn),
                Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
                scope,
                sessions,
                &RankedItemId::Statement(sid),
                0.5,
                &empty_texts,
            )
        };

        // Scoped to session 7: only session 7's text renders.
        let c7 = render(Some(&[7]), s7);
        assert_eq!(
            c7.text, "Alice test:plays soccer",
            "the asked session's statement renders in full"
        );
        for (sid, label) in [(s9, "session 9"), (s0, "the default session")] {
            let c = render(Some(&[7]), sid);
            assert_eq!(
                c.item_id,
                u128::from_be_bytes(sid.to_bytes()),
                "{label}'s candidate stays listed"
            );
            assert!(
                c.text.is_empty(),
                "{label}'s text must not cross into a session-7 trace, got {:?}",
                c.text
            );
        }
        // Two sessions asked, both render; the third still does not.
        assert!(!render(Some(&[7, 9]), s7).text.is_empty());
        assert!(!render(Some(&[7, 9]), s9).text.is_empty());
        assert!(render(Some(&[7, 9]), s0).text.is_empty());
    }

    #[test]
    fn trace_default_session_is_selectable_not_a_wildcard() {
        let (_dir, db, scope, s7, s9, s0) = sessioned_statement_trace_fixture();
        let rtxn = db.read_txn().unwrap();
        let empty_texts: HashMap<MemoryId, String> = HashMap::new();
        let render = |sessions: Option<&[u64]>, sid: brain_core::StatementId| {
            candidate_from_ranked(
                Some(&rtxn),
                Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
                scope,
                sessions,
                &RankedItemId::Statement(sid),
                0.5,
                &empty_texts,
            )
        };

        // Asking for session 0 selects the statements carrying no session, and
        // nothing else.
        assert_eq!(render(Some(&[0]), s0).text, "Alice test:plays chess");
        assert!(render(Some(&[0]), s7).text.is_empty());
        assert!(render(Some(&[0]), s9).text.is_empty());

        // No filter discloses every session in the caller's own scope.
        for sid in [s7, s9, s0] {
            assert!(
                !render(None, sid).text.is_empty(),
                "an unfiltered trace discloses every session in the caller's scope"
            );
        }

        // A session nobody wrote to discloses nothing, and reports no error.
        for sid in [s7, s9, s0] {
            assert!(render(Some(&[999]), sid).text.is_empty());
        }
    }

    #[test]
    fn trace_session_wall_never_widens_the_tenant_wall() {
        // Session scoping narrows WITHIN `(namespace, space)`; it never admits
        // another tenant's statement, whatever session that statement carries.
        let (_dir, db, scope_a, _scope_b, .., sid_b, _, _) = scoped_trace_fixture();
        let rtxn = db.read_txn().unwrap();
        let empty_texts: HashMap<MemoryId, String> = HashMap::new();
        for sessions in [None, Some(&[0u64][..]), Some(&[7u64][..])] {
            let c = candidate_from_ranked(
                Some(&rtxn),
                Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
                scope_a,
                sessions,
                &RankedItemId::Statement(sid_b),
                0.5,
                &empty_texts,
            );
            assert!(
                c.text.is_empty(),
                "a foreign tenant's statement stays walled for {sessions:?}"
            );
        }
    }

    #[test]
    fn candidate_from_ranked_memory_renders_only_walled_map() {
        // The memory scope wall lives in `fetch_candidate_texts` (which only
        // populates the map for in-scope rows). At the render boundary a memory
        // whose id is absent from the map (foreign, missing, or tombstoned since
        // fusion) must therefore render with no text.
        let mid_in = MemoryId::pack(1, 7, 1);
        let mid_out = MemoryId::pack(1, 8, 1);
        let mut texts: HashMap<MemoryId, String> = HashMap::new();
        texts.insert(mid_in, "in-scope body".to_string());
        let scope =
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16]);

        let c_in = candidate_from_ranked(
            None,
            None,
            scope,
            None,
            &RankedItemId::Memory(mid_in),
            0.5,
            &texts,
        );
        assert_eq!(c_in.text, "in-scope body");
        let c_out = candidate_from_ranked(
            None,
            None,
            scope,
            None,
            &RankedItemId::Memory(mid_out),
            0.5,
            &texts,
        );
        assert_eq!(c_out.item_id, mid_out.raw());
        assert!(
            c_out.text.is_empty(),
            "a memory absent from the walled map renders no text"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn fetch_candidate_texts_walls_foreign_space_memory() {
        use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_index::{IndexParams, SharedHnsw};
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        use brain_metadata::tables::text::TEXTS_TABLE;
        use brain_metadata::MetadataDb;
        use std::sync::Arc;

        struct ZeroDispatcher;
        impl brain_embed::Dispatcher for ZeroDispatcher {
            fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; brain_embed::VECTOR_DIM]) })
            }
            fn embed_batch<'a>(
                &'a self,
                texts: &'a [&'a str],
            ) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move {
                    Ok(texts
                        .iter()
                        .map(|_| [0.0; brain_embed::VECTOR_DIM])
                        .collect())
                })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xAB; 16]
            }
        }

        let tempdir = tempfile::tempdir().unwrap();
        let metadata: Arc<MetadataDb> =
            Arc::new(MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap());
        // Key material is addressed by the namespace NAME, so a namespace with
        // no registry row opens keyless and seals nothing. The caller is the
        // system tenant, whose row every store carries; the foreign tenant is
        // interned under its own name and holds the id the registry allocates
        // it.
        let foreign_ns = {
            let wtxn = metadata.write_txn().unwrap();
            let id =
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, "bob-tenant", 1).unwrap();
            wtxn.commit().unwrap();
            id
        };
        assert_ne!(
            foreign_ns,
            NamespaceId::SYSTEM,
            "the foreign tenant must be a second namespace, or the wall is between a space \
             and itself",
        );
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let executor = crate::test_support::keyed_executor_for_tests(
            Arc::new(ZeroDispatcher) as Arc<dyn brain_embed::Dispatcher>,
            shared,
            hnsw_writer,
            metadata.clone(),
            tempdir.path(),
        );
        let ctx = crate::test_support::ops_context_for_tests(executor, tempdir.path());

        // Scope A is the caller; scope B is a foreign space in a different
        // namespace. Seed one memory + text row in each.
        let space_a = SpaceId::from([0xA1; 16]);
        let space_b = SpaceId::from([0xB2; 16]);
        let mid_a = MemoryId::pack(1, 7, 1);
        let mid_b = MemoryId::pack(1, 8, 1);
        // Each row goes into ITS OWN namespace's store, which is where the
        // read under test resolves it. Seeding the shard store leaves both
        // rows in a file `fetch_candidate_texts` never opens, and the wall
        // then looks like it holds for a reason it does not.
        for (ns, space, mid, body) in [
            (NamespaceId::SYSTEM, space_a, mid_a, "alice private note"),
            (foreign_ns, space_b, mid_b, "bob private note"),
        ] {
            let store = crate::test_support::tenant_store_for(&ctx, ns);
            let wtxn = store.write_txn().unwrap();
            {
                let mut mt = wtxn.open_table(MEMORIES_TABLE).unwrap();
                let tt = wtxn.open_table(TEXTS_TABLE).unwrap();
                let m = MemoryMetadata::new_active(
                    mid,
                    ns,
                    space,
                    SessionId(0),
                    mid.slot(),
                    1,
                    None,
                    brain_core::TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0xAB; 16],
                    0.5,
                    body.len() as u32,
                    1_700_000_000_000_000_000,
                );
                mt.insert(&mid.to_be_bytes(), &m).unwrap();
                // Both tables closed: the payload seals against the memory
                // row, so it opens MEMORIES itself.
                drop(mt);
                drop(tt);
                brain_metadata::tables::memory_payload::put_text_self_scoped(
                    &wtxn,
                    store.subject_keys(),
                    mid,
                    body.as_bytes(),
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let scope_a = brain_metadata::RowScope::new(NamespaceId::SYSTEM, space_a);
        let ids: HashSet<MemoryId> = [mid_a, mid_b].into_iter().collect();
        let texts =
            fetch_candidate_texts(&ids, scope_a, brain_metadata::ScopeMode::Space, &ctx).unwrap();

        assert_eq!(
            texts.get(&mid_a).map(String::as_str),
            Some("alice private note"),
            "same-space memory text must be present in the trace"
        );
        assert!(
            !texts.contains_key(&mid_b),
            "foreign-space memory must be walled out of the trace text map"
        );
        // Belt-and-suspenders: B's body never appears in any value.
        assert!(texts.values().all(|t| !t.contains("bob")));
    }

    /// The knowledge space's text is readable under the fused mode and refused
    /// under the strict one.
    ///
    /// Text is sealed against the keying its OWN row implies, so this also
    /// proves the payload of a row in a space the caller is not acting in
    /// opens at all — the half of the fused read that the admission predicate
    /// alone does not answer.
    #[cfg(target_os = "linux")]
    #[test]
    fn fetch_candidate_texts_opens_the_knowledge_space_only_in_the_fused_mode() {
        use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_index::{IndexParams, SharedHnsw};
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        use brain_metadata::MetadataDb;
        use std::sync::Arc;

        struct ZeroDispatcher;
        impl brain_embed::Dispatcher for ZeroDispatcher {
            fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async move { Ok([0.0; brain_embed::VECTOR_DIM]) })
            }
            fn embed_batch<'a>(
                &'a self,
                texts: &'a [&'a str],
            ) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move {
                    Ok(texts
                        .iter()
                        .map(|_| [0.0; brain_embed::VECTOR_DIM])
                        .collect())
                })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0xAB; 16]
            }
        }

        let tempdir = tempfile::tempdir().unwrap();
        let metadata: Arc<MetadataDb> =
            Arc::new(MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap());
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let executor = crate::test_support::keyed_executor_for_tests(
            Arc::new(ZeroDispatcher) as Arc<dyn brain_embed::Dispatcher>,
            shared,
            hnsw_writer,
            metadata.clone(),
            tempdir.path(),
        );
        let ctx = crate::test_support::ops_context_for_tests(executor, tempdir.path());

        let ns = NamespaceId::SYSTEM;
        let own = SpaceId::from([0xA1; 16]);
        let knowledge = SpaceId::from(brain_metadata::knowledge_space(ns.raw()));
        let sibling = SpaceId::from([0xC3; 16]);
        let mid_own = MemoryId::pack(0, 7, 1);
        let mid_kb = MemoryId::pack(0, 8, 1);
        let mid_sibling = MemoryId::pack(0, 9, 1);

        let store = crate::test_support::tenant_store_for(&ctx, ns);
        for (space, mid, body) in [
            (own, mid_own, "this app's own note"),
            (knowledge, mid_kb, "the tenant-wide note"),
            (sibling, mid_sibling, "another app's note"),
        ] {
            let wtxn = store.write_txn().unwrap();
            {
                let mut mt = wtxn.open_table(MEMORIES_TABLE).unwrap();
                let m = MemoryMetadata::new_active(
                    mid,
                    ns,
                    space,
                    SessionId(0),
                    mid.slot(),
                    1,
                    None,
                    brain_core::TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0xAB; 16],
                    0.5,
                    body.len() as u32,
                    1_700_000_000_000_000_000,
                );
                mt.insert(&mid.to_be_bytes(), &m).unwrap();
                drop(mt);
                brain_metadata::tables::memory_payload::put_text_self_scoped(
                    &wtxn,
                    store.subject_keys(),
                    mid,
                    body.as_bytes(),
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let scope = brain_metadata::RowScope::new(ns, own);
        let ids: HashSet<MemoryId> = [mid_own, mid_kb, mid_sibling].into_iter().collect();

        let fused = fetch_candidate_texts(
            &ids,
            scope,
            brain_metadata::ScopeMode::SpaceAndKnowledge,
            &ctx,
        )
        .unwrap();
        assert_eq!(
            fused.get(&mid_own).map(String::as_str),
            Some("this app's own note")
        );
        assert_eq!(
            fused.get(&mid_kb).map(String::as_str),
            Some("the tenant-wide note"),
            "the knowledge space's text must open under the fused read",
        );
        assert!(
            !fused.contains_key(&mid_sibling),
            "a sibling app space is not the knowledge space and must stay walled out",
        );

        let strict =
            fetch_candidate_texts(&ids, scope, brain_metadata::ScopeMode::Space, &ctx).unwrap();
        assert_eq!(
            strict.get(&mid_own).map(String::as_str),
            Some("this app's own note")
        );
        assert!(
            !strict.contains_key(&mid_kb),
            "the strict mode must refuse the knowledge space",
        );
        assert!(!strict.contains_key(&mid_sibling));
    }

    // ── R4: in-txn read-your-writes confidence semantics ────────────────────

    #[test]
    fn pending_confidence_gate_matches_committed_salience_semantics() {
        // Committed path gates memory hits by `salience >= confidence_min`
        // (brain-planner `filter_confidence`). The overlay must agree: filter
        // pending hits by salience, never cosine.
        //
        // High salience, LOW cosine → committed KEEPS it (salience-based), so the
        // overlay must keep it too. A cosine floor would have wrongly dropped it.
        assert!(pending_clears_confidence(0.9, 0.5));
        // Low salience, (any) cosine → committed DROPS it; overlay must drop it.
        assert!(!pending_clears_confidence(0.3, 0.5));
        // Exactly at the floor is kept (>=), matching committed.
        assert!(pending_clears_confidence(0.5, 0.5));
        // Zero threshold admits everything (committed leaves confidence_min unset).
        assert!(pending_clears_confidence(0.0, 0.0));
    }
}

#[cfg(test)]
mod stale_flag_tests {
    use super::stale_evidence_flag;
    use brain_metadata::tables::memory::flags::{ACTIVE, STALE};

    #[test]
    fn the_stale_flag_is_the_read_time_verdict() {
        assert_eq!(stale_evidence_flag(ACTIVE, true), ACTIVE | STALE);
        assert_eq!(stale_evidence_flag(ACTIVE | STALE, false), ACTIVE);
        assert_eq!(stale_evidence_flag(ACTIVE, false), ACTIVE);
    }
}
