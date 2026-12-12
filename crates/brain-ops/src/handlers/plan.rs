//! PLAN handler.
//!
//! Wires the planner + the bi-BFS path executor through the
//! dispatcher and projects a `PathStream` (the executor's per-path
//! frames plus a terminal summary) into a sequence of wire
//! `PlanResponseFrame`s.
//!
//! One mid-stream frame per scored path (top-N after sort + truncate)
//! followed by a single terminal frame carrying the `plan_status`. The
//! terminal frame has `is_final = true`; mid-stream frames have
//! `is_final = false` and `plan_status = None`. An empty path stream
//! (no path found, base set empty, etc.) is surfaced as a single
//! terminal frame — clients still see exactly one final frame
//! regardless of how much the executor produced.

use std::collections::{HashMap, HashSet};

use brain_core::{EdgeKind, MemoryId};
use brain_metadata::TextReader;
use brain_planner::executor::{path_stream, QueryInterrupted, ResidentReasoning};
use brain_planner::{
    execute_path_stream, plan_path_inner, Path, PathFrame, PathStream, PathStreamTerminal,
    PlanExecutionMetadata, PlanStatus, PlanTraceDirection as InternalPlanTraceDirection,
    PlanTraceMeetingPoint as InternalPlanTraceMeetingPoint, PlanTraceNode as InternalPlanTraceNode,
};
use brain_planner::{ExecError, PathPlan};
use brain_protocol::envelope::request::{PlanRequest, PlanState};
use brain_protocol::envelope::response::{
    PlanResponseFrame, PlanStatus as WirePlanStatus, PlanStep, PlanTrace,
    PlanTraceDirection as WirePlanTraceDirection, PlanTraceMeetingPoint, PlanTraceNode,
    TransitionKind,
};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::query_cues::{prepare_query_cues, prepare_space_query_cues, CuePreparation};
use crate::state::txn_lens::{build_executor_with_lens, validate_lens};
use crate::RequestCaller;

use super::limits::{check_byte_len, check_entry_count, REASONING_TEXT_MAX_BYTES};
use super::query::MAX_SESSION_FILTER;

pub async fn handle_plan(
    req: PlanRequest,
    ctx: &OpsContext,
) -> Result<Vec<PlanResponseFrame>, OpError> {
    let (mut plan, trace_requested) = prepare_plan(&req, ctx)?;
    let texts: Vec<&str> = [&plan.start, &plan.goal]
        .into_iter()
        .filter_map(|state| match state {
            PlanState::ByText(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    validate_lens(ctx, req.txn_id)?;
    let prepared = prepare_query_cues(ctx, &texts, &mut plan.budget.max_wall_time_ms).await?;
    let stream = match prepared {
        CuePreparation::BudgetExhausted => budget_exhausted(),
        CuePreparation::Ready(cues) => {
            let exec_ctx = build_executor_with_lens(ctx, req.txn_id)?.with_query_cues(cues);
            execute_path_stream(plan, &exec_ctx, trace_requested).await?
        }
    };

    render(stream, |ids| fetch_trace_texts(ids, ctx))
}

fn prepare_plan(req: &PlanRequest, ctx: &OpsContext) -> Result<(PathPlan, bool), OpError> {
    for (field, state) in [("start", &req.start), ("goal", &req.goal)] {
        if let PlanState::ByText(text) = state {
            check_byte_len(field, text.len(), REASONING_TEXT_MAX_BYTES)?;
        }
    }
    if let Some(session_filter) = &req.session_filter {
        check_entry_count("session_filter", session_filter.len(), MAX_SESSION_FILTER)?;
    }

    let trace_requested = req.trace;
    let plan = plan_path_inner(req, &ctx.planner_ctx)?;

    Ok((plan, trace_requested))
}

pub struct PreparedPlan {
    plan: PathPlan,
    trace: bool,
    cues: CuePreparation,
}

impl PreparedPlan {
    pub async fn prepare(
        req: &PlanRequest,
        caller: &RequestCaller,
        ctx: &OpsContext,
        deadline_at: std::time::Instant,
    ) -> Result<Self, OpError> {
        let (mut plan, trace) = prepare_plan(req, ctx)?;
        let texts: Vec<&str> = [&plan.start, &plan.goal]
            .into_iter()
            .filter_map(|state| match state {
                PlanState::ByText(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();

        let wall = &mut plan.budget.max_wall_time_ms;
        *wall = (*wall).min(
            u32::try_from(
                deadline_at
                    .saturating_duration_since(std::time::Instant::now())
                    .as_millis(),
            )
            .unwrap_or(u32::MAX),
        );
        let cues = prepare_space_query_cues(ctx, caller, &texts, wall).await?;
        Ok(Self { plan, trace, cues })
    }

    pub fn execute(
        self,
        records: &brain_planner::executor::ResidentSpaceRead,
        keys: &brain_metadata::GenerationReadKeys,
        overlay: Option<&brain_planner::TxnSnapshot>,
        deadline: &brain_planner::executor::QueryDeadline,
    ) -> Result<Vec<PlanResponseFrame>, OpError> {
        let CuePreparation::Ready(cues) = self.cues else {
            return Self::timeout();
        };
        let result =
            ResidentReasoning::with_snapshot(records, keys, &cues, overlay, deadline, |reader| {
                let stream = path_stream(self.plan, reader, self.trace)?;
                render(stream, |ids| read_trace_texts(ids, &reader.text_reader()?))
            });
        match result {
            Err(OpError::ExecError(
                ExecError::ReasoningBudget
                | ExecError::ReasoningInterrupted(QueryInterrupted::Deadline),
            )) => Self::timeout(),
            Err(OpError::ExecError(ExecError::ReasoningInterrupted(cause))) => {
                Err(OpError::RecallInterrupted(cause))
            }
            result => result,
        }
    }

    fn timeout() -> Result<Vec<PlanResponseFrame>, OpError> {
        render(budget_exhausted(), |_| Ok(HashMap::new()))
    }
}

fn budget_exhausted() -> PathStream {
    PathStream {
        paths: Vec::new(),
        terminal: PathStreamTerminal {
            status: PlanStatus::BudgetExhausted,
            paths_emitted: 0,
            trace: None,
        },
    }
}

fn render(
    stream: PathStream,

    read_texts: impl FnOnce(&HashSet<MemoryId>) -> Result<HashMap<MemoryId, String>, OpError>,
) -> Result<Vec<PlanResponseFrame>, OpError> {
    let mut frames: Vec<PlanResponseFrame> = Vec::with_capacity(stream.paths.len() + 1);
    for path_frame in stream.paths {
        frames.push(path_frame_to_wire(path_frame));
    }
    // Terminal frame — always emitted, regardless of how many paths
    // the stream produced. Carries the aggregate status and marks
    // end-of-stream, plus the full per-stage trace when the caller
    // requested `trace = true`.
    let trace = match stream.terminal.trace {
        Some(t) => Some(build_plan_trace(t, read_texts)?),
        None => None,
    };
    frames.push(PlanResponseFrame {
        steps: Vec::new(),
        is_final: true,
        plan_status: Some(to_wire_status(stream.terminal.status)),
        trace,
    });
    Ok(frames)
}

fn path_frame_to_wire(frame: PathFrame) -> PlanResponseFrame {
    PlanResponseFrame {
        steps: path_to_steps(&frame.path),
        is_final: false,
        plan_status: None,
        trace: None,
    }
}

fn to_wire_status(s: PlanStatus) -> WirePlanStatus {
    match s {
        PlanStatus::GoalReached => WirePlanStatus::GoalReached,
        PlanStatus::BudgetExhausted => WirePlanStatus::BudgetExhausted,
        PlanStatus::NoPathFound => WirePlanStatus::NoPathFound,
        // The wire enum has no `Timeout` variant — surface a wall-time
        // stop as BudgetExhausted. A future wire revision can add
        // the variant.
        PlanStatus::Timeout => WirePlanStatus::BudgetExhausted,
    }
}

fn path_to_steps(path: &Path) -> Vec<PlanStep> {
    let n = path.nodes.len();
    path.nodes
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let transition_kind = if i == 0 {
                TransitionKind::Initial
            } else {
                edge_to_transition(path.edges[i - 1])
            };
            #[allow(clippy::cast_precision_loss)]
            let estimated_distance_to_goal = (n - 1 - i) as f32;
            PlanStep {
                step_index: u32::try_from(i).unwrap_or(u32::MAX),
                memory_id: (*id).into(),
                text: path.node_text.get(i).cloned().unwrap_or_default(),
                transition_kind,
                confidence: path.score,
                estimated_distance_to_goal,
            }
        })
        .collect()
}

fn edge_to_transition(kind: EdgeKind) -> TransitionKind {
    match kind {
        EdgeKind::Caused => TransitionKind::Causal,
        EdgeKind::FollowedBy => TransitionKind::Temporal,
        EdgeKind::SimilarTo => TransitionKind::Similarity,
        other => TransitionKind::Other(format!("{other:?}")),
    }
}

// ---------------------------------------------------------------------------
// Trace bridging: internal `brain_planner::PlanExecutionMetadata` → wire
// `PlanTrace`.
// ---------------------------------------------------------------------------

/// Structure the executor's internal BFS trace into the wire `PlanTrace` a
/// `trace = true` caller receives. The internal types carry no text at all
/// (id/score-only captures) — every explored node and meeting point needs a
/// batched text fetch here, mirroring `handlers/recall.rs`'s
/// `fetch_candidate_texts` pattern.
fn build_plan_trace(
    meta: PlanExecutionMetadata,
    read_texts: impl FnOnce(&HashSet<MemoryId>) -> Result<HashMap<MemoryId, String>, OpError>,
) -> Result<PlanTrace, OpError> {
    let PlanExecutionMetadata {
        explored,
        meeting_points,
    } = meta;

    let mut ids: HashSet<MemoryId> = HashSet::with_capacity(explored.len() + meeting_points.len());
    for n in &explored {
        ids.insert(n.memory_id);
    }
    for m in &meeting_points {
        ids.insert(m.memory_id);
    }
    let texts = read_texts(&ids)?;
    let text_of = |id: MemoryId| texts.get(&id).cloned().unwrap_or_default();

    let explored_wire = explored
        .into_iter()
        .map(|n| node_to_wire(n, &text_of))
        .collect();
    let meeting_points_wire = meeting_points
        .into_iter()
        .map(|m| meeting_point_to_wire(m, &text_of))
        .collect();

    Ok(PlanTrace {
        explored: explored_wire,
        meeting_points: meeting_points_wire,
    })
}

fn node_to_wire(n: InternalPlanTraceNode, text_of: &impl Fn(MemoryId) -> String) -> PlanTraceNode {
    PlanTraceNode {
        memory_id: n.memory_id.raw(),
        text: text_of(n.memory_id),
        direction: direction_to_wire(n.direction),
        depth: u32::try_from(n.depth).unwrap_or(u32::MAX),
        // The wire field is named `parent_edge` but carries the parent
        // NODE's id (not the edge kind) — see `PlanTraceNode::parent_id`
        // on the internal side for the field this maps from.
        parent_edge: n.parent_id.map(MemoryId::raw),
        alignment_score: n.alignment_score,
    }
}

fn direction_to_wire(d: InternalPlanTraceDirection) -> WirePlanTraceDirection {
    match d {
        InternalPlanTraceDirection::Forward => WirePlanTraceDirection::Forward,
        InternalPlanTraceDirection::Backward => WirePlanTraceDirection::Backward,
    }
}

fn meeting_point_to_wire(
    m: InternalPlanTraceMeetingPoint,
    text_of: &impl Fn(MemoryId) -> String,
) -> PlanTraceMeetingPoint {
    PlanTraceMeetingPoint {
        memory_id: m.memory_id.raw(),
        text: text_of(m.memory_id),
        included_in_result: m.included_in_result,
    }
}

/// Fetch stored text for a set of memory ids in one batched redb read,
/// mirroring `handlers/recall.rs`'s `fetch_candidate_texts`. A
/// missing/tombstoned-since-trace row maps to an empty string rather than a
/// fatal error: an observability payload losing one candidate's text is not
/// the same failure class as a missing final answer row.
fn fetch_trace_texts(
    ids: &HashSet<MemoryId>,
    ctx: &OpsContext,
) -> Result<HashMap<MemoryId, String>, OpError> {
    if ids.is_empty() {
        return Ok(HashMap::new());
    }
    let store = ctx.executor.tenant_store()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("plan trace read_txn: {e}")))?;
    let texts = TextReader::open(&rtxn, store.subject_keys(), ctx.executor.caller_scope())
        .map_err(|e| OpError::Internal(format!("plan trace open texts: {e}")))?;

    read_trace_texts(ids, &texts)
}

fn read_trace_texts(
    ids: &HashSet<MemoryId>,
    texts: &TextReader<'_>,
) -> Result<HashMap<MemoryId, String>, OpError> {
    let mut out = HashMap::with_capacity(ids.len());
    for &id in ids {
        // A memory with no text row renders with an empty body, as before. A
        // text that exists and does not open fails the trace: an
        // observability payload that silently blanks exactly the memories a
        // destroyed key covers is the shape this seal exists to prevent.
        let text = texts
            .get_string(id)
            .map_err(|e| OpError::Internal(format!("plan trace text unreadable: {e}")))?
            .unwrap_or_default();
        out.insert(id, text);
    }
    Ok(out)
}
