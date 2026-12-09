//! `execute_path` — bidirectional-BFS executor for the PLAN
//! cognitive operation.
//!
//! Steps:
//!
//! 1. **Endpoint resolution.** `PlanState::ByMemoryId` is used
//!    directly. `PlanState::ByText` runs a small ANN search against
//!    the index to anchor the endpoint at the K nearest memories.
//! 2. **Bidirectional BFS.** Alternately expand the smaller frontier
//!    by one hop, scanning `edges_out` (forward) or `edges_in`
//!    (backward) filtered to the plan's `edge_kinds`. Stop on
//!    intersection or budget exhaustion.
//! 3. **Path scoring.**
//!    `score = length × edge_weight × salience` (geometric mean for
//!    edge-weight and salience).
//! 4. **Truncate** to `scoring.top_n` and return.

use redb::ReadableTable;
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

use brain_core::{EdgeKind, MemoryId};
use brain_embed::VECTOR_DIM;
use brain_index::{
    RankedItemId, SemanticFilters, SemanticFiltersConfigSlot, SemanticQuery,
    SemanticRetrieverConfig, SemanticScope,
};
use brain_metadata::tables::edge::{list_memory_edges_from, list_memory_edges_to};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::TextReader;
use brain_protocol::envelope::request::PlanState;

use crate::plan::common::SessionScope;
use crate::plan::path::PathPlan;
use crate::vsa::{cosine_to_centroid, semantic_centroid};

use super::context::ExecutorContext;
use super::error::ExecError;
use super::result::{
    Path, PathFrame, PathResult, PathStream, PathStreamTerminal, PlanExecutionMetadata, PlanStatus,
    PlanTraceDirection, PlanTraceMeetingPoint, PlanTraceNode,
};

const ENDPOINT_RECALL_K: usize = 5;
const ENDPOINT_RECALL_EF: usize = 32;

/// Score every candidate path produced by the bi-BFS, then emit them
/// one frame at a time in score-descending order followed by a
/// terminal summary. This is the streaming entrypoint the wire
/// handler drives; `execute_path` is the aggregate convenience.
///
/// Truncation to `scoring.top_n` still applies — the stream caps at
/// that count regardless of how many meeting points the BFS found.
///
/// `trace` mirrors RECALL's `trace_detail` / REASON's `trace`: `false`
/// (the default) is the fast path, byte-for-byte unchanged from
/// before full-detail tracing existed. `true` additionally populates
/// `PathStreamTerminal.trace` with the full per-stage BFS detail (see
/// [`PlanExecutionMetadata`]).
pub async fn execute_path_stream(
    plan: PathPlan,
    ctx: &ExecutorContext,
    trace: bool,
) -> Result<PathStream, ExecError> {
    let top_n = plan.scoring.top_n.max(1);
    let result = execute_path(plan, ctx, trace).await?;
    let paths_emitted = u32::try_from(result.paths.len().min(top_n)).unwrap_or(u32::MAX);
    let frames: Vec<PathFrame> = result
        .paths
        .into_iter()
        .take(top_n)
        .enumerate()
        .map(|(i, p)| PathFrame {
            path_index: u32::try_from(i).unwrap_or(u32::MAX),
            path: p,
        })
        .collect();
    Ok(PathStream {
        paths: frames,
        terminal: PathStreamTerminal {
            status: result.status,
            paths_emitted,
            trace: result.trace,
        },
    })
}

/// `trace` gates the opt-in full-detail trace (see
/// [`PlanExecutionMetadata`]): `false` is today's behavior with zero
/// extra capture or allocation; `true` additionally populates
/// `PathResult.trace` with the full BFS visited-map contents and
/// meeting-point cap detail.
pub async fn execute_path(
    plan: PathPlan,
    ctx: &ExecutorContext,
    trace: bool,
) -> Result<PathResult, ExecError> {
    // 1. Resolve endpoints. ByMemoryId is direct; ByText runs a
    //    small ANN search; ByVector isn't wired yet.
    //    Each side resolves to a ranked candidate list; the two lists are
    //    then made disjoint (see `disjoint_endpoints`) so the start and goal
    //    anchors never collapse onto each other just because the ANN
    //    neighbourhoods of two different cues overlap.
    let (starts, goals) = disjoint_endpoints(
        resolve_endpoint(&plan.start, &plan.session_scope, ctx)?,
        resolve_endpoint(&plan.goal, &plan.session_scope, ctx)?,
    );

    if starts.is_empty() || goals.is_empty() {
        return Ok(PathResult {
            paths: Vec::new(),
            status: PlanStatus::NoPathFound,
            trace: None,
        });
    }

    // Consensus direction across the goal-side endpoint memories. The
    // forward BFS sorts each frontier's neighbours by cosine alignment
    // to this centroid so the budget is spent on goal-proximate paths
    // first. `None` whenever we can't reliably read the relevant text
    // (missing rows, empty endpoint sets, embed failures); BFS then
    // falls back to its native insertion order.
    let goal_centroid = build_endpoint_centroid(&plan.goal, &goals, ctx);

    // 2. Bi-BFS along the configured edge kinds.
    let edge_kinds: HashSet<EdgeKind> = plan.traversal.edge_kinds.iter().copied().collect();
    let bfs = run_bidirectional_bfs(
        &starts,
        &goals,
        plan.traversal.max_depth,
        &edge_kinds,
        plan.budget.max_branches_explored as usize,
        plan.budget.max_wall_time_ms as u64,
        plan.traversal.max_paths,
        goal_centroid.as_ref(),
        &plan.session_scope,
        ctx,
        trace,
    )?;

    if bfs.paths.is_empty() {
        return Ok(PathResult {
            paths: Vec::new(),
            status: bfs.status,
            trace: bfs.trace,
        });
    }

    // 3. Hydrate node metadata (salience + text for the wire frame).
    let mut paths = hydrate_paths(bfs.paths, ctx)?;

    // 4. Score + sort + truncate.
    for p in &mut paths {
        p.score = score_path(p, &plan.scoring);
    }
    paths.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    paths.truncate(plan.scoring.top_n.max(1));

    Ok(PathResult {
        paths,
        status: bfs.status,
        trace: bfs.trace,
    })
}

/// A committed or pending memory is evidence owned by the caller and by an
/// admitted session. Missing rows and in-flight deletions are not evidence.
/// Relation rows have no session and remain traversable between admitted memories.
pub fn memory_allowed(
    rtxn: &redb::ReadTransaction,
    ctx: &ExecutorContext,
    id: MemoryId,
    sessions: &SessionScope,
) -> Result<bool, ExecError> {
    if let Some(snap) = &ctx.txn {
        if snap.tombstoned.contains(&id) {
            return Ok(false);
        }
    }
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    let row = table
        .get(id.to_be_bytes())
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    if let Some(row) = row {
        let row = row.value();
        return Ok(row.namespace_id == ctx.caller_namespace.raw()
            && row.space_id_bytes == <[u8; 16]>::from(ctx.caller_space)
            && sessions.contains(row.session_id.into()));
    }
    Ok(ctx
        .txn
        .as_ref()
        .and_then(|snap| snap.pending_memories.get(&id))
        .is_some_and(|pending| sessions.contains(pending.session_id)))
}

/// Return up to `k` active memories admitted by the caller's evidence scope.
pub fn search_scoped_memories(
    ctx: &ExecutorContext,
    text: &str,
    sessions: &SessionScope,
    k: usize,
    ef: usize,
) -> Result<Vec<(MemoryId, f32)>, ExecError> {
    let semantic = ctx.semantic_retriever()?;
    let vector = ctx.query_cue(text)?;
    let tombstoned = ctx.txn.as_ref().map(|snap| &snap.tombstoned);
    let config = SemanticRetrieverConfig {
        top_k: k.saturating_add(tombstoned.map_or(0, |ids| ids.len())),
        ef_search: ef,
        similarity_threshold: -1.0,
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: ctx.caller_namespace.raw(),
            space_ids: vec![ctx.caller_space],
            session_ids: sessions.0.iter().map(|session| session.0).collect(),
            include_tombstoned: false,
            ..Default::default()
        }),
        ..Default::default()
    };
    let hits = semantic
        .retrieve(
            &SemanticQuery::Vector(Box::new(vector)),
            SemanticScope::Memory,
            &config,
            ctx.space_vectors.as_deref(),
        )
        .map_err(|cause| ExecError::IndexSearchFailed(cause.to_string()))?;
    Ok(hits
        .into_iter()
        .filter_map(|hit| match hit.id {
            RankedItemId::Memory(id) if !tombstoned.is_some_and(|ids| ids.contains(&id)) => {
                Some((id, hit.score))
            }
            _ => None,
        })
        .take(k)
        .collect())
}

// ---------------------------------------------------------------------------
// Endpoint resolution.
// ---------------------------------------------------------------------------

/// Split the two ranked endpoint candidate lists into disjoint seed sets.
///
/// `ByText` endpoints anchor on the top-K ANN hits for their cue. In a small
/// (or topically tight) space those neighbourhoods overlap heavily — with two
/// memories total, BOTH memories are in the start set AND the goal set. The
/// BFS used to treat every overlapping id as a trivial `start == goal`
/// meeting point and emit one single-node path per overlap: the reported
/// symptom of a PLAN returning the goal memory and the start memory as two
/// "paths" of one step each (`step_index` 0, `Initial`, distance 0), in
/// score order rather than start → goal order.
///
/// Rules (each list is ranked best-first; its head is that side's anchor):
///
/// * If both anchors are the same memory, the endpoints genuinely resolve to
///   one memory — that id stays on both sides and the BFS reports the
///   one-node `start == goal` path. This is by design (e.g. PLAN from a
///   memory to a cue that best matches that same memory).
/// * Otherwise every id appears on exactly one side. A side's anchor is never
///   given away; any other shared id goes to the side it scored higher on
///   (ties to the start side).
///
/// `ByMemoryId` endpoints resolve to a single pinned id, which is by
/// definition that side's anchor.
fn disjoint_endpoints(
    starts: Vec<(MemoryId, f32)>,
    goals: Vec<(MemoryId, f32)>,
) -> (HashSet<MemoryId>, HashSet<MemoryId>) {
    let start_anchor = starts.first().map(|(id, _)| *id);
    let goal_anchor = goals.first().map(|(id, _)| *id);
    if start_anchor.is_some() && start_anchor == goal_anchor {
        // Same best memory on both sides: a genuine start == goal plan.
        let only: HashSet<MemoryId> = start_anchor.into_iter().collect();
        return (only.clone(), only);
    }
    let goal_scores: HashMap<MemoryId, f32> = goals.iter().copied().collect();
    let start_scores: HashMap<MemoryId, f32> = starts.iter().copied().collect();
    // An id shared by both lists belongs to the start side when it is the
    // start anchor, never when it is the goal anchor, and otherwise when it
    // scored at least as high against the start cue.
    let belongs_to_start = |id: MemoryId| -> bool {
        if Some(id) == start_anchor {
            return true;
        }
        if Some(id) == goal_anchor {
            return false;
        }
        match (start_scores.get(&id), goal_scores.get(&id)) {
            (Some(s), Some(g)) => s >= g,
            (Some(_), None) => true,
            _ => false,
        }
    };
    let start_set = starts
        .iter()
        .map(|(id, _)| *id)
        .filter(|id| !goal_scores.contains_key(id) || belongs_to_start(*id))
        .collect();
    let goal_set = goals
        .iter()
        .map(|(id, _)| *id)
        .filter(|id| !start_scores.contains_key(id) || !belongs_to_start(*id))
        .collect();
    (start_set, goal_set)
}

/// Resolve one endpoint to its ranked candidate list, best first.
/// `ByMemoryId` yields the single pinned id (score `1.0`); `ByText` yields
/// the in-scope ANN hits with their cosine scores, in the index's
/// descending order.
fn resolve_endpoint(
    state: &PlanState,
    sessions: &SessionScope,
    ctx: &ExecutorContext,
) -> Result<Vec<(MemoryId, f32)>, ExecError> {
    match state {
        PlanState::ByMemoryId(raw) => {
            let store = ctx.tenant_store()?;
            let rtxn = store
                .read_txn()
                .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
            let id = MemoryId::from(*raw);
            // Tombstoned starts and goals yield an empty endpoint set.
            if ctx.index.is_tombstoned(id) {
                return Ok(Vec::new());
            }
            // Tenant wall: the caller must not seed a traversal with another
            // tenant's memory id. The per-shard edge graph is tenant-blind at
            // the id level, so a foreign seed would let the BFS read a foreign
            // tenant's subgraph text. An out-of-scope (or missing) id yields an
            // empty endpoint — indistinguishable from tombstoned, so it leaks
            // nothing (not even existence).
            if !memory_allowed(&rtxn, ctx, id, sessions)? {
                return Ok(Vec::new());
            }
            Ok(vec![(id, 1.0)])
        }
        PlanState::ByText(text) => {
            search_scoped_memories(ctx, text, sessions, ENDPOINT_RECALL_K, ENDPOINT_RECALL_EF)
        }
        PlanState::ByVector { .. } => Err(ExecError::Unsupported(
            "PLAN endpoint ByVector — wire vector window not yet exposed to the executor",
        )),
    }
}

// ---------------------------------------------------------------------------
// Bidirectional BFS.
// ---------------------------------------------------------------------------

/// Parent-pointer entry. `parent = None` for the seed (frontier
/// origin); otherwise `(prev_node, edge_into_this_node, weight)`.
#[derive(Clone, Copy, Debug)]
struct Crumb {
    parent: Option<MemoryId>,
    edge: Option<EdgeKind>,
    edge_weight: f32,
    depth: usize,
}

struct BfsRaw {
    /// Each path is a `(nodes, edges, edge_weights)` chain from a
    /// start to a goal.
    paths: Vec<(Vec<MemoryId>, Vec<EdgeKind>, Vec<f32>)>,
    status: PlanStatus,
    /// Full-detail BFS trace. `Some` only when `trace = true` **and**
    /// the BFS actually ran (the trivial start == goal short-circuit
    /// below has nothing to trace); `None` otherwise.
    trace: Option<PlanExecutionMetadata>,
}

#[allow(clippy::too_many_arguments)]
fn run_bidirectional_bfs(
    starts: &HashSet<MemoryId>,
    goals: &HashSet<MemoryId>,
    max_depth: usize,
    edge_kinds: &HashSet<EdgeKind>,
    max_branches: usize,
    max_wall_time_ms: u64,
    max_paths: usize,
    goal_centroid: Option<&[f32; VECTOR_DIM]>,
    sessions: &SessionScope,
    ctx: &ExecutorContext,
    trace: bool,
) -> Result<BfsRaw, ExecError> {
    // Quick win: any start == any goal.
    let trivial: Vec<MemoryId> = starts.intersection(goals).copied().collect();
    if !trivial.is_empty() {
        return Ok(BfsRaw {
            paths: trivial
                .into_iter()
                .map(|id| (vec![id], Vec::new(), Vec::new()))
                .collect(),
            status: PlanStatus::GoalReached,
            trace: None,
        });
    }

    let started = Instant::now();
    let wall_ms = max_wall_time_ms;
    let mut nodes_explored = 0usize;

    // Visited maps with parent pointers, one per side.
    let mut fwd: HashMap<MemoryId, Crumb> = HashMap::new();
    let mut bwd: HashMap<MemoryId, Crumb> = HashMap::new();
    let mut fwd_q: VecDeque<MemoryId> = VecDeque::new();
    let mut bwd_q: VecDeque<MemoryId> = VecDeque::new();

    for &s in starts {
        fwd.insert(
            s,
            Crumb {
                parent: None,
                edge: None,
                edge_weight: 1.0,
                depth: 0,
            },
        );
        fwd_q.push_back(s);
        nodes_explored += 1;
    }
    for &g in goals {
        bwd.insert(
            g,
            Crumb {
                parent: None,
                edge: None,
                edge_weight: 1.0,
                depth: 0,
            },
        );
        bwd_q.push_back(g);
        nodes_explored += 1;
    }

    let mut meeting_points: Vec<MemoryId> = Vec::new();
    let mut status = PlanStatus::NoPathFound;

    // Full-detail trace accumulators. Unused (never inserted into) on
    // the `trace = false` fast path, so the empty `HashMap`/`Vec`
    // allocate nothing.
    //
    // `alignment_scores` is filled by `order_by_goal_proximity` for
    // whichever forward-frontier neighbours it actually scores.
    // `trace_meeting_points` records every meeting point found,
    // including ones beyond `max_paths` that `meeting_points` (the
    // capped list driving the real `paths` result) never receives.
    let mut alignment_scores: HashMap<MemoryId, f32> = HashMap::new();
    let mut trace_meeting_points: Vec<(MemoryId, bool)> = Vec::new();

    // Open one read txn for the whole BFS — repeated `read_txn()` calls
    // are cheap but not free, and the BFS may do hundreds of lookups.
    let rtxn = ctx
        .tenant_store()?
        .read_txn()
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    // No edge tables to open: the convenience helpers take the read
    // txn directly and open the right table internally.

    // Alternate expansion of the smaller frontier until depth budget
    // is exhausted on both sides.
    while !fwd_q.is_empty() && !bwd_q.is_empty() {
        if started.elapsed().as_millis() as u64 > wall_ms {
            status = PlanStatus::Timeout;
            break;
        }
        if nodes_explored >= max_branches {
            status = PlanStatus::BudgetExhausted;
            break;
        }

        // Pick the smaller frontier; expand one BFS level.
        let expand_forward = fwd_q.len() <= bwd_q.len();
        let (queue, visited, other_visited, is_forward) = if expand_forward {
            (&mut fwd_q, &mut fwd, &bwd, true)
        } else {
            (&mut bwd_q, &mut bwd, &fwd, false)
        };

        let level_size = queue.len();
        for _ in 0..level_size {
            let node = match queue.pop_front() {
                Some(n) => n,
                None => break,
            };
            let crumb = visited[&node];
            if crumb.depth >= max_depth {
                continue;
            }

            // Fetch neighbours along this direction.
            let mut neighbours: Vec<(EdgeKind, MemoryId, f32)> = if is_forward {
                list_memory_edges_from(&rtxn, node, None, 0)
                    .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?
                    .rows
                    .into_iter()
                    .filter(|(k, _, _)| edge_kinds.contains(k))
                    .map(|(k, t, data)| (k, t, data.weight))
                    .collect()
            } else {
                list_memory_edges_to(&rtxn, node, None, 0)
                    .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?
                    .rows
                    .into_iter()
                    .filter(|(k, _, _)| edge_kinds.contains(k))
                    .map(|(k, s, data)| (k, s, data.weight))
                    .collect()
            };

            // Drop committed tombstoned memories from PLAN traversals.
            // In-flight tombstones are applied after pending links are added.
            neighbours.retain(|(_, other, _)| !ctx.index.is_tombstoned(*other));

            // Layer the txn snapshot on top: add pending links matching
            // this direction; remove pending unlinks.
            if let Some(snap) = &ctx.txn {
                if is_forward {
                    for (src, kind, tgt, w) in &snap.pending_links {
                        if *src == node && edge_kinds.contains(kind) {
                            neighbours.push((*kind, *tgt, *w));
                        }
                    }
                    neighbours.retain(|(k, t, _)| !snap.pending_unlinks.contains(&(node, *k, *t)));
                } else {
                    for (src, kind, tgt, w) in &snap.pending_links {
                        if *tgt == node && edge_kinds.contains(kind) {
                            neighbours.push((*kind, *src, *w));
                        }
                    }
                    neighbours.retain(|(k, s, _)| !snap.pending_unlinks.contains(&(*s, *k, node)));
                }
                // Drop in-flight tombstones (committed ones already
                // dropped above).
                neighbours.retain(|(_, other, _)| !snap.tombstoned.contains(other));
            }

            let mut scoped = Vec::with_capacity(neighbours.len());
            for neighbour in neighbours {
                if memory_allowed(&rtxn, ctx, neighbour.1, sessions)? {
                    scoped.push(neighbour);
                }
            }
            let mut neighbours = scoped;

            // Forward-frontier only: spend the budget on neighbours
            // whose stored vector aligns with the goal direction first.
            // The backward frontier is already at the goal; sorting it
            // by goal proximity is a no-op.
            if is_forward {
                neighbours = order_by_goal_proximity(
                    neighbours,
                    goal_centroid,
                    ctx,
                    if trace {
                        Some(&mut alignment_scores)
                    } else {
                        None
                    },
                );
            }

            for (kind, next, weight) in neighbours {
                if visited.contains_key(&next) {
                    continue; // already seen on this side → skip
                }
                visited.insert(
                    next,
                    Crumb {
                        parent: Some(node),
                        edge: Some(kind),
                        edge_weight: weight,
                        depth: crumb.depth + 1,
                    },
                );
                queue.push_back(next);
                nodes_explored += 1;

                // A meeting point is only a valid path when the stitched
                // chain fits the caller's step budget. Each side is
                // individually capped at `max_depth`, so without this
                // combined check a path of up to `2 × max_depth` hops
                // could be returned for a `max_steps = max_depth` request.
                let within_budget = other_visited
                    .get(&next)
                    .is_some_and(|other| crumb.depth + 1 + other.depth <= max_depth);
                if within_budget {
                    // Every meeting point beyond `max_paths` is
                    // silently dropped from `meeting_points` (and thus
                    // from `paths`) exactly as before — `included`
                    // captures that same cap decision. In full-detail
                    // mode we additionally keep looking past the cap
                    // (skip the early `break` below) so
                    // `trace_meeting_points` sees every meeting point
                    // this level actually finds.
                    let included = meeting_points.len() < max_paths;
                    if included {
                        meeting_points.push(next);
                    }
                    if trace {
                        trace_meeting_points.push((next, included));
                    }
                    if !trace && meeting_points.len() >= max_paths {
                        break;
                    }
                }

                if nodes_explored >= max_branches {
                    status = PlanStatus::BudgetExhausted;
                    break;
                }
            }
            if (!trace && meeting_points.len() >= max_paths) || status != PlanStatus::NoPathFound {
                break;
            }
        }

        if !meeting_points.is_empty() {
            status = PlanStatus::GoalReached;
            break;
        }
    }

    // Full-detail trace: snapshot every node in both visited maps, plus
    // the meeting points found (capped and dropped alike). Built after
    // the BFS loop so it reflects everything actually explored,
    // including the extra level-tail exploration `trace = true` didn't
    // cut short above.
    let trace_metadata = if trace {
        let mut explored = Vec::with_capacity(fwd.len() + bwd.len());
        for (&id, crumb) in &fwd {
            explored.push(PlanTraceNode {
                memory_id: id,
                direction: PlanTraceDirection::Forward,
                depth: crumb.depth,
                parent_edge: crumb.edge,
                parent_id: crumb.parent,
                alignment_score: alignment_scores.get(&id).copied(),
            });
        }
        for (&id, crumb) in &bwd {
            explored.push(PlanTraceNode {
                memory_id: id,
                direction: PlanTraceDirection::Backward,
                depth: crumb.depth,
                parent_edge: crumb.edge,
                parent_id: crumb.parent,
                // The goal-direction heuristic only ever sorts the
                // forward frontier (see `order_by_goal_proximity`'s
                // is_forward gate above) — backward nodes are never
                // scored against the goal centroid.
                alignment_score: None,
            });
        }
        let meeting_points = trace_meeting_points
            .into_iter()
            .map(|(memory_id, included_in_result)| PlanTraceMeetingPoint {
                memory_id,
                included_in_result,
            })
            .collect();
        Some(PlanExecutionMetadata {
            explored,
            meeting_points,
        })
    } else {
        None
    };

    // Reconstruct paths from each meeting point.
    let paths = meeting_points
        .into_iter()
        .filter_map(|m| reconstruct(m, &fwd, &bwd))
        .collect();

    Ok(BfsRaw {
        paths,
        status,
        trace: trace_metadata,
    })
}

/// Walk parent pointers from a meeting node out to the seeds on
/// both sides; stitch them into a forward-oriented
/// `(nodes, edges, edge_weights)` chain. Self-loops are impossible
/// because visited maps reject re-entry; we assert it anyway.
fn reconstruct(
    meet: MemoryId,
    fwd: &HashMap<MemoryId, Crumb>,
    bwd: &HashMap<MemoryId, Crumb>,
) -> Option<(Vec<MemoryId>, Vec<EdgeKind>, Vec<f32>)> {
    // Forward side: walk from meet → seed via fwd parents.
    let mut fwd_nodes = vec![meet];
    let mut fwd_edges: Vec<EdgeKind> = Vec::new();
    let mut fwd_weights: Vec<f32> = Vec::new();
    let mut cur = meet;
    while let Some(c) = fwd.get(&cur) {
        match c.parent {
            None => break,
            Some(p) => {
                fwd_nodes.push(p);
                fwd_edges.push(c.edge?);
                fwd_weights.push(c.edge_weight);
                cur = p;
            }
        }
    }
    fwd_nodes.reverse();
    fwd_edges.reverse();
    fwd_weights.reverse();

    // Backward side: walk from meet → goal seed via bwd parents.
    // `c.edge` on the bwd map is the edge `(c.parent → cur)` running
    // backward — i.e. in the forward orientation it's actually
    // `(cur → c.parent)` with the same `EdgeKind`.
    let mut bwd_nodes: Vec<MemoryId> = Vec::new();
    let mut bwd_edges: Vec<EdgeKind> = Vec::new();
    let mut bwd_weights: Vec<f32> = Vec::new();
    let mut cur = meet;
    while let Some(c) = bwd.get(&cur) {
        match c.parent {
            None => break,
            Some(p) => {
                bwd_nodes.push(p);
                bwd_edges.push(c.edge?);
                bwd_weights.push(c.edge_weight);
                cur = p;
            }
        }
    }

    // Stitch: forward chain ends at meet; backward chain starts at meet.
    let mut nodes = fwd_nodes;
    nodes.extend(bwd_nodes);
    let mut edges = fwd_edges;
    edges.extend(bwd_edges);
    let mut weights = fwd_weights;
    weights.extend(bwd_weights);

    // Self-loop guard. Visited maps make this redundant on each
    // side, but the meet-point can theoretically appear twice if the
    // BFS finds the same node via both sides' seeds; assert.
    let mut seen = HashSet::with_capacity(nodes.len());
    for n in &nodes {
        if !seen.insert(*n) {
            return None; // discard; self-loop slipped through
        }
    }

    Some((nodes, edges, weights))
}

// ---------------------------------------------------------------------------
// Hydration: pull salience + text for the wire frame.
// ---------------------------------------------------------------------------

fn hydrate_paths(
    raw: Vec<(Vec<MemoryId>, Vec<EdgeKind>, Vec<f32>)>,
    ctx: &ExecutorContext,
) -> Result<Vec<Path>, ExecError> {
    let store = ctx.tenant_store()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    // A memory's text is sealed under its own subject's data key, so a path
    // hydration needs the key source. A store with none renders no text and
    // refuses, rather than rendering a path with its bodies silently blank.
    let texts = TextReader::open(&rtxn, store.subject_keys(), ctx.caller_scope())
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;

    let mut out = Vec::with_capacity(raw.len());
    for (nodes, edges, edge_weights) in raw {
        let mut sal = Vec::with_capacity(nodes.len());
        let mut text = Vec::with_capacity(nodes.len());
        for &id in &nodes {
            // Look up committed first; fall back to the txn snapshot
            // (in-flight memory rows live there, not in redb yet).
            let row = table
                .get(id.to_be_bytes())
                .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
            let (salience, is_pending) = if let Some(access) = row {
                (access.value().salience, false)
            } else if let Some(pending) = ctx
                .txn
                .as_ref()
                .and_then(|snap| snap.pending_memories.get(&id))
            {
                (pending.salience, true)
            } else {
                return Err(ExecError::MemoryNotFound { memory_id: id });
            };
            sal.push(salience);

            // Committed rows fetch from TEXTS_TABLE. Pending txn rows
            // get an empty string — the txn snapshot doesn't carry
            // text today, and surfacing empty is honest.
            let node_text = if is_pending {
                String::new()
            } else {
                texts
                    .get_string(id)
                    .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?
                    .unwrap_or_default()
            };
            text.push(node_text);
        }
        out.push(Path {
            nodes,
            edges,
            edge_weights,
            score: 0.0,
            node_salience: sal,
            node_text: text,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Scoring.
// ---------------------------------------------------------------------------

fn geomean(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 1.0;
    }
    let mut log_sum = 0.0_f32;
    let mut n = 0u32;
    for &x in xs {
        if x <= 0.0 {
            // Any zero factor collapses the geomean to 0.
            return 0.0;
        }
        log_sum += x.ln();
        n += 1;
    }
    (log_sum / n as f32).exp()
}

fn score_path(p: &Path, scoring: &crate::plan::path::ScoringStep) -> f32 {
    let length_score = if scoring.include_length_score {
        1.0 / (1.0 + p.edges.len() as f32)
    } else {
        1.0
    };
    // Edge-weight: geometric mean of the per-edge weights along the
    // path. For symmetric kinds like SimilarTo and
    // for Contradicts (which can be negative), we take absolute value
    // so the geomean stays well-defined; the magnitude is what
    // contributes to confidence.
    let edge_score = if scoring.include_edge_weight_score && !p.edge_weights.is_empty() {
        let abs: Vec<f32> = p.edge_weights.iter().map(|w| w.abs()).collect();
        geomean(&abs)
    } else {
        1.0
    };
    let salience_score = if scoring.include_salience_score {
        geomean(&p.node_salience)
    } else {
        1.0
    };
    length_score * edge_score * salience_score
}

// ---------------------------------------------------------------------------
// Goal-direction heuristic: pull a semantic centroid out of the goal-
// side endpoint memories and bias the forward-expansion order toward
// neighbours that already point that way. Algebra mirrors HRR bundling
// (sum + L2 normalize) operating directly in the 1024-dim embedding
// space so we don't need a separate projection.
// ---------------------------------------------------------------------------

/// Build the consensus direction for an endpoint set: the goal cue's
/// embedding for a text goal, otherwise the bundle of each endpoint
/// memory's stored vector. `None` whenever:
///
/// - the endpoint set is empty,
/// - no endpoint has a readable stored vector (or no semantic
///   retriever is configured),
/// - the prepared cue is missing or belongs to another model,
/// - or the resulting sum has no well-defined direction (zero-norm).
///
/// Returns the L2-normalized sum across whichever endpoints we can
/// read — partial reads still produce a centroid, since the BFS only
/// needs a direction, not a faithful average.
fn build_endpoint_centroid(
    state: &PlanState,
    endpoints: &HashSet<MemoryId>,
    ctx: &ExecutorContext,
) -> Option<[f32; VECTOR_DIM]> {
    if endpoints.is_empty() {
        return None;
    }

    // ByText uses the prepared query vector for the exact goal text.
    if let PlanState::ByText(text) = state {
        return match ctx.query_cue(text) {
            Ok(vector) => Some(vector),
            Err(e) => {
                tracing::debug!(error = %e, "PLAN goal-centroid: prepared cue unavailable; skipping");
                None
            }
        };
    }

    // ByMemoryId / ByVector fallthrough: read each endpoint's stored
    // vector. Skip silently on any failure — the BFS still
    // runs, just without the goal-direction sort.
    let vectors = match collect_endpoint_vectors(endpoints, ctx) {
        Ok(v) => v,
        Err(e) => {
            tracing::debug!(error = %e, "PLAN goal-centroid: stored vector lookup failed; skipping");
            return None;
        }
    };
    if vectors.is_empty() {
        return None;
    }
    let refs: Vec<&[f32; VECTOR_DIM]> = vectors.iter().collect();
    match semantic_centroid::<VECTOR_DIM>(&refs) {
        Ok(c) => Some(c),
        Err(e) => {
            tracing::debug!(error = ?e, "PLAN goal-centroid: bundle failed; skipping");
            None
        }
    }
}

/// Read each endpoint memory's stored vector from the semantic
/// retriever. Returns whatever we could resolve; endpoints with no
/// stored vector, or whose vector will not open (a destroyed subject
/// key reads this way), are skipped quietly.
/// An error here means no retriever is configured — the caller treats
/// that as "no centroid" rather than failing the whole PLAN.
fn collect_endpoint_vectors(
    endpoints: &HashSet<MemoryId>,
    ctx: &ExecutorContext,
) -> Result<Vec<[f32; VECTOR_DIM]>, ExecError> {
    let semantic = ctx.semantic_retriever()?;

    let mut out = Vec::with_capacity(endpoints.len());
    for &id in endpoints {
        match semantic.vector_for(id) {
            Ok(Some(v)) => out.push(v),
            Ok(None) => {}
            Err(e) => {
                tracing::debug!(?id, error = %e, "PLAN goal-centroid: stored vector unreadable; skipping endpoint");
            }
        }
    }
    Ok(out)
}

/// Order the forward-expansion neighbours by how well their memory
/// vectors align with the goal centroid. Returns the input unchanged
/// when no centroid is provided, when no semantic retriever is
/// configured, or when fewer than two neighbours are present (a single
/// candidate is already optimal).
///
/// `trace_scores` is the opt-in full-detail sink: when `Some`, every
/// neighbour's raw alignment score is recorded into it (keyed by
/// memory id) before the score is consumed for sort order — the
/// direct analogue of REASON's `topic_alignment_factor` un-collapse.
/// `None` on the default fast path costs nothing extra; the scores
/// are already computed unconditionally below for the sort itself.
fn order_by_goal_proximity(
    mut neighbours: Vec<(EdgeKind, MemoryId, f32)>,
    goal_centroid: Option<&[f32; VECTOR_DIM]>,
    ctx: &ExecutorContext,
    trace_scores: Option<&mut HashMap<MemoryId, f32>>,
) -> Vec<(EdgeKind, MemoryId, f32)> {
    let Some(centroid) = goal_centroid else {
        return neighbours;
    };
    if neighbours.len() < 2 {
        return neighbours;
    }

    let scores = match neighbour_alignment_scores(&neighbours, centroid, ctx) {
        Ok(s) => s,
        Err(e) => {
            tracing::debug!(error = %e, "PLAN goal-direction: neighbour alignment lookup failed; proceeding unsorted");
            return neighbours;
        }
    };

    if let Some(acc) = trace_scores {
        for ((_, id, _), &score) in neighbours.iter().zip(scores.iter()) {
            acc.insert(*id, score);
        }
    }

    // Stable sort by alignment descending. Equal scores preserve the
    // original insertion order so the centroid only re-ranks where it
    // has signal.
    let mut indexed: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::with_capacity(neighbours.len());
    for (i, _) in indexed {
        out.push(neighbours[i]);
    }
    // Drop the original by swap to free its allocation.
    neighbours.clear();
    out
}

/// Per-neighbour cosine to the goal centroid, derived from each
/// neighbour's stored vector. Returns one score per neighbour
/// preserving the input order. A neighbour with no stored vector, or
/// whose vector will not open → 0.0 (neutral, sorts last after any
/// positively-aligned candidate). A missing retriever short-circuits
/// the whole call so the caller can fall back to unsorted.
fn neighbour_alignment_scores(
    neighbours: &[(EdgeKind, MemoryId, f32)],
    centroid: &[f32; VECTOR_DIM],
    ctx: &ExecutorContext,
) -> Result<Vec<f32>, ExecError> {
    let semantic = ctx.semantic_retriever()?;

    let mut scores = Vec::with_capacity(neighbours.len());
    for (_, id, _) in neighbours {
        let score = match semantic.vector_for(*id) {
            Ok(Some(v)) => cosine_to_centroid(&v, centroid),
            Ok(None) | Err(_) => 0.0,
        };
        scores.push(score);
    }
    Ok(scores)
}

// ---------------------------------------------------------------------------
// Tests. Endpoint-splitting unit tests below; the end-to-end PLAN pipeline is
// covered by `crates/brain-ops/tests/plan.rs`.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u128) -> MemoryId {
        MemoryId::from(n)
    }

    fn set(ids: &[u128]) -> HashSet<MemoryId> {
        ids.iter().map(|n| id(*n)).collect()
    }

    /// Regression: two memories, both in each cue's top-K. Both ids in
    /// BOTH seed sets would make the BFS emit two one-node
    /// "start == goal" paths (goal memory first, both `step_index` 0).
    /// Each anchor stays on its own side.
    #[test]
    fn overlapping_text_neighbourhoods_split_by_anchor() {
        let start = vec![(id(1), 0.93), (id(2), 0.41)];
        let goal = vec![(id(2), 0.95), (id(1), 0.44)];
        let (s, g) = disjoint_endpoints(start, goal);
        assert_eq!(s, set(&[1]));
        assert_eq!(g, set(&[2]));
        assert!(s.is_disjoint(&g));
    }

    /// Non-anchor ids shared by both sides go to the side they scored
    /// higher on; ties go to the start side.
    #[test]
    fn shared_non_anchor_ids_go_to_the_better_side() {
        let start = vec![(id(1), 0.9), (id(3), 0.7), (id(4), 0.5)];
        let goal = vec![(id(2), 0.9), (id(3), 0.6), (id(4), 0.5), (id(5), 0.4)];
        let (s, g) = disjoint_endpoints(start, goal);
        assert_eq!(s, set(&[1, 3, 4]));
        assert_eq!(g, set(&[2, 5]));
    }

    /// Same best memory for both cues: by design a one-node start == goal
    /// plan, so that id (and only that id) seeds both sides.
    #[test]
    fn identical_anchors_resolve_to_a_single_shared_memory() {
        let start = vec![(id(7), 0.99), (id(8), 0.5)];
        let goal = vec![(id(7), 0.97), (id(9), 0.5)];
        let (s, g) = disjoint_endpoints(start, goal);
        assert_eq!(s, set(&[7]));
        assert_eq!(g, set(&[7]));
    }

    /// A pinned `ByMemoryId` endpoint is its side's anchor and is never
    /// given away to a `ByText` side that merely contains it.
    #[test]
    fn pinned_memory_id_keeps_its_side() {
        let start = vec![(id(1), 1.0)];
        let goal = vec![(id(2), 0.8), (id(1), 0.99)];
        let (s, g) = disjoint_endpoints(start, goal);
        assert_eq!(s, set(&[1]));
        assert_eq!(g, set(&[2]));
    }

    #[test]
    fn empty_side_stays_empty() {
        let (s, g) = disjoint_endpoints(Vec::new(), vec![(id(2), 0.8)]);
        assert!(s.is_empty());
        assert_eq!(g, set(&[2]));
    }
}

#[cfg(test)]
pub use scope_tests::{fixture, with_test_cue, Fixture};

#[cfg(test)]
mod scope_tests {
    use super::*;
    use crate::executor::context::{
        FixtureKeySources, NamespaceStores, PendingMemorySnapshot, QueryCue, QueryCues, TxnSnapshot,
    };
    use crate::executor::writer::{WriterError, WriterHandle};
    use brain_core::{MemoryKind, SessionId, SpaceId};
    use brain_embed::Dispatcher;
    use brain_index::{IndexParams, SharedHnsw, Writer};
    use brain_metadata::tables::edge::{link, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE};
    use brain_metadata::{tables::memory::MemoryMetadata, MetadataDb};
    use brain_protocol::envelope::request::{PlanBudget, PlanRequest};
    use futures_lite::future::block_on;
    use std::sync::Arc;

    struct Embedder;
    impl Dispatcher for Embedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async {
                let mut v = [0.0; VECTOR_DIM];
                v[0] = 1.0;
                Ok(v)
            })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                let mut out = Vec::new();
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
            [0; 16]
        }
    }

    struct PanicDispatcher;
    impl Dispatcher for PanicDispatcher {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            panic!("executor attempted an embedding")
        }
        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            panic!("executor attempted a batch embedding")
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    pub fn with_test_cue(mut fixture: Fixture, text: &str) -> Fixture {
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = 1.0;
        let mut cues = QueryCues::new();
        cues.insert(
            text.to_owned(),
            QueryCue::new([0; 16], vector.to_vec()).unwrap(),
        )
        .unwrap();
        fixture.ctx = fixture.ctx.with_query_cues(cues);
        fixture
    }
    struct NoWriter;
    impl WriterHandle for NoWriter {
        fn reserve_memory_id<'a>(
            &'a self,
            _: brain_core::NamespaceId,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<MemoryId, WriterError>> + 'a>>
        {
            Box::pin(async { panic!("read-only fixture") })
        }
    }
    struct FixtureSemantic {
        index: SharedHnsw,
        store: Arc<MetadataDb>,
    }

    impl brain_index::SemanticRetriever for FixtureSemantic {
        fn retrieve(
            &self,
            query: &SemanticQuery,
            scope: SemanticScope,
            config: &SemanticRetrieverConfig,
            _: Option<&dyn brain_index::SpaceVectorSource>,
        ) -> Result<Vec<brain_index::RankedItem>, brain_index::SemanticError> {
            assert_eq!(scope, SemanticScope::Memory);
            let SemanticQuery::Vector(vector) = query else {
                panic!("expected a vector query");
            };
            let rtxn = self.store.read_txn().unwrap();
            let table = rtxn.open_table(MEMORIES_TABLE).unwrap();
            let filters = &config.filters.0;
            assert!(!filters.include_tombstoned);
            let hits = self
                .index
                .search(vector, config.top_k, Some(config.ef_search), |id| {
                    table.get(id.to_be_bytes()).unwrap().is_some_and(|row| {
                        let row = row.value();
                        row.is_active()
                            && row.namespace_id == filters.namespace_id
                            && filters
                                .space_ids
                                .contains(&SpaceId::from(row.space_id_bytes))
                            && (filters.session_ids.is_empty()
                                || filters.session_ids.contains(&row.session_id))
                    })
                });
            Ok(brain_index::project_memory_hits(
                hits,
                config.similarity_threshold,
            ))
        }
    }

    pub struct Fixture {
        pub ctx: ExecutorContext,
        pub ids: Vec<MemoryId>,
        index_writer: Writer,
        _dir: tempfile::TempDir,
    }
    impl Fixture {
        pub fn insert_vector(&mut self, id: MemoryId, vector: &[f32; VECTOR_DIM]) {
            self.index_writer.insert(id, vector).unwrap();
        }
    }
    pub fn fixture(sessions: &[u64], edges: &[(usize, EdgeKind, usize)]) -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let (index, index_writer) =
            SharedHnsw::from_index(brain_index::HnswIndex::new(IndexParams::default_v1()).unwrap());
        let stores = NamespaceStores::new(db, dir.path().to_path_buf())
            .with_key_sources(Arc::new(FixtureKeySources));
        let ctx = ExecutorContext::new(Arc::new(Embedder), index, stores, Arc::new(NoWriter));
        let store = ctx.tenant_store().unwrap();
        let semantic = Arc::new(FixtureSemantic {
            index: ctx.index.clone(),
            store: store.clone(),
        });
        let ctx = ctx.with_semantic_retriever(semantic);
        let ids: Vec<_> = (1..=sessions.len())
            .map(|i| MemoryId::from(i as u128))
            .collect();
        let wtxn = store.write_txn().unwrap();
        for (i, &session) in sessions.iter().enumerate() {
            let row = MemoryMetadata::new_active(
                ids[i],
                ctx.caller_namespace,
                SpaceId::default(),
                SessionId(session),
                (i + 1) as u64,
                1,
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                32,
                1_000_000 + i as u64,
            );
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(ids[i].to_be_bytes(), row)
                .unwrap();
            brain_metadata::tables::memory_payload::put_text_self_scoped(
                &wtxn,
                store.subject_keys(),
                ids[i],
                b"OAuth login flow is blocked",
            )
            .unwrap();
        }
        {
            let mut forward = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            for &(a, kind, b) in edges {
                link(
                    &mut forward,
                    &mut reverse,
                    brain_core::NodeRef::Memory(ids[a]),
                    brain_core::EdgeKindRef::Builtin(kind),
                    brain_core::NodeRef::Memory(ids[b]),
                    brain_metadata::tables::edge::zero_disambiguator(),
                    &EdgeData::new(
                        1.0,
                        brain_metadata::tables::edge::origin::EXPLICIT,
                        brain_metadata::tables::edge::derived_by::CLIENT,
                        1,
                    ),
                )
                .unwrap();
            }
        }
        wtxn.commit().unwrap();
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = 1.0;
        let mut main = brain_index::HnswIndex::new(IndexParams::default_v1()).unwrap();
        for &id in &ids {
            main.insert(id, &vector).unwrap();
        }
        ctx.index.swap(main);
        Fixture {
            ctx,
            ids,
            index_writer,
            _dir: dir,
        }
    }
    fn plan(f: &Fixture, filter: Option<Vec<u64>>, goal: usize) -> PathPlan {
        crate::planner::path::plan_path_inner(
            &PlanRequest {
                start: PlanState::ByMemoryId(f.ids[0].raw()),
                goal: PlanState::ByMemoryId(f.ids[goal].raw()),
                session_filter: filter,
                budget: PlanBudget {
                    max_steps: 4,
                    max_wall_time_ms: 10_000,
                    max_branches_explored: 32,
                },
                strategy_hint: None,
                request_id: None,
                txn_id: None,
                act_as: None,
                trace: false,
            },
            &crate::context::PlannerContext::default(),
        )
        .unwrap()
    }

    #[test]
    fn missing_semantic_retriever_is_unsupported() {
        let f = fixture(&[], &[]);
        let ctx = ExecutorContext::new(
            f.ctx.embedder.clone(),
            f.ctx.index.clone(),
            f.ctx.stores.clone(),
            f.ctx.writer.clone(),
        );
        assert!(matches!(
            resolve_endpoint(
                &PlanState::ByText("OAuth".into()),
                &SessionScope::default(),
                &ctx
            ),
            Err(ExecError::Unsupported(_))
        ));
    }

    #[test]
    fn query_cue_redaction_path_refuses_missing_cue() {
        let f = fixture(&[], &[]);
        let ctx = ExecutorContext::new(
            Arc::new(PanicDispatcher),
            f.ctx.index.clone(),
            f.ctx.stores.clone(),
            f.ctx.writer.clone(),
        )
        .with_semantic_retriever(Arc::new(FixtureSemantic {
            index: f.ctx.index.clone(),
            store: f.ctx.tenant_store().unwrap(),
        }));
        let result = search_scoped_memories(
            &ctx,
            "missing cue",
            &SessionScope::default(),
            1,
            ENDPOINT_RECALL_EF,
        );
        assert!(
            matches!(result, Err(ExecError::QueryCueMissing { text_bytes }) if text_bytes == "missing cue".len())
        );
    }

    /// A retriever whose index is bound to the model it names, or to none.
    struct BoundIndex(Option<[u8; 16]>);

    impl brain_index::SemanticRetriever for BoundIndex {
        fn retrieve(
            &self,
            _: &SemanticQuery,
            _: SemanticScope,
            _: &SemanticRetrieverConfig,
            _: Option<&dyn brain_index::SpaceVectorSource>,
        ) -> Result<Vec<brain_index::RankedItem>, brain_index::SemanticError> {
            Ok(Vec::new())
        }

        fn index_model_fingerprint(&self) -> Option<[u8; 16]> {
            self.0
        }
    }

    fn ctx_with_cue(index_model: Option<[u8; 16]>, cue_model: [u8; 16]) -> ExecutorContext {
        let f = fixture(&[], &[]);
        let mut cues = QueryCues::new();
        cues.insert(
            "cue".into(),
            QueryCue::new(cue_model, vec![0.25; VECTOR_DIM]).unwrap(),
        )
        .unwrap();
        f.ctx
            .with_semantic_retriever(Arc::new(BoundIndex(index_model)))
            .with_query_cues(cues)
    }

    #[test]
    fn query_cue_redaction_path_refuses_mismatched_cue() {
        let ctx = ctx_with_cue(Some([0x11; 16]), [0xAB; 16]);
        let error = ctx.query_cue("cue").unwrap_err();
        assert!(
            matches!(
                error,
                ExecError::QueryCueModelMismatch { text_bytes, cue, space }
                    if text_bytes == "cue".len() && cue == [0xAB; 16] && space == [0x11; 16]
            ),
            "{error:?}"
        );
    }

    /// The executor's own embedder is not the reference: a cue from that same
    /// model is refused when the space's index holds another one.
    #[test]
    fn executor_checks_the_cue_against_the_space_index_not_its_own_embedder() {
        let own_model = Embedder.fingerprint();
        let ctx = ctx_with_cue(Some([0x11; 16]), own_model);
        assert!(matches!(
            ctx.query_cue("cue"),
            Err(ExecError::QueryCueModelMismatch { space, .. }) if space == [0x11; 16]
        ));

        let ctx = ctx_with_cue(Some([0xAB; 16]), [0xAB; 16]);
        assert_eq!(ctx.query_cue("cue").unwrap(), [0.25; VECTOR_DIM]);
    }

    #[test]
    fn an_index_bound_to_no_model_accepts_a_cue_from_any_model() {
        let ctx = ctx_with_cue(None, [0xAB; 16]);
        assert_eq!(ctx.query_cue("cue").unwrap(), [0.25; VECTOR_DIM]);
    }

    #[test]
    fn text_endpoint_uses_prepared_cue_without_embedding() {
        let f = fixture(&[7], &[]);
        let dispatcher = Arc::new(PanicDispatcher);
        let mut cues = QueryCues::new();
        cues.insert(
            "prepared cue".into(),
            QueryCue::new(dispatcher.fingerprint(), {
                let mut vector = vec![0.0; VECTOR_DIM];
                vector[0] = 1.0;
                vector
            })
            .unwrap(),
        )
        .unwrap();
        let ctx = ExecutorContext::new(
            dispatcher,
            f.ctx.index.clone(),
            f.ctx.stores.clone(),
            f.ctx.writer.clone(),
        )
        .with_semantic_retriever(Arc::new(FixtureSemantic {
            index: f.ctx.index.clone(),
            store: f.ctx.tenant_store().unwrap(),
        }))
        .with_query_cues(cues);
        assert!(search_scoped_memories(
            &ctx,
            "prepared cue",
            &SessionScope::default(),
            1,
            ENDPOINT_RECALL_EF
        )
        .is_ok());
    }

    #[test]
    fn text_plan_uses_prepared_cues_without_embedding() {
        let f = fixture(&[7, 7], &[(0, EdgeKind::Caused, 1)]);
        let mut vector = vec![0.0; VECTOR_DIM];
        vector[0] = 1.0;
        let mut cues = QueryCues::new();
        for text in ["start cue", "goal cue"] {
            cues.insert(
                text.into(),
                QueryCue::new(PanicDispatcher.fingerprint(), vector.clone()).unwrap(),
            )
            .unwrap();
        }
        let ctx = ExecutorContext::new(
            Arc::new(PanicDispatcher),
            f.ctx.index.clone(),
            f.ctx.stores.clone(),
            f.ctx.writer.clone(),
        )
        .with_semantic_retriever(Arc::new(FixtureSemantic {
            index: f.ctx.index.clone(),
            store: f.ctx.tenant_store().unwrap(),
        }))
        .with_query_cues(cues);
        let mut p = plan(&f, None, 1);
        p.start = PlanState::ByText("start cue".into());
        p.goal = PlanState::ByText("goal cue".into());
        assert!(block_on(execute_path(p, &ctx, false)).is_ok());
    }

    #[test]
    fn in_flight_forget_is_excluded_from_scoped_text_endpoint() {
        let f = fixture(&[7, 7], &[]);
        let f = with_test_cue(f, "OAuth");
        let sessions = SessionScope(vec![SessionId(7)]);
        let first =
            search_scoped_memories(&f.ctx, "OAuth", &sessions, 1, ENDPOINT_RECALL_EF).unwrap()[0].0;
        let ctx = f.ctx.with_txn(Arc::new(TxnSnapshot {
            tombstoned: HashSet::from([first]),
            ..Default::default()
        }));
        let hits = search_scoped_memories(&ctx, "OAuth", &sessions, 1, ENDPOINT_RECALL_EF).unwrap();
        assert_eq!(hits.len(), 1);
        assert_ne!(hits[0].0, first);
    }

    #[test]
    fn text_endpoint_searches_past_out_of_scope_top_k() {
        block_on(async {
            let excluded_count = 2 * ENDPOINT_RECALL_K;
            let start = excluded_count;
            let goal = start + 1;
            let mut sessions = vec![8; excluded_count];
            sessions.extend([7, 7]);
            let f = fixture(&sessions, &[(start, EdgeKind::Caused, goal)]);
            let f = with_test_cue(f, "OAuth login flow");

            let mut query = [0.0; VECTOR_DIM];
            query[0] = 1.0;
            let mut allowed = [0.0; VECTOR_DIM];
            allowed[0] = 0.6;
            allowed[1] = 0.8;
            let mut main = brain_index::HnswIndex::new(IndexParams::default_v1()).unwrap();
            for &id in &f.ids[..excluded_count] {
                main.insert(id, &query).unwrap();
            }
            main.insert(f.ids[start], &allowed).unwrap();
            f.ctx.index.swap(main);

            let unscoped =
                f.ctx
                    .index
                    .search_active(&query, ENDPOINT_RECALL_K, Some(ENDPOINT_RECALL_EF));
            assert_eq!(unscoped.len(), ENDPOINT_RECALL_K);
            assert!(unscoped
                .iter()
                .all(|(id, _)| f.ids[..excluded_count].contains(id)));

            let mut scoped = plan(&f, Some(vec![7]), goal);
            scoped.start = PlanState::ByText("OAuth login flow".into());
            let result = execute_path(scoped, &f.ctx, false).await.unwrap();
            assert_eq!(result.status, PlanStatus::GoalReached);
            assert_eq!(result.paths[0].nodes, vec![f.ids[start], f.ids[goal]]);
        });
    }

    #[test]
    fn scoped_path_traverses_sessionless_edges_and_excludes_foreign_memory() {
        block_on(async {
            let f = fixture(
                &[7, 7, 8],
                &[(0, EdgeKind::Caused, 1), (0, EdgeKind::Caused, 2)],
            );
            let scoped = execute_path(plan(&f, Some(vec![7]), 1), &f.ctx, true)
                .await
                .unwrap();
            assert_eq!(scoped.status, PlanStatus::GoalReached);
            assert_eq!(scoped.paths[0].nodes, f.ids[..2]);
            assert!(scoped
                .trace
                .unwrap()
                .explored
                .iter()
                .all(|n| n.memory_id != f.ids[2]));
            let unscoped = execute_path(plan(&f, None, 2), &f.ctx, false)
                .await
                .unwrap();
            assert_eq!(unscoped.paths[0].nodes, vec![f.ids[0], f.ids[2]]);
            let empty = execute_path(plan(&f, Some(vec![]), 2), &f.ctx, false)
                .await
                .unwrap();
            assert_eq!(empty.paths[0].nodes, unscoped.paths[0].nodes);
            assert_eq!(empty.paths[0].score, unscoped.paths[0].score);
        });
    }

    #[test]
    fn scoped_path_cannot_cross_foreign_session_intermediate() {
        block_on(async {
            let f = fixture(
                &[7, 8, 7],
                &[(0, EdgeKind::Caused, 1), (1, EdgeKind::Caused, 2)],
            );
            assert!(!execute_path(plan(&f, None, 2), &f.ctx, false)
                .await
                .unwrap()
                .paths
                .is_empty());
            let scoped = execute_path(plan(&f, Some(vec![7]), 2), &f.ctx, false)
                .await
                .unwrap();
            assert_eq!(scoped.status, PlanStatus::NoPathFound);
            assert!(scoped.paths.is_empty());
        });
    }

    #[test]
    fn scoped_memory_id_seed_and_unknown_session_return_no_path() {
        block_on(async {
            let f = fixture(&[7, 8], &[(0, EdgeKind::Caused, 1)]);
            for sessions in [vec![8], vec![99]] {
                let p = plan(&f, Some(sessions), 1);
                assert!(p.starting_recall.is_none());
                let result = execute_path(p, &f.ctx, false).await.unwrap();
                assert!(result.paths.is_empty());
                assert_eq!(result.status, PlanStatus::NoPathFound);
            }
        });
    }

    #[test]
    fn pending_memory_evidence_uses_its_snapshot_session() {
        block_on(async {
            let mut f = fixture(&[7], &[]);
            let pending = MemoryId::from(100u128);
            let mut snap = TxnSnapshot::default();
            snap.pending_memories.insert(
                pending,
                PendingMemorySnapshot {
                    vector: [0.0; VECTOR_DIM],
                    salience: 0.5,
                    kind: MemoryKind::Episodic,
                    session_id: SessionId(8),
                    created_at_unix_nanos: 1,
                },
            );
            snap.pending_links
                .push((f.ids[0], EdgeKind::Caused, pending, 1.0));
            f.ctx = f.ctx.with_txn(Arc::new(snap));
            let mut p = plan(&f, None, 0);
            p.goal = PlanState::ByMemoryId(pending.raw());
            assert_eq!(
                execute_path(p.clone(), &f.ctx, false).await.unwrap().paths[0].nodes,
                vec![f.ids[0], pending]
            );
            p.session_scope = SessionScope(vec![SessionId(7)]);
            assert!(execute_path(p, &f.ctx, false)
                .await
                .unwrap()
                .paths
                .is_empty());
        });
    }
}

#[cfg(test)]
mod scoped_text_tests {
    use super::*;
    #[test]
    fn text_endpoints_admit_only_session_evidence() {
        let f = scope_tests::with_test_cue(scope_tests::fixture(&[7, 8], &[]), "OAuth login flow");
        let text = PlanState::ByText("OAuth login flow".into());
        assert_eq!(
            resolve_endpoint(&text, &SessionScope(vec![7.into()]), &f.ctx)
                .unwrap()
                .iter()
                .map(|h| h.0)
                .collect::<Vec<_>>(),
            vec![f.ids[0]]
        );
        assert_eq!(
            resolve_endpoint(&text, &SessionScope::default(), &f.ctx)
                .unwrap()
                .len(),
            2
        );
        assert!(
            resolve_endpoint(&text, &SessionScope(vec![99.into()]), &f.ctx)
                .unwrap()
                .is_empty()
        );
    }
}
