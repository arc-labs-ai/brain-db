//! `PathPlan` — the plan for a `PLAN` request (the cognitive
//! operation, not the planner's output).
//!
//! Named `PathPlan` to avoid `ExecutionPlan::Plan(PlanPlan)` confusion.
//! The shape: embed both endpoints, RECALL near each, traverse the
//! graph between them via bidirectional BFS, score paths, return.
//!
//! This module is the planner-side shape only. The matching executors
//! are [`execute_path`] and [`execute_path_stream`], which run the
//! bidirectional BFS.
//!
//! [`execute_path`]: crate::executor::execute_path
//! [`execute_path_stream`]: crate::executor::execute_path_stream

use brain_core::EdgeKind;
use brain_protocol::envelope::request::{PlanBudget, PlanState, PlanStrategy};

use super::common::{RecallSubStep, SessionScope};

#[derive(Debug, Clone)]
pub struct PathPlan {
    /// Membership restricts evidence: committed and pending memories, typed
    /// statements, and entity name mentions must belong to a listed session.
    /// Empty admits every session.
    /// Memory-id seeds are subject to the same scope. Memory relations and
    /// entity identities carry no session: relations remain traversable and
    /// identities remain usable; displayed names use scoped mentions. Predicate
    /// definitions, lookup indexes and contradiction membership records are also
    /// sessionless structure and remain available under any evidence scope.
    pub session_scope: SessionScope,
    pub start: PlanState,
    pub goal: PlanState,
    pub budget: PlanBudget,
    pub strategy: PlanStrategy,
    /// `Some` when `start` is `ByText`; `None` when
    /// `start = ByMemoryId` (the memory is already addressable, no
    /// need to embed-and-recall).
    pub starting_recall: Option<RecallSubStep>,
    /// Same shape as `starting_recall` for the goal endpoint.
    pub goal_recall: Option<RecallSubStep>,
    pub traversal: TraversalStep,
    pub scoring: ScoringStep,
    pub response: EvidenceResponseStep,
    pub estimated_cost_ms: f32,
}

/// Bidirectional BFS along the named edge kinds.
#[derive(Debug, Clone)]
pub struct TraversalStep {
    pub edge_kinds: Vec<EdgeKind>,
    pub max_depth: usize,
    pub bidirectional: bool,
    /// Hard cap on candidate paths the traversal accumulates.
    pub max_paths: usize,
}

/// Path scoring weights.
#[derive(Debug, Clone, Copy)]
pub struct ScoringStep {
    pub include_length_score: bool,
    pub include_edge_weight_score: bool,
    pub include_salience_score: bool,
    /// Final cap on paths returned to the caller.
    pub top_n: usize,
}

impl Default for ScoringStep {
    fn default() -> Self {
        Self {
            include_length_score: true,
            include_edge_weight_score: true,
            include_salience_score: true,
            top_n: 10,
        }
    }
}

/// Response shape for PLAN / REASON. Distinct from the recall
/// `ResponseStep` because these return paths / evidence, not flat
/// hit lists.
#[derive(Debug, Clone, Copy)]
pub struct EvidenceResponseStep {
    pub include_paths: bool,
    pub include_text: bool,
    pub include_metadata: bool,
}

/// Default edge kinds for the PLAN traversal: `[CAUSED, FOLLOWED_BY,
/// CONTINUED_BY]` — cause, timeline succession, and the next memory of a
/// subject's thread. The wire `PlanRequest` doesn't yet carry an explicit
/// list; this is what the planner uses.
#[must_use]
pub fn default_plan_edge_kinds() -> Vec<EdgeKind> {
    vec![
        EdgeKind::Caused,
        EdgeKind::FollowedBy,
        EdgeKind::ContinuedBy,
    ]
}
