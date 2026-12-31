//! Graph paths a recall walked from a bound subject through a chain of
//! relations, each edge with the claim it crossed and the memories that
//! evidence it.
//!
//! A complete path answers: its last edge's far end is the answer. A partial
//! path reached only some of the chain's relations and answers nothing; it
//! says how far the stored graph goes and why the walk stopped there.

use std::ops::Deref;

use serde::{Deserialize, Serialize};

use super::hit_evidence::{
    Capped, ClaimRelationWire, ClaimValueWire, EntityRefWire, EvidenceBoundError, OccurrenceQuote,
};
use crate::{WireMemoryId, WireUuid};

/// Most paths one recall frame carries: a protocol bound a decoder sizes its
/// path buffers from.
pub const MAX_PATHS: usize = 6;
/// Most relations one path crosses.
pub const MAX_PATH_EDGES: usize = 8;
/// Most evidence memories one path edge lists.
pub const MAX_EDGE_MEMORIES: usize = 2;

/// The subject a path starts from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathAnchorWire {
    pub entity: EntityRefWire,
    /// The position of the cue's subject operand the anchor binds.
    pub operand: u8,
    /// The cue's subject named several entities and this is one of them; an
    /// answer reached from it is not certain.
    pub ambiguous: bool,
}

/// Which end of an edge's claim the path entered from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathDirectionWire {
    /// `from` is the claim's subject and `to` its object.
    Forward,
    /// `from` is the claim's object and `to` its subject.
    Backward,
}

/// A memory that evidences a path edge, with the bounded excerpt set members
/// quote; `quote` is absent when the memory's text could not be read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathMemoryWire {
    pub memory_id: WireMemoryId,
    pub quote: Option<OccurrenceQuote>,
}

/// The stored row and temporal evidence of a path edge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PathEdgeEvidenceWire {
    Claim {
        #[serde(with = "crate::cbor::byte_array16")]
        statement_id: WireUuid,
    },
    AssertionRelation(Box<AssertionPathEdgeWire>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionPathEdgeWire {
    #[serde(with = "crate::cbor::byte_array16")]
    pub relation_id: WireUuid,
    pub from_role: brain_core::nodes::relation::RelationRole,
    pub to_role: brain_core::nodes::relation::RelationRole,
    pub time: brain_core::nodes::ProjectedAssertionTime,
}

/// One relation or terminal claim a path crossed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathEdgeWire {
    pub evidence: PathEdgeEvidenceWire,
    pub relation: ClaimRelationWire,
    pub direction: PathDirectionWire,
    pub from: EntityRefWire,
    pub to: ClaimValueWire,
    /// The first admitted memories citing the claim, in source order; empty
    /// for a claim stated directly.
    pub memories: Capped<PathMemoryWire, MAX_EDGE_MEMORIES>,
}

/// Why a walk stopped before a path took every relation of the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathStopWire {
    /// The request's deadline came before the next read.
    Deadline,
    /// The recall's graph row allowance was spent.
    Rows,
    /// No live claim continues the path.
    NoEdge,
    /// The path's last entity is not of the class the cue asks for.
    KindMismatch,
}

/// Whether a path took every relation of the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PathCompletionWire {
    Complete,
    /// `reached` of the chain's `of` relations, then `stop`.
    Partial {
        reached: u8,
        of: u8,
        stop: PathStopWire,
    },
}

/// One path: its anchor, the edges it crossed in order, and its answer.
///
/// A complete path has an answer, the far end of its last edge. A partial
/// path has none, and lists exactly the `reached` edges it crossed; only a
/// path stopped by `KindMismatch` reaches every relation and still answers
/// nothing, because its last entity is not of the class asked for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "PathViewFields", into = "PathViewFields")]
pub struct PathView {
    anchor: PathAnchorWire,
    edges: Capped<PathEdgeWire, MAX_PATH_EDGES>,
    answer: Option<ClaimValueWire>,
    completion: PathCompletionWire,
    score: f32,
    truncated_steps: u8,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PathViewFields {
    anchor: PathAnchorWire,
    edges: Capped<PathEdgeWire, MAX_PATH_EDGES>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    answer: Option<ClaimValueWire>,
    completion: PathCompletionWire,
    score: f32,
    #[serde(default)]
    truncated_steps: u8,
}

impl PathView {
    /// A path, refused when its completion disagrees with its edges or its
    /// answer: a complete path answers with its last edge's far end, and a
    /// partial path answers nothing and lists exactly the edges it reached.
    pub fn new(
        anchor: PathAnchorWire,
        edges: Capped<PathEdgeWire, MAX_PATH_EDGES>,
        completion: PathCompletionWire,
        score: f32,
        truncated_steps: u8,
    ) -> Result<Self, EvidenceBoundError> {
        let answer = match completion {
            PathCompletionWire::Complete => Some(
                edges
                    .last()
                    .map(|edge| edge.to.clone())
                    .ok_or(EvidenceBoundError::PathShape)?,
            ),
            PathCompletionWire::Partial { reached, of, stop } => {
                let short = reached < of || (reached == of && stop == PathStopWire::KindMismatch);
                if usize::from(reached) != edges.len() || !short {
                    return Err(EvidenceBoundError::PathShape);
                }
                None
            }
        };
        if !score.is_finite() || usize::from(truncated_steps) > edges.len() {
            return Err(EvidenceBoundError::PathShape);
        }
        Ok(Self {
            anchor,
            edges,
            answer,
            completion,
            score,
            truncated_steps,
        })
    }

    #[must_use]
    pub fn anchor(&self) -> &PathAnchorWire {
        &self.anchor
    }

    #[must_use]
    pub fn edges(&self) -> &[PathEdgeWire] {
        &self.edges
    }

    /// The far end of the last edge of a complete path; `None` for a partial one.
    #[must_use]
    pub fn answer(&self) -> Option<&ClaimValueWire> {
        self.answer.as_ref()
    }

    #[must_use]
    pub const fn completion(&self) -> PathCompletionWire {
        self.completion
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.completion == PathCompletionWire::Complete
    }

    /// The product of the path's edge weights: how well stored evidence
    /// supports it, never how similar it is to the cue.
    #[must_use]
    pub const fn score(&self) -> f32 {
        self.score
    }

    /// Edges read from a relation range with more rows than the walk's share.
    #[must_use]
    pub const fn truncated_steps(&self) -> u8 {
        self.truncated_steps
    }
}

impl TryFrom<PathViewFields> for PathView {
    type Error = EvidenceBoundError;

    fn try_from(fields: PathViewFields) -> Result<Self, Self::Error> {
        let view = Self::new(
            fields.anchor,
            fields.edges,
            fields.completion,
            fields.score,
            fields.truncated_steps,
        )?;
        if view.answer != fields.answer {
            return Err(EvidenceBoundError::PathShape);
        }
        Ok(view)
    }
}

impl From<PathView> for PathViewFields {
    fn from(view: PathView) -> Self {
        Self {
            anchor: view.anchor,
            edges: view.edges,
            answer: view.answer,
            completion: view.completion,
            score: view.score,
            truncated_steps: view.truncated_steps,
        }
    }
}

/// The paths of one recall frame: at most [`MAX_PATHS`], complete paths
/// before partial ones, each group by descending score.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(
    try_from = "Capped<PathView, MAX_PATHS>",
    into = "Capped<PathView, MAX_PATHS>"
)]
pub struct Paths(Capped<PathView, MAX_PATHS>);

impl Paths {
    /// The paths, refused when they are out of order.
    pub fn new(paths: Capped<PathView, MAX_PATHS>) -> Result<Self, EvidenceBoundError> {
        let ordered = paths.windows(2).all(|pair| {
            let (left, right) = (&pair[0], &pair[1]);
            match (left.is_complete(), right.is_complete()) {
                (true, false) => true,
                (false, true) => false,
                _ => left.score >= right.score,
            }
        });
        if !ordered {
            return Err(EvidenceBoundError::PathShape);
        }
        Ok(Self(paths))
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Deref for Paths {
    type Target = [PathView];

    fn deref(&self) -> &[PathView] {
        &self.0
    }
}

impl TryFrom<Capped<PathView, MAX_PATHS>> for Paths {
    type Error = EvidenceBoundError;

    fn try_from(paths: Capped<PathView, MAX_PATHS>) -> Result<Self, Self::Error> {
        Self::new(paths)
    }
}

impl From<Paths> for Capped<PathView, MAX_PATHS> {
    fn from(paths: Paths) -> Self {
        paths.0
    }
}

/// What a recall's graph walk did, on a traced recall that planned a chain.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTraceWalk {
    /// One entry per depth the walk reached, in order.
    pub depths: Vec<RecallTraceWalkDepth>,
    pub refused: RecallTraceWalkRefusals,
    /// Edges skipped because their far entity was already on the path.
    pub cycles_skipped: u32,
    /// Steps refused because the bridge entity's spellings in the two
    /// edges' evidence do not nest.
    pub witness_rejects: u32,
    /// Why the walk stopped before every state took every relation; absent
    /// when it ran out of states to expand.
    pub stop: Option<RecallTraceWalkStop>,
    /// Range reads, each one relation sense at one end of one entity.
    pub reads: u32,
    pub elapsed_us: u64,
    /// The slowest single range read, the walk's deadline reserve.
    pub slowest_read_us: u64,
    /// One entry per path on the frame, in frame order.
    pub paths: Vec<RecallTraceWalkPath>,
}

/// One depth of a walk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTraceWalkDepth {
    /// Index rows this depth was allowed.
    pub rows_allowed: u32,
    pub rows_read: u32,
    pub states_expanded: u32,
    /// States left unexpanded when the depth's allowance ran out.
    pub pruned: u32,
    /// Range reads that left rows past their share unread.
    pub truncated: u32,
}

/// Claims a walk read and did not step, by reason.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTraceWalkRefusals {
    pub superseded: u32,
    pub denied: u32,
    pub modality: u32,
    pub unbound: u32,
    pub not_admitted: u32,
    /// Terminal claims whose event falls outside the cue's event window.
    pub out_of_window: u32,
}

/// Where and why a walk stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTraceWalkStop {
    pub reason: PathStopWire,
    /// The one-based depth whose read the walk did not make.
    pub depth: u8,
}

/// Whether one path on the frame reserved a place on the page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTraceWalkPath {
    pub complete: bool,
    /// Page places the path's evidence memories took that no lane had filled.
    pub reserved: u8,
}
