//! Projection of ordered physical witnesses into recall path evidence.

use std::time::Duration;

use brain_core::nodes::{relation::RelationRole, ProjectedAssertionTime};
use brain_core::{EntityId, MemoryId, PredicateId, RelationId, StatementId};
use brain_metadata::{RefusalCounts, StepEnd, StepFar};

/// The admitted operand that anchors a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathAnchor {
    entity: EntityId,
    operand: usize,
    ambiguous: bool,
}

impl PathAnchor {
    pub const fn entity(self) -> EntityId {
        self.entity
    }
    pub const fn operand(self) -> usize {
        self.operand
    }
    pub const fn is_ambiguous(self) -> bool {
        self.ambiguous
    }
}

/// Why a walk, or a path, stopped short.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkStop {
    Deadline,
    Rows,
    NoEdge,
    KindMismatch,
}

/// The stored proof of a relation or a terminal literal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathEvidence {
    Relation(Box<AssertionPathEdge>),
    Claim(StatementId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssertionPathEdge {
    id: RelationId,
    from_role: RelationRole,
    to_role: RelationRole,
    time: ProjectedAssertionTime,
}

impl AssertionPathEdge {
    pub const fn id(&self) -> RelationId {
        self.id
    }

    pub const fn roles(&self) -> (&RelationRole, &RelationRole) {
        (&self.from_role, &self.to_role)
    }

    pub const fn time(&self) -> ProjectedAssertionTime {
        self.time
    }
}

/// One stored witness a path crossed.
#[derive(Clone, Debug, PartialEq)]
pub struct PathEdge {
    row: PathEvidence,
    predicate: PredicateId,
    end: StepEnd,
    from: EntityId,
    to: StepFar,
    evidence: Vec<MemoryId>,
    proof: Vec<crate::query::Witness>,
    truncated: bool,
}

impl PathEdge {
    #[must_use]
    pub const fn statement(&self) -> Option<StatementId> {
        match self.row {
            PathEvidence::Claim(id) => Some(id),
            PathEvidence::Relation(_) => None,
        }
    }

    pub const fn stored(&self) -> &PathEvidence {
        &self.row
    }

    #[must_use]
    pub const fn predicate(&self) -> PredicateId {
        self.predicate
    }

    /// The end of the claim `from` holds: `Subject` reads the claim forward.
    #[must_use]
    pub const fn end(&self) -> StepEnd {
        self.end
    }

    #[must_use]
    pub const fn from(&self) -> EntityId {
        self.from
    }

    #[must_use]
    pub const fn to(&self) -> &StepFar {
        &self.to
    }

    /// The claim's first admitted citing memories, in source order.
    #[must_use]
    pub fn evidence(&self) -> &[MemoryId] {
        &self.evidence
    }

    pub fn proof(&self) -> &[crate::query::Witness] {
        &self.proof
    }

    /// The edge came from a range read to its share with rows left unread.
    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }
}

/// Whether a path took every relation of the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkCompletion {
    Complete,
    Partial { reached: u8, of: u8, stop: WalkStop },
}

/// One path a walk found.
#[derive(Clone, Debug, PartialEq)]
pub struct WalkPath {
    anchor: PathAnchor,
    edges: Vec<PathEdge>,
    completion: WalkCompletion,
    score: f64,
}

impl WalkPath {
    #[must_use]
    pub const fn anchor(&self) -> PathAnchor {
        self.anchor
    }

    #[must_use]
    pub fn edges(&self) -> &[PathEdge] {
        &self.edges
    }

    #[must_use]
    pub const fn completion(&self) -> WalkCompletion {
        self.completion
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.completion == WalkCompletion::Complete
    }

    #[must_use]
    pub const fn score(&self) -> f64 {
        self.score
    }

    /// The far end of the last edge of a complete path.
    #[must_use]
    pub fn answer(&self) -> Option<&StepFar> {
        self.is_complete()
            .then(|| self.edges.last().map(PathEdge::to))
            .flatten()
    }

    #[must_use]
    pub fn truncated_steps(&self) -> usize {
        self.edges.iter().filter(|edge| edge.truncated).count()
    }

    /// The memories that place this path's evidence on the page: the first
    /// admitted evidence memory of each edge, last edge first, each once.
    #[must_use]
    pub fn reserved_memories(&self) -> Vec<MemoryId> {
        let mut memories = Vec::new();
        for edge in self.edges.iter().rev() {
            if let Some(&memory) = edge.evidence.first() {
                if !memories.contains(&memory) {
                    memories.push(memory);
                }
            }
        }
        memories
    }
}

/// What one depth of a walk spent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkDepth {
    pub rows_allowed: u32,
    pub rows_read: u32,
    pub states_expanded: u32,
    pub pruned: u32,
    pub truncated: u32,
}

/// Everything a walk found, and what it cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WalkReport {
    paths: Vec<WalkPath>,
    depths: Vec<WalkDepth>,
    refused: RefusalCounts,
    out_of_window: u32,
    cycles_skipped: u32,
    witness_rejects: u32,
    stop: Option<(WalkStop, u8)>,
    reads: u32,
    rows: u32,
    elapsed: Duration,
    slowest_read: Duration,
}

impl WalkReport {
    /// Complete paths by descending score, then, only when none is
    /// complete, the deepest partial paths by descending score.
    #[must_use]
    pub fn paths(&self) -> &[WalkPath] {
        &self.paths
    }

    #[must_use]
    pub fn depths(&self) -> &[WalkDepth] {
        &self.depths
    }

    #[must_use]
    pub const fn refused(&self) -> RefusalCounts {
        self.refused
    }

    #[must_use]
    pub const fn out_of_window(&self) -> u32 {
        self.out_of_window
    }

    #[must_use]
    pub const fn cycles_skipped(&self) -> u32 {
        self.cycles_skipped
    }

    #[must_use]
    pub const fn witness_rejects(&self) -> u32 {
        self.witness_rejects
    }

    /// Why the walk stopped short, and the first depth affected by that stop.
    #[must_use]
    pub const fn stop(&self) -> Option<(WalkStop, u8)> {
        self.stop
    }

    /// Range reads made.
    #[must_use]
    pub const fn reads(&self) -> u32 {
        self.reads
    }

    /// Index rows read across every range.
    #[must_use]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    #[must_use]
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }

    #[must_use]
    pub const fn slowest_read(&self) -> Duration {
        self.slowest_read
    }

    /// The best complete path whose answer is of the asked class.
    #[must_use]
    pub fn answer(&self) -> Option<&WalkPath> {
        self.paths.iter().find(|path| path.is_complete())
    }
}

#[path = "resident_exact_recall_path_execution.rs"]
mod execution;
pub use execution::execute_paths;

impl WalkReport {
    fn retain(&mut self, path: WalkPath) {
        let quality = |path: &WalkPath| (path.is_complete(), path.edges.len());
        if let Some(first) = self.paths.first() {
            match quality(&path).cmp(&quality(first)) {
                std::cmp::Ordering::Less => return,
                std::cmp::Ordering::Greater => self.paths.clear(),
                std::cmp::Ordering::Equal => {}
            }
        }
        let compare = |left: &WalkPath, right: &WalkPath| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.anchor.entity.cmp(&right.anchor.entity))
                .then_with(|| {
                    left.edges
                        .iter()
                        .map(PathEdge::statement)
                        .cmp(right.edges.iter().map(PathEdge::statement))
                })
        };
        let Err(position) = self
            .paths
            .binary_search_by(|existing| compare(existing, &path))
        else {
            return;
        };
        let cap = brain_protocol::ops::memory::MAX_PATHS;
        if position < cap {
            if self.paths.len() == cap {
                self.paths.pop();
            }
            self.paths.insert(position, path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::reservation::PageReservation;
    use super::*;
    use crate::query::{attach_reach, Reach};
    use crate::retrieval::fusion::FusedItem;
    use brain_index::RankedItemId;

    #[test]
    fn cited_paths_survive_passage_fusion() {
        let evidence = MemoryId::from_be_bytes([1; 16]);
        let passage = MemoryId::from_be_bytes([2; 16]);
        let anchor = EntityId::from_bytes([3; 16]);
        let destination = EntityId::from_bytes([4; 16]);
        let statement = StatementId::from_bytes([5; 16]);
        let path = WalkPath {
            anchor: PathAnchor {
                entity: anchor,
                operand: 0,
                ambiguous: false,
            },
            edges: vec![PathEdge {
                row: PathEvidence::Claim(statement),
                predicate: PredicateId::from(1),
                end: StepEnd::Subject,
                from: anchor,
                to: StepFar::Entity(destination),
                evidence: vec![evidence],
                proof: Vec::new(),
                truncated: false,
            }],
            completion: WalkCompletion::Complete,
            score: 1.0,
        };
        let mut report = WalkReport::default();
        report.retain(path);
        let mut ranks: Vec<_> = [(passage, 1.0), (MemoryId::from_be_bytes([6; 16]), 0.5)]
            .into_iter()
            .map(|(id, fused_score)| FusedItem {
                id: RankedItemId::Memory(id),
                fused_score,
                contributing: Vec::new(),
                rerank_score: None,
            })
            .collect();
        attach_reach(
            &mut ranks,
            vec![Reach {
                id: evidence,
                score: 0.5,
                proof: statement,
            }],
            3,
            1,
            |proof, _| {
                assert_eq!(proof, statement);
            },
        );
        let answer = report.answer().unwrap();
        let reserved = PageReservation::default().with_walk(answer.reserved_memories());
        reserved.admit_walk(&mut ranks);
        reserved.place(&mut ranks, 2);
        assert_eq!(ranks[0].id, RankedItemId::Memory(passage));
        assert_eq!(ranks[1].id, RankedItemId::Memory(evidence));
        assert_eq!(answer.edges()[0].evidence(), [evidence]);
    }
}
