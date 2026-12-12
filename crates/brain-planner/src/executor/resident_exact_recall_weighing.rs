//! Bounded weighing of one recall's fused candidates. The page cutoff uses
//! only ordinary hits because a summary can be redundant. The graph seed
//! cutoff uses every weighed direct hit. Diversity requires fully weighed
//! candidates because it can promote any novel hit onto the page.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use brain_core::{MemoryId, MemoryKind};

use crate::retrieval::fusion::FusedItem;

use super::consolidated::ConsolidatedHits;
use super::{
    memory_id_for_hydration, order_weighted, RecallResult, RecallWeight, CHECKPOINT_INTERVAL,
};

/// Drop a candidate whose initial salience is below the read floor.
pub fn weigh_at_salience_floor<T>(
    initial: f32,
    floor: f32,
    weigh: impl FnOnce() -> RecallResult<Option<T>>,
) -> RecallResult<Option<T>> {
    if initial < floor {
        return Ok(None);
    }
    weigh()
}

#[cfg(test)]
#[test]
fn salience_floor_unavailable_hint_weighs() {
    let calls = std::cell::Cell::new(0);
    let weigh = || {
        calls.set(calls.get() + 1);
        Ok(Some(7))
    };

    assert_eq!(
        weigh_at_salience_floor(f32::NAN, 0.5, weigh).unwrap(),
        Some(7)
    );
    assert_eq!(weigh_at_salience_floor(0.5, 0.5, weigh).unwrap(), Some(7));
    assert_eq!(weigh_at_salience_floor(0.25, 0.5, weigh).unwrap(), None);
    assert_eq!(calls.get(), 2);
}

/// The reads weighing makes, all inside one recall snapshot.
pub trait CandidateReads {
    /// `memory`'s weight before its evidence is read, with its kind, or
    /// `None` when its salience at the read time is below the floor.
    fn weigh(&mut self, memory: MemoryId) -> RecallResult<Option<(RecallWeight, MemoryKind)>>;

    /// `weight` with its stale flag set from the claims `memory` evidences.
    fn evidence(&mut self, memory: MemoryId, weight: RecallWeight) -> RecallResult<RecallWeight>;

    /// The sources `summary` holds a `DerivedFrom` edge to, or `None` when it
    /// holds more than recall reads.
    fn sources(&mut self, summary: MemoryId) -> RecallResult<Option<Vec<MemoryId>>>;

    /// Fails once the recall's deadline or budget is spent.
    fn check(&mut self) -> RecallResult<()>;
}

#[derive(Clone, Copy)]
enum Visit {
    Unread,
    /// Under the salience floor; the recall drops it.
    Dropped,
    /// Read, and below the bar before its evidence is read.
    Deferred,
    /// Its fused score is its weighted score.
    Weighed,
}

/// One recall's fused candidates as weighing reaches them: direct candidates
/// first, then graph-only candidates, each run in fused order.
pub struct BoundedWeighing {
    items: Vec<FusedItem>,
    ids: Vec<MemoryId>,
    visits: Vec<Visit>,
    positions: HashMap<MemoryId, usize>,
    direct: usize,
    cursor: usize,
    weighed: Vec<usize>,
    page: TopScores,
    seeds: TopScores,
    summaries: ConsolidatedHits,
    weights: HashMap<MemoryId, RecallWeight>,
    exhaustive: bool,
}

impl BoundedWeighing {
    /// Weighing for a page of `limit` hits whose graph walk, if any, starts
    /// from the best `seeds` direct hits.
    pub fn new(limit: usize, seeds: usize) -> Self {
        Self {
            items: Vec::new(),
            ids: Vec::new(),
            visits: Vec::new(),
            positions: HashMap::new(),
            direct: 0,
            cursor: 0,
            weighed: Vec::new(),
            page: TopScores::new(limit),
            seeds: TopScores::new(seeds),
            summaries: ConsolidatedHits::default(),
            weights: HashMap::new(),
            exhaustive: false,
        }
    }

    /// Require weighted scores for the entire candidate pool.
    pub fn require_complete(mut self, complete: bool) -> Self {
        self.exhaustive = complete;
        self
    }

    /// Weighs the direct candidates `ranks`, in fused order, as far as the
    /// page and the graph seeds need.
    pub fn weigh_direct(
        &mut self,
        reads: &mut impl CandidateReads,
        ranks: Vec<FusedItem>,
    ) -> RecallResult<()> {
        self.append(reads, ranks)?;
        self.direct = self.items.len();
        self.settle(reads)
    }

    /// The best `count` weighed direct hits, ties in fused order.
    pub fn seeds(&self, count: usize) -> Vec<MemoryId> {
        let mut direct: Vec<usize> = self
            .weighed
            .iter()
            .copied()
            .filter(|at| *at < self.direct)
            .collect();
        direct.sort_by(|left, right| {
            self.items[*right]
                .fused_score
                .total_cmp(&self.items[*left].fused_score)
                .then(left.cmp(right))
        });
        direct
            .into_iter()
            .take(count)
            .map(|at| self.ids[at])
            .collect()
    }

    /// Whether `memory` is a direct candidate.
    pub fn is_direct(&self, memory: MemoryId) -> bool {
        self.positions
            .get(&memory)
            .is_some_and(|at| *at < self.direct)
    }

    /// Joins candidates reached only by graph expansion. `ranked` turns the
    /// lowest weighed direct score into their fused candidates, best first.
    pub fn weigh_graph(
        &mut self,
        reads: &mut impl CandidateReads,
        ranked: impl FnOnce(f64) -> Vec<FusedItem>,
    ) -> RecallResult<()> {
        self.seeds = TopScores::new(0);
        let direct_complete = self.is_complete();
        self.append(reads, ranked(self.lowest_direct()))?;
        if direct_complete {
            self.settle(reads)?;
        }
        Ok(())
    }

    /// Candidates the recall keeps: every one not under the salience floor.
    pub fn len(&self) -> usize {
        self.visits
            .iter()
            .filter(|visit| !matches!(visit, Visit::Dropped))
            .count()
    }

    /// The weighed hits ordered by weighted score, ties in fused order, with
    /// redundant summaries removed; then every hit not weighed, in fused
    /// order. Returns them with each weighed hit's weight.
    pub fn finish(
        self,
        checkpoint: impl FnMut() -> RecallResult<()>,
    ) -> RecallResult<(Vec<FusedItem>, HashMap<MemoryId, RecallWeight>)> {
        let mut head = Vec::with_capacity(self.weighed.len());
        let mut tail = Vec::new();
        for (item, visit) in self.items.into_iter().zip(self.visits) {
            match visit {
                Visit::Weighed => head.push(item),
                Visit::Dropped => {}
                Visit::Unread | Visit::Deferred => tail.push(item),
            }
        }
        order_weighted(&mut head);
        self.summaries.retain_novel(
            &mut head,
            |id| self.positions.contains_key(&id),
            checkpoint,
        )?;
        head.extend(tail);
        Ok((head, self.weights))
    }

    fn append(
        &mut self,
        reads: &mut impl CandidateReads,
        ranks: Vec<FusedItem>,
    ) -> RecallResult<()> {
        self.items.reserve(ranks.len());
        for item in ranks {
            let at = self.items.len();
            if at.is_multiple_of(CHECKPOINT_INTERVAL) {
                reads.check()?;
            }
            let id = memory_id_for_hydration(item.id)?;
            self.positions.insert(id, at);
            self.ids.push(id);
            self.visits.push(Visit::Unread);
            self.items.push(item);
        }
        Ok(())
    }

    /// The score a candidate must reach to enter the page or the seeds;
    /// `None` while either still has room.
    fn bar(&self) -> Option<f64> {
        if self.exhaustive {
            return None;
        }
        Some(self.page.bar()?.min(self.seeds.bar()?))
    }

    fn below_bar(&self, score: f64) -> bool {
        self.bar().is_some_and(|bar| score < bar)
    }

    /// Whether every candidate is weighed or dropped.
    fn is_complete(&self) -> bool {
        self.cursor == self.items.len()
            && !self
                .visits
                .iter()
                .any(|visit| matches!(visit, Visit::Deferred))
    }

    fn settle(&mut self, reads: &mut impl CandidateReads) -> RecallResult<()> {
        while self.cursor < self.items.len() {
            if self.cursor.is_multiple_of(CHECKPOINT_INTERVAL) {
                reads.check()?;
            }
            let best = self.items[self.cursor].fused_score * RecallWeight::MAX_FACTOR;
            if self.below_bar(best) {
                break;
            }
            self.cursor += 1;
            self.visit(reads, self.cursor - 1)?;
        }
        Ok(())
    }

    fn visit(&mut self, reads: &mut impl CandidateReads, at: usize) -> RecallResult<()> {
        let id = self.ids[at];
        let (weight, summary) = match self.visits[at] {
            Visit::Weighed | Visit::Dropped | Visit::Deferred => return Ok(()),
            Visit::Unread => match reads.weigh(id)? {
                Some((weight, kind)) => (weight, kind == MemoryKind::Consolidated),
                None => {
                    self.visits[at] = Visit::Dropped;
                    return Ok(());
                }
            },
        };
        if !summary && self.below_bar(self.items[at].fused_score * weight.factor()) {
            self.visits[at] = Visit::Deferred;
            return Ok(());
        }
        let weight = reads.evidence(id, weight)?;
        self.items[at].fused_score *= weight.factor();
        self.visits[at] = Visit::Weighed;
        self.weights.insert(id, weight);
        let score = self.items[at].fused_score;
        self.weighed.push(at);
        if at < self.direct {
            self.seeds.push(score);
        }
        if summary {
            if let Some(sources) = reads.sources(id)? {
                self.summaries.note(id, sources);
            }
        } else {
            self.page.push(score);
        }
        Ok(())
    }

    fn lowest_direct(&self) -> f64 {
        self.weighed
            .iter()
            .filter(|at| **at < self.direct)
            .map(|at| self.items[*at].fused_score)
            .min_by(f64::total_cmp)
            .unwrap_or(0.0)
    }
}

/// The best `capacity` scores pushed so far.
struct TopScores {
    capacity: usize,
    heap: BinaryHeap<Reverse<Score>>,
}

impl TopScores {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            heap: BinaryHeap::with_capacity(capacity.saturating_add(1)),
        }
    }

    fn push(&mut self, score: f64) {
        if self.capacity == 0 {
            return;
        }
        self.heap.push(Reverse(Score(score)));
        if self.heap.len() > self.capacity {
            self.heap.pop();
        }
    }

    /// The lowest of the best `capacity` scores once there are that many;
    /// with no capacity, every score is below it.
    fn bar(&self) -> Option<f64> {
        if self.capacity == 0 {
            return Some(f64::INFINITY);
        }
        if self.heap.len() < self.capacity {
            return None;
        }
        self.heap.peek().map(|lowest| lowest.0 .0)
    }
}

/// A weighted score ordered by [`f64::total_cmp`].
struct Score(f64);

impl PartialEq for Score {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Score {}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_weighing_tests.rs"]
mod tests;
