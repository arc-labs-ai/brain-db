//! Bounded weighing of one recall's fused candidates.
//!
//! A weight multiplies a fused score by at most [`RecallWeight::MAX_FACTOR`]
//! and candidates arrive best first, so once the page and the graph seeds are
//! full, a candidate whose fused score times that factor is below the bar
//! reaches neither, and nor does any candidate after it; none of them is read.
//! The bar is the lower of two scores: the `limit`-th best weighed score among
//! hits that no noted summary absorbs, and, until the graph walk has its seeds,
//! the seed count's best weighed direct score. The collapse only raises the
//! summaries it keeps, so the collapsed page's `limit`-th score is never below
//! the bar.
//!
//! A candidate whose weight before its evidence is read already puts it under
//! the bar keeps its claims unread, since stale evidence only halves a score.
//! It is weighed in full if the bar later falls to it. Every candidate that
//! holds a `DerivedFrom` edge to a weighed hit is weighed too, so each summary
//! that could absorb a hit on the page is noted before the collapse. A
//! `Consolidated` candidate is always weighed in full once read.
//!
//! Graph-only hits rank behind every direct hit, scaled by the lowest weighed
//! direct score. They are weighed only once every direct candidate is, so that
//! scale is exact. When direct candidates are left unweighed and no graph-only
//! hit summarises a weighed hit, no graph-only hit can reach the page and none
//! is read. When one does, every direct candidate is weighed first.
//!
//! Hits never weighed follow the weighed ones in fused order.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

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
    /// holds more than the collapse reads.
    fn sources(&mut self, summary: MemoryId) -> RecallResult<Option<Vec<MemoryId>>>;

    /// Every memory that holds a `DerivedFrom` edge to `memory`.
    fn holders(&mut self, memory: MemoryId) -> RecallResult<Vec<MemoryId>>;

    /// Fails once the recall's deadline or budget is spent.
    fn check(&mut self) -> RecallResult<()>;
}

#[derive(Clone, Copy)]
enum Visit {
    Unread,
    /// Under the salience floor; the recall drops it.
    Dropped,
    /// Read, and below the bar before its evidence is read.
    Deferred(RecallWeight),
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
    deferred: Vec<usize>,
    forced: Vec<usize>,
    weighed: Vec<usize>,
    discovered: usize,
    holders: HashMap<MemoryId, Vec<MemoryId>>,
    page: TopScores,
    seeds: TopScores,
    absorbed: HashSet<MemoryId>,
    summaries: ConsolidatedHits,
    weights: HashMap<MemoryId, RecallWeight>,
    trailing: Vec<FusedItem>,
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
            deferred: Vec::new(),
            forced: Vec::new(),
            weighed: Vec::new(),
            discovered: 0,
            holders: HashMap::new(),
            page: TopScores::new(limit),
            seeds: TopScores::new(seeds),
            absorbed: HashSet::new(),
            summaries: ConsolidatedHits::default(),
            weights: HashMap::new(),
            trailing: Vec::new(),
            exhaustive: false,
        }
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

    /// Joins the graph-only candidates `graph` reached. `ranked` turns the
    /// lowest weighed direct score into their fused candidates, best first.
    pub fn weigh_graph(
        &mut self,
        reads: &mut impl CandidateReads,
        graph: &[MemoryId],
        ranked: impl FnOnce(f64) -> Vec<FusedItem>,
    ) -> RecallResult<()> {
        self.seeds = TopScores::new(0);
        if graph.is_empty() {
            return Ok(());
        }
        if !self.is_complete() {
            self.discover(reads)?;
            let graph: HashSet<MemoryId> = graph.iter().copied().collect();
            let summarised = self
                .holders
                .values()
                .flatten()
                .any(|holder| graph.contains(holder));
            if !summarised {
                self.trailing = ranked(self.lowest_direct());
                return Ok(());
            }
            self.exhaustive = true;
            self.settle(reads)?;
            self.exhaustive = false;
        }
        let ranks = ranked(self.lowest_direct());
        self.discover(reads)?;
        let start = self.items.len();
        self.append(reads, ranks)?;
        for holders in self.holders.values() {
            for holder in holders {
                if let Some(&at) = self.positions.get(holder) {
                    if at >= start {
                        self.forced.push(at);
                    }
                }
            }
        }
        self.settle(reads)
    }

    /// Candidates the recall keeps: every one not under the salience floor.
    pub fn len(&self) -> usize {
        self.visits
            .iter()
            .filter(|visit| !matches!(visit, Visit::Dropped))
            .count()
            + self.trailing.len()
    }

    /// The weighed hits ordered by weighted score, ties in fused order, with
    /// the noted summaries collapsed; then every hit not weighed, in fused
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
                Visit::Unread | Visit::Deferred(_) => tail.push(item),
            }
        }
        order_weighted(&mut head);
        self.summaries.collapse(&mut head, checkpoint)?;
        head.extend(tail);
        head.extend(self.trailing);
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
            && self
                .deferred
                .iter()
                .all(|at| !matches!(self.visits[*at], Visit::Deferred(_)))
    }

    fn settle(&mut self, reads: &mut impl CandidateReads) -> RecallResult<()> {
        loop {
            while self.cursor < self.items.len() {
                if self.cursor.is_multiple_of(CHECKPOINT_INTERVAL) {
                    reads.check()?;
                }
                let unread = matches!(self.visits[self.cursor], Visit::Unread);
                let best = self.items[self.cursor].fused_score * RecallWeight::MAX_FACTOR;
                if unread && self.below_bar(best) {
                    break;
                }
                self.cursor += 1;
                self.visit(reads, self.cursor - 1)?;
            }
            if !self.is_complete() {
                self.discover(reads)?;
            }
            let mut pending = std::mem::take(&mut self.forced);
            for &at in &self.deferred {
                if let Visit::Deferred(weight) = self.visits[at] {
                    if !self.below_bar(self.items[at].fused_score * weight.factor()) {
                        pending.push(at);
                    }
                }
            }
            pending.retain(|at| matches!(self.visits[*at], Visit::Unread | Visit::Deferred(_)));
            if pending.is_empty() {
                return Ok(());
            }
            for (count, at) in pending.into_iter().enumerate() {
                if count.is_multiple_of(CHECKPOINT_INTERVAL) {
                    reads.check()?;
                }
                self.visit(reads, at)?;
            }
            let visits = &self.visits;
            self.deferred
                .retain(|at| matches!(visits[*at], Visit::Deferred(_)));
        }
    }

    fn visit(&mut self, reads: &mut impl CandidateReads, at: usize) -> RecallResult<()> {
        let id = self.ids[at];
        let (weight, summary) = match self.visits[at] {
            Visit::Weighed | Visit::Dropped => return Ok(()),
            Visit::Deferred(weight) => (weight, false),
            Visit::Unread => match reads.weigh(id)? {
                Some((weight, kind)) => (weight, kind == MemoryKind::Consolidated),
                None => {
                    self.visits[at] = Visit::Dropped;
                    return Ok(());
                }
            },
        };
        if !summary && self.below_bar(self.items[at].fused_score * weight.factor()) {
            if matches!(self.visits[at], Visit::Unread) {
                self.visits[at] = Visit::Deferred(weight);
                self.deferred.push(at);
            }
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
        let noted = match summary {
            true => reads.sources(id)?.map(|sources| self.note(id, sources)),
            false => None,
        };
        if noted.is_some() || self.absorbed.contains(&id) {
            self.refill_page();
        } else {
            self.page.push(score);
        }
        Ok(())
    }

    /// Notes `summary` with its `sources`, which leave the page's scores.
    fn note(&mut self, summary: MemoryId, sources: Vec<MemoryId>) {
        for source in &sources {
            if *source != summary {
                self.absorbed.insert(*source);
            }
        }
        self.summaries.note(summary, sources);
    }

    /// Refills the page's scores from every weighed hit no noted summary
    /// absorbs, each noted summary at the best score among itself and its
    /// weighed sources.
    fn refill_page(&mut self) {
        let raised: HashMap<MemoryId, f64> = self
            .summaries
            .raised(|memory| {
                let at = *self.positions.get(&memory)?;
                matches!(self.visits[at], Visit::Weighed).then(|| self.items[at].fused_score)
            })
            .collect();
        let scores = self
            .weighed
            .iter()
            .map(|at| self.ids[*at])
            .filter(|id| !self.absorbed.contains(id))
            .map(|id| {
                raised
                    .get(&id)
                    .copied()
                    .unwrap_or(self.items[self.positions[&id]].fused_score)
            });
        self.page.refill(scores);
    }

    /// Reads the holders of every weighed hit not yet asked, and queues each
    /// holder that is a candidate not yet weighed.
    fn discover(&mut self, reads: &mut impl CandidateReads) -> RecallResult<()> {
        while self.discovered < self.weighed.len() {
            if self.discovered.is_multiple_of(CHECKPOINT_INTERVAL) {
                reads.check()?;
            }
            let id = self.ids[self.weighed[self.discovered]];
            self.discovered += 1;
            let holders = reads.holders(id)?;
            for holder in &holders {
                if let Some(&at) = self.positions.get(holder) {
                    if matches!(self.visits[at], Visit::Unread | Visit::Deferred(_)) {
                        self.forced.push(at);
                    }
                }
            }
            if !holders.is_empty() {
                self.holders.insert(id, holders);
            }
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

    fn refill(&mut self, scores: impl Iterator<Item = f64>) {
        self.heap.clear();
        for score in scores {
            self.push(score);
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
