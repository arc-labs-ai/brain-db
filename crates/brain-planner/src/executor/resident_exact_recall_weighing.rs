//! Bounded weighing of one recall's fused candidates. Diversity requires
//! fully weighed candidates because it can promote any novel hit onto the page.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use brain_core::{MemoryId, MemoryKind};

use crate::retrieval::fusion::FusedItem;

use super::consolidated::ConsolidatedHits;
use super::succession;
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

    /// The `(successor, predecessor)` pairs among `ranked`, which is in
    /// weighted order and holds `page` hits on the recall's page: a
    /// predecessor's claim in a statement cell the recall matched is no
    /// longer current, and its successor holds that cell's current claim.
    fn successions(
        &mut self,
        ranked: &[FusedItem],
        page: usize,
    ) -> RecallResult<Vec<(MemoryId, MemoryId)>> {
        let _ = (ranked, page);
        Ok(Vec::new())
    }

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

/// The candidates weighing removed: those under the salience floor in fused
/// order, withheld summaries in weighted order.
#[derive(Default)]
pub struct WeighingDrops {
    under_salience: Vec<MemoryId>,
    trailing_summaries: Vec<MemoryId>,
}

impl WeighingDrops {
    /// Candidates whose salience at the read time is below the recall's floor.
    pub fn under_salience(&self) -> &[MemoryId] {
        &self.under_salience
    }

    /// `Consolidated` candidates withheld because every source they hold
    /// ranks ahead of them.
    pub fn trailing_summaries(&self) -> &[MemoryId] {
        &self.trailing_summaries
    }
}

/// One recall's candidates in fused score order.
pub struct BoundedWeighing {
    items: Vec<FusedItem>,
    ids: Vec<MemoryId>,
    visits: Vec<Visit>,
    cursor: usize,
    weighed: Vec<usize>,
    limit: usize,
    page: TopScores,
    summaries: ConsolidatedHits,
    weights: HashMap<MemoryId, RecallWeight>,
    exhaustive: bool,
}

impl BoundedWeighing {
    pub fn new(limit: usize) -> Self {
        Self {
            items: Vec::new(),
            ids: Vec::new(),
            visits: Vec::new(),
            cursor: 0,
            weighed: Vec::new(),
            limit,
            page: TopScores::new(limit),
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

    /// Weighs candidates in fused order as far as the page requires.
    pub fn weigh_candidates(
        &mut self,
        reads: &mut impl CandidateReads,
        ranks: Vec<FusedItem>,
    ) -> RecallResult<()> {
        self.append(reads, ranks)?;
        self.settle(reads)
    }

    /// Candidates the recall keeps: every one not under the salience floor.
    pub fn len(&self) -> usize {
        self.visits
            .iter()
            .filter(|visit| !matches!(visit, Visit::Dropped))
            .count()
    }

    /// The weighed hits ordered by weighted score, ties in fused order, each
    /// successor ahead of the predecessors it succeeds, each summary behind
    /// its sources on the page and summaries that trail all their sources
    /// withheld; then every hit not weighed, in fused order. Returns them with
    /// each weighed hit's weight and every candidate weighing removed.
    pub fn finish(
        self,
        reads: &mut impl CandidateReads,
    ) -> RecallResult<(
        Vec<FusedItem>,
        HashMap<MemoryId, RecallWeight>,
        WeighingDrops,
    )> {
        let mut head = Vec::with_capacity(self.weighed.len());
        let mut tail = Vec::new();
        let mut under_salience = Vec::new();
        for ((item, visit), id) in self.items.into_iter().zip(self.visits).zip(self.ids) {
            match visit {
                Visit::Weighed => head.push(item),
                Visit::Dropped => under_salience.push(id),
                Visit::Unread | Visit::Deferred => tail.push(item),
            }
        }
        order_weighted(&mut head);
        let successions = reads.successions(&head, self.limit)?;
        succession::order(&mut head, &successions);
        let trailing_summaries = self
            .summaries
            .place(&mut head, self.limit, || reads.check())?;
        head.extend(tail);
        Ok((
            head,
            self.weights,
            WeighingDrops {
                under_salience,
                trailing_summaries,
            },
        ))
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
            self.ids.push(id);
            self.visits.push(Visit::Unread);
            self.items.push(item);
        }
        Ok(())
    }

    /// The score a candidate must reach to enter a full page.
    fn bar(&self) -> Option<f64> {
        if self.exhaustive {
            return None;
        }
        self.page.bar()
    }

    fn below_bar(&self, score: f64) -> bool {
        self.bar().is_some_and(|bar| score < bar)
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
        if summary {
            self.summaries.note(id, reads.sources(id)?);
        } else {
            self.page.push(score);
        }
        Ok(())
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
