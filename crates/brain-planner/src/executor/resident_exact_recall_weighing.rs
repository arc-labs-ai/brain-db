//! Bounded weighing of one recall's fused candidates. Weighing orders exactly
//! the candidates a recall can read past its page: diversity reads the
//! weighted order as deep as its pool, so weighing reaches that depth and
//! leaves every candidate whose fused score cannot climb into it unread.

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

    /// The successions among `ranked`, every candidate with the weighed ones
    /// first in weighted order, whose first `page` are the recall's page: the
    /// `(successor, predecessor)` pairs where a predecessor's claim in a
    /// statement cell the recall matched is no longer current and its
    /// successor holds that cell's current claim; and the history of every
    /// current claim the recall matched.
    fn successions(
        &mut self,
        ranked: &[MemoryId],
        page: usize,
    ) -> RecallResult<succession::Successions> {
        let _ = (ranked, page);
        Ok(succession::Successions::default())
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
        }
    }

    /// Orders the first `depth` candidates exactly as weighing every candidate
    /// would, never fewer than the page: a candidate is read only while its
    /// fused score, raised by the largest weight, could still reach the
    /// `depth`-th weighted score.
    #[must_use]
    pub fn ordered_through(mut self, depth: usize) -> Self {
        self.page = TopScores::new(depth.max(self.limit));
        self
    }

    /// Weighs each of `memories` the candidates hold, whatever its score:
    /// memories a later stage places on the page by rule rather than by score.
    pub fn weigh_held(
        &mut self,
        reads: &mut impl CandidateReads,
        memories: impl IntoIterator<Item = MemoryId>,
    ) -> RecallResult<()> {
        let positions = self.positions();
        for memory in memories {
            if let Some(&at) = positions.get(&memory) {
                self.weigh_now(reads, at)?;
            }
        }
        Ok(())
    }

    fn positions(&self) -> HashMap<MemoryId, usize> {
        self.ids
            .iter()
            .enumerate()
            .map(|(at, id)| (*id, at))
            .collect()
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
    /// successor ahead of the predecessors it succeeds, the history of each
    /// current claim the recall matched just behind its holder, each summary
    /// behind its sources and summaries that trail all their sources
    /// withheld; then every hit not weighed, in fused order. A candidate a
    /// succession reorders (a successor, its predecessor, a matched claim's
    /// holder or a memory in its history), or a source of a weighed summary,
    /// is weighed whatever its score. Returns them with each weighed hit's
    /// weight, every candidate weighing removed, and the `(holder, earlier)`
    /// history pairs it placed.
    #[allow(clippy::type_complexity)]
    pub fn finish(
        mut self,
        reads: &mut impl CandidateReads,
    ) -> RecallResult<(
        Vec<FusedItem>,
        HashMap<MemoryId, RecallWeight>,
        WeighingDrops,
        Vec<(MemoryId, MemoryId)>,
    )> {
        let successions = reads.successions(&self.candidates(), self.limit)?;
        let positions = self.positions();
        // Every memory a succession reorders is weighed, so a reorder moves
        // weighted scores only.
        let reordered: Vec<MemoryId> = successions
            .displaced()
            .iter()
            .flat_map(|&(successor, predecessor)| [successor, predecessor])
            .chain(
                successions
                    .history()
                    .iter()
                    .flat_map(|&(holder, earlier)| [holder, earlier]),
            )
            .collect();
        for memory in reordered {
            if let Some(&at) = positions.get(&memory) {
                self.weigh_now(reads, at)?;
            }
        }
        let mut noted = 0;
        while noted < self.summaries.noted() {
            let sources = self.summaries.sources_from(noted);
            noted = self.summaries.noted();
            for memory in sources {
                if let Some(&at) = positions.get(&memory) {
                    self.weigh_now(reads, at)?;
                }
            }
        }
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
        succession::order(&mut head, successions.displaced());
        succession::follow(&mut head, successions.history());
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
            successions.history().to_vec(),
        ))
    }

    /// Every candidate not under the salience floor: the weighed ones in
    /// weighted order, then the rest in fused order.
    fn candidates(&self) -> Vec<MemoryId> {
        let mut weighed: Vec<usize> = self.weighed.clone();
        weighed.sort_by(|&left, &right| {
            self.items[right]
                .fused_score
                .total_cmp(&self.items[left].fused_score)
                .then(left.cmp(&right))
        });
        let mut candidates: Vec<MemoryId> = weighed.into_iter().map(|at| self.ids[at]).collect();
        candidates.extend(
            self.ids
                .iter()
                .zip(&self.visits)
                .filter(|(_, visit)| matches!(visit, Visit::Unread | Visit::Deferred))
                .map(|(id, _)| *id),
        );
        candidates
    }

    /// Weighs the candidate at `at` whatever its score; a summary is noted
    /// with its sources.
    fn weigh_now(&mut self, reads: &mut impl CandidateReads, at: usize) -> RecallResult<()> {
        if !matches!(self.visits[at], Visit::Unread | Visit::Deferred) {
            return Ok(());
        }
        let id = self.ids[at];
        let Some((weight, kind)) = reads.weigh(id)? else {
            self.visits[at] = Visit::Dropped;
            return Ok(());
        };
        let weight = reads.evidence(id, weight)?;
        self.items[at].fused_score *= weight.factor();
        self.visits[at] = Visit::Weighed;
        self.weights.insert(id, weight);
        self.weighed.push(at);
        if kind == MemoryKind::Consolidated {
            self.summaries.note(id, reads.sources(id)?);
        }
        Ok(())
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

    /// The score a candidate must reach to enter the ordered depth once it
    /// is full.
    fn bar(&self) -> Option<f64> {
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
