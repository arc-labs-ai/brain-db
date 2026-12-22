//! Succession between one recall's candidates.
//!
//! A memory whose claim in a statement cell is no longer current — superseded,
//! contested, withdrawn, or past the end of its validity — is succeeded by a
//! candidate that holds that cell's current claim. When the recall matched a
//! statement in the cell, the successor ranks ahead of its predecessor: it
//! takes the predecessor's place, and the predecessor takes the successor's.
//! A cell no candidate holds currently (a contested cell) names no successor.
//!
//! A cell's history follows its current state: a candidate evidencing a claim
//! that the current claim the recall matched displaced, along the claim's
//! `supersedes` chain, ranks just behind the candidate holding the current
//! claim, newest first. A question about the earlier value reaches it beside
//! the value that replaced it, and a question about the current value gets
//! the current value first.

use std::collections::{BTreeSet, HashMap, HashSet};

use brain_core::MemoryId;
use brain_index::RankedItemId;

use crate::retrieval::fusion::FusedItem;

/// The most claims recall reads back along one current claim's `supersedes`
/// chain.
pub const HISTORY_CLAIMS: usize = 3;

/// The most memories recall reads as evidence of one displaced claim.
pub const HISTORY_EVIDENCE: usize = 4;

/// A statement cell: the subject entity and the predicate a claim fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cell {
    subject: [u8; 16],
    predicate: u32,
}

impl Cell {
    pub fn new(subject: [u8; 16], predicate: u32) -> Self {
        Self { subject, predicate }
    }
}

/// Whether a claim holds at the recall's read time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standing {
    Current,
    Retired,
    /// A value the source denies: it says what the subject does not hold, so
    /// its memory neither holds the cell nor gave the cell up.
    Denied,
    /// A value that takes effect later: its memory holds nothing yet and has
    /// given nothing up.
    Planned,
}

/// One claim a memory evidences: its cell and its standing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellClaim {
    cell: Cell,
    standing: Standing,
}

impl CellClaim {
    pub fn new(cell: Cell, standing: Standing) -> Self {
        Self { cell, standing }
    }

    pub fn cell(&self) -> Cell {
        self.cell
    }

    /// Whether the claim holds its cell at the recall's read time.
    pub fn is_current(&self) -> bool {
        self.standing == Standing::Current
    }
}

/// The cells one recall matched and the claims its candidates evidence.
#[derive(Default)]
pub struct SuccessionEvidence {
    asked: HashSet<Cell>,
    holders: HashMap<Cell, BTreeSet<MemoryId>>,
    retired: HashMap<MemoryId, BTreeSet<Cell>>,
}

impl SuccessionEvidence {
    /// Records that the recall matched a statement in `cell`.
    pub fn ask(&mut self, cell: Cell) {
        self.asked.insert(cell);
    }

    /// Whether the recall matched a statement in any cell.
    pub fn is_empty(&self) -> bool {
        self.asked.is_empty()
    }

    /// Records that `memory` evidences `claim`.
    pub fn hold(&mut self, memory: MemoryId, claim: CellClaim) {
        match claim.standing {
            Standing::Current => {
                self.holders.entry(claim.cell).or_default().insert(memory);
            }
            Standing::Retired => {
                self.retired.entry(memory).or_default().insert(claim.cell);
            }
            Standing::Denied | Standing::Planned => {}
        }
    }

    /// The `(successor, predecessor)` pairs: the predecessor's claim in a
    /// matched cell is retired, it holds no current claim there, and the
    /// successor does. Each pair once, in memory order.
    pub fn pairs(&self) -> Vec<(MemoryId, MemoryId)> {
        let mut pairs = BTreeSet::new();
        for (&predecessor, cells) in &self.retired {
            for cell in cells.iter().filter(|cell| self.asked.contains(cell)) {
                let Some(holders) = self.holders.get(cell) else {
                    continue;
                };
                if holders.contains(&predecessor) {
                    continue;
                }
                for &successor in holders {
                    pairs.insert((successor, predecessor));
                }
            }
        }
        pairs.into_iter().collect()
    }
}

/// What one recall's candidates say about the cells it matched.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Successions {
    displaced: Vec<(MemoryId, MemoryId)>,
    history: Vec<(MemoryId, MemoryId)>,
}

impl Successions {
    /// `displaced` are the `(successor, predecessor)` pairs of
    /// [`SuccessionEvidence::pairs`]; `history` the `(holder, earlier)` pairs
    /// of a current claim's holder and each memory evidencing a claim it
    /// displaced, in chain order, newest first.
    pub fn new(displaced: Vec<(MemoryId, MemoryId)>, history: Vec<(MemoryId, MemoryId)>) -> Self {
        Self { displaced, history }
    }

    pub fn displaced(&self) -> &[(MemoryId, MemoryId)] {
        &self.displaced
    }

    pub fn history(&self) -> &[(MemoryId, MemoryId)] {
        &self.history
    }

    /// The memories of [`Self::history`] behind their holders, each once.
    pub fn earlier(&self) -> impl Iterator<Item = MemoryId> + '_ {
        let mut seen = HashSet::new();
        self.history
            .iter()
            .map(|&(_, earlier)| earlier)
            .filter(move |earlier| seen.insert(*earlier))
    }
}

/// Places every earlier memory in `history`, in weighted `items`, just behind
/// the holder of the current claim that displaced its claim, when it ranks
/// lower: the earlier memories of one holder follow it in `history` order.
/// Scores only rise, so a memory already ahead of its holder keeps its place.
pub fn follow(items: &mut [FusedItem], history: &[(MemoryId, MemoryId)]) {
    if history.is_empty() {
        return;
    }
    let positions: HashMap<MemoryId, usize> = items
        .iter()
        .enumerate()
        .filter_map(|(at, item)| match item.id {
            RankedItemId::Memory(id) => Some((id, at)),
            _ => None,
        })
        .collect();
    let mut behind: HashMap<MemoryId, f64> = HashMap::new();
    let mut placed = HashSet::new();
    let mut moved = false;
    for &(holder, earlier) in history {
        let (Some(&holder_at), Some(&earlier_at)) =
            (positions.get(&holder), positions.get(&earlier))
        else {
            continue;
        };
        if holder == earlier || !placed.insert(earlier) {
            continue;
        }
        let last = *behind.entry(holder).or_insert(items[holder_at].fused_score);
        let score = last.next_down();
        if items[earlier_at].fused_score < score {
            items[earlier_at].fused_score = score;
            moved = true;
        }
        behind.insert(holder, items[earlier_at].fused_score.min(last));
    }
    if moved {
        items.sort_by(|left, right| right.fused_score.total_cmp(&left.fused_score));
    }
}

/// Reorders `items`, in weighted order, so that every successor in `pairs`
/// ranks ahead of its predecessor. A successor at or below its predecessor
/// takes the predecessor's score, and the predecessor takes the successor's
/// (or the next score below, when they were equal). Repeats until no pair is
/// out of order, at most once per pair plus one; then reorders by score.
pub fn order(items: &mut [FusedItem], pairs: &[(MemoryId, MemoryId)]) {
    if pairs.is_empty() {
        return;
    }
    let positions: HashMap<MemoryId, usize> = items
        .iter()
        .enumerate()
        .filter_map(|(at, item)| match item.id {
            RankedItemId::Memory(id) => Some((id, at)),
            _ => None,
        })
        .collect();
    let present: Vec<(usize, usize)> = pairs
        .iter()
        .filter_map(|(successor, predecessor)| {
            Some((*positions.get(successor)?, *positions.get(predecessor)?))
        })
        .collect();
    let mut moved = false;
    for _ in 0..=present.len() {
        let mut changed = false;
        for &(successor, predecessor) in &present {
            let (low, high) = (items[successor].fused_score, items[predecessor].fused_score);
            if low < high || (low == high && successor > predecessor) {
                items[successor].fused_score = high;
                items[predecessor].fused_score = if low < high { low } else { high.next_down() };
                changed = true;
            }
        }
        if !changed {
            break;
        }
        moved = true;
    }
    if moved {
        items.sort_by(|left, right| right.fused_score.total_cmp(&left.fused_score));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(slot: u64) -> MemoryId {
        MemoryId::pack(7, slot, 1)
    }

    fn fused(id: MemoryId, score: f64) -> FusedItem {
        FusedItem {
            id: RankedItemId::Memory(id),
            fused_score: score,
            contributing: Vec::new(),
            rerank_score: None,
        }
    }

    fn ids(items: &[FusedItem]) -> Vec<MemoryId> {
        items
            .iter()
            .map(|item| match item.id {
                RankedItemId::Memory(id) => id,
                _ => unreachable!("memory candidates only"),
            })
            .collect()
    }

    fn cell(subject: u8, predicate: u32) -> Cell {
        Cell::new([subject; 16], predicate)
    }

    /// A sensor's superseded reading, a lease's superseded notice period and
    /// a patient's superseded dose: in each the memory holding the current
    /// claim succeeds the memory whose claim it displaced.
    #[test]
    fn the_current_claim_holder_succeeds_the_memory_whose_claim_it_displaced() {
        for (subject, predicate) in [(1, 10), (2, 20), (3, 30)] {
            let (older, newer, unrelated) = (id(1), id(2), id(3));
            let mut evidence = SuccessionEvidence::default();
            evidence.ask(cell(subject, predicate));
            evidence.hold(
                older,
                CellClaim::new(cell(subject, predicate), Standing::Retired),
            );
            evidence.hold(
                newer,
                CellClaim::new(cell(subject, predicate), Standing::Current),
            );
            evidence.hold(unrelated, CellClaim::new(cell(9, 99), Standing::Current));
            assert_eq!(evidence.pairs(), [(newer, older)]);

            let mut items = vec![fused(older, 0.9), fused(unrelated, 0.5), fused(newer, 0.4)];
            order(&mut items, &evidence.pairs());
            assert_eq!(ids(&items), [newer, unrelated, older]);
            assert_eq!(items[0].fused_score, 0.9);
            assert_eq!(items[2].fused_score, 0.4);
        }
    }

    /// A value that takes effect later holds nothing yet: before "starting
    /// Monday, 10:00" begins, the memory stating 9:30 is not succeeded by it.
    #[test]
    fn a_planned_value_neither_holds_nor_gives_up_its_cell() {
        let (older, newer) = (id(1), id(2));
        let mut evidence = SuccessionEvidence::default();
        evidence.ask(cell(1, 10));
        evidence.hold(older, CellClaim::new(cell(1, 10), Standing::Current));
        evidence.hold(newer, CellClaim::new(cell(1, 10), Standing::Planned));
        assert!(evidence.pairs().is_empty());
    }

    /// "Our standup is at 9:30, not 9:00", then "the standup moves to 10:00":
    /// the first memory still records the denied 9:00, which holds nothing,
    /// so the memory holding 10:00 succeeds it. Same for a dose ("5 mg, not
    /// 10 mg") and a delivery dock ("dock 3 instead of dock 1").
    #[test]
    fn a_denied_value_does_not_hold_the_cell_for_its_memory() {
        for (subject, predicate) in [(1, 10), (2, 20), (3, 30)] {
            let (older, newer) = (id(1), id(2));
            let mut evidence = SuccessionEvidence::default();
            evidence.ask(cell(subject, predicate));
            evidence.hold(
                older,
                CellClaim::new(cell(subject, predicate), Standing::Retired),
            );
            evidence.hold(
                older,
                CellClaim::new(cell(subject, predicate), Standing::Denied),
            );
            evidence.hold(
                newer,
                CellClaim::new(cell(subject, predicate), Standing::Current),
            );
            assert_eq!(evidence.pairs(), [(newer, older)]);
        }
    }

    /// A retired claim in a cell the recall never matched orders nothing:
    /// the query is not about that fact.
    #[test]
    fn a_cell_the_recall_did_not_match_orders_nothing() {
        let (older, newer) = (id(1), id(2));
        let mut evidence = SuccessionEvidence::default();
        evidence.ask(cell(5, 50));
        evidence.hold(older, CellClaim::new(cell(1, 10), Standing::Retired));
        evidence.hold(newer, CellClaim::new(cell(1, 10), Standing::Current));
        assert!(evidence.pairs().is_empty());
    }

    /// A contested cell has no current claim, so no candidate succeeds the
    /// memories contesting it; a memory that also holds the current claim is
    /// not its own predecessor.
    #[test]
    fn a_contested_cell_names_no_successor() {
        let (first, second, restated) = (id(1), id(2), id(3));
        let mut evidence = SuccessionEvidence::default();
        evidence.ask(cell(1, 10));
        evidence.hold(first, CellClaim::new(cell(1, 10), Standing::Retired));
        evidence.hold(second, CellClaim::new(cell(1, 10), Standing::Retired));
        assert!(evidence.pairs().is_empty());

        evidence.ask(cell(2, 20));
        evidence.hold(restated, CellClaim::new(cell(2, 20), Standing::Retired));
        evidence.hold(restated, CellClaim::new(cell(2, 20), Standing::Current));
        assert!(evidence.pairs().is_empty());
    }

    /// A chain of displacements ends with the current holder first, and a
    /// successor already ahead keeps its place.
    #[test]
    fn a_chain_of_successors_orders_newest_first() {
        let (oldest, middle, newest) = (id(1), id(2), id(3));
        let mut items = vec![fused(oldest, 0.9), fused(middle, 0.6), fused(newest, 0.3)];
        order(
            &mut items,
            &[(middle, oldest), (newest, middle), (newest, oldest)],
        );
        assert_eq!(ids(&items), [newest, middle, oldest]);

        let mut ahead = vec![fused(newest, 0.9), fused(oldest, 0.5)];
        order(&mut ahead, &[(newest, oldest)]);
        assert_eq!(ids(&ahead), [newest, oldest]);
        assert_eq!(ahead[1].fused_score, 0.5);
    }

    /// The memory of an earlier value (a city someone moved away from, a
    /// price a renegotiation replaced) ranks just behind the memory of the
    /// value that replaced it, above memories that matched the question
    /// better on their own, whatever each scored.
    #[test]
    fn an_earlier_value_ranks_just_behind_the_value_that_replaced_it() {
        for (earlier_score, unrelated_score) in [(0.1, 0.5), (0.2, 0.8), (0.05, 0.3)] {
            let (current, unrelated, earlier) = (id(1), id(2), id(3));
            let mut items = vec![
                fused(current, 0.9),
                fused(unrelated, unrelated_score),
                fused(earlier, earlier_score),
            ];
            follow(&mut items, &[(current, earlier)]);
            assert_eq!(ids(&items), [current, earlier, unrelated]);
            assert_eq!(items[0].fused_score, 0.9);
            assert!(items[1].fused_score < 0.9);
        }
    }

    /// Two earlier values of one cell follow the current one in chain
    /// order, newest first, whatever their own scores.
    #[test]
    fn a_chain_of_earlier_values_follows_the_current_one_newest_first() {
        let (current, previous, oldest, unrelated) = (id(1), id(2), id(3), id(4));
        let mut items = vec![
            fused(current, 0.9),
            fused(unrelated, 0.6),
            fused(oldest, 0.3),
            fused(previous, 0.1),
        ];
        follow(&mut items, &[(current, previous), (current, oldest)]);
        assert_eq!(ids(&items), [current, previous, oldest, unrelated]);
    }

    /// History never lowers a memory: one already ranked ahead of the holder
    /// of the current claim keeps its place, and a memory not among the
    /// candidates moves nothing.
    #[test]
    fn history_never_lowers_a_memory_or_reaches_past_the_candidates() {
        let (current, earlier, absent) = (id(1), id(2), id(3));
        let mut items = vec![fused(earlier, 0.9), fused(current, 0.5)];
        follow(&mut items, &[(current, earlier), (current, absent)]);
        assert_eq!(ids(&items), [earlier, current]);
        assert_eq!(items[0].fused_score, 0.9);
        assert_eq!(items[1].fused_score, 0.5);
    }

    /// Equal scores still put the successor first.
    #[test]
    fn a_tied_successor_ranks_first() {
        let (older, newer) = (id(1), id(2));
        let mut items = vec![fused(older, 0.5), fused(newer, 0.5)];
        order(&mut items, &[(newer, older)]);
        assert_eq!(ids(&items), [newer, older]);
        assert!(items[1].fused_score < items[0].fused_score);
    }
}
