//! Rotation and per-namespace bookmarks for the HyPE refresh sweep.

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;

use brain_core::{MemoryId, NamespaceId};

/// Caps the rows read across all namespaces in one cycle.
/// Zero rows yields no budget.
pub struct RefreshBudget(NonZeroUsize);

impl RefreshBudget {
    pub fn new(rows: usize) -> Option<Self> {
        NonZeroUsize::new(rows).map(Self)
    }
}

/// Keeps the last namespace served and the resume bookmarks across cycles.
/// Each bookmark belongs to its namespace, which must be in the latest targets.
#[derive(Default)]
pub struct RefreshSchedule {
    last_served: Option<NamespaceId>,
    resume: HashMap<NamespaceId, MemoryId>,
}

/// Holds one cycle's namespaces in rotation order, its per-turn quantum
/// (the budget divided by the target count, rounded up), and its remaining budget.
pub struct RefreshCycle {
    line: VecDeque<NamespaceId>,
    quantum: NonZeroUsize,
    remaining: usize,
}

/// Grants one namespace a read of at most `grant` rows strictly after `after`.
pub struct RefreshTurn {
    namespace: NamespaceId,
    after: Option<MemoryId>,
    grant: NonZeroUsize,
}

/// Reports every row inspected during a turn and how the read ended.
pub struct TurnReport {
    rows_read: usize,
    end: TurnEnd,
}

/// A turn's outcome determines its bookmark and whether it stays in the cycle's line.
pub enum TurnEnd {
    /// The full grant was inspected. Resume strictly after this row.
    Paused(MemoryId),
    /// The range is exhausted. Start at the beginning in a later cycle.
    ReachedEnd,
    /// Keep the bookmark, or advance it through the last resumable row.
    Stopped(Option<MemoryId>),
}

impl RefreshSchedule {
    /// Starts a cycle after the last namespace served and drops bookmarks outside the targets.
    /// Targets are unique and in ascending namespace order.
    pub fn begin<T>(
        &mut self,
        targets: &[T],
        budget: RefreshBudget,
        namespace: impl Fn(&T) -> NamespaceId,
    ) -> RefreshCycle {
        debug_assert!(targets
            .windows(2)
            .all(|pair| namespace(&pair[0]) < namespace(&pair[1])));
        self.resume
            .retain(|ns, _| targets.binary_search_by_key(ns, &namespace).is_ok());
        if self.resume.len() <= self.resume.capacity() / 4 {
            self.resume.shrink_to_fit();
        }

        let start = self.last_served.map_or(0, |last| {
            targets.partition_point(|target| namespace(target) <= last)
        });
        let (before, after) = targets.split_at(start);
        let remaining = budget.0.get();
        RefreshCycle {
            line: after.iter().chain(before).map(namespace).collect(),
            quantum: NonZeroUsize::new(remaining.div_ceil(targets.len().max(1))).unwrap(),
            remaining,
        }
    }

    /// Returns the namespace's exclusive resume bookmark, if one exists.
    pub fn resume_after(&self, namespace: NamespaceId) -> Option<MemoryId> {
        self.resume.get(&namespace).copied()
    }
}

impl RefreshCycle {
    /// Finish each issued turn before asking for another. Expiry leaves the
    /// rotation and all bookmarks at the last completed turn.
    pub fn next_turn(
        &mut self,
        schedule: &RefreshSchedule,
        mut expired: impl FnMut() -> bool,
    ) -> Option<RefreshTurn> {
        let grant = NonZeroUsize::new(self.quantum.get().min(self.remaining))?;
        if self.line.is_empty() || expired() {
            return None;
        }
        let namespace = self.line.pop_front()?;
        Some(RefreshTurn {
            namespace,
            after: schedule.resume_after(namespace),
            grant,
        })
    }

    /// Charges inspected rows, updates the bookmark and rotation, and requeues paused turns.
    ///
    /// # Panics
    ///
    /// Panics if `rows_read` exceeds the grant or remaining budget, or if
    /// `Paused` reports fewer rows than granted. A reported bookmark requires
    /// rows read and must belong to the namespace and follow `after`.
    pub fn finish(
        &mut self,
        schedule: &mut RefreshSchedule,
        turn: RefreshTurn,
        report: TurnReport,
    ) {
        assert!(report.rows_read <= turn.grant.get());
        assert!(report.rows_read <= self.remaining);
        let bookmark = match report.end {
            TurnEnd::Paused(last) => {
                assert_eq!(report.rows_read, turn.grant.get());
                Some(last)
            }
            TurnEnd::Stopped(last) => last,
            TurnEnd::ReachedEnd => None,
        };
        if let Some(last) = bookmark {
            assert!(report.rows_read > 0);
            assert_eq!(last.namespace(), turn.namespace);
            assert!(turn.after.is_none_or(|after| last > after));
            schedule.resume.insert(turn.namespace, last);
        } else if matches!(report.end, TurnEnd::ReachedEnd) {
            schedule.resume.remove(&turn.namespace);
        }

        self.remaining -= report.rows_read;
        schedule.last_served = Some(turn.namespace);
        if matches!(report.end, TurnEnd::Paused(_)) {
            self.line.push_back(turn.namespace);
        }
    }
}

impl RefreshTurn {
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub fn after(&self) -> Option<MemoryId> {
        self.after
    }

    pub fn grant(&self) -> usize {
        self.grant.get()
    }
}

impl TurnReport {
    /// Include every inspected row, including a row that stopped the turn.
    pub fn new(rows_read: usize, end: TurnEnd) -> Self {
        Self { rows_read, end }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::{BTreeMap, BTreeSet};

    use proptest::prelude::*;

    use super::*;

    type Tables = BTreeMap<NamespaceId, u64>;

    fn run(
        cycle: &mut RefreshCycle,
        schedule: &mut RefreshSchedule,
        mut expired: impl FnMut() -> bool,
        mut read: impl FnMut(&RefreshTurn) -> TurnReport,
    ) {
        while let Some(turn) = cycle.next_turn(schedule, &mut expired) {
            let report = read(&turn);
            cycle.finish(schedule, turn, report);
        }
    }

    #[derive(Default)]
    struct Visits {
        turns: Vec<NamespaceId>,
        rows: BTreeSet<MemoryId>,
        ended: BTreeSet<NamespaceId>,
    }

    impl Visits {
        fn read(&mut self, turn: &RefreshTurn, tables: &Tables) -> TurnReport {
            self.read_with_fault(turn, tables, None)
        }

        fn read_with_fault(
            &mut self,
            turn: &RefreshTurn,
            tables: &Tables,
            fault_after: Option<u64>,
        ) -> TurnReport {
            let ns = turn.namespace();
            self.turns.push(ns);
            let after = turn.after().map_or(0, MemoryId::slot);
            let available = tables[&ns].saturating_sub(after).min(turn.grant() as u64);
            let fault_after = fault_after.filter(|&offset| offset < available);
            let count = fault_after.map_or(available, |offset| offset + 1);
            for slot in after + 1..=after + count {
                assert!(self.rows.insert(memory(ns, slot)), "row inspected twice");
            }
            let end = if let Some(offset) = fault_after {
                self.ended.insert(ns);
                TurnEnd::Stopped((offset > 0).then(|| memory(ns, after + offset)))
            } else if count == turn.grant() as u64 {
                TurnEnd::Paused(memory(ns, after + count))
            } else {
                self.ended.insert(ns);
                TurnEnd::ReachedEnd
            };
            TurnReport::new(count as usize, end)
        }
    }

    fn memory(ns: NamespaceId, slot: u64) -> MemoryId {
        MemoryId::pack(ns.raw(), slot, 1)
    }

    fn sweep(schedule: &mut RefreshSchedule, tables: &Tables, rows: usize) -> Visits {
        let targets: Vec<_> = tables.keys().copied().collect();
        let mut visits = Visits::default();
        let mut cycle = schedule.begin(&targets, RefreshBudget::new(rows).unwrap(), |ns| *ns);
        run(
            &mut cycle,
            schedule,
            || false,
            |turn| visits.read(turn, tables),
        );
        visits
    }

    #[test]
    fn three_namespaces_twenty_rows_budget_six() {
        let mut schedule = RefreshSchedule::default();
        let tables: Tables = (1..=3).map(|ns| (NamespaceId(ns), 20)).collect();
        for slot in (2..=20).step_by(2) {
            let visits = sweep(&mut schedule, &tables, 6);
            assert_eq!(visits.rows.len(), 6);
            for &ns in tables.keys() {
                assert!(visits.rows.contains(&memory(ns, slot - 1)));
                assert!(visits.rows.contains(&memory(ns, slot)));
                assert_eq!(schedule.resume_after(ns), Some(memory(ns, slot)));
            }
        }
        let visits = sweep(&mut schedule, &tables, 6);
        assert!(visits.rows.is_empty());
        assert_eq!(visits.ended.len(), 3);
        assert!(schedule.resume.is_empty());
    }

    #[test]
    fn small_namespace_is_not_starved_by_large() {
        let mut schedule = RefreshSchedule::default();
        let [large, small] = [NamespaceId(1), NamespaceId(2)];
        let tables = Tables::from([(large, 1000), (small, 3)]);
        for cycle in 1..=20 {
            let visits = sweep(&mut schedule, &tables, 8);
            let expected_turns = if cycle == 1 {
                [large, small, large]
            } else {
                [small, large, large]
            };
            assert_eq!(visits.turns, expected_turns);
            assert_eq!(visits.rows.len(), 8);
            assert_eq!(
                visits
                    .rows
                    .iter()
                    .filter(|row| row.namespace() == small)
                    .count(),
                3
            );
            assert_eq!(schedule.resume_after(small), None);
        }
    }

    #[test]
    fn thousand_namespaces_rotate_with_budget_eight() {
        let mut schedule = RefreshSchedule::default();
        let tables: Tables = (1..=1000).map(|ns| (NamespaceId(ns), 20)).collect();
        let mut served = Vec::new();
        for _ in 0..125 {
            let visits = sweep(&mut schedule, &tables, 8);
            assert_eq!(visits.rows.len(), 8);
            assert_eq!(visits.turns.len(), 8);
            served.extend(visits.turns);
        }
        assert_eq!(served, tables.keys().copied().collect::<Vec<_>>());
    }

    #[test]
    fn one_namespace_gets_the_whole_budget() {
        let large = NamespaceId(1);
        for tables in [
            Tables::from([(large, 100)]),
            Tables::from([(large, 100), (NamespaceId(2), 0)]),
        ] {
            let mut schedule = RefreshSchedule::default();
            let visits = sweep(&mut schedule, &tables, 8);
            assert_eq!(visits.rows.len(), 8);
            assert_eq!(schedule.resume_after(large), Some(memory(large, 8)));
        }
    }

    #[test]
    fn churn_keeps_rotation_and_bounds_bookmarks() {
        let mut schedule = RefreshSchedule::default();
        let [a, b, c, d, e] = [1, 2, 3, 4, 5].map(NamespaceId);
        let tables = Tables::from([(b, 20), (c, 20), (e, 20)]);
        assert_eq!(sweep(&mut schedule, &tables, 2).turns, [b, c]);
        let tables = Tables::from([(a, 20), (d, 20), (e, 20)]);
        assert_eq!(sweep(&mut schedule, &tables, 2).turns, [d, e]);
        assert_eq!(schedule.resume_after(b), None);
        assert_eq!(schedule.resume_after(c), None);
        assert_eq!(sweep(&mut schedule, &tables, 2).turns, [a, d]);
        assert_eq!(schedule.resume_after(d), Some(memory(d, 2)));
    }

    #[test]
    fn deadline_before_turn_does_not_advance() {
        let mut schedule = RefreshSchedule::default();
        let [a, b] = [NamespaceId(1), NamespaceId(2)];
        let targets = [a, b];
        let started = Cell::new(false);
        let mut cycle = schedule.begin(&targets, RefreshBudget::new(6).unwrap(), |ns| *ns);
        run(
            &mut cycle,
            &mut schedule,
            || started.get(),
            |turn| {
                assert_eq!(turn.namespace(), a);
                started.set(true);
                TurnReport::new(1, TurnEnd::Stopped(Some(memory(a, 1))))
            },
        );
        assert_eq!(schedule.last_served, Some(a));
        let mut cycle = schedule.begin(&targets, RefreshBudget::new(6).unwrap(), |ns| *ns);
        let turn = cycle.next_turn(&schedule, || false).unwrap();
        assert_eq!(turn.namespace(), b);
        cycle.finish(&mut schedule, turn, TurnReport::new(0, TurnEnd::ReachedEnd));
        let turn = cycle.next_turn(&schedule, || false).unwrap();
        assert_eq!(turn.namespace(), a);
        assert_eq!(turn.after(), Some(memory(a, 1)));
    }

    #[test]
    fn faulting_namespace_leaves_the_line_keeps_bookmark() {
        let mut schedule = RefreshSchedule::default();
        let [a, b] = [NamespaceId(1), NamespaceId(2)];
        let tables = Tables::from([(a, 20), (b, 20)]);
        sweep(&mut schedule, &tables, 4);
        let bookmark = schedule.resume_after(a);
        let mut visits = Visits::default();
        let mut cycle = schedule.begin(&[a, b], RefreshBudget::new(4).unwrap(), |ns| *ns);
        run(
            &mut cycle,
            &mut schedule,
            || false,
            |turn| {
                if turn.namespace() == a {
                    assert_eq!(turn.after(), bookmark);
                    visits.turns.push(a);
                    TurnReport::new(1, TurnEnd::Stopped(None))
                } else {
                    visits.read(turn, &tables)
                }
            },
        );
        assert_eq!(visits.turns, [a, b, b]);
        assert_eq!(visits.rows.len(), 3);
        assert_eq!(schedule.resume_after(a), bookmark);
    }

    proptest! {
        #[test]
        fn refresh_schedule_invariants(
            counts in prop::collection::vec(0u64..=100, 0..=50),
            budget in 1usize..=20,
            changes in prop::collection::vec((0usize..50, any::<bool>()), 1..=50),
            deadlines in prop::collection::vec(prop::option::of(0usize..=50), 50),
            faults in prop::collection::vec(prop::option::of(0u64..=4), 50),
        ) {
            let mut schedule = RefreshSchedule::default();
            let mut tables: Tables = counts.iter().enumerate()
                .map(|(index, &count)| (NamespaceId(index as u32), count))
                .collect();
            let mut waiting = BTreeMap::new();
            let mut stable_full_cycles = 0;

            for (cycle, (limit, fault_after)) in deadlines.into_iter().zip(faults).enumerate() {
                let (index, insert) = changes[cycle % changes.len()];
                let ns = NamespaceId(index as u32);
                let previous_target_count = tables.len();
                if insert {
                    tables.entry(ns).or_insert(100);
                } else {
                    tables.remove(&ns);
                }
                if tables.len() != previous_target_count {
                    stable_full_cycles = 0;
                }
                waiting.retain(|ns, _| tables.contains_key(ns));

                let targets: Vec<_> = tables.keys().copied().collect();
                let quantum = budget.div_ceil(targets.len().max(1));
                let bound = (targets.len() * quantum).div_ceil(budget);
                let turns_left = Cell::new(limit.unwrap_or(usize::MAX));
                let stopped = Cell::new(false);
                let mut visits = Visits::default();
                let mut cycle =
                    schedule.begin(&targets, RefreshBudget::new(budget).unwrap(), |ns| *ns);
                run(
                    &mut cycle,
                    &mut schedule,
                    || {
                        let left = turns_left.get();
                        turns_left.set(left.saturating_sub(1));
                        stopped.set(left == 0);
                        left == 0
                    },
                    |turn| visits.read_with_fault(turn, &tables, fault_after),
                );

                if !stopped.get() {
                    stable_full_cycles += 1;
                }
                prop_assert!(visits.rows.len() <= budget);
                if !stopped.get() && visits.rows.len() < budget {
                    prop_assert_eq!(visits.ended.len(), targets.len());
                }
                for (&ns, &bookmark) in &schedule.resume {
                    prop_assert!(tables.contains_key(&ns));
                    prop_assert_eq!(bookmark.namespace(), ns);
                }
                for (&ns, &count) in &tables {
                    if count == 0 {
                        continue;
                    }
                    let missed = waiting.entry(ns).or_insert(0);
                    if visits.turns.contains(&ns) {
                        *missed = 0;
                    } else if !stopped.get() {
                        *missed += 1;
                        // The rotating pointer can cross each of the 50 possible ids
                        // at most once before reaching a continuously live namespace.
                        prop_assert!(*missed < 50);
                        // A fixed target set also satisfies the quantum-based bound.
                        prop_assert!((*missed).min(stable_full_cycles) < bound);
                    }
                }
            }
        }
    }
}
