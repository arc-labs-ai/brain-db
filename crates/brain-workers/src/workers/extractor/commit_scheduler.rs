//! When one lane's prepared results may commit.
//!
//! A result commits as soon as it is prepared, in whatever order results
//! finish. Two kinds wait, each for exactly what it depends on:
//!
//! - a result whose preparation took an order-sensitive identity path waits
//!   until no write of its space ordered before it is unseen: launched and not
//!   yet finished, or left uncommitted by this lane;
//! - a result that reads a key a result held before it writes, or writes a
//!   key one reads, waits for that result.
//!
//! The owner decides on the keys each preparation reports ([`CommitGate`]);
//! this scheduler tracks what the lane has not seen, holds the results the
//! owner handed back, and releases each one once what it waits for is gone.
//! Its state is bounded by the lane's resident rows: one entry per launched
//! row not yet finished and one per held result, each freed by origin.

use std::collections::BTreeMap;

use brain_core::commit_counts::HeldBack;
use brain_core::conflict_key::ConflictKeys;
use brain_core::derivation_order::OriginKey;

use super::CommitGate;

/// One held result: why it waits, the keys its last preparation reported,
/// and the result itself.
struct Held<T> {
    cause: HeldBack,
    keys: ConflictKeys,
    item: T,
}

/// The commit state of one lane's results.
pub struct CommitScheduler<T> {
    /// Launched rows whose results have not finished, counted per origin.
    unseen: BTreeMap<OriginKey, usize>,
    /// The earliest write of the space this lane left uncommitted.
    floor: Option<OriginKey>,
    /// Held results by origin, then by the order they were held: writes of
    /// one origin may hold several results.
    held: BTreeMap<(OriginKey, u64), Held<T>>,
    holds: u64,
}

impl<T> CommitScheduler<T> {
    /// A lane none of whose rows has launched, behind `floor`: the earliest
    /// write of its space the lane will not commit, if any.
    pub fn new(floor: Option<OriginKey>) -> Self {
        Self {
            unseen: BTreeMap::new(),
            floor,
            held: BTreeMap::new(),
            holds: 0,
        }
    }

    /// A row of write `origin` was launched.
    pub fn launched(&mut self, origin: OriginKey) {
        *self.unseen.entry(origin).or_default() += 1;
    }

    /// The result of a launched row of write `origin` finished.
    pub fn finished(&mut self, origin: OriginKey) {
        if let Some(count) = self.unseen.get_mut(&origin) {
            *count -= 1;
            if *count == 0 {
                self.unseen.remove(&origin);
            }
        }
    }

    /// Write `origin` leaves this lane uncommitted.
    pub fn left_uncommitted(&mut self, origin: OriginKey) {
        self.floor = Some(self.floor.map_or(origin, |floor| floor.min(origin)));
    }

    /// The earliest write the lane has not seen commit or finish.
    pub fn unseen_from(&self) -> Option<OriginKey> {
        let launched = self.unseen.keys().next().copied();
        match (launched, self.floor) {
            (Some(launched), Some(floor)) => Some(launched.min(floor)),
            (launched, floor) => launched.or(floor),
        }
    }

    /// Holds `item`, prepared from write `origin`, as the owner handed it back.
    pub fn hold(&mut self, origin: OriginKey, cause: HeldBack, keys: ConflictKeys, item: T) {
        self.held
            .insert((origin, self.holds), Held { cause, keys, item });
        self.holds += 1;
    }

    /// Takes every held result that may commit now, in origin order: one that
    /// waits on order once no write before it is unseen, and any one that
    /// reads no key a result still held before it writes and writes none one
    /// reads. A read of a key in this group's earlier writes waits for the next
    /// group, so the owner prepares it after that write is visible.
    pub fn take_ready_behind(&mut self, pending_offer: Option<OriginKey>) -> Vec<(OriginKey, T)> {
        let unseen = self.unseen_from().into_iter().chain(pending_offer).min();
        let mut kept: Vec<&ConflictKeys> = Vec::new();
        let mut next_writes: Vec<&ConflictKeys> = Vec::new();
        let mut ready = Vec::new();
        for (&(origin, hold), held) in &self.held {
            let waits_on_order =
                held.cause == HeldBack::Order && unseen.is_some_and(|unseen| unseen < origin);
            if waits_on_order
                || kept.iter().any(|keys| keys.depends_either_way(&held.keys))
                || next_writes
                    .iter()
                    .any(|keys| held.keys.reads_writes_of(keys))
            {
                kept.push(&held.keys);
            } else {
                next_writes.push(&held.keys);
                ready.push((origin, hold));
            }
        }
        ready
            .into_iter()
            .filter_map(|key| self.held.remove(&key).map(|held| (key.0, held.item)))
            .collect()
    }

    /// The earliest outstanding origin whose publication can change the offer.
    pub fn offer_frontier(&self) -> Option<OriginKey> {
        self.unseen_from()
            .into_iter()
            .chain(self.held.keys().next().map(|key| key.0))
            .min()
    }

    /// What a batch commits behind: the earliest unseen write and every
    /// result still held.
    pub fn gate(&self, pending_offer: Option<OriginKey>) -> CommitGate {
        CommitGate::new(
            self.unseen_from().into_iter().chain(pending_offer).min(),
            self.held
                .iter()
                .map(|((origin, _), held)| (*origin, held.keys.clone()))
                .collect(),
        )
    }

    /// Whether any result is held.
    pub fn holds(&self) -> bool {
        !self.held.is_empty()
    }

    /// Takes every held result, in origin order.
    pub fn take_all(&mut self) -> Vec<T> {
        std::mem::take(&mut self.held)
            .into_values()
            .map(|held| held.item)
            .collect()
    }

    /// Entries the scheduler holds: unseen origins and held results.
    #[cfg(test)]
    pub fn entries(&self) -> usize {
        self.unseen.len() + self.held.len()
    }
}

#[cfg(test)]
mod tests {
    use brain_core::conflict_key::{ConflictKey, ConflictKeySet};

    use super::*;

    fn origin(lsn: u64) -> OriginKey {
        OriginKey::new(lsn).expect("a write order is positive")
    }

    fn keys(reads: &[u8], writes: &[u8]) -> ConflictKeys {
        let mut set = ConflictKeySet::new(16);
        for &byte in reads {
            set.read(ConflictKey::from_digest([byte; 16]));
        }
        for &byte in writes {
            set.write(ConflictKey::from_digest([byte; 16]));
        }
        set.finish()
    }

    #[test]
    fn an_order_sensitive_result_waits_only_while_an_earlier_write_is_unseen() {
        let mut scheduler = CommitScheduler::new(None);
        scheduler.launched(origin(1));
        scheduler.launched(origin(2));
        scheduler.finished(origin(2));
        scheduler.hold(origin(2), HeldBack::Order, keys(&[1], &[]), "second");
        assert!(
            scheduler.take_ready_behind(None).is_empty(),
            "write 1 is unseen"
        );
        assert!(scheduler.gate(None).unseen_before(origin(2)));
        scheduler.finished(origin(1));
        assert_eq!(scheduler.take_ready_behind(None), [(origin(2), "second")]);
        assert_eq!(scheduler.entries(), 0, "the state drains to empty");
    }

    #[test]
    fn a_result_left_uncommitted_keeps_later_order_sensitive_results_waiting() {
        let mut scheduler = CommitScheduler::new(None);
        scheduler.left_uncommitted(origin(3));
        scheduler.hold(origin(5), HeldBack::Order, keys(&[1], &[]), "later");
        scheduler.hold(origin(2), HeldBack::Order, keys(&[1], &[]), "earlier");
        assert_eq!(scheduler.take_ready_behind(None), [(origin(2), "earlier")]);
        assert!(scheduler.take_ready_behind(None).is_empty());
        assert_eq!(scheduler.take_all(), ["later"]);
    }

    #[test]
    fn a_conflicting_result_waits_for_the_held_result_before_it_and_no_other() {
        let mut scheduler = CommitScheduler::new(None);
        scheduler.launched(origin(1));
        scheduler.hold(origin(2), HeldBack::Order, keys(&[7], &[8]), "reader");
        scheduler.hold(origin(3), HeldBack::Conflict, keys(&[8], &[]), "dependent");
        scheduler.hold(origin(4), HeldBack::Conflict, keys(&[9], &[]), "unrelated");
        assert_eq!(
            scheduler.take_ready_behind(None),
            [(origin(4), "unrelated")]
        );
        let gate = scheduler.gate(None);
        assert_eq!(gate.held_before(origin(9)).count(), 2);
        scheduler.finished(origin(1));
        assert_eq!(
            scheduler.take_ready_behind(None),
            [(origin(2), "reader")],
            "a dependent member waits until the earlier group commits"
        );
        assert_eq!(
            scheduler.take_ready_behind(None),
            [(origin(3), "dependent")]
        );
    }

    #[test]
    fn results_without_order_sensitive_paths_never_wait_on_unseen_writes() {
        let mut scheduler = CommitScheduler::new(Some(origin(1)));
        scheduler.launched(origin(2));
        scheduler.hold(origin(5), HeldBack::RecordBytes, keys(&[], &[4]), "full");
        scheduler.hold(origin(6), HeldBack::Conflict, keys(&[], &[5]), "met");
        assert_eq!(
            scheduler.take_ready_behind(None),
            [(origin(5), "full"), (origin(6), "met")]
        );
    }

    /// One result of the model lane: its keys and whether its preparation
    /// took an order-sensitive identity path.
    struct Model {
        keys: ConflictKeys,
        sensitive: bool,
    }

    /// The owner's rule on one batch in origin order: a sensitive member
    /// waits while an earlier write is unseen; a member whose keys meet an
    /// earlier batch member's or a held result's waits for it.
    fn owner(
        batch: &[OriginKey],
        models: &[Model],
        gate: &CommitGate,
    ) -> (Vec<OriginKey>, Vec<(OriginKey, HeldBack)>) {
        let mut committed = Vec::new();
        let mut held = Vec::new();
        let mut before: Vec<&ConflictKeys> = Vec::new();
        for &origin in batch {
            let model = &models[usize::try_from(origin.lsn()).unwrap() - 1];
            let cause = if model.sensitive && gate.unseen_before(origin) {
                Some(HeldBack::Order)
            } else if before
                .iter()
                .any(|keys| model.keys.depends_either_way(keys))
                || gate
                    .held_before(origin)
                    .any(|keys| keys.depends_either_way(&model.keys))
            {
                Some(HeldBack::Conflict)
            } else {
                None
            };
            before.push(&model.keys);
            match cause {
                Some(cause) => held.push((origin, cause)),
                None => committed.push(origin),
            }
        }
        (committed, held)
    }

    fn permutations(items: Vec<u64>) -> Vec<Vec<u64>> {
        if items.len() <= 1 {
            return vec![items];
        }
        let mut all = Vec::new();
        for index in 0..items.len() {
            let mut rest = items.clone();
            let first = rest.remove(index);
            for mut tail in permutations(rest) {
                tail.insert(0, first);
                all.push(tail);
            }
        }
        all
    }

    #[test]
    fn every_finish_order_commits_each_result_once_after_what_it_waits_for_and_drains() {
        let models = [
            Model {
                keys: keys(&[], &[1]),
                sensitive: false,
            },
            Model {
                keys: keys(&[1], &[2]),
                sensitive: true,
            },
            Model {
                keys: keys(&[3], &[]),
                sensitive: false,
            },
            Model {
                keys: keys(&[2], &[4]),
                sensitive: false,
            },
            Model {
                keys: keys(&[5], &[6]),
                sensitive: true,
            },
        ];
        for finish in permutations((1..=5).collect()) {
            let mut scheduler = CommitScheduler::new(None);
            for lsn in 1..=5 {
                scheduler.launched(origin(lsn));
            }
            let mut order: Vec<OriginKey> = Vec::new();
            let mut finished: Vec<u64> = Vec::new();
            for &lsn in &finish {
                scheduler.finished(origin(lsn));
                finished.push(lsn);
                let mut ready = vec![origin(lsn)];
                loop {
                    ready.extend(
                        scheduler
                            .take_ready_behind(None)
                            .into_iter()
                            .map(|(at, ())| at),
                    );
                    if ready.is_empty() {
                        break;
                    }
                    ready.sort_unstable();
                    let gate = scheduler.gate(None);
                    let waiting: Vec<(OriginKey, HeldBack)> = scheduler
                        .held
                        .iter()
                        .map(|((at, _), held)| (*at, held.cause))
                        .collect();
                    let (committed, held) = owner(&ready, &models, &gate);
                    for &at in &committed {
                        let model = &models[usize::try_from(at.lsn()).unwrap() - 1];
                        assert!(
                            !waiting.iter().chain(&held).any(|(earlier, _)| {
                                *earlier < at
                                    && models[usize::try_from(earlier.lsn()).unwrap() - 1]
                                        .keys
                                        .depends_either_way(&model.keys)
                            }),
                            "{finish:?}: {at:?} commits while a conflicting earlier result waits"
                        );
                        assert!(
                            !model.sensitive || (1..at.lsn()).all(|lsn| finished.contains(&lsn)),
                            "{finish:?}: {at:?} took an order-sensitive path and commits \
                             before an earlier write finished"
                        );
                    }
                    order.extend(committed);
                    for (at, cause) in held {
                        let model = &models[usize::try_from(at.lsn()).unwrap() - 1];
                        scheduler.hold(at, cause, model.keys.clone(), ());
                    }
                    ready.clear();
                }
            }
            assert_eq!(scheduler.entries(), 0, "{finish:?} leaves nothing held");
            assert_eq!(order.len(), 5, "{finish:?} commits every result once");
        }
    }
}
