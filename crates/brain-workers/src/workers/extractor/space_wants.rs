//! Spaces waiting for the extraction scheduler to load them, or to load more
//! rows of their open lane.
//!
//! Waiting spaces are served round-robin between namespaces: a tenant with
//! one queued space is served after at most one space of every other tenant,
//! however many spaces those tenants listed first. Within a namespace spaces
//! keep the order they were listed in. A space waits at most once.

use std::collections::{HashMap, HashSet, VecDeque};

use brain_core::NamespaceId;

use crate::workers::space_derivation::SpaceDerivationTarget;

#[derive(Default)]
pub struct SpaceWants {
    turns: VecDeque<NamespaceId>,
    queued: HashMap<NamespaceId, VecDeque<SpaceDerivationTarget>>,
    waiting: HashSet<SpaceDerivationTarget>,
}

impl SpaceWants {
    /// Queues the space behind its namespace's waiting spaces; a space
    /// already waiting keeps its place.
    pub fn push(&mut self, target: SpaceDerivationTarget) {
        if !self.waiting.insert(target) {
            return;
        }
        let queue = self.queued.entry(target.namespace()).or_default();
        if queue.is_empty() {
            self.turns.push_back(target.namespace());
        }
        queue.push_back(target);
    }

    /// The next namespace's first waiting space.
    pub fn pop(&mut self) -> Option<SpaceDerivationTarget> {
        let namespace = self.turns.pop_front()?;
        let queue = self.queued.get_mut(&namespace)?;
        let target = queue.pop_front()?;
        if queue.is_empty() {
            self.queued.remove(&namespace);
        } else {
            self.turns.push_back(namespace);
        }
        self.waiting.remove(&target);
        Some(target)
    }

    /// Takes the space out of the queue wherever it waits.
    pub fn take(&mut self, target: SpaceDerivationTarget) -> bool {
        if !self.waiting.remove(&target) {
            return false;
        }
        let namespace = target.namespace();
        if let Some(queue) = self.queued.get_mut(&namespace) {
            queue.retain(|queued| *queued != target);
            if queue.is_empty() {
                self.queued.remove(&namespace);
                self.turns.retain(|turn| *turn != namespace);
            }
        }
        true
    }

    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    /// Waiting spaces that `holds` accepts.
    pub fn count(&self, holds: impl Fn(&SpaceDerivationTarget) -> bool) -> usize {
        self.waiting.iter().filter(|target| holds(target)).count()
    }

    /// Every waiting space, in serving order.
    pub fn drain(&mut self) -> impl Iterator<Item = SpaceDerivationTarget> + '_ {
        std::iter::from_fn(move || self.pop())
    }
}

#[cfg(test)]
mod tests {
    use brain_core::SpaceId;

    use super::*;

    fn space(namespace: u32, n: u8) -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId::from(namespace), SpaceId::from([n; 16]))
    }

    #[test]
    fn a_tenant_listed_last_is_served_after_one_space_of_each_other_tenant() {
        let mut wants = SpaceWants::default();
        for n in 1..=5 {
            wants.push(space(7, n));
        }
        wants.push(space(8, 1));
        wants.push(space(9, 1));
        let order: Vec<_> = wants.drain().collect();
        assert_eq!(
            order,
            [
                space(7, 1),
                space(8, 1),
                space(9, 1),
                space(7, 2),
                space(7, 3),
                space(7, 4),
                space(7, 5)
            ]
        );
        assert!(wants.is_empty());
    }

    #[test]
    fn a_space_waits_once_and_a_taken_space_leaves_its_turn() {
        let mut wants = SpaceWants::default();
        wants.push(space(7, 1));
        wants.push(space(7, 1));
        wants.push(space(8, 1));
        assert!(wants.take(space(8, 1)));
        assert!(!wants.take(space(8, 1)));
        assert_eq!(wants.pop(), Some(space(7, 1)));
        assert_eq!(wants.pop(), None);
        wants.push(space(8, 1));
        assert_eq!(wants.pop(), Some(space(8, 1)));
    }
}
