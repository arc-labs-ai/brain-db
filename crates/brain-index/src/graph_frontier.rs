//! Level-synchronous graph traversal in keyspace order.
//!
//! Callers expand the anchors and record their neighbours before requesting
//! level 1. Each returned level is scanned completely before requesting the
//! next one. Anchors are visited immediately and never appear in a level.

use std::collections::BTreeSet;

/// A node a walk may visit, ordered by the bytes used by the range scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeKey(pub [u8; 17]);

/// How wide and deep a walk may go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkBounds {
    /// Maximum number of levels after the anchors, which have depth zero.
    pub max_depth: u8,
    /// Maximum nodes in an emitted level. The lowest keys survive truncation.
    pub max_frontier: usize,
}

/// One level's work in ascending, duplicate-free range-scan order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level {
    pub depth: u8,
    pub nodes: Vec<NodeKey>,
}

enum WalkState {
    Collecting(BTreeSet<NodeKey>),
    DepthLimited(BTreeSet<NodeKey>),
    Finished,
}

/// Collects one complete level of discoveries before applying its width limit.
///
/// Visited nodes comprise the anchors and every emitted level. Pending nodes
/// are deduplicated separately; nodes dropped by truncation remain eligible
/// for discovery at a later level. Finishing a walk is permanent, including
/// when a caller records discoveries after completion. At the depth limit,
/// distinct unvisited discoveries are retained only for reporting the limit.
pub struct Frontier {
    visited: BTreeSet<NodeKey>,
    state: WalkState,
    depth: u8,
    bounds: WalkBounds,
    truncated: u64,
}

impl Frontier {
    /// Start a walk from anchors, marking each distinct anchor visited.
    ///
    /// Call `discover` with the anchors' neighbours before `next_level`.
    /// Empty anchors or a depth limit of zero finish the walk immediately.
    #[must_use]
    pub fn new(anchors: impl IntoIterator<Item = NodeKey>, bounds: WalkBounds) -> Self {
        let visited: BTreeSet<_> = anchors.into_iter().collect();
        let state = if visited.is_empty() {
            WalkState::Finished
        } else if bounds.max_depth == 0 {
            WalkState::DepthLimited(BTreeSet::new())
        } else {
            WalkState::Collecting(BTreeSet::new())
        };

        Self {
            visited,
            state,
            depth: 0,
            bounds,
            truncated: 0,
        }
    }

    /// Finalize the discoveries as the next level, sorted and deduplicated.
    ///
    /// The lowest `max_frontier` keys survive. An empty frontier finishes the
    /// walk; after `None`, all subsequent calls return `None` as well.
    pub fn next_level(&mut self) -> Option<Level> {
        let pending = match std::mem::replace(&mut self.state, WalkState::Finished) {
            WalkState::Collecting(pending) => pending,
            state => {
                self.state = state;
                return None;
            }
        };

        let retained = pending.len().min(self.bounds.max_frontier);
        let dropped = pending.len().saturating_sub(retained);
        let dropped = u64::try_from(dropped).unwrap_or(u64::MAX);
        self.truncated = self.truncated.saturating_add(dropped);

        if retained == 0 {
            return None;
        }

        let depth = self.depth.checked_add(1)?;
        let nodes: Vec<_> = pending.into_iter().take(retained).collect();
        self.visited.extend(nodes.iter().copied());
        self.depth = depth;
        if depth < self.bounds.max_depth {
            self.state = WalkState::Collecting(BTreeSet::new());
        } else {
            self.state = WalkState::DepthLimited(BTreeSet::new());
        }

        Some(Level { depth, nodes })
    }

    /// Record a neighbour of an anchor or of the level being scanned.
    ///
    /// Visited nodes and duplicate discoveries are ignored. At the depth limit,
    /// distinct unvisited discoveries count toward `depth_limited`, never toward
    /// width truncation. Discoveries after exhaustion are ignored.
    pub fn discover(&mut self, node: NodeKey) {
        if self.visited.contains(&node) {
            return;
        }
        match &mut self.state {
            WalkState::Collecting(pending) | WalkState::DepthLimited(pending) => {
                pending.insert(node);
            }
            WalkState::Finished => {}
        }
    }

    /// Depth of the most recently emitted level, or zero before any level.
    #[must_use]
    pub fn depth(&self) -> u8 {
        self.depth
    }

    /// Number of distinct anchors and nodes in emitted levels.
    #[must_use]
    pub fn visited(&self) -> usize {
        self.visited.len()
    }

    /// Distinct candidates dropped at finalized levels because of width limits.
    ///
    /// Counts accumulate across levels and saturate at `u64::MAX`.
    #[must_use]
    pub fn truncated(&self) -> u64 {
        self.truncated
    }

    /// Distinct unvisited nodes refused because the walk reached its depth limit.
    ///
    /// Duplicate discoveries count once, including discoveries recorded after
    /// `next_level` returns `None`. Counts saturate at `u64::MAX`.
    #[must_use]
    pub fn depth_limited(&self) -> u64 {
        match &self.state {
            WalkState::DepthLimited(nodes) => u64::try_from(nodes.len()).unwrap_or(u64::MAX),
            WalkState::Collecting(_) | WalkState::Finished => 0,
        }
    }
}

#[cfg(test)]
pub struct Xorshift(u64);

#[cfg(test)]
impl Xorshift {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{Frontier, Level, NodeKey, WalkBounds, Xorshift};

    fn key(value: u8) -> NodeKey {
        NodeKey([value; 17])
    }

    fn bounds(max_depth: u8, max_frontier: usize) -> WalkBounds {
        WalkBounds {
            max_depth,
            max_frontier,
        }
    }

    #[test]
    fn shuffled_discoveries_emit_in_ascending_byte_order() {
        let anchor = NodeKey([255; 17]);
        let mut low = [0; 17];
        low[16] = 1;
        let mut middle = [0; 17];
        middle[15] = 1;
        let mut high = [0; 17];
        high[0] = 1;
        let mut frontier = Frontier::new([anchor], bounds(3, 10));

        for node in [NodeKey(high), NodeKey(low), NodeKey(middle)] {
            frontier.discover(node);
        }

        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 1,
                nodes: vec![NodeKey(low), NodeKey(middle), NodeKey(high)],
            })
        );
        assert_eq!(frontier.depth(), 1);
        assert_eq!(frontier.visited(), 4);
        assert_eq!(frontier.truncated(), 0);
    }

    #[test]
    fn three_parents_emit_their_shared_neighbour_once() {
        let mut frontier = Frontier::new([key(0)], bounds(3, 10));
        for parent in [key(3), key(1), key(2)] {
            frontier.discover(parent);
        }
        let parents = frontier.next_level().unwrap();
        assert_eq!(parents.nodes, vec![key(1), key(2), key(3)]);

        for _parent in parents.nodes {
            frontier.discover(key(4));
        }

        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 2,
                nodes: vec![key(4)],
            })
        );
        assert_eq!(frontier.visited(), 5);
        assert_eq!(frontier.truncated(), 0);
        assert_eq!(frontier.next_level(), None);
    }

    #[test]
    fn three_cycle_terminates_with_three_visited_nodes() {
        let mut frontier = Frontier::new([key(0)], bounds(10, 10));
        frontier.discover(key(1));
        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 1,
                nodes: vec![key(1)],
            })
        );
        frontier.discover(key(2));
        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 2,
                nodes: vec![key(2)],
            })
        );
        frontier.discover(key(0));
        frontier.discover(key(1));
        frontier.discover(key(2));

        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.visited(), 3);
        assert_eq!(frontier.depth(), 2);
    }

    #[test]
    fn anchors_are_visited_once_and_never_emitted() {
        let mut frontier = Frontier::new([key(2), key(0), key(2)], bounds(3, 10));
        assert_eq!(frontier.visited(), 2);
        assert_eq!(frontier.depth(), 0);
        frontier.discover(key(2));
        frontier.discover(key(1));
        frontier.discover(key(0));
        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 1,
                nodes: vec![key(1)],
            })
        );
        frontier.discover(key(0));
        frontier.discover(key(2));
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.visited(), 3);
    }

    #[test]
    fn zero_depth_refuses_all_discoveries() {
        let mut frontier = Frontier::new([key(0)], bounds(0, 10));
        frontier.discover(key(1));

        assert_eq!(frontier.depth_limited(), 1);
        assert_eq!(frontier.next_level(), None);
        frontier.discover(key(2));
        frontier.discover(key(1));
        frontier.discover(key(0));
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.depth(), 0);
        assert_eq!(frontier.visited(), 1);
        assert_eq!(frontier.truncated(), 0);
        assert_eq!(frontier.depth_limited(), 2);
    }

    #[test]
    fn depth_two_emits_only_two_levels() {
        let mut frontier = Frontier::new([key(0)], bounds(2, 10));
        frontier.discover(key(1));
        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 1,
                nodes: vec![key(1)],
            })
        );
        frontier.discover(key(2));
        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 2,
                nodes: vec![key(2)],
            })
        );
        frontier.discover(key(3));
        frontier.discover(key(3));
        frontier.discover(key(2));

        assert_eq!(frontier.depth_limited(), 1);
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.depth(), 2);
        assert_eq!(frontier.visited(), 3);
        assert_eq!(frontier.truncated(), 0);
        assert_eq!(frontier.depth_limited(), 1);
        frontier.discover(key(4));
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.depth_limited(), 2);
        assert_eq!(frontier.visited(), 3);
    }

    #[test]
    fn truncation_keeps_lowest_keys_regardless_of_discovery_order() {
        let mut descending = Frontier::new([key(0)], bounds(3, 2));
        let mut shuffled = Frontier::new([key(0)], bounds(3, 2));
        for value in [5, 4, 3, 2, 1, 5, 3] {
            descending.discover(key(value));
        }
        for value in [3, 1, 5, 2, 4, 3, 5] {
            shuffled.discover(key(value));
        }
        let expected = Some(Level {
            depth: 1,
            nodes: vec![key(1), key(2)],
        });
        let descending_level = descending.next_level();
        let shuffled_level = shuffled.next_level();

        assert_eq!(descending_level, expected);
        assert_eq!(descending_level, shuffled_level);
        assert_eq!(descending.truncated(), 3);
        assert_eq!(shuffled.truncated(), 3);
        assert_eq!(descending.visited(), 3);
        assert_eq!(shuffled.visited(), 3);

        for frontier in [&mut descending, &mut shuffled] {
            for value in [8, 7, 6, 6, 2, 0] {
                frontier.discover(key(value));
            }
            assert_eq!(
                frontier.next_level(),
                Some(Level {
                    depth: 2,
                    nodes: vec![key(6), key(7)],
                })
            );
            assert_eq!(frontier.truncated(), 4);
            assert_eq!(frontier.visited(), 5);
            assert_eq!(frontier.next_level(), None);
            assert_eq!(frontier.truncated(), 4);
        }
    }

    #[test]
    fn width_zero_counts_distinct_drops_and_finishes() {
        let mut frontier = Frontier::new([key(0)], bounds(3, 0));
        for value in [3, 1, 2, 1, 0] {
            frontier.discover(key(value));
        }

        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.truncated(), 3);
        assert_eq!(frontier.depth_limited(), 0);
        assert_eq!(frontier.visited(), 1);
        assert_eq!(frontier.depth(), 0);
        frontier.discover(key(4));
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.truncated(), 3);
    }

    #[test]
    fn truncated_node_can_be_reached_at_a_later_level() {
        let mut frontier = Frontier::new([key(0)], bounds(3, 1));
        frontier.discover(key(2));
        frontier.discover(key(1));
        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 1,
                nodes: vec![key(1)],
            })
        );
        assert_eq!(frontier.visited(), 2);
        assert_eq!(frontier.truncated(), 1);
        frontier.discover(key(2));
        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 2,
                nodes: vec![key(2)],
            })
        );
        assert_eq!(frontier.visited(), 3);
        assert_eq!(frontier.truncated(), 1);
    }

    #[test]
    fn empty_anchors_finish_immediately_and_cannot_be_revived() {
        let mut frontier = Frontier::new([], bounds(3, 10));
        frontier.discover(key(1));
        assert_eq!(frontier.next_level(), None);
        frontier.discover(key(2));
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.visited(), 0);
        assert_eq!(frontier.depth(), 0);
        assert_eq!(frontier.truncated(), 0);
        assert_eq!(frontier.depth_limited(), 0);
    }

    #[test]
    fn exhausted_frontier_cannot_be_revived_by_late_discoveries() {
        let mut frontier = Frontier::new([key(0)], bounds(3, 10));
        assert_eq!(frontier.next_level(), None);
        frontier.discover(key(1));
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.visited(), 1);
        assert_eq!(frontier.depth(), 0);
        assert_eq!(frontier.truncated(), 0);
        assert_eq!(frontier.depth_limited(), 0);
    }

    #[test]
    fn random_discoveries_preserve_the_lowest_distinct_candidates() {
        let mut random = Xorshift::new(0x4d59_5df4_d0f3_3173);
        let discoveries: Vec<_> = (0..200)
            .map(|_| key((random.next_u64() % 32) as u8))
            .collect();
        let expected: BTreeSet<_> = discoveries
            .iter()
            .copied()
            .filter(|&node| node != key(0))
            .collect();
        let nodes: Vec<_> = expected.iter().copied().take(7).collect();
        let mut frontier = Frontier::new([key(0)], bounds(3, 7));
        for node in discoveries {
            frontier.discover(node);
        }

        assert_eq!(
            frontier.next_level(),
            Some(Level {
                depth: 1,
                nodes: nodes.clone(),
            })
        );
        assert_eq!(frontier.visited(), nodes.len().saturating_add(1));
        assert_eq!(
            frontier.truncated(),
            expected.len().saturating_sub(nodes.len()) as u64
        );
        assert_eq!(frontier.depth_limited(), 0);
    }

    #[test]
    fn maximum_depth_does_not_wrap_to_zero() {
        let mut frontier = Frontier::new([key(0)], bounds(u8::MAX, 1));
        for depth in 1..=u8::MAX {
            frontier.discover(key(depth));
            assert_eq!(
                frontier.next_level(),
                Some(Level {
                    depth,
                    nodes: vec![key(depth)],
                })
            );
        }
        frontier.discover(NodeKey([0; 17]));
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.next_level(), None);
        assert_eq!(frontier.depth(), u8::MAX);
        assert_eq!(frontier.visited(), 256);
        assert_eq!(frontier.truncated(), 0);
    }
}
