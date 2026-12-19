//! Immutable, space-local adjacency and the policy for loading it into memory.

use std::collections::BTreeSet;

use crate::graph_frontier::NodeKey;

/// Refusals when a space exceeds the compact adjacency address space.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum AdjacencyError {
    #[error("adjacency has {found} distinct nodes; the maximum is {maximum}")]
    TooManyNodes { found: u64, maximum: u32 },
    #[error("adjacency has {found} distinct edges; the maximum is {maximum}")]
    TooManyEdges { found: u64, maximum: u32 },
}

#[derive(Debug, PartialEq, Eq)]
struct CompactCounts {
    nodes: u32,
    edges: u32,
}

impl CompactCounts {
    fn parse(nodes: u64, edges: u64) -> Result<Self, AdjacencyError> {
        let nodes = u32::try_from(nodes).map_err(|_| AdjacencyError::TooManyNodes {
            found: nodes,
            maximum: u32::MAX,
        })?;
        let edges = u32::try_from(edges).map_err(|_| AdjacencyError::TooManyEdges {
            found: edges,
            maximum: u32::MAX,
        })?;
        Ok(Self { nodes, edges })
    }
}

/// Compressed sparse row adjacency over one space's edges.
///
/// Built once from a space's edges and then immutable: a write invalidates it
/// and the next read rebuilds, because a partially updated adjacency would
/// answer a walk with a graph that never existed.
///
/// Nodes are strictly ascending. There is one offset per node plus a terminal
/// offset; offsets start at zero, never decrease, and end at the target count.
/// Every target indexes an existing node. Construction establishes these
/// invariants before any neighbour lookup can occur.
pub struct Adjacency {
    nodes: Vec<NodeKey>,
    offsets: Vec<u32>,
    targets: Vec<u32>,
}

/// Whether a space should be walked in memory or left on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkMode {
    /// Load the adjacency and chase pointers.
    Resident { edges: u64, max_bytes: u64 },
    /// Range-scan the keyspace per level.
    OnDisk { edges: u64 },
}

/// Decide from the edge count, including the ceiling in the resident allowance.
///
/// The byte estimate allows two distinct endpoints per edge. Shared endpoints
/// and repeated edges reduce the actual adjacency size.
#[must_use]
pub fn walk_mode(edges: u64, max_resident_edges: u64) -> WalkMode {
    if edges <= max_resident_edges {
        WalkMode::Resident {
            edges,
            max_bytes: resident_bytes(edges.saturating_mul(2), edges),
        }
    } else {
        WalkMode::OnDisk { edges }
    }
}

/// Bytes in the node, offset and target arrays, excluding allocation metadata.
///
/// Every node has an offset and the final offset marks the end of all targets.
/// Byte counts exceeding `u64::MAX` saturate at that value.
#[must_use]
pub const fn resident_bytes(nodes: u64, edges: u64) -> u64 {
    nodes
        .saturating_mul(std::mem::size_of::<NodeKey>() as u64)
        .saturating_add(
            nodes
                .saturating_add(1)
                .saturating_mul(std::mem::size_of::<u32>() as u64),
        )
        .saturating_add(edges.saturating_mul(std::mem::size_of::<u32>() as u64))
}

impl Adjacency {
    /// Build from unordered, possibly repeated directed pairs.
    ///
    /// Every distinct edge is retained once, with ascending targets per node.
    /// Refuses more than `u32::MAX` distinct nodes or edges.
    pub fn build(edges: &[(NodeKey, NodeKey)]) -> Result<Self, AdjacencyError> {
        let mut pairs = edges.to_vec();
        pairs.sort_unstable_by_key(|&(from, to)| (to, from));
        pairs.dedup();

        let nodes: Vec<_> = pairs
            .iter()
            .flat_map(|&(from, to)| [from, to])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let counts = CompactCounts::parse(nodes.len() as u64, pairs.len() as u64)?;

        let mut indexed_edges = Vec::with_capacity(pairs.len());
        let mut pairs = pairs.into_iter().peekable();
        for (node, index) in nodes.iter().copied().zip(0..counts.nodes) {
            while let Some(&(from, to)) = pairs.peek() {
                if to != node {
                    break;
                }
                indexed_edges.push((from, index));
                pairs.next();
            }
        }
        indexed_edges.sort_unstable();

        let mut offsets = Vec::with_capacity(nodes.len().saturating_add(1));
        let mut targets = Vec::with_capacity(counts.edges as usize);
        let mut indexed_edges = indexed_edges.into_iter().peekable();
        let mut offset = 0_u32;
        offsets.push(offset);
        for &node in &nodes {
            while let Some(&(from, target)) = indexed_edges.peek() {
                if from != node {
                    break;
                }
                targets.push(target);
                offset = offset.saturating_add(1);
                indexed_edges.next();
            }
            offsets.push(offset);
        }

        assert!(nodes.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(offsets.len(), nodes.len().saturating_add(1));
        assert_eq!(offsets.first(), Some(&0));
        assert_eq!(
            offsets.last().copied().map(u64::from),
            Some(targets.len() as u64)
        );
        assert!(offsets.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(targets
            .iter()
            .all(|&target| (target as usize) < nodes.len()));

        Ok(Self {
            nodes,
            offsets,
            targets,
        })
    }

    /// Number of distinct source and target nodes in this space's edges.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Number of distinct directed edges.
    #[must_use]
    pub fn edges(&self) -> usize {
        self.targets.len()
    }

    /// A node's outgoing targets, ascending. Unknown nodes and sinks are empty.
    #[must_use]
    pub fn neighbours(&self, node: NodeKey) -> Vec<NodeKey> {
        let Ok(index) = self.nodes.binary_search(&node) else {
            return Vec::new();
        };
        let start = self.offsets[index] as usize;
        let end = self.offsets[index.saturating_add(1)] as usize;
        self.targets[start..end]
            .iter()
            .map(|&target| self.nodes[target as usize])
            .collect()
    }

    /// Bytes in the node, offset and target arrays, excluding allocation metadata.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        resident_bytes(self.nodes.len() as u64, self.targets.len() as u64)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::graph_frontier::Xorshift;

    use super::{
        resident_bytes, walk_mode, Adjacency, AdjacencyError, CompactCounts, NodeKey, WalkMode,
    };

    fn key(value: u8) -> NodeKey {
        NodeKey([value; 17])
    }

    fn build(edges: &[(NodeKey, NodeKey)]) -> Adjacency {
        Adjacency::build(edges).unwrap()
    }

    #[test]
    fn compact_counts_accept_the_limit_and_refuse_each_overflow() {
        let maximum = u64::from(u32::MAX);
        let above = maximum.saturating_add(1);

        assert_eq!(
            CompactCounts::parse(maximum, maximum),
            Ok(CompactCounts {
                nodes: u32::MAX,
                edges: u32::MAX,
            })
        );
        assert_eq!(
            CompactCounts::parse(above, 0),
            Err(AdjacencyError::TooManyNodes {
                found: above,
                maximum: u32::MAX,
            })
        );
        assert_eq!(
            CompactCounts::parse(0, above),
            Err(AdjacencyError::TooManyEdges {
                found: above,
                maximum: u32::MAX,
            })
        );
    }

    #[test]
    fn shuffled_pairs_produce_ascending_targets_and_nodes() {
        let adjacency = build(&[
            (key(3), key(8)),
            (key(1), key(9)),
            (key(3), key(2)),
            (key(1), key(4)),
            (key(3), key(5)),
            (key(1), key(2)),
        ]);

        assert_eq!(adjacency.neighbours(key(1)), vec![key(2), key(4), key(9)]);
        assert_eq!(adjacency.neighbours(key(3)), vec![key(2), key(5), key(8)]);
        assert_eq!(
            adjacency.nodes,
            vec![key(1), key(2), key(3), key(4), key(5), key(8), key(9)]
        );
        assert_eq!(adjacency.nodes(), 7);
        assert_eq!(adjacency.edges(), 6);
    }

    #[test]
    fn duplicate_pairs_occupy_one_edge_each() {
        let adjacency = build(&[
            (key(1), key(2)),
            (key(1), key(3)),
            (key(1), key(2)),
            (key(1), key(3)),
        ]);

        assert_eq!(adjacency.edges(), 2);
        assert_eq!(adjacency.neighbours(key(1)), vec![key(2), key(3)]);
        assert_eq!(adjacency.nodes(), 3);
    }

    #[test]
    fn unknown_nodes_and_target_only_nodes_have_no_outgoing_edges() {
        let adjacency = build(&[(key(1), key(2))]);

        assert_eq!(adjacency.nodes(), 2);
        assert_eq!(adjacency.edges(), 1);
        assert_eq!(adjacency.neighbours(key(1)), vec![key(2)]);
        assert_eq!(adjacency.neighbours(key(2)), Vec::<NodeKey>::new());
        assert_eq!(adjacency.neighbours(key(255)), Vec::<NodeKey>::new());
    }

    #[test]
    fn self_edges_are_retained_once() {
        let adjacency = build(&[(key(7), key(7)), (key(7), key(7))]);

        assert_eq!(adjacency.nodes(), 1);
        assert_eq!(adjacency.edges(), 1);
        assert_eq!(adjacency.neighbours(key(7)), vec![key(7)]);
    }

    #[test]
    fn two_hundred_random_pairs_preserve_exactly_the_input_relationships() {
        let mut random = Xorshift::new(0x4d59_5df4_d0f3_3173);
        let pairs: Vec<_> = (0..200)
            .map(|_| {
                let from = key((random.next_u64() % 32) as u8);
                let to = key((random.next_u64() % 32) as u8);
                (from, to)
            })
            .collect();
        let expected: BTreeSet<_> = pairs.iter().copied().collect();
        let expected_nodes: BTreeSet<_> = pairs.iter().flat_map(|&(from, to)| [from, to]).collect();
        let adjacency = build(&pairs);
        let actual: BTreeSet<_> = adjacency
            .nodes
            .iter()
            .copied()
            .flat_map(|from| {
                adjacency
                    .neighbours(from)
                    .into_iter()
                    .map(move |to| (from, to))
            })
            .collect();

        assert_eq!(actual, expected);
        assert_eq!(adjacency.edges(), expected.len());
        assert_eq!(
            adjacency.nodes.iter().copied().collect::<BTreeSet<_>>(),
            expected_nodes
        );
    }

    #[test]
    fn bytes_match_the_distinct_node_and_edge_counts() {
        let adjacency = build(&[
            (key(1), key(2)),
            (key(2), key(3)),
            (key(3), key(1)),
            (key(1), key(2)),
        ]);

        assert_eq!(adjacency.nodes(), 3);
        assert_eq!(adjacency.edges(), 3);
        assert_eq!(std::mem::size_of_val(adjacency.nodes.as_slice()), 51);
        assert_eq!(std::mem::size_of_val(adjacency.offsets.as_slice()), 16);
        assert_eq!(std::mem::size_of_val(adjacency.targets.as_slice()), 12);
        assert_eq!(adjacency.bytes(), 79);
    }

    #[test]
    fn empty_edges_have_no_nodes_or_targets() {
        let adjacency = build(&[]);

        assert_eq!(adjacency.nodes(), 0);
        assert_eq!(adjacency.edges(), 0);
        assert_eq!(adjacency.neighbours(key(0)), Vec::<NodeKey>::new());
        assert_eq!(adjacency.offsets, vec![0]);
        assert_eq!(adjacency.bytes(), 4);
    }

    #[test]
    fn resident_allowance_includes_the_ceiling() {
        assert_eq!(
            walk_mode(50_000, 50_000),
            WalkMode::Resident {
                edges: 50_000,
                max_bytes: 2_300_004,
            }
        );
        assert_eq!(
            walk_mode(50_001, 50_000),
            WalkMode::OnDisk { edges: 50_001 }
        );
        assert_eq!(
            walk_mode(0, 0),
            WalkMode::Resident {
                edges: 0,
                max_bytes: 4,
            }
        );
        assert_eq!(walk_mode(1, 0), WalkMode::OnDisk { edges: 1 });
    }

    #[test]
    fn fifty_thousand_edges_with_ten_thousand_nodes_fit_under_512_kib() {
        fn node(value: u16) -> NodeKey {
            let mut bytes = [0; 17];
            bytes[..2].copy_from_slice(&value.to_be_bytes());
            NodeKey(bytes)
        }

        let edges: Vec<_> = (0_u16..10_000)
            .flat_map(|from| {
                (1..=5)
                    .map(move |distance| (node(from), node(from.saturating_add(distance) % 10_000)))
            })
            .collect();
        let adjacency = build(&edges);

        assert_eq!(adjacency.nodes(), 10_000);
        assert_eq!(adjacency.edges(), 50_000);
        assert_eq!(adjacency.bytes(), 410_004);
        assert!(adjacency.bytes() < 524_288);
        assert_eq!(
            walk_mode(50_000, 50_000),
            WalkMode::Resident {
                edges: 50_000,
                max_bytes: 2_300_004,
            }
        );
    }

    #[test]
    fn byte_counts_include_the_terminal_offset_and_saturate() {
        assert_eq!(resident_bytes(0, 0), 4);
        assert_eq!(resident_bytes(1, 1), 29);
        assert_eq!(resident_bytes(u64::MAX, 0), u64::MAX);
        assert_eq!(resident_bytes(0, u64::MAX), u64::MAX);
        assert_eq!(
            walk_mode(u64::MAX, u64::MAX),
            WalkMode::Resident {
                edges: u64::MAX,
                max_bytes: u64::MAX,
            }
        );
    }
}
