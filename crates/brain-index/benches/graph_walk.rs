//! Compare three access patterns over the same ordered graph keyspace.
//!
//! `per_node_seek` models a separate lookup for every node, with each frontier
//! shuffled out of key order. `sorted_frontier` collects and sorts each level,
//! then merges it with one B-tree range cursor. `resident_csr` walks an
//! `Adjacency` built before timing; its public neighbour API includes a node
//! binary search and an allocated result, rather than exposing compact indices.
//!
//! Arm 1 understates real seek cost: a BTreeMap in RAM has no page faults,
//! whereas redb does. The real locality gap is larger than this model shows.
//! A sparse frontier can still make a range cursor visit many unrelated keys;
//! the benchmark charges that work instead of assuming a scan always wins.
//!
//! Fixtures contain exactly 1k, 50k and 500k distinct directed edges. Most
//! sources have small fanouts and a few are hubs. All arms follow three hops
//! from the same three anchors, including cycles and shared discoveries only
//! once per node. Depth-three nodes are counted but are not expanded.
//!
//! Graph generation, CSR construction and the throughput census are untimed.
//! Discovery, frontier allocation, sorting and shuffling are timed walk work.
//! Criterion throughput elements are edges actually traversed, not total
//! fixture edges. CSR is measured at every size, including above the resident
//! allowance, to expose its cost independently of the loading policy.
//!
//! The manifest must register `graph_walk` with `harness = false`.

use std::collections::{BTreeMap, HashSet};

use brain_index::adjacency::{walk_mode, Adjacency, AdjacencyError};
use brain_index::graph_frontier::{Frontier, Level, NodeKey, WalkBounds};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

const GRAPH_SEED: u64 = 0x4d59_5df4_d0f3_3173;
const WALK_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const RESIDENT_EDGE_ALLOWANCE: u64 = 50_000;

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn shuffle<T>(&mut self, nodes: &mut [T]) {
        for upper in (1..nodes.len()).rev() {
            let width = upper.saturating_add(1);
            let other = (self.next() % width as u64) as usize;
            nodes.swap(upper, other);
        }
    }

    fn fanout(&mut self) -> usize {
        match self.next() % 100 {
            0..=89 => 1_usize.saturating_add((self.next() % 4) as usize),
            90..=98 => 8_usize.saturating_add((self.next() % 25) as usize),
            _ => 128_usize.saturating_add((self.next() % 257) as usize),
        }
    }
}

/// Multiplication permutes identifiers so numeric discovery order is not key order.
#[must_use]
fn node_key(node: usize) -> NodeKey {
    let identity = node as u64;
    let mut bytes = [0_u8; 17];
    bytes[0] = 1;
    bytes[1..9].copy_from_slice(&identity.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_be_bytes());
    bytes[9..17].copy_from_slice(&identity.to_be_bytes());
    NodeKey(bytes)
}

struct Fixture {
    graph: BTreeMap<NodeKey, Vec<NodeKey>>,
    adjacency: Adjacency,
    anchors: Vec<NodeKey>,
    bounds: WalkBounds,
}

impl Fixture {
    fn build(edges: usize) -> Result<Self, AdjacencyError> {
        // Every endpoint has a keyspace entry, including sources with no edges.
        // The node allowance leaves room for all distinct edges at every size.
        let node_count = edges.saturating_div(8).max(16).min(edges);
        let mut nodes: Vec<_> = (0..node_count).map(node_key).collect();
        let mut random = Xorshift(GRAPH_SEED);
        random.shuffle(&mut nodes);
        let mut graph: BTreeMap<_, Vec<_>> = nodes
            .iter()
            .copied()
            .map(|node| (node, Vec::new()))
            .collect();
        let mut remaining = edges;

        while remaining > 0 {
            for &source in &nodes {
                if remaining == 0 {
                    break;
                }
                let neighbours = graph.entry(source).or_default();
                let additional = random
                    .fanout()
                    .min(remaining)
                    .min(node_count.saturating_sub(neighbours.len()));
                let target_count = neighbours.len().saturating_add(additional);
                if additional == 0 {
                    continue;
                }

                let mut target = (random.next() % node_count as u64) as usize;
                while neighbours.len() < target_count {
                    if !neighbours.contains(&nodes[target]) {
                        neighbours.push(nodes[target]);
                        remaining = remaining.saturating_sub(1);
                    }
                    target = target.saturating_add(1);
                    if target == node_count {
                        target = 0;
                    }
                }
            }
        }

        for neighbours in graph.values_mut() {
            random.shuffle(neighbours);
        }
        let pairs: Vec<_> = graph
            .iter()
            .flat_map(|(&source, neighbours)| {
                neighbours.iter().map(move |&target| (source, target))
            })
            .collect();
        let adjacency = Adjacency::build(&pairs)?;

        Ok(Self {
            graph,
            adjacency,
            anchors: nodes.into_iter().take(3).collect(),
            bounds: WalkBounds {
                max_depth: 3,
                max_frontier: node_count,
            },
        })
    }

    /// Count expanded edges with the production frontier before measurements.
    #[must_use]
    fn traversed_edges(&self) -> u64 {
        let mut frontier = Frontier::new(self.anchors.iter().copied(), self.bounds);
        let mut level = Level {
            depth: 0,
            nodes: self.anchors.clone(),
        };
        let mut edges = 0_u64;
        while level.depth < self.bounds.max_depth {
            for node in &level.nodes {
                if let Some(neighbours) = self.graph.get(node) {
                    edges = edges.saturating_add(neighbours.len() as u64);
                    for &neighbour in neighbours {
                        frontier.discover(neighbour);
                    }
                }
            }
            let Some(next) = frontier.next_level() else {
                break;
            };
            level = next;
        }
        edges
    }
}

#[derive(Clone, Copy)]
enum Access {
    PerNodeSeek,
    SortedFrontier,
    ResidentCsr,
}

impl Access {
    fn expand(
        self,
        fixture: &Fixture,
        nodes: &mut [NodeKey],
        random: &mut Xorshift,
        mut discover: impl FnMut(&[NodeKey]),
    ) {
        match self {
            Self::PerNodeSeek => {
                random.shuffle(nodes);
                for node in nodes {
                    if let Some(neighbours) = fixture.graph.get(node) {
                        discover(neighbours);
                    }
                }
            }
            Self::SortedFrontier => {
                nodes.sort_unstable();
                let (Some(&first), Some(&last)) = (nodes.first(), nodes.last()) else {
                    return;
                };
                let mut requested = nodes.iter().copied().peekable();
                // One range cursor consumes every intervening key, even misses.
                for (&node, neighbours) in fixture.graph.range(first..=last) {
                    while requested.peek().is_some_and(|&target| target < node) {
                        requested.next();
                    }
                    if requested.peek() == Some(&node) {
                        discover(neighbours);
                        requested.next();
                    }
                    if requested.peek().is_none() {
                        break;
                    }
                }
            }
            Self::ResidentCsr => {
                for &node in nodes.iter() {
                    discover(&fixture.adjacency.neighbours(node));
                }
            }
        }
    }
}

/// All endpoints belong to the fixture, so its frontier allowance never truncates.
/// Discovery order is retained until the selected access pattern rearranges it.
#[must_use]
fn walk(fixture: &Fixture, access: Access) -> (usize, u64) {
    let mut visited: HashSet<_> = fixture.anchors.iter().copied().collect();
    let mut level = Level {
        depth: 0,
        nodes: fixture.anchors.clone(),
    };
    let mut random = Xorshift(WALK_SEED);
    let mut traversed_edges = 0_u64;

    while level.depth < fixture.bounds.max_depth && !level.nodes.is_empty() {
        let mut next = Vec::new();
        access.expand(fixture, &mut level.nodes, &mut random, |neighbours| {
            traversed_edges = traversed_edges.saturating_add(neighbours.len() as u64);
            for &neighbour in neighbours {
                if visited.insert(neighbour) {
                    next.push(neighbour);
                }
            }
        });
        level = Level {
            depth: level.depth.saturating_add(1),
            nodes: next,
        };
    }

    (visited.len(), traversed_edges)
}

fn graph_walk(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("graph_walk_edges");
    for edges in [1_000_usize, 50_000, 500_000] {
        let fixture = match Fixture::build(edges) {
            Ok(fixture) => fixture,
            Err(refusal) => {
                eprintln!("graph_walk/{edges}: fixture refused: {refusal}");
                continue;
            }
        };
        let traversed_edges = fixture.traversed_edges();
        eprintln!(
            "graph_walk/{edges}: traversed_edges={traversed_edges}, csr_bytes={}, policy={:?}",
            fixture.adjacency.bytes(),
            walk_mode(edges as u64, RESIDENT_EDGE_ALLOWANCE),
        );
        group.throughput(Throughput::Elements(traversed_edges));

        for (name, access) in [
            ("per_node_seek", Access::PerNodeSeek),
            ("sorted_frontier", Access::SortedFrontier),
            ("resident_csr", Access::ResidentCsr),
        ] {
            group.bench_function(BenchmarkId::new(name, edges), |bench| {
                bench.iter(|| {
                    let (nodes, edges) = walk(black_box(&fixture), access);
                    black_box(nodes);
                    black_box(edges);
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, graph_walk);
criterion_main!(benches);
