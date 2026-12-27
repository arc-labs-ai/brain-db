//! Reproducible, domain-independent inputs for oracle and native reads.

use serde::Deserialize;

use super::reference::{Entry, Fact, Hop, Id, Log, Pin, Publication, Times, Value, Write};

pub const SCOPE: Id = 1;
pub const PREDICATE: Id = 1;
// A four-edge chain distinguishes a terminal probe and a split from one- and two-hop reads.
pub const DEPTH: usize = 4;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    Empty,
    Single,
    Chain,
    OutHub,
    InHub,
    Opposing,
    Mixed,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityKind {
    Person,
    Organization,
    Place,
    Thing,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub seed: u32,
    pub alphabet: String,
    pub topology: Topology,
    pub kinds: Vec<EntityKind>,
    pub noise: u32,
    pub skew: u32,
}

// Public replay cases cover empty/single, direction, skew independent of size and
// size independent of skew. The compact relation is also the starting point for shrinking.
const DEVELOPMENT: [(u32, Topology, u32, u32); 9] = [
    (11, Topology::Empty, 0, 0),
    (19, Topology::Single, 0, 0),
    (29, Topology::Chain, 0, 1),
    (41, Topology::OutHub, 0, 3),
    (53, Topology::InHub, 0, 3),
    (67, Topology::Opposing, 0, 3),
    (71, Topology::Mixed, 0, 3),
    (83, Topology::Mixed, 24, 3),
    (97, Topology::Mixed, 24, 6),
];

pub fn cases() -> Vec<Case> {
    let Some(path) = std::env::var_os("CARGO_READ_PATH_SEALED_MANIFEST") else {
        return DEVELOPMENT
            .into_iter()
            .map(|(seed, topology, noise, skew)| Case {
                seed,
                alphabet: "Lumen".into(),
                topology,
                kinds: vec![
                    EntityKind::Organization,
                    EntityKind::Thing,
                    EntityKind::Place,
                    EntityKind::Person,
                ],
                noise,
                skew,
            })
            .collect();
    };
    let bytes = std::fs::read(path).expect("sealed fixture manifest");
    let commitment = std::env::var("CARGO_READ_PATH_SEALED_DIGEST").expect("sealed commitment");
    let revision = std::env::var("CARGO_READ_PATH_REVISION").expect("frozen candidate revision");
    assert_eq!(blake3::hash(&bytes).to_hex().as_str(), commitment);
    let cases: Vec<Case> = serde_json::from_slice(&bytes).expect("sealed fixture schema");
    assert!(!cases.is_empty() && cases.iter().all(|case| !case.kinds.is_empty()));
    eprintln!("read-path candidate={revision} manifest={commitment} cases={cases:?}");
    cases
}

#[derive(Clone, Debug)]
pub struct EdgeInput {
    pub id: Id,
    pub from: Id,
    pub to: Id,
    pub predicate: Id,
}

impl Case {
    pub fn name(&self, vertex: Id) -> String {
        format!("{}{}X{vertex}", self.alphabet, self.seed)
    }

    pub fn kind(&self, vertex: Id) -> EntityKind {
        self.kinds[(vertex as usize) % self.kinds.len()]
    }

    pub fn predicate(&self, id: Id) -> String {
        format!("predicate{}_{}", self.seed, id)
    }

    pub fn edges(&self, reversed_writes: bool) -> Vec<EdgeInput> {
        let mut triples = match self.topology {
            Topology::Empty => vec![],
            Topology::Single => vec![(0, 1, PREDICATE)],
            _ => (0..DEPTH as Id).map(|i| (i, i + 1, PREDICATE)).collect(),
        };
        let leaves = DEPTH as Id + 1..DEPTH as Id + 1 + self.skew;
        match self.topology {
            Topology::OutHub => triples.extend(leaves.map(|i| (0, i, PREDICATE))),
            Topology::InHub => triples.extend(leaves.map(|i| (i, 0, PREDICATE))),
            Topology::Opposing | Topology::Mixed => {
                for i in leaves {
                    triples.extend([(0, i, PREDICATE), (i, 2, PREDICATE)]);
                }
                // The same endpoints have parallel proofs, and the back edge forms a cycle.
                triples.extend([(0, 1, PREDICATE + 1), (2, 0, PREDICATE)]);
            }
            _ => {}
        }
        let tail = DEPTH as Id + self.skew + 1;
        triples.extend((0..self.noise).map(|i| (tail + i, tail + i + 1, PREDICATE + 1)));
        let mut edges: Vec<_> = triples
            .into_iter()
            .enumerate()
            .map(|(i, (from, to, predicate))| EdgeInput {
                id: i as Id + 1,
                from,
                to,
                predicate,
            })
            .collect();
        if !edges.is_empty() {
            let shift = self.seed as usize % edges.len();
            edges.rotate_left(shift);
        }
        if reversed_writes {
            edges.reverse();
        }
        edges
    }

    pub fn ledger(&self, reversed_writes: bool) -> (Log, u64) {
        let mut log = Log::default();
        let mut record = 0;
        let mut append = |write| {
            record += 1;
            log.record(Entry {
                scope: SCOPE,
                version: record,
                publication: Publication::Committed(record),
                write,
            });
        };
        let edges = self.edges(reversed_writes);
        let vertices = edges
            .iter()
            .flat_map(|edge| [edge.from, edge.to])
            .collect::<std::collections::BTreeSet<_>>();
        for vertex in vertices {
            append(Write::Entity(vertex));
            append(Write::Alias {
                entity: vertex,
                spelling: self.name(vertex),
            });
        }
        for edge in edges {
            append(Write::Memory {
                id: edge.id,
                said: None,
            });
            append(Write::Fact(Fact {
                id: edge.id,
                subject: edge.from,
                object: Value::Entity(edge.to),
                predicate: edge.predicate,
                times: Times::default(),
                affirmative: true,
                asserted: true,
            }));
            append(Write::Source {
                fact: edge.id,
                memory: edge.id,
            });
        }
        (log, record)
    }
}

pub fn pin(record: u64) -> Pin {
    Pin {
        scope: SCOPE,
        record,
        valid: 0,
        pending: None,
    }
}

pub fn hops(depth: usize, reverse: bool) -> Vec<Hop> {
    vec![
        Hop {
            predicate: None,
            reverse,
            time: None
        };
        depth
    ]
}
