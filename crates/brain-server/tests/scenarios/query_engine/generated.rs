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

use std::collections::BTreeMap;

use super::reference::proofs::{
    Arm, Caps, Cardinality, Citation, Image, Input, Multiplicity, Occurrence, Paging, Rank,
    RankPool, Request, Role, Sizes, Sources,
};

#[derive(Default)]
pub struct ProofLog {
    pub log: Log,
    version: u64,
}

impl ProofLog {
    pub fn write(&mut self, scope: Id, publication: Publication, write: Write) -> u64 {
        self.version += 1;
        self.log.record(Entry {
            scope,
            publication,
            version: self.version,
            write,
        });
        self.version
    }

    pub fn committed(&mut self, at: u64, write: Write) -> u64 {
        self.write(SCOPE, Publication::Committed(at), write)
    }

    pub fn image(&mut self, at: u64, id: Id, said: Option<i64>, bytes: usize) -> Image {
        Image {
            scope: SCOPE,
            id,
            version: self.committed(at, Write::Evidence { id, said, bytes }),
        }
    }

    pub fn assertion(&mut self, at: u64, fact: Fact) -> Image {
        Image {
            scope: SCOPE,
            id: fact.id,
            version: self.committed(at, Write::Fact(fact)),
        }
    }

    pub fn cite(
        &mut self,
        at: u64,
        fact: Image,
        source: Image,
        position: Id,
        attribution: impl IntoIterator<Item = (Id, Value)>,
    ) {
        self.committed(
            at,
            Write::Cite(Citation {
                fact,
                source,
                position,
                attribution: attribution.into_iter().collect(),
            }),
        );
    }
}

pub fn proof_fact(id: Id, occurrence: &Occurrence, subject: Id, object: Value) -> Fact {
    Fact {
        id,
        subject,
        object,
        predicate: occurrence.predicate,
        times: Times::default(),
        affirmative: true,
        asserted: true,
    }
}

pub fn proof_occurrence(seed: Id, index: Id, subject: Id, object: Id) -> Occurrence {
    Occurrence {
        id: index,
        predicate: seed.wrapping_add(index),
        subject: Role {
            id: 2 * index,
            variable: subject,
        },
        object: Role {
            id: 2 * index + 1,
            variable: object,
        },
        time: None,
        asserted_only: true,
        sources: Sources::One,
    }
}

pub fn proof_arm(id: Id, order: Id, occurrences: Vec<Occurrence>) -> Arm {
    let output = occurrences.last().unwrap().object.variable;
    Arm {
        id,
        order,
        occurrences,
        output,
        unequal: Vec::new(),
        witnesses: Multiplicity::Canonical,
        premise: None,
    }
}

pub fn proof_request(arms: Vec<Arm>) -> Request {
    Request {
        bindings: BTreeMap::from([(0, Input::Exact(Value::Entity(0)))]),
        arms,
        cardinality: Cardinality::Single,
        certify_absence: true,
    }
}

// These fixture units make framing, each link, each source image, and each optional
// hit independently observable in exact-fit and one-unit-short assertions.
pub fn proof_paging(slots: usize, sources: usize, bytes: usize) -> Paging {
    Paging {
        caps: Caps {
            slots,
            sources,
            bytes,
        },
        sizes: Sizes {
            framing: 2,
            bundle: 3,
            incidence: 2,
            ranked_hit: 1,
        },
        admissions: Vec::new(),
    }
}

pub struct ProofCase {
    pub writes: ProofLog,
    pub request: Request,
    pub images: Vec<(Image, Image)>,
    pub rank: RankPool,
    pub alias: String,
}

impl Case {
    /// Each arm reads the same generated schema at a different logical branch ID.
    /// A complete path ends at a scalar, and adjacent occurrences may cite one image.
    pub fn proof_case(
        &self,
        depth: Id,
        fanout: Id,
        shared: bool,
        reverse_noise: bool,
        terminal: Value,
    ) -> ProofCase {
        assert!(depth > 0 && fanout > 0);
        let mut writes = ProofLog::default();
        let alias = format!("{}-{}-\u{3bb}", self.alphabet, self.seed);
        let upper = depth * fanout;
        for id in 0..upper {
            writes.committed(1, Write::Entity(id));
        }
        writes.committed(
            1,
            Write::Alias {
                entity: 0,
                spelling: alias.clone(),
            },
        );
        let occurrences: Vec<_> = (0..depth)
            .map(|index| proof_occurrence(self.seed, index, index, index + 1))
            .collect();
        let mut images = Vec::new();
        for path in 0..fanout {
            let mut previous = 0;
            let mut shared_image = None;
            for (index, occurrence) in (0..depth).zip(&occurrences) {
                let id = path * depth + index + 1;
                let object = if index + 1 == depth {
                    terminal.clone()
                } else {
                    Value::Entity(id)
                };
                let mut fact = proof_fact(id, occurrence, previous, object.clone());
                fact.times.event = Some(i64::from(index));
                fact.times.asserted = Some(2);
                let assertion = writes.assertion(2, fact);
                let image = if shared && index < depth - 1 {
                    *shared_image.get_or_insert_with(|| writes.image(2, id, Some(-1), 5))
                } else {
                    writes.image(2, id, Some(-1), 5)
                };
                writes.cite(
                    2,
                    assertion,
                    image,
                    index,
                    [
                        (occurrence.subject.id, Value::Entity(previous)),
                        (occurrence.object.id, object),
                    ],
                );
                images.push((assertion, image));
                previous = id;
            }
        }
        let mut hits = Vec::new();
        for id in 0..self.noise {
            let source = writes.image(2, upper + id + 1, None, 4);
            hits.push(Rank {
                source,
                score: i64::from(id % 2),
                excerpt_bytes: Some(3),
            });
        }
        hits.extend(images.last().map(|(_, source)| Rank {
            source: *source,
            score: -1,
            excerpt_bytes: None,
        }));
        if reverse_noise {
            hits.reverse();
        }
        let request = proof_request(vec![proof_arm(self.seed, 0, occurrences)]);
        ProofCase {
            writes,
            request,
            images,
            rank: RankPool {
                hits,
                stop: None,
                provider_available: false,
            },
            alias,
        }
    }
}
