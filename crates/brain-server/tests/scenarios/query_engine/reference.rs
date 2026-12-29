//! Independent evaluator over the scenario's input operations.

#[path = "reference/proofs.rs"]
pub mod proofs;

use std::collections::{BTreeMap, BTreeSet};

pub type Key = [u8; 16];

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub from: Key,
    pub to: Key,
    pub claim: Key,
    pub source: u128,
}

#[derive(Clone, Copy, Debug)]
pub enum Operation {
    Publish(Edge),
    Retract(Key),
}

#[derive(Clone, Debug, Default)]
pub struct Log {
    operations: Vec<(u64, Operation)>,
    entries: Vec<Entry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Citation(pub Key, pub u128);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Path {
    pub endpoint: Key,
    pub citations: Vec<Citation>,
}

impl Log {
    pub fn append(&mut self, epoch: u64, operation: Operation) {
        assert!(self
            .operations
            .last()
            .is_none_or(|(last, _)| *last <= epoch));
        self.operations.push((epoch, operation));
    }

    pub fn paths(
        &self,
        epoch: u64,
        seed: Key,
        target: Option<Key>,
        reverse: bool,
        depth: usize,
    ) -> Vec<Path> {
        let mut edges = BTreeMap::new();
        for (_, operation) in self.operations.iter().take_while(|(at, _)| *at <= epoch) {
            match *operation {
                Operation::Publish(edge) => {
                    edges.insert(edge.claim, edge);
                }
                Operation::Retract(claim) => {
                    edges.remove(&claim);
                }
            }
        }

        let mut results = Vec::new();
        let mut stack = vec![(vec![seed], Vec::new())];
        while let Some((vertices, citations)) = stack.pop() {
            let at = *vertices.last().unwrap();
            if citations.len() == depth {
                if target.is_none_or(|target| at == target) {
                    results.push(Path {
                        endpoint: at,
                        citations,
                    });
                }
                continue;
            }
            for edge in edges.values() {
                let (from, to) = if reverse {
                    (edge.to, edge.from)
                } else {
                    (edge.from, edge.to)
                };
                if from != at || vertices.contains(&to) {
                    continue;
                }
                let mut path = vertices.clone();
                path.push(to);
                let mut proof = citations.clone();
                proof.push(Citation(edge.claim, edge.source));
                stack.push((path, proof));
            }
        }
        results.sort_unstable();
        results
    }
}

pub fn distinct_endpoints(paths: &[Path]) -> BTreeSet<Key> {
    paths.iter().map(|path| path.endpoint).collect()
}

/// Logical fixture keys are allocated before any database writes.
pub type Id = u32;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Value {
    Entity(Id),
    Integer(i64),
    WideInteger(i128),
    Float(proofs::Finite),
    Boolean(bool),
    SignedTime(i64),
    Bytes(Vec<u8>),
    Text(String),
    Null,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimeAxis {
    Asserted,
    Said,
    Event,
    Valid,
}

#[derive(Clone, Copy, Debug)]
pub struct TimeFilter {
    pub axis: TimeAxis,
    pub start: i64,
    pub end: i64,
}

#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct Times {
    pub asserted: Option<i64>,
    pub said: Option<i64>,
    pub event: Option<i64>,
    pub valid_from: Option<i64>,
    pub valid_until: Option<i64>,
}

impl Times {
    fn valid_at(self, at: i64) -> bool {
        self.valid_from.is_none_or(|start| start <= at)
            && self.valid_until.is_none_or(|end| at < end)
    }

    fn matches(self, filter: TimeFilter) -> bool {
        let instant = match filter.axis {
            TimeAxis::Asserted => self.asserted,
            TimeAxis::Said => self.said,
            TimeAxis::Event => self.event,
            TimeAxis::Valid => {
                return self.valid_until.is_none_or(|end| filter.start < end)
                    && self.valid_from.is_none_or(|start| start < filter.end);
            }
        };
        instant.is_some_and(|at| filter.start <= at && at < filter.end)
    }
}

#[derive(Clone, Debug)]
pub struct Fact {
    pub id: Id,
    pub subject: Id,
    pub object: Value,
    pub predicate: Id,
    pub times: Times,
    pub affirmative: bool,
    pub asserted: bool,
}

#[derive(Clone, Debug)]
pub enum Write {
    Entity(Id),
    Alias {
        entity: Id,
        spelling: String,
    },
    Redirect {
        from: Id,
        to: Id,
    },
    Memory {
        id: Id,
        said: Option<i64>,
    },
    Custody {
        memory: Id,
        admitted: bool,
    },
    Fact(Fact),
    Source {
        fact: Id,
        memory: Id,
    },
    Evidence {
        id: Id,
        said: Option<i64>,
        bytes: usize,
    },
    Cite(proofs::Citation),
    Retract(Id),
    Floor(u64),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Publication {
    Committed(u64),
    Pending(Id),
    Aborted,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub scope: Id,
    pub version: u64,
    pub publication: Publication,
    pub write: Write,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Pin {
    pub scope: Id,
    pub record: u64,
    pub valid: i64,
    pub pending: Option<Id>,
}

impl Pin {
    fn includes(self, entry: &Entry) -> bool {
        entry.scope == self.scope
            && match entry.publication {
                Publication::Committed(at) => at <= self.record,
                Publication::Pending(tx) => self.pending == Some(tx),
                Publication::Aborted => false,
            }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Hop {
    pub predicate: Option<Id>,
    pub reverse: bool,
    pub time: Option<TimeFilter>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Proof {
    pub occurrence: usize,
    pub scope: Id,
    pub fact: Id,
    pub fact_version: u64,
    pub source: Id,
    pub source_version: u64,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Answer {
    pub value: Value,
    pub proof: Vec<Proof>,
}

#[derive(Debug)]
pub struct Answers {
    rows: Vec<Answer>,
}

impl Answers {
    pub fn rows(&self) -> &[Answer] {
        &self.rows
    }

    pub fn members(&self) -> BTreeSet<&Value> {
        self.rows.iter().map(|row| &row.value).collect()
    }

    /// An identical proved row occupies one stable position after reduction.
    pub fn page(&self, after: Option<&Answer>, size: usize) -> Vec<&Answer> {
        let start = after.map_or(0, |row| {
            self.rows.partition_point(|candidate| candidate <= row)
        });
        let mut page = Vec::new();
        for row in &self.rows[start..] {
            if page.len() == size {
                break;
            }
            if page.last() != Some(&row) {
                page.push(row);
            }
        }
        page
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum Binding {
    Missing,
    Unique(Id),
    Ambiguous(BTreeSet<Id>),
}

#[derive(Default)]
pub struct View<'a> {
    entities: BTreeSet<Id>,
    aliases: BTreeMap<&'a str, Vec<Id>>,
    redirects: BTreeMap<Id, Id>,
    facts: BTreeMap<Id, (u64, &'a Fact)>,
    sources: BTreeMap<Id, BTreeSet<Id>>,
    memories: BTreeMap<Id, (u64, Option<i64>)>,
    revoked: BTreeSet<Id>,
    evidence: BTreeMap<proofs::Image, (Option<i64>, usize)>,
    citations: BTreeMap<proofs::Image, BTreeSet<&'a proofs::Citation>>,
    publications: BTreeMap<u64, Publication>,
}

impl Log {
    pub fn record(&mut self, entry: Entry) {
        assert!(self
            .entries
            .last()
            .is_none_or(|last| last.version < entry.version));
        self.entries.push(entry);
    }

    /// Current custody and retention can revoke access to an otherwise visible past image.
    pub fn view(&self, pin: Pin) -> Option<View<'_>> {
        let mut view = View::default();
        for entry in &self.entries {
            if entry.scope == pin.scope && matches!(entry.publication, Publication::Committed(_)) {
                match entry.write {
                    Write::Floor(floor) if pin.record < floor => return None,
                    Write::Custody { memory, admitted } => {
                        if admitted {
                            view.revoked.remove(&memory);
                        } else {
                            view.revoked.insert(memory);
                        }
                    }
                    _ => {}
                }
            }
            if !pin.includes(entry) {
                continue;
            }
            view.publications.insert(entry.version, entry.publication);
            match &entry.write {
                Write::Entity(entity) => {
                    view.entities.insert(*entity);
                }
                Write::Alias { entity, spelling } => {
                    view.aliases.entry(spelling).or_default().push(*entity);
                }
                Write::Redirect { from, to } => {
                    view.redirects.insert(*from, *to);
                }
                Write::Memory { id, said } => {
                    view.memories.insert(*id, (entry.version, *said));
                }
                Write::Evidence { id, said, bytes } => {
                    view.evidence.insert(
                        proofs::Image {
                            scope: entry.scope,
                            id: *id,
                            version: entry.version,
                        },
                        (*said, *bytes),
                    );
                }
                Write::Cite(citation)
                    if citation.fact.scope == pin.scope && citation.source.scope == pin.scope =>
                {
                    view.citations
                        .entry(citation.fact)
                        .or_default()
                        .insert(citation);
                }
                Write::Cite(_) => {}
                Write::Fact(fact) => {
                    view.facts.insert(fact.id, (entry.version, fact));
                }
                Write::Source { fact, memory } => {
                    view.sources.entry(*fact).or_default().insert(*memory);
                }
                Write::Retract(fact) => {
                    view.facts.remove(fact);
                    view.sources.remove(fact);
                }
                Write::Custody { .. } | Write::Floor(_) => {}
            }
        }
        Some(view)
    }

    pub fn answers(&self, pin: Pin, start: Id, alternatives: &[Vec<Hop>]) -> Option<Answers> {
        let view = self.view(pin)?;
        let mut answers = Vec::new();
        if let Some(start) = view.canonical(start) {
            for hops in alternatives {
                view.scan(
                    pin,
                    hops,
                    &Value::Entity(start),
                    &mut vec![start],
                    &[],
                    &mut answers,
                );
            }
        }
        answers.sort();
        Some(Answers { rows: answers })
    }
}

impl View<'_> {
    fn canonical(&self, mut entity: Id) -> Option<Id> {
        let mut seen = BTreeSet::new();
        while let Some(next) = self.redirects.get(&entity) {
            if !seen.insert(entity) {
                return None;
            }
            entity = *next;
        }
        self.entities.contains(&entity).then_some(entity)
    }

    /// The request supplies its admitted spelling variants and their interpretation is
    /// resolved independently of which facts happen to match.
    pub fn bind(&self, variants: &[&str]) -> Binding {
        let candidates: BTreeSet<_> = variants
            .iter()
            .filter_map(|spelling| self.aliases.get(spelling))
            .flatten()
            .filter_map(|&entity| self.canonical(entity))
            .collect();
        match candidates.len() {
            0 => Binding::Missing,
            1 => Binding::Unique(*candidates.first().unwrap()),
            _ => Binding::Ambiguous(candidates),
        }
    }

    fn scan(
        &self,
        pin: Pin,
        hops: &[Hop],
        at: &Value,
        visited: &mut Vec<Id>,
        proof: &[Proof],
        answers: &mut Vec<Answer>,
    ) {
        let Some((hop, rest)) = hops.split_first() else {
            answers.push(Answer {
                value: at.clone(),
                proof: proof.to_vec(),
            });
            return;
        };
        for &(version, fact) in self.facts.values() {
            if !fact.affirmative
                || !fact.asserted
                || !fact.times.valid_at(pin.valid)
                || hop
                    .predicate
                    .is_some_and(|predicate| fact.predicate != predicate)
            {
                continue;
            }
            let Some(subject) = self.canonical(fact.subject) else {
                continue;
            };
            let subject = Value::Entity(subject);
            let object = match &fact.object {
                Value::Entity(id) => {
                    let Some(canonical) = self.canonical(*id) else {
                        continue;
                    };
                    Value::Entity(canonical)
                }
                literal => literal.clone(),
            };
            let (from, to) = if hop.reverse {
                (&object, &subject)
            } else {
                (&subject, &object)
            };
            if from != at {
                continue;
            }
            if matches!(to, Value::Entity(id) if visited.contains(id)) {
                continue;
            }
            let occurrence = visited.len();
            let sources: Vec<_> = self
                .sources
                .get(&fact.id)
                .into_iter()
                .flatten()
                .filter_map(|memory| {
                    let &(source_version, said) = self.memories.get(memory)?;
                    let times = Times { said, ..fact.times };
                    (!self.revoked.contains(memory)
                        && hop.time.is_none_or(|filter| times.matches(filter)))
                    .then_some(Proof {
                        occurrence,
                        scope: pin.scope,
                        fact: fact.id,
                        fact_version: version,
                        source: *memory,
                        source_version,
                    })
                })
                .collect();
            if sources.is_empty() {
                continue;
            }
            let ordered = [proof, &sources].concat();
            if let Value::Entity(id) = to {
                visited.push(*id);
                self.scan(pin, rest, to, visited, &ordered, answers);
                visited.pop();
            } else if rest.is_empty() {
                self.scan(pin, rest, to, visited, &ordered, answers);
            }
        }
    }
}

#[cfg(test)]
#[path = "reference/hand_checks.rs"]
mod hand_checks;

#[test]
fn reference_folds_answer_proofs_at_the_pinned_coordinates() {
    hand_checks::typed_paths_keep_roles_sources_and_rank_independent();
    hand_checks::alternative_proofs_pack_atomically_and_resume_in_key_order();
    hand_checks::incompatible_bindings_and_unopened_arms_are_distinct();
    hand_checks::corrections_and_rivals_follow_pinned_time_and_attribution();
    hand_checks::typed_reductions_and_binding_preserve_dispositions();
}
