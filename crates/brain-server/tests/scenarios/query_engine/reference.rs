//! Independent evaluator over the scenario's input operations.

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
