use std::cell::{Cell, RefCell};
use std::fmt;
use std::mem::{self, size_of};
use std::rc::{Rc, Weak};

use crate::query::{ProvenanceHandle, RelationOccurrence, Witness};

use super::scratch::Scratch;
use super::{FrontierReservation, QueryStop, WorkBudget};

/// A retained row pins its proof and every shared parent until its consumer releases it.
#[derive(Clone, Default)]
pub struct Proof {
    root: Option<Rc<Node>>,
    omitted: bool,
}

struct Node {
    handle: ProvenanceHandle,
    kind: Kind,
    _memory: FrontierReservation,
}

enum Kind {
    Empty,
    Edge(Witness),
    Pair(Proof, Proof),
    Sample {
        first: Proof,
        more: Rc<SampleBuffer>,
        missing_groups: bool,
    },
}

impl Drop for Node {
    fn drop(&mut self) {
        let mut kind = mem::replace(&mut self.kind, Kind::Empty);
        while let Kind::Pair(mut prefix, _) = kind {
            let Some(mut parent) = prefix
                .root
                .take()
                .and_then(|node| Rc::try_unwrap(node).ok())
            else {
                break;
            };
            kind = mem::replace(&mut parent.kind, Kind::Empty);
        }
    }
}

impl fmt::Debug for Proof {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Proof")
            .field("handle", &self.handle())
            .finish()
    }
}

impl Proof {
    fn node(
        kind: Kind,
        omitted: bool,
        memory: FrontierReservation,
        budget: &mut WorkBudget,
    ) -> Result<Self, QueryStop> {
        let handle = budget.provenance_slot()?;
        Ok(Self {
            root: Some(Rc::new(Node {
                handle,
                kind,
                _memory: memory,
            })),
            omitted,
        })
    }

    fn node_bytes() -> usize {
        size_of::<Node>() + 2 * size_of::<usize>()
    }

    pub fn witness(witness: Witness, budget: &mut WorkBudget) -> Result<Self, QueryStop> {
        budget.charge(1)?;
        Self::node(
            Kind::Edge(witness),
            false,
            budget.reserve(Self::node_bytes())?,
            budget,
        )
    }

    pub fn then(mut self, mut after: Self, budget: &mut WorkBudget) -> Result<Self, QueryStop> {
        let omitted = self.omitted || after.omitted;
        if self.root.is_none() {
            after.omitted = omitted;
            return Ok(after);
        }
        if after.root.is_none() {
            self.omitted = omitted;
            return Ok(self);
        }
        budget.charge(1)?;
        Self::node(
            Kind::Pair(self, after),
            omitted,
            budget.reserve(Self::node_bytes())?,
            budget,
        )
    }

    pub fn handle(&self) -> Option<ProvenanceHandle> {
        self.root.as_ref().map(|node| node.handle)
    }

    pub fn mark_omitted(&mut self) {
        self.omitted = true;
    }

    /// Validate required evidence before an operator can discard or reduce its binding.
    pub fn validate_required(
        &self,
        budget: &mut WorkBudget,
        mut validate: impl FnMut(Witness, &mut WorkBudget) -> Result<(), super::PullError>,
    ) -> Result<(), super::PullError> {
        if self.root.is_none() {
            return Ok(());
        }
        let mut pending = Scratch::default();
        pending.push(self, budget)?;
        while let Some(proof) = pending.pop() {
            budget.charge(1)?;
            let Some(node) = proof.root.as_deref() else {
                continue;
            };
            match &node.kind {
                Kind::Empty => {}
                Kind::Edge(edge) => validate(*edge, budget)?,
                Kind::Pair(left, right) => {
                    pending.push(right, budget)?;
                    pending.push(left, budget)?;
                }
                Kind::Sample { first, .. } => pending.push(first, budget)?,
            }
        }
        Ok(())
    }

    fn first_witness(&self, budget: &mut WorkBudget) -> Option<Witness> {
        let mut proof = self;
        loop {
            if !budget.sample_work(1) {
                return None;
            }
            proof = match &proof.root.as_deref()?.kind {
                Kind::Edge(witness) => return Some(*witness),
                Kind::Pair(first, _) | Kind::Sample { first, .. } => first,
                Kind::Empty => return None,
            };
        }
    }

    /// Visit one witness per contributing binding in reduction input order.
    pub fn visit_groups(
        &self,
        limit: usize,
        budget: &mut WorkBudget,
        mut visitor: impl FnMut(Witness),
    ) -> bool {
        let Some(node) = self.root.as_deref() else {
            return self.omitted;
        };
        if limit == 0 {
            return true;
        }
        let Kind::Sample {
            first,
            more,
            missing_groups,
        } = &node.kind
        else {
            return match self.first_witness(budget) {
                Some(witness) => {
                    visitor(witness);
                    self.omitted
                }
                None => true,
            };
        };
        let Some(first) = first.first_witness(budget) else {
            return true;
        };
        visitor(first);
        let Some(len) = more.len() else {
            return true;
        };
        for index in 0..len.min(limit - 1) {
            let Some(witness) = more
                .get(index)
                .and_then(|sample| sample.first_witness(budget))
            else {
                return true;
            };
            visitor(witness);
        }
        *missing_groups || len >= limit
    }

    /// Visit one proof from each required branch before visiting optional samples.
    pub fn visit_required(&self, budget: &mut WorkBudget, mut visitor: impl FnMut(Witness)) {
        let mut pending = Scratch::default();
        if !pending.sample(self.clone(), budget) {
            return;
        }
        while let Some(proof) = pending.pop() {
            if !budget.sample_work(1) {
                return;
            }
            let Some(node) = proof.root.as_deref() else {
                continue;
            };
            match &node.kind {
                Kind::Empty => {}
                Kind::Edge(edge) => visitor(*edge),
                Kind::Pair(left, right) => {
                    if !pending.sample(right.clone(), budget)
                        || !pending.sample(left.clone(), budget)
                    {
                        return;
                    }
                }
                Kind::Sample { first, .. } => {
                    if !pending.sample(first.clone(), budget) {
                        return;
                    }
                }
            }
        }
    }

    pub fn visit(
        &self,
        occurrences: Option<&[RelationOccurrence]>,
        budget: &mut WorkBudget,
        mut visitor: impl FnMut(Witness),
    ) -> bool {
        if self.root.is_none() {
            return self.omitted;
        }
        let mut omitted = self.omitted;
        let mut pending = Scratch::default();
        if !pending.sample(self.clone(), budget) {
            return true;
        }
        while let Some(proof) = pending.pop() {
            if !budget.sample_work(1) {
                return true;
            }
            omitted |= proof.omitted;
            let Some(node) = proof.root.as_deref() else {
                continue;
            };
            match &node.kind {
                Kind::Empty => {}
                Kind::Edge(edge) => {
                    if let Some(occurrences) = occurrences {
                        if !budget.sample_work(occurrences.len()) {
                            return true;
                        }
                    }
                    if occurrences.is_none_or(|selected| selected.contains(&edge.occurrence())) {
                        visitor(*edge);
                    }
                }
                Kind::Pair(first, second) => {
                    if !pending.sample(second.clone(), budget)
                        || !pending.sample(first.clone(), budget)
                    {
                        return true;
                    }
                }
                Kind::Sample { first, more, .. } => {
                    if let Some(len) = more.len() {
                        if !budget.sample_work(len) {
                            return true;
                        }
                        for index in (0..len).rev() {
                            if let Some(sample) = more.get(index) {
                                if !pending.sample(sample, budget) {
                                    omitted = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        omitted = true;
                    }
                    if !pending.sample(first.clone(), budget) {
                        return true;
                    }
                }
            }
        }
        omitted
    }
}

/// Required frontier growth may release every additional citation sample.
/// The first proof stays with its group independently of citation capacity.
#[derive(Debug, Default)]
pub struct EvidenceMemory {
    head: RefCell<Weak<SampleBuffer>>,
}

impl EvidenceMemory {
    pub fn evict(&self) {
        loop {
            let Some(sample) = self.head.borrow().upgrade() else {
                return;
            };
            sample.unlink();
            drop(sample.values.borrow_mut().take());
        }
    }

    fn attach(&self, sample: &Rc<SampleBuffer>) {
        let link = Rc::downgrade(sample);
        let former = self.head.replace(link.clone());
        if let Some(former) = former.upgrade() {
            former.previous.replace(link);
        }
        sample.next.replace(former);
        sample.linked.set(true);
    }
}

struct SampleBuffer {
    values: RefCell<Option<Scratch<Proof>>>,
    previous: RefCell<Weak<Self>>,
    next: RefCell<Weak<Self>>,
    linked: Cell<bool>,
    owner: Rc<EvidenceMemory>,
    _memory: FrontierReservation,
}

impl SampleBuffer {
    fn unlink(&self) {
        if !self.linked.replace(false) {
            return;
        }
        let previous = self.previous.take();
        let next = self.next.take();
        if let Some(next) = next.upgrade() {
            next.previous.replace(previous.clone());
        }
        if let Some(previous) = previous.upgrade() {
            previous.next.replace(next);
        } else {
            self.owner.head.replace(next);
        }
    }

    fn len(&self) -> Option<usize> {
        self.values.borrow().as_ref().map(|values| values.len())
    }

    fn get(&self, index: usize) -> Option<Proof> {
        self.values.borrow().as_ref()?.get(index).cloned()
    }
}

impl Drop for SampleBuffer {
    fn drop(&mut self) {
        self.unlink();
    }
}

pub struct Samples {
    first: Option<Proof>,
    more: Rc<SampleBuffer>,
    node: FrontierReservation,
    omitted: bool,
    missing_groups: bool,
}

impl Samples {
    pub fn new(budget: &WorkBudget) -> Result<Self, QueryStop> {
        let memory = budget.reserve(size_of::<SampleBuffer>() + 2 * size_of::<usize>())?;
        let node = budget.reserve(Proof::node_bytes())?;
        let more = Rc::new(SampleBuffer {
            values: RefCell::new(Some(Scratch::default())),
            previous: RefCell::default(),
            next: RefCell::default(),
            linked: Cell::default(),
            owner: budget.evidence_memory(),
            _memory: memory,
        });
        Ok(Self {
            first: None,
            more,
            node,
            omitted: false,
            missing_groups: false,
        })
    }

    pub fn add(&mut self, proof: &Proof, budget: &WorkBudget) {
        self.omitted |= proof.omitted;
        if proof.root.is_none() {
            self.missing_groups |= proof.omitted;
            return;
        }
        if self.first.is_none() {
            self.first = Some(proof.clone());
        } else if self.first.as_ref().and_then(Proof::handle) != proof.handle() {
            let sampled = self
                .more
                .values
                .borrow_mut()
                .as_mut()
                .is_some_and(|more| more.sample(proof.clone(), budget));
            if sampled && !self.more.linked.get() {
                self.more.owner.attach(&self.more);
            }
            self.omitted |= !sampled;
            self.missing_groups |= !sampled;
        }
    }

    pub fn finish(self, grouped: bool, budget: &mut WorkBudget) -> Result<Proof, QueryStop> {
        let mut first = self.first.unwrap_or_default();
        first.omitted |= self.omitted;
        match self.more.len() {
            Some(0) if !grouped || first.root.is_none() => Ok(first),
            None if !grouped => {
                first.mark_omitted();
                Ok(first)
            }
            _ => Proof::node(
                Kind::Sample {
                    first,
                    more: self.more,
                    missing_groups: self.missing_groups,
                },
                self.omitted,
                self.node,
                budget,
            ),
        }
    }
}
