use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::fmt;
use std::mem::{self, size_of};
use std::rc::{Rc, Weak};

use crate::query::{ProvenanceHandle, RelationOccurrence, Scalar, Var, Witness};

use super::scratch::{sort_by, Scratch};
use super::{FrontierReservation, PhysicalRow, PullError, PulledRow, QueryStop, WorkBudget};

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
    Coordinates(Scratch<Witness>),
    Binding {
        occurrence: RelationOccurrence,
        fields: Scratch<(Var, Scalar)>,
        _payload: FrontierReservation,
        coordinates: Proof,
    },
    Pair(Proof, Proof),
    Reduction(Scratch<Contribution>),
    Sample {
        first: Proof,
        more: Rc<SampleBuffer>,
        missing_groups: bool,
    },
}

/// Ordered events delimiting each reduction and each of its contributing input rows.
#[derive(Clone, Copy, Debug)]
pub enum RequiredProofEvent<'a> {
    BeginReduction,
    BeginContribution(&'a PhysicalRow),
    Witness(&'a Witness),
    EndContribution,
    EndReduction,
}

pub enum BoundProofEvent<'a> {
    Proof(RequiredProofEvent<'a>),
    BeginOccurrence(RelationOccurrence, &'a [(Var, Scalar)]),
    EndOccurrence,
}

pub struct Contribution {
    binding: PhysicalRow,
    proof: Proof,
    _memory: FrontierReservation,
}

impl Contribution {
    pub fn new(row: PulledRow) -> Self {
        let PulledRow {
            row,
            proof,
            _memory,
            ..
        } = row;
        Self {
            binding: row,
            proof,
            _memory,
        }
    }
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

    pub fn coordinates(&self) -> &[Witness] {
        match self.root.as_deref().map(|node| &node.kind) {
            Some(Kind::Edge(witness)) => std::slice::from_ref(witness),
            Some(Kind::Coordinates(witnesses)) => witnesses,
            Some(Kind::Binding { coordinates, .. }) => coordinates.coordinates(),
            _ => &[],
        }
    }

    /// Canonicalize one occurrence's coordinates before comparing physical projections.
    pub fn normalize(self, budget: &mut WorkBudget) -> Result<Self, PullError> {
        if self.root.is_none() || !self.coordinates().is_empty() {
            return Ok(self);
        }
        let mut coordinates = Scratch::default();
        self.validate_required(budget, |witness, budget| {
            Ok(coordinates.push(witness, budget)?)
        })?;
        sort_by(&mut coordinates, |left, right| {
            budget.charge(1)?;
            Ok::<_, QueryStop>(left.compare_at_pin(*right))
        })?;
        let mut unique = 0;
        for index in 0..coordinates.len() {
            budget.charge(1)?;
            if unique == 0 || coordinates[index] != coordinates[unique - 1] {
                coordinates[unique] = coordinates[index];
                unique += 1;
            }
        }
        coordinates.truncate(unique);
        Ok(Self::node(
            Kind::Coordinates(coordinates),
            self.omitted,
            budget.reserve(Self::node_bytes())?,
            budget,
        )?)
    }

    pub fn bind_occurrence(
        self,
        occurrence: RelationOccurrence,
        row: &PhysicalRow,
        budget: &mut WorkBudget,
    ) -> Result<Self, QueryStop> {
        let mut fields = Scratch::default();
        let mut payload = budget.reserve(0)?;
        fields.ensure(row.values().len(), budget)?;
        for (field, value) in row.shape().fields().iter().zip(row.values()) {
            let bytes = super::runner::payload_bytes(value);
            budget.charge(bytes.saturating_add(1))?;
            payload.grow(bytes)?;
            fields.push((field.var(), value.clone()), budget)?;
        }
        let omitted = self.omitted;
        Self::node(
            Kind::Binding {
                occurrence,
                fields,
                _payload: payload,
                coordinates: self,
            },
            omitted,
            budget.reserve(Self::node_bytes())?,
            budget,
        )
    }

    /// Validate required evidence before an operator can discard or reduce its binding.
    pub fn validate_required(
        &self,
        budget: &mut WorkBudget,
        mut validate: impl FnMut(Witness, &mut WorkBudget) -> Result<(), PullError>,
    ) -> Result<(), PullError> {
        let mut witnesses = RequiredWitnesses::new(self, budget)?;
        while let Some(witness) = witnesses.next(budget)? {
            validate(witness, budget)?;
        }
        Ok(())
    }

    pub fn visit_required_groups(
        &self,
        budget: &mut WorkBudget,
        mut visitor: impl FnMut(RequiredProofEvent<'_>, &mut WorkBudget) -> Result<(), PullError>,
    ) -> Result<(), PullError> {
        let mut traversal = RequiredWitnesses::new(self, budget)?;
        while let Some(event) = traversal.next_event(budget)? {
            if let BoundProofEvent::Proof(event) = event {
                visitor(event, budget)?;
            }
        }
        Ok(())
    }

    pub fn visit_bound_groups(
        &self,
        budget: &mut WorkBudget,
        mut visitor: impl FnMut(BoundProofEvent<'_>, &mut WorkBudget) -> Result<(), PullError>,
    ) -> Result<(), PullError> {
        let mut traversal = RequiredWitnesses::new(self, budget)?;
        while let Some(event) = traversal.next_event(budget)? {
            visitor(event, budget)?;
        }
        Ok(())
    }

    pub fn compare_required(
        &self,
        other: &Self,
        budget: &mut WorkBudget,
    ) -> Result<Ordering, QueryStop> {
        let mut left = RequiredWitnesses::new(self, budget)?;
        let mut right = RequiredWitnesses::new(other, budget)?;
        loop {
            let order = match (left.next(budget)?, right.next(budget)?) {
                (Some(left), Some(right)) => left.compare_at_pin(right),
                (None, None) => return Ok(Ordering::Equal),
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
            };
            if order != Ordering::Equal {
                return Ok(order);
            }
        }
    }

    pub fn ordered_groups(
        mut groups: Scratch<Contribution>,
        budget: &mut WorkBudget,
    ) -> Result<Self, QueryStop> {
        sort_by(&mut groups, |left, right| {
            budget.charge(1)?;
            left.proof.compare_required(&right.proof, budget)
        })?;
        budget.charge(groups.len().saturating_add(1))?;
        let omitted = groups.iter().any(|group| group.proof.omitted);
        Self::node(
            Kind::Reduction(groups),
            omitted,
            budget.reserve(Self::node_bytes())?,
            budget,
        )
    }

    fn first_witness(&self, budget: &mut WorkBudget) -> Option<Witness> {
        let mut proof = self;
        loop {
            if !budget.sample_work(1) {
                return None;
            }
            proof = match &proof.root.as_deref()?.kind {
                Kind::Edge(witness) => return Some(*witness),
                Kind::Coordinates(witnesses) => return witnesses.first().copied(),
                Kind::Binding { coordinates, .. } => coordinates,
                Kind::Pair(first, _) | Kind::Sample { first, .. } => first,
                Kind::Reduction(_) => {
                    let mut first = None;
                    proof.visit_display(None, false, budget, |witness, _| {
                        first = Some(witness);
                        false
                    });
                    return first;
                }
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
        self.visit_display(None, false, budget, |witness, _| {
            visitor(witness);
            true
        });
    }

    pub fn visit(
        &self,
        occurrences: Option<&[RelationOccurrence]>,
        budget: &mut WorkBudget,
        mut visitor: impl FnMut(Witness, &mut WorkBudget),
    ) -> bool {
        self.visit_display(occurrences, true, budget, |witness, budget| {
            visitor(witness, budget);
            true
        })
    }

    fn visit_display(
        &self,
        occurrences: Option<&[RelationOccurrence]>,
        include_samples: bool,
        budget: &mut WorkBudget,
        mut visitor: impl FnMut(Witness, &mut WorkBudget) -> bool,
    ) -> bool {
        if self.root.is_none() {
            return self.omitted;
        }
        let mut omitted = self.omitted;
        let mut pending = Scratch::default();
        if !pending.sample(DisplayFrame::Proof(self.clone()), budget) {
            return true;
        }
        while let Some(frame) = pending.pop() {
            if !budget.sample_work(1) {
                return true;
            }
            let proof = match frame {
                DisplayFrame::Proof(proof) => proof,
                DisplayFrame::Reduction(proof, index) => {
                    if !DisplayFrame::next_group(proof, index, &mut pending, budget) {
                        return true;
                    }
                    continue;
                }
            };
            omitted |= proof.omitted;
            let Some(node) = proof.root.as_deref() else {
                continue;
            };
            match &node.kind {
                Kind::Empty => {}
                Kind::Edge(_) | Kind::Coordinates(_) | Kind::Binding { .. } => {
                    for &edge in proof.coordinates() {
                        let coordinates = usize::from(matches!(node.kind, Kind::Coordinates(_)));
                        if !budget.sample_work(occurrences.map_or(0, <[_]>::len) + coordinates) {
                            return true;
                        }
                        if occurrences.is_none_or(|selected| selected.contains(&edge.occurrence()))
                            && !visitor(edge, budget)
                        {
                            return omitted;
                        }
                    }
                }
                Kind::Pair(first, second) => {
                    if !pending.sample(DisplayFrame::Proof(second.clone()), budget)
                        || !pending.sample(DisplayFrame::Proof(first.clone()), budget)
                    {
                        return true;
                    }
                }
                Kind::Reduction(_) => {
                    if !DisplayFrame::next_group(proof, 0, &mut pending, budget) {
                        return true;
                    }
                }
                Kind::Sample { first, more, .. } => {
                    if include_samples {
                        if let Some(len) = more.len() {
                            if !budget.sample_work(len) {
                                return true;
                            }
                            for index in (0..len).rev() {
                                if let Some(sample) = more.get(index) {
                                    if !pending.sample(DisplayFrame::Proof(sample), budget) {
                                        omitted = true;
                                        break;
                                    }
                                }
                            }
                        } else {
                            omitted = true;
                        }
                    }
                    if !pending.sample(DisplayFrame::Proof(first.clone()), budget) {
                        return true;
                    }
                }
            }
        }
        omitted
    }
}

enum DisplayFrame {
    Proof(Proof),
    Reduction(Proof, usize),
}

impl DisplayFrame {
    fn next_group(
        proof: Proof,
        index: usize,
        pending: &mut Scratch<Self>,
        budget: &WorkBudget,
    ) -> bool {
        let Some(Kind::Reduction(groups)) = proof.root.as_deref().map(|node| &node.kind) else {
            unreachable!("display reduction frame");
        };
        let Some(group) = groups.get(index) else {
            return true;
        };
        let child = group.proof.clone();
        (index + 1 == groups.len() || pending.sample(Self::Reduction(proof, index + 1), budget))
            && pending.sample(Self::Proof(child), budget)
    }
}

enum RequiredFrame<'a> {
    Proof(&'a Proof),
    Contributions(&'a [Contribution]),
    EndContribution,
    EndOccurrence,
}

struct RequiredWitnesses<'a> {
    pending: Scratch<RequiredFrame<'a>>,
    coordinates: &'a [Witness],
}

impl<'a> RequiredWitnesses<'a> {
    fn new(proof: &'a Proof, budget: &WorkBudget) -> Result<Self, QueryStop> {
        let mut traversal = Self {
            pending: Scratch::default(),
            coordinates: &[],
        };
        traversal.push(proof, budget)?;
        Ok(traversal)
    }

    fn push(&mut self, proof: &'a Proof, budget: &WorkBudget) -> Result<(), QueryStop> {
        if proof.root.is_some() {
            self.pending.push(RequiredFrame::Proof(proof), budget)?;
        }
        Ok(())
    }

    fn next(&mut self, budget: &mut WorkBudget) -> Result<Option<Witness>, QueryStop> {
        while let Some(event) = self.next_event(budget)? {
            if let BoundProofEvent::Proof(RequiredProofEvent::Witness(witness)) = event {
                return Ok(Some(*witness));
            }
        }
        Ok(None)
    }

    fn next_event(
        &mut self,
        budget: &mut WorkBudget,
    ) -> Result<Option<BoundProofEvent<'a>>, QueryStop> {
        loop {
            if let Some((witness, rest)) = self.coordinates.split_first() {
                budget.charge(1)?;
                self.coordinates = rest;
                return Ok(Some(BoundProofEvent::Proof(RequiredProofEvent::Witness(
                    witness,
                ))));
            }
            let Some(frame) = self.pending.pop() else {
                return Ok(None);
            };
            budget.charge(1)?;
            let proof = match frame {
                RequiredFrame::Proof(proof) => proof,
                RequiredFrame::Contributions(groups) => {
                    let Some((group, rest)) = groups.split_first() else {
                        return Ok(Some(BoundProofEvent::Proof(
                            RequiredProofEvent::EndReduction,
                        )));
                    };
                    self.pending
                        .push(RequiredFrame::Contributions(rest), budget)?;
                    self.pending.push(RequiredFrame::EndContribution, budget)?;
                    self.push(&group.proof, budget)?;
                    return Ok(Some(BoundProofEvent::Proof(
                        RequiredProofEvent::BeginContribution(&group.binding),
                    )));
                }
                RequiredFrame::EndOccurrence => return Ok(Some(BoundProofEvent::EndOccurrence)),
                RequiredFrame::EndContribution => {
                    return Ok(Some(BoundProofEvent::Proof(
                        RequiredProofEvent::EndContribution,
                    )));
                }
            };
            let node = proof.root.as_deref().expect("required proof node");
            match &node.kind {
                Kind::Empty => {}
                Kind::Edge(_) | Kind::Coordinates(_) => self.coordinates = proof.coordinates(),
                Kind::Binding {
                    occurrence, fields, ..
                } => {
                    self.pending.push(RequiredFrame::EndOccurrence, budget)?;
                    self.coordinates = proof.coordinates();
                    return Ok(Some(BoundProofEvent::BeginOccurrence(*occurrence, fields)));
                }
                Kind::Pair(left, right) => {
                    self.push(right, budget)?;
                    self.push(left, budget)?;
                }
                Kind::Reduction(groups) => {
                    self.pending
                        .push(RequiredFrame::Contributions(groups), budget)?;
                    return Ok(Some(BoundProofEvent::Proof(
                        RequiredProofEvent::BeginReduction,
                    )));
                }
                Kind::Sample { first, .. } => self.push(first, budget)?,
            }
        }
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
