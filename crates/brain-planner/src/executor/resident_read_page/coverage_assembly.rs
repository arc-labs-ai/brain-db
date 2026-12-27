//! Terminal packing for validated required proofs and bounded ranked context.

use std::cmp::Ordering;
use std::hash::Hash;
use std::mem::{size_of, size_of_val};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::executor::QueryDeadline;
use crate::plan::recall::{
    DerivationRequirement, RequiredIntent, SourceRequirement, WitnessMultiplicity,
};
use crate::query::{
    sort_by, BranchId, FrontierReservation, IdentityType, OperatorBudget, PullError, QueryFault,
    QueryStop, ReadDomain, ReadFailure, ReadOutcome, ReadStatus, RelationOccurrence, Scratch,
    Table, VersionedRow, Witness, WorkBudget,
};

use super::{check_access, AccessFailure, PageAccessError, PageBinding, PageIncomplete};

mod retained_order;
use retained_order::RetainedOrder;

/// A typed key in the checked projection's canonical order. Width accounts for retained
/// variable-width data and bounds the work of hashing or comparing that data.
pub trait CoverageOrderKey: Ord {
    fn key_bytes(&self) -> usize;
}

impl CoverageOrderKey for usize {
    fn key_bytes(&self) -> usize {
        size_of::<Self>()
    }
}

impl CoverageOrderKey for () {
    fn key_bytes(&self) -> usize {
        0
    }
}

/// The adapter measures the complete encoded envelope, including incidence references and
/// framing. Source images have their own encoded sizes and are charged once per page.
pub struct Envelope<T> {
    payload: T,
    encoded: usize,
    _memory: FrontierReservation,
}

impl<T> Envelope<T> {
    pub fn new(
        encoded: usize,
        owned_bytes: usize,
        budget: &WorkBudget,
        build: impl FnOnce() -> T,
    ) -> Result<Self, QueryStop> {
        let memory = budget.reserve(owned_bytes)?;
        Ok(Self {
            payload: build(),
            encoded,
            _memory: memory,
        })
    }

    pub fn payload(&self) -> &T {
        &self.payload
    }
}

#[derive(Clone)]
pub struct SourceImage(Rc<EncodedSource>);

struct EncodedSource {
    version: VersionedRow,
    bytes: Box<[u8]>,
    _memory: FrontierReservation,
}

impl SourceImage {
    pub fn encode(
        version: VersionedRow,
        bytes: usize,
        budget: &mut WorkBudget,
        encode: impl FnOnce() -> Box<[u8]>,
    ) -> Result<Self, PullError> {
        budget.charge(units(bytes))?;
        let memory = budget.reserve(sum(rc_bytes::<EncodedSource>(), bytes)?)?;
        let encoded = encode();
        if version.kind != IdentityType::Memory || encoded.len() != bytes {
            return Err(QueryFault::SourceContract.into());
        }
        Ok(Self(Rc::new(EncodedSource {
            version,
            bytes: encoded,
            _memory: memory,
        })))
    }

    pub fn version(&self) -> VersionedRow {
        self.0.version
    }

    pub fn encoded(&self) -> &[u8] {
        &self.0.bytes
    }
}

/// Identifies the obligation independently of the chosen versioned derivation.
#[derive(Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CoverageKey<K> {
    branch: BranchId,
    member: K,
}

impl<K> CoverageKey<K> {
    pub fn new(branch: BranchId, member: K) -> Self {
        Self { branch, member }
    }

    pub fn branch(&self) -> BranchId {
        self.branch
    }

    pub fn member(&self) -> &K {
        &self.member
    }
}

/// The projection supplies witnesses in logical derivation/occurrence order. Each incidence
/// retains its exact witness coordinate, even when several incidences share a source image.
pub struct ProofBundle<K, O, T> {
    coverage: Rc<CoverageKey<K>>,
    order: O,
    incidences: Box<[Witness]>,
    sources: Box<[SourceImage]>,
    envelope: Envelope<T>,
    _memory: FrontierReservation,
    _key_memory: Rc<FrontierReservation>,
}

impl<K: CoverageOrderKey, O: CoverageOrderKey, T> ProofBundle<K, O, T> {
    pub fn checked(
        coverage: CoverageKey<K>,
        order: O,
        incidences: Box<[Witness]>,
        mut sources: Box<[SourceImage]>,
        envelope: Envelope<T>,
        budget: &mut WorkBudget,
    ) -> Result<Self, PullError> {
        let key_memory = budget.reserve(sum(
            sum(
                rc_bytes::<CoverageKey<K>>(),
                rc_bytes::<FrontierReservation>(),
            )?,
            coverage.member.key_bytes(),
        )?)?;
        let memory = budget.reserve(sum(
            sum(rc_bytes::<Self>(), order.key_bytes())?,
            sum(size_of_val(&*incidences), size_of_val(&*sources))?,
        )?)?;
        sort_by(&mut sources, |left, right| {
            budget.charge(1)?;
            Ok::<_, QueryStop>(source_order(left.version(), right.version()))
        })?;
        for pair in sources.windows(2) {
            budget.charge(1)?;
            if pair[0].version() == pair[1].version() {
                return Err(QueryFault::SourceContract.into());
            }
        }
        Ok(Self {
            coverage: Rc::new(coverage),
            order,
            incidences,
            sources,
            envelope,
            _memory: memory,
            _key_memory: Rc::new(key_memory),
        })
    }

    pub fn key(&self) -> &CoverageKey<K> {
        &self.coverage
    }

    pub fn order(&self) -> &O {
        &self.order
    }

    pub fn incidences(&self) -> &[Witness] {
        &self.incidences
    }

    pub fn payload(&self) -> &T {
        self.envelope.payload()
    }

    fn width(&self) -> usize {
        self.coverage
            .member
            .key_bytes()
            .saturating_add(self.order.key_bytes())
            .saturating_add(size_of_val(self.incidences()))
    }

    fn canonical_order(&self, other: &Self) -> Ordering {
        self.order
            .cmp(&other.order)
            .then_with(|| self.coverage.member.cmp(&other.coverage.member))
            .then_with(|| self.coverage.branch.cmp(&other.coverage.branch))
            .then_with(|| {
                self.incidences
                    .iter()
                    .zip(&other.incidences)
                    .map(|(&left, &right)| left.compare_at_pin(right))
                    .find(|&order| order != Ordering::Equal)
                    .unwrap_or_else(|| self.incidences.len().cmp(&other.incidences.len()))
            })
    }

    fn validate(
        &self,
        domain: ReadDomain,
        shape: &mut Shape,
        derivation: &DerivationRequirement,
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        budget.charge(sum(shape.occurrences.len(), self.sources.len())?)?;
        for (_, _, seen) in shape.occurrences.iter_mut() {
            *seen = false;
        }
        let mut used = Scratch::default();
        used.ensure(self.sources.len(), budget)?;
        for image in &self.sources {
            if !in_domain(image.version(), domain) {
                return Err(QueryFault::ScopeMismatch.into());
            }
            used.push(false, budget)?;
        }
        for &witness in &self.incidences {
            budget.charge(search_units(shape.occurrences.len()))?;
            let index = shape
                .occurrences
                .binary_search_by_key(&witness.occurrence(), |&(occurrence, _, _)| occurrence)
                .map_err(|_| QueryFault::BranchContract)?;
            let (_, requirement, seen) = &mut shape.occurrences[index];
            if !in_domain(witness.row(), domain) {
                return Err(QueryFault::ScopeMismatch.into());
            }
            if let Some(source) = witness.source() {
                budget.charge(search_units(self.sources.len()))?;
                let index = self
                    .sources
                    .binary_search_by(|image| source_order(image.version(), source))
                    .map_err(|_| QueryFault::SourceContract)?;
                if self.sources[index].version() != source {
                    return Err(QueryFault::ScopeMismatch.into());
                }
                used[index] = true;
            } else if *requirement != SourceRequirement::Version {
                return Err(QueryFault::SourceContract.into());
            }
            if *requirement == SourceRequirement::CitingExcerpt && witness.span().is_none() {
                return Err(QueryFault::SourceContract.into());
            }
            *seen = true;
        }
        let covered = if self.incidences.is_empty() && shape.empty_reduction {
            true
        } else {
            derivation.satisfied(|id| {
                budget.charge(search_units(shape.occurrences.len()))?;
                Ok::<_, QueryStop>(
                    shape
                        .occurrences
                        .binary_search_by_key(&id, |&(id, _, _)| id)
                        .is_ok_and(|index| shape.occurrences[index].2),
                )
            })?
        };
        if !covered || used.contains(&false) {
            return Err(QueryFault::SourceContract.into());
        }
        Ok(())
    }
}

fn in_domain(row: VersionedRow, domain: ReadDomain) -> bool {
    row.scope == domain.scope()
        && domain
            .record()
            .is_some_and(|record| row.recorded_from <= record)
}

fn source_order(left: VersionedRow, right: VersionedRow) -> Ordering {
    (left.id, left.recorded_from).cmp(&(right.id, right.recorded_from))
}

fn sum(left: usize, right: usize) -> Result<usize, QueryStop> {
    left.checked_add(right).ok_or(QueryStop::Frontier)
}

fn rc_bytes<T>() -> usize {
    size_of::<T>() + 2 * size_of::<usize>()
}

fn units(bytes: usize) -> usize {
    1 + bytes.div_ceil(size_of::<usize>())
}

fn search_units(entries: usize) -> usize {
    (usize::BITS - entries.leading_zeros()) as usize + 1
}

struct Shape {
    empty_reduction: bool,
    occurrences: Scratch<(RelationOccurrence, SourceRequirement, bool)>,
    quota: Option<usize>,
    _descriptor: FrontierReservation,
}

struct Choice<K, O, T> {
    key: Rc<CoverageKey<K>>,
    _key_memory: Rc<FrontierReservation>,
    selected: RetainedOrder<Rc<ProofBundle<K, O, T>>>,
    quota: Option<usize>,
}

impl<K: CoverageOrderKey, O: CoverageOrderKey, T> Choice<K, O, T> {
    fn include(
        &mut self,
        proof: ProofBundle<K, O, T>,
        budget: &mut WorkBudget,
    ) -> Result<(), QueryStop> {
        self.selected
            .include(Rc::new(proof), self.quota, budget, |left, right, budget| {
                budget.charge(units(left.width().min(right.width())))?;
                Ok(left.canonical_order(right))
            })
    }
}

/// Collects projected rows directly from the required read sink under its shared grant.
pub struct AssembleCoverage<'a, K, O, T> {
    intent: &'a RequiredIntent,
    domain: ReadDomain,
    shapes: Scratch<Shape>,
    lookup: Table<usize>,
    choices: Scratch<Choice<K, O, T>>,
}

impl<'a, K: CoverageOrderKey + Hash, O: CoverageOrderKey, T> AssembleCoverage<'a, K, O, T> {
    fn new(
        intent: &'a RequiredIntent,
        domain: ReadDomain,
        budget: &mut WorkBudget,
    ) -> Result<Self, PullError> {
        let mut shapes = Scratch::default();
        let branches = intent.answer_requirements().branches();
        shapes.ensure(branches.len(), budget)?;
        for branch in branches {
            let mut occurrences = Scratch::default();
            occurrences.ensure(branch.occurrences().len(), budget)?;
            let mut descriptor_bytes = size_of_val(branch.values());
            for occurrence in branch.occurrences() {
                budget.charge(sum(occurrence.roles().len(), occurrence.time().len())?)?;
                descriptor_bytes = sum(descriptor_bytes, size_of_val(occurrence.roles()))?;
                descriptor_bytes = sum(descriptor_bytes, size_of_val(occurrence.time()))?;
                occurrences.push(
                    (occurrence.occurrence(), occurrence.source(), false),
                    budget,
                )?;
            }
            sort_by(&mut occurrences, |left, right| {
                budget.charge(1)?;
                Ok::<_, QueryStop>(left.0.cmp(&right.0))
            })?;
            let quota = match branch.witnesses() {
                WitnessMultiplicity::Canonical => Some(1),
                WitnessMultiplicity::Corroborating(count) => Some(count.get()),
                WitnessMultiplicity::All => None,
            };
            shapes.push(
                Shape {
                    empty_reduction: !branch.reduction().aggregates().is_empty()
                        && branch.reduction().group().is_empty(),
                    occurrences,
                    quota,
                    _descriptor: budget.reserve(descriptor_bytes)?,
                },
                budget,
            )?;
        }
        Ok(Self {
            intent,
            domain,
            shapes,
            lookup: Table::default(),
            choices: Scratch::default(),
        })
    }

    pub fn observe(
        &mut self,
        proof: ProofBundle<K, O, T>,
        budget: &mut WorkBudget,
    ) -> Result<(), ReadFailure> {
        let shape = self
            .shapes
            .get_mut(proof.key().branch.0 as usize)
            .ok_or(QueryFault::BranchContract)?;
        let derivation = self
            .intent
            .answer_requirements()
            .branch(proof.key().branch)
            .ok_or(QueryFault::BranchContract)?
            .derivation();
        proof.validate(self.domain, shape, derivation, budget)?;
        let key_work = units(proof.key().member.key_bytes());
        budget.charge(key_work)?;
        let hash = self.lookup.hash([proof.key()]);
        let mut slot = self.lookup.head(hash);
        while let Some(entry) = self.lookup.next(&mut slot, hash, budget)? {
            budget.charge(key_work)?;
            let choice = &mut self.choices[*self.lookup.get(entry)];
            if *choice.key == *proof.coverage {
                return Ok(choice.include(proof, budget)?);
            }
        }
        let mut choice = Choice {
            key: Rc::clone(&proof.coverage),
            _key_memory: Rc::clone(&proof._key_memory),
            selected: RetainedOrder::new(shape.quota, budget)?,
            quota: shape.quota,
        };
        choice.include(proof, budget)?;
        let index = self.choices.len();
        self.choices.ensure(index + 1, budget)?;
        self.lookup.insert(hash, index, budget)?;
        self.choices.push(choice, budget)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CoverageCounts {
    bundles: usize,
    incidences: usize,
}

impl CoverageCounts {
    pub fn bundles(self) -> usize {
        self.bundles
    }

    pub fn incidences(self) -> usize {
        self.incidences
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OmissionCount {
    Exact(usize),
    AtLeast(usize),
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObligationState {
    ExhaustedEmpty,
    Witnessed {
        emitted: usize,
        pending: usize,
        unmet: usize,
    },
}

#[derive(Default)]
struct Obligation {
    positions: Scratch<usize>,
    unmet: usize,
}

impl Obligation {
    fn state(&self, delivered: usize) -> ObligationState {
        if self.positions.is_empty() {
            return ObligationState::ExhaustedEmpty;
        }
        let emitted = self
            .positions
            .partition_point(|position| *position < delivered);
        ObligationState::Witnessed {
            emitted,
            pending: self.positions.len() - emitted,
            unmet: self.unmet,
        }
    }
}

struct MemberObligation<K> {
    key: Rc<CoverageKey<K>>,
    _key_memory: Rc<FrontierReservation>,
    obligation: Obligation,
}

struct CoverageLedger<K> {
    execution: Rc<ReadOutcome>,
    branch: Scratch<Obligation>,
    members: Scratch<MemberObligation<K>>,
    total: CoverageCounts,
    unmet: usize,
    _memory: FrontierReservation,
}

struct Selected<K, O, T> {
    bundle: Rc<ProofBundle<K, O, T>>,
    member: usize,
}

struct Retained<K, O, T> {
    ordered: Scratch<Selected<K, O, T>>,
    ledger: Rc<CoverageLedger<K>>,
}

impl<'a, K: CoverageOrderKey + Hash, O: CoverageOrderKey, T> AssembleCoverage<'a, K, O, T> {
    fn finish(
        self,
        execution: Rc<ReadOutcome>,
        budget: &mut WorkBudget,
    ) -> Result<Retained<K, O, T>, CoverageError> {
        if execution.domain() != self.domain {
            return Err(CoverageError::Fault(Rc::new(QueryFault::ScopeMismatch)));
        }
        let ReadStatus::ExhaustedExact(certificate) = execution.status() else {
            if matches!(execution.status(), ReadStatus::Cancelled) {
                return Err(CoverageError::Cancelled);
            }
            return Err(CoverageError::RequiredRead {
                outcome: execution,
                omitted: OmissionCount::Unknown,
            });
        };
        if certificate.covered_branches().len() != self.shapes.len() {
            return Err(CoverageError::Fault(Rc::new(QueryFault::BranchContract)));
        }
        let mut branches = Scratch::default();
        for (index, (branch, shape)) in certificate
            .covered_branches()
            .iter()
            .zip(self.shapes.iter())
            .enumerate()
        {
            budget.charge(sum(1, shape.occurrences.len())?)?;
            if branch.id().0 as usize != index
                || !branch.occurrences().iter().copied().eq(shape
                    .occurrences
                    .iter()
                    .map(|&(occurrence, _, _)| occurrence))
            {
                return Err(CoverageError::Fault(Rc::new(QueryFault::BranchContract)));
            }
            branches.push(Obligation::default(), budget)?;
        }
        let memory = budget.reserve(rc_bytes::<CoverageLedger<K>>())?;
        let mut ordered = Scratch::default();
        let mut members = Scratch::default();
        let mut total = CoverageCounts::default();
        let mut unmet_total = 0;
        for choice in self.choices {
            budget.charge(1)?;
            let unmet = choice
                .quota
                .map_or(0, |quota| quota - choice.selected.len());
            unmet_total = sum(unmet_total, unmet)?;
            let obligation = Obligation {
                positions: Scratch::default(),
                unmet,
            };
            let member = members.len();
            branches[choice.key.branch.0 as usize].unmet =
                sum(branches[choice.key.branch.0 as usize].unmet, unmet)?;
            members.push(
                MemberObligation {
                    key: choice.key,
                    _key_memory: choice._key_memory,
                    obligation,
                },
                budget,
            )?;
            for bundle in choice.selected.into_values() {
                budget.charge(1)?;
                total.incidences = sum(total.incidences, bundle.incidences.len())?;
                ordered.push(Selected { bundle, member }, budget)?;
            }
        }
        sort_by(&mut ordered, |left, right| {
            budget.charge(units(left.bundle.width().min(right.bundle.width())))?;
            Ok::<_, QueryStop>(left.bundle.canonical_order(&right.bundle))
        })?;
        for (position, item) in ordered.iter().enumerate() {
            budget.charge(1)?;
            let branch = item.bundle.coverage.branch.0 as usize;
            branches[branch].positions.push(position, budget)?;
            members[item.member]
                .obligation
                .positions
                .push(position, budget)?;
        }
        total.bundles = ordered.len();
        Ok(Retained {
            ordered,
            ledger: Rc::new(CoverageLedger {
                execution,
                branch: branches,
                members,
                total,
                unmet: unmet_total,
                _memory: memory,
            }),
        })
    }
}

/// All three caps apply independently and include framing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PageCost {
    slots: usize,
    sources: usize,
    bytes: usize,
}

impl PageCost {
    pub const fn new(slots: usize, sources: usize, bytes: usize) -> Self {
        Self {
            slots,
            sources,
            bytes,
        }
    }

    pub const fn slots(self) -> usize {
        self.slots
    }

    pub const fn sources(self) -> usize {
        self.sources
    }

    pub const fn bytes(self) -> usize {
        self.bytes
    }

    fn add(self, other: Self) -> Result<Self, QueryStop> {
        Ok(Self::new(
            sum(self.slots, other.slots)?,
            sum(self.sources, other.sources)?,
            sum(self.bytes, other.bytes)?,
        ))
    }

    fn intersect(self, other: Self) -> Self {
        Self::new(
            self.slots.min(other.slots),
            self.sources.min(other.sources),
            self.bytes.min(other.bytes),
        )
    }

    fn remaining(self, used: Self) -> Option<Self> {
        Some(Self::new(
            self.slots.checked_sub(used.slots)?,
            self.sources.checked_sub(used.sources)?,
            self.bytes.checked_sub(used.bytes)?,
        ))
    }
}

pub struct CoverageRequest<'a> {
    intent: &'a Arc<RequiredIntent>,
    binding: PageBinding,
    cap: PageCost,
    deadline: &'a QueryDeadline,
}

impl<'a> CoverageRequest<'a> {
    pub fn new(
        intent: &'a Arc<RequiredIntent>,
        binding: PageBinding,
        cap: PageCost,
        deadline: &'a QueryDeadline,
    ) -> Self {
        Self {
            intent,
            binding,
            cap,
            deadline,
        }
    }
}

/// The owner supplies current scope/transaction and reopens exact retained versions on the pin.
pub trait CoverageAccess<P> {
    fn binding(&mut self, pin: &P) -> Result<PageBinding, PageAccessError>;

    fn witness(
        &mut self,
        pin: &P,
        witness: Witness,
        budget: &mut WorkBudget,
    ) -> Result<(), CoverageError>;

    fn optional_source(
        &mut self,
        pin: &P,
        source: VersionedRow,
        budget: &mut WorkBudget,
    ) -> Result<(), CoverageError>;
}

#[derive(Debug)]
pub enum CoverageError {
    Access(PageIncomplete),
    Cancelled,
    Fault(Rc<QueryFault>),
    Stopped(QueryStop),
    RequiredRead {
        outcome: Rc<ReadOutcome>,
        omitted: OmissionCount,
    },
}

impl From<AccessFailure> for CoverageError {
    fn from(failure: AccessFailure) -> Self {
        match failure {
            AccessFailure::Incomplete(reason) => Self::Access(reason),
            AccessFailure::Cancelled => Self::Cancelled,
            AccessFailure::Fault(fault) => Self::Fault(fault),
        }
    }
}

impl From<QueryStop> for CoverageError {
    fn from(stop: QueryStop) -> Self {
        match stop {
            QueryStop::Cancelled => Self::Cancelled,
            _ => Self::Stopped(stop),
        }
    }
}

impl From<QueryFault> for CoverageError {
    fn from(error: QueryFault) -> Self {
        Self::Fault(Rc::new(error))
    }
}

impl From<PullError> for CoverageError {
    fn from(error: PullError) -> Self {
        match error {
            PullError::Stopped(stop) => stop.into(),
            PullError::Fault(fault) => Self::Fault(Rc::new(fault)),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankedPopulation {
    Exhaustive,
    Windowed,
    Stopped(QueryStop),
}

/// Context arrives in the ranker's total order with its stable identity tie-break.
pub struct RankedPool<R> {
    candidates: Scratch<RankedCandidate<R>>,
    population: RankedPopulation,
    capacity: usize,
}

struct RankedCandidate<R> {
    envelope: Envelope<R>,
    source: Option<SourceImage>,
}

impl<R> RankedPool<R> {
    pub fn new(population: RankedPopulation, capacity: usize) -> Self {
        Self {
            candidates: Scratch::default(),
            population,
            capacity,
        }
    }

    /// Returns false when the declared input window is full.
    pub fn push(
        &mut self,
        candidate: Envelope<R>,
        source: Option<SourceImage>,
        budget: &mut WorkBudget,
    ) -> Result<bool, QueryStop> {
        budget.charge(1)?;
        if self.candidates.len() == self.capacity {
            if self.population == RankedPopulation::Exhaustive {
                self.population = RankedPopulation::Windowed;
            }
            return Ok(false);
        }
        self.candidates.push(
            RankedCandidate {
                envelope: candidate,
                source,
            },
            budget,
        )?;
        Ok(true)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankedDelivery {
    Deferred,
    Delivered {
        population: RankedPopulation,
        omitted: OmissionCount,
    },
    Unavailable(OmissionCount),
}

#[derive(Default)]
struct Images {
    lookup: Table<VersionedRow>,
    sources: Scratch<SourceImage>,
}

impl Images {
    fn contains(&self, version: VersionedRow, budget: &mut WorkBudget) -> Result<bool, QueryStop> {
        budget.charge(1)?;
        let hash = self.lookup.hash([version]);
        let mut slot = self.lookup.head(hash);
        while let Some(entry) = self.lookup.next(&mut slot, hash, budget)? {
            if *self.lookup.get(entry) == version {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn cost(
        &self,
        encoded: usize,
        sources: &[SourceImage],
        other: &Self,
        budget: &mut WorkBudget,
    ) -> Result<(PageCost, PageCost), QueryStop> {
        let mut fresh = PageCost::new(1, 0, encoded);
        let mut incremental = fresh;
        for image in sources {
            let cost = PageCost::new(0, 1, image.encoded().len());
            fresh = fresh.add(cost)?;
            if !self.contains(image.version(), budget)?
                && !other.contains(image.version(), budget)?
            {
                incremental = incremental.add(cost)?;
            }
        }
        Ok((fresh, incremental))
    }

    fn insert(
        &mut self,
        sources: &[SourceImage],
        other: &Self,
        budget: &mut WorkBudget,
    ) -> Result<(), QueryStop> {
        for source in sources {
            if !other.contains(source.version(), budget)?
                && !self.contains(source.version(), budget)?
            {
                let hash = self.lookup.hash([source.version()]);
                self.lookup.insert(hash, source.version(), budget)?;
                self.sources.push(source.clone(), budget)?;
            }
        }
        Ok(())
    }
}

struct Context<R> {
    ranked: Scratch<RankedCandidate<R>>,
    images: Images,
    delivery: RankedDelivery,
    _memory: Option<FrontierReservation>,
}

impl<R> Context<R> {
    fn empty(delivery: RankedDelivery) -> Self {
        Self {
            ranked: Scratch::default(),
            images: Images::default(),
            delivery,
            _memory: None,
        }
    }
}

pub struct CoveragePage<K, O, T, R> {
    required: Scratch<Rc<ProofBundle<K, O, T>>>,
    images: Images,
    ranked: Context<R>,
    ledger: Rc<CoverageLedger<K>>,
    used: PageCost,
    delivered: CoverageCounts,
}

impl<K, O, T, R> CoveragePage<K, O, T, R> {
    pub fn required(&self) -> impl ExactSizeIterator<Item = &ProofBundle<K, O, T>> {
        self.required.iter().map(Rc::as_ref)
    }

    pub fn sources(&self) -> impl Iterator<Item = &SourceImage> {
        self.images
            .sources
            .iter()
            .chain(self.ranked.images.sources.iter())
    }

    pub fn ranked(&self) -> impl ExactSizeIterator<Item = &R> {
        self.ranked
            .ranked
            .iter()
            .map(|candidate| candidate.envelope.payload())
    }

    pub fn ranked_delivery(&self) -> RankedDelivery {
        self.ranked.delivery
    }

    pub fn used(&self) -> PageCost {
        self.used
    }

    pub fn total(&self) -> CoverageCounts {
        self.ledger.total
    }

    pub fn pending(&self) -> CoverageCounts {
        CoverageCounts {
            bundles: self.ledger.total.bundles - self.delivered.bundles,
            incidences: self.ledger.total.incidences - self.delivered.incidences,
        }
    }

    pub fn execution(&self) -> &ReadOutcome {
        &self.ledger.execution
    }

    pub fn branch(&self, id: BranchId) -> Option<ObligationState> {
        self.ledger
            .branch
            .get(id.0 as usize)
            .map(|branch| branch.state(self.delivered.bundles))
    }

    pub fn members(&self) -> impl Iterator<Item = (&CoverageKey<K>, ObligationState)> {
        self.ledger.members.iter().map(|member| {
            (
                member.key.as_ref(),
                member.obligation.state(self.delivered.bundles),
            )
        })
    }

    pub fn unmet(&self) -> usize {
        self.ledger.unmet
    }
}

pub enum CoverageOutcome<P, K, O, T, R, D> {
    Final(CoveragePage<K, O, T, R>),
    Pending {
        page: CoveragePage<K, O, T, R>,
        next: Box<CoverageContinuation<P, K, O, T, R, D>>,
    },
    Insufficient {
        page: CoveragePage<K, O, T, R>,
        reason: CoverageInsufficiency,
    },
    Incomplete(CoverageError),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoverageInsufficiency {
    ProofTooWide { needed: PageCost },
    UnmetWitnessRequirement,
}

/// One owned position in a retained canonical stream. The registry drops the owner at
/// expiry or revocation, releasing the pin and the admission seat together.
pub struct CoverageContinuation<P, K, O, T, R, D> {
    pin: P,
    intent: Arc<RequiredIntent>,
    binding: PageBinding,
    expires_at: Instant,
    cap: PageCost,
    framing_bytes: usize,
    retained: Retained<K, O, T>,
    delivered: CoverageCounts,
    budget: WorkBudget,
    ranked: Option<D>,
    _ranked: std::marker::PhantomData<fn() -> R>,
    _memory: FrontierReservation,
}

type CoverageResult<P, K, O, T, R, D> = Result<CoverageOutcome<P, K, O, T, R, D>, CoverageError>;

/// Execute the exact root once on the admission held by the pin. The sink receives
/// validated bundles, and optional context receives only the final page's residual grant.
pub fn execute_coverage<P, K, O, T, R, D>(
    pin: P,
    lease: CoverageLease,
    request: CoverageRequest<'_>,
    access: impl CoverageAccess<P>,
    execute: impl FnOnce(
        &P,
        &RequiredIntent,
        &mut AssembleCoverage<K, O, T>,
        &mut WorkBudget,
    ) -> ReadOutcome,
    ranked: Option<D>,
) -> CoverageOutcome<P, K, O, T, R, D>
where
    K: CoverageOrderKey + Hash,
    O: CoverageOrderKey,
    D: FnOnce(&P, PageCost, &mut WorkBudget) -> Result<RankedPool<R>, QueryStop>,
{
    execute_resolved_coverage(
        pin,
        lease,
        request,
        access,
        |pin, intent, collector, budget| Ok(Rc::new(execute(pin, intent, collector, budget))),
        ranked,
    )
}

pub fn execute_resolved_coverage<P, K, O, T, R, D>(
    pin: P,
    lease: CoverageLease,
    request: CoverageRequest<'_>,
    mut access: impl CoverageAccess<P>,
    execute: impl FnOnce(
        &P,
        &RequiredIntent,
        &mut AssembleCoverage<K, O, T>,
        &mut WorkBudget,
    ) -> Result<Rc<ReadOutcome>, CoverageError>,
    ranked: Option<D>,
) -> CoverageOutcome<P, K, O, T, R, D>
where
    K: CoverageOrderKey + Hash,
    O: CoverageOrderKey,
    D: FnOnce(&P, PageCost, &mut WorkBudget) -> Result<RankedPool<R>, QueryStop>,
{
    let run = || -> CoverageResult<P, K, O, T, R, D> {
        let expires_at = request.binding.cutoff(lease.expires_at);
        check_access(request.binding, request.deadline, expires_at, || {
            access.binding(&pin)
        })?;
        let domain = request.binding.domain();
        if request.intent.alternatives()[0].contract().scope() != domain.scope() {
            return Err(CoverageError::Fault(Rc::new(QueryFault::ScopeMismatch)));
        }
        let mut budget = WorkBudget::new(
            lease.grant.rows() as usize,
            lease.grant.candidates() as usize,
            lease.grant.bytes() as usize,
            request.deadline.with_cutoff(expires_at),
        )?;
        let memory = budget.reserve(size_of::<CoverageContinuation<P, K, O, T, R, D>>())?;
        let mut collector = AssembleCoverage::new(request.intent, domain, &mut budget)?;
        let execution = execute(&pin, request.intent, &mut collector, &mut budget)?;
        let retained = collector.finish(execution, &mut budget)?;
        CoverageContinuation {
            pin,
            intent: Arc::clone(request.intent),
            binding: request.binding,
            expires_at,
            cap: request.cap,
            framing_bytes: lease.framing_bytes,
            retained,
            delivered: CoverageCounts::default(),
            budget,
            ranked,
            _ranked: std::marker::PhantomData,
            _memory: memory,
        }
        .publish(&request, &mut access)
    };
    run().unwrap_or_else(CoverageOutcome::Incomplete)
}

pub struct CoverageLease {
    expires_at: Instant,
    grant: OperatorBudget,
    framing_bytes: usize,
}

impl CoverageLease {
    pub fn new(expires_at: Instant, grant: OperatorBudget, framing_bytes: usize) -> Self {
        Self {
            expires_at,
            grant,
            framing_bytes,
        }
    }
}

impl<P, K, O, T, R, D> CoverageContinuation<P, K, O, T, R, D>
where
    K: CoverageOrderKey,
    O: CoverageOrderKey,
    D: FnOnce(&P, PageCost, &mut WorkBudget) -> Result<RankedPool<R>, QueryStop>,
{
    pub fn position(&self) -> &ProofBundle<K, O, T> {
        &self.retained.ordered[self.delivered.bundles - 1].bundle
    }

    pub fn resume(
        mut self: Box<Self>,
        request: CoverageRequest<'_>,
        mut access: impl CoverageAccess<P>,
    ) -> CoverageOutcome<P, K, O, T, R, D> {
        let run = || -> CoverageResult<P, K, O, T, R, D> {
            check_access(request.binding, request.deadline, self.expires_at, || {
                access.binding(&self.pin)
            })?;
            if self.binding != request.binding || self.intent.as_ref() != request.intent.as_ref() {
                return Err(CoverageError::Access(PageIncomplete::BindingChanged));
            }
            self.budget
                .resume_deadline(request.deadline.with_cutoff(self.expires_at));
            self.recheck(0..self.retained.ordered.len(), &mut access)?;
            (*self).publish(&request, &mut access)
        };
        run().unwrap_or_else(CoverageOutcome::Incomplete)
    }

    fn recheck(
        &mut self,
        range: std::ops::Range<usize>,
        access: &mut impl CoverageAccess<P>,
    ) -> Result<(), CoverageError> {
        for item in &self.retained.ordered[range] {
            self.budget.charge(1)?;
            for &witness in item.bundle.incidences() {
                self.budget.charge(1)?;
                access.witness(&self.pin, witness, &mut self.budget)?;
            }
        }
        Ok(())
    }

    fn publish(
        mut self,
        request: &CoverageRequest<'_>,
        access: &mut impl CoverageAccess<P>,
    ) -> CoverageResult<P, K, O, T, R, D> {
        let cap = self.cap.intersect(request.cap);
        let framing = PageCost::new(0, 0, self.framing_bytes);
        let mut used = if cap.remaining(framing).is_some() {
            framing
        } else {
            PageCost::default()
        };
        let mut required = Scratch::default();
        let mut images = Images::default();
        let empty = Images::default();
        let start = self.delivered.bundles;
        let mut too_wide = cap.remaining(framing).is_none().then_some(framing);
        for item in &self.retained.ordered[start..] {
            if too_wide.is_some() {
                break;
            }
            self.budget.charge(1)?;
            let bundle = &item.bundle;
            let (fresh, incremental) = images.cost(
                bundle.envelope.encoded,
                &bundle.sources,
                &empty,
                &mut self.budget,
            )?;
            let next = used.add(incremental)?;
            if cap.remaining(next).is_none() {
                let needed = framing.add(fresh)?;
                if cap.remaining(needed).is_none() {
                    too_wide = Some(needed);
                }
                break;
            }
            self.budget.charge(units(incremental.bytes))?;
            images.insert(&bundle.sources, &empty, &mut self.budget)?;
            required.push(Rc::clone(bundle), &self.budget)?;
            self.delivered.bundles += 1;
            self.delivered.incidences += bundle.incidences.len();
            used = next;
        }

        let end = self.delivered.bundles;
        let all = self.retained.ordered.len();
        let complete = end == all && too_wide.is_none() && self.retained.ledger.unmet == 0;
        let mut context = Context::empty(RankedDelivery::Deferred);
        // Publication accounts for pending versions as well as the bundles it emits.
        self.recheck(0..all, access)?;
        check_access(self.binding, request.deadline, self.expires_at, || {
            access.binding(&self.pin)
        })?;
        if complete {
            let residual = cap.remaining(used).expect("committed page fits its cap");
            let discovers = self.ranked.is_some();
            let (ranked, ranked_cost) = self.fill_context(residual, &images, request, access);
            context = ranked;
            if discovers {
                match self.recheck(0..all, access) {
                    Err(CoverageError::Stopped(QueryStop::Frontier))
                        if context._memory.is_some() =>
                    {
                        context =
                            Context::empty(RankedDelivery::Unavailable(OmissionCount::Unknown));
                        self.recheck(0..all, access)?;
                    }
                    result => {
                        result?;
                        used = used.add(ranked_cost)?;
                    }
                }
            }
            check_access(self.binding, request.deadline, self.expires_at, || {
                access.binding(&self.pin)
            })?;
        }
        let page = CoveragePage {
            required,
            images,
            ranked: context,
            ledger: Rc::clone(&self.retained.ledger),
            delivered: self.delivered,
            used,
        };
        if let Some(needed) = too_wide {
            return Ok(CoverageOutcome::Insufficient {
                page,
                reason: CoverageInsufficiency::ProofTooWide { needed },
            });
        }
        if end == all {
            return Ok(if complete {
                CoverageOutcome::Final(page)
            } else {
                CoverageOutcome::Insufficient {
                    page,
                    reason: CoverageInsufficiency::UnmetWitnessRequirement,
                }
            });
        }
        debug_assert!(end > start);
        Ok(CoverageOutcome::Pending {
            page,
            next: Box::new(self),
        })
    }

    fn fill_context(
        &mut self,
        residual: PageCost,
        required: &Images,
        request: &CoverageRequest<'_>,
        access: &mut impl CoverageAccess<P>,
    ) -> (Context<R>, PageCost) {
        let Some(discover) = self.ranked.take() else {
            return (
                Context::empty(RankedDelivery::Unavailable(OmissionCount::Unknown)),
                PageCost::default(),
            );
        };
        let run = || -> Result<(Context<R>, PageCost), CoverageError> {
            let available = self.budget.remaining_frontier();
            let memory = self
                .budget
                .try_reserve(available)
                .ok_or(QueryStop::Frontier)?;
            let mut optional = WorkBudget::new(
                self.budget.remaining_rows(),
                self.budget.remaining_work(),
                available,
                request.deadline.with_cutoff(self.expires_at),
            )?;
            let pool = discover(&self.pin, residual, &mut optional)?;
            let mut context = Context::empty(RankedDelivery::Deferred);
            let total = pool.candidates.len();
            let mut used = PageCost::default();
            for candidate in pool.candidates {
                optional.candidate()?;
                let sources = candidate.source.as_slice();
                let (_, cost) = context.images.cost(
                    candidate.envelope.encoded,
                    sources,
                    required,
                    &mut optional,
                )?;
                let next = used.add(cost)?;
                if residual.remaining(next).is_none() {
                    break;
                }
                for source in sources {
                    if !in_domain(source.version(), self.binding.domain()) {
                        return Err(CoverageError::Fault(Rc::new(QueryFault::ScopeMismatch)));
                    }
                    access.optional_source(&self.pin, source.version(), &mut optional)?;
                }
                optional.charge(units(cost.bytes))?;
                context.images.insert(sources, required, &mut optional)?;
                context.ranked.push(candidate, &optional)?;
                used = next;
            }
            context.delivery = RankedDelivery::Delivered {
                population: pool.population,
                omitted: OmissionCount::Exact(total - context.ranked.len()),
            };
            let retained = available - optional.remaining_frontier();
            drop(memory);
            context._memory = Some(self.budget.reserve(retained)?);
            Ok((context, used))
        };
        run().unwrap_or_else(|_| {
            (
                Context::empty(RankedDelivery::Unavailable(OmissionCount::Unknown)),
                PageCost::default(),
            )
        })
    }
}
