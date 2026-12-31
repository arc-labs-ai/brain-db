use std::mem::size_of;

use brain_core::nodes::assertion_derivation::AssertionId;
use brain_core::nodes::relation::ValidityInterval;
use brain_core::nodes::{Assertion, Citation, CitedValue, PredicateResolution, Role};
use brain_core::time::Span;
use brain_core::{ClaimModality, EntityId, MemoryId, PredicateId, StatementObject, StatementValue};
use brain_metadata::attribution::SubjectBasis;
use brain_metadata::query_access::{ReadBudget, ScopedRead, ScopedReadError};
use brain_metadata::{declared_vocabulary, DeclScope, SpaceAssertionTable};

use crate::executor::{
    RequiredCoverage, RequiredResidentReadError, ResidentReadFamily, ResidentRecallRead,
};
use crate::plan::recall::{
    AnswerBranch, AnswerRole, OccurrenceRequirement, PremiseModality, PremiseRequirement,
    RequiredIntent, SourceRequirement,
};
use crate::query::{
    claim_at_version, read_error, BranchId, Expr, FrontierReservation, IdentityType,
    IncompleteCause, PhysicalRow, PullError, PulledRow, QueryFault, QueryStop, ReadDomain,
    ReadFailure, ReadGrant, ReadOutcome, ReadStatus, RequiredProofEvent, RowConsumption, Scalar,
    TimeAxis, Truth, Var, Witness, WorkBudget,
};

/// A source assertion attesting the oriented premise tuple at the read pin.
#[derive(Clone, Copy, Debug)]
pub struct PremiseWitness {
    coordinate: Witness,
    assertion: AssertionId,
    citation: Span,
    subject: EntityId,
    basis: SubjectBasis,
    predicate: PredicateId,
    role: AnswerRole,
    object: Option<EntityId>,
    modality: ClaimModality,
    denied: bool,
    validity: ValidityInterval,
    event_at: Option<u64>,
    said_at: Option<i64>,
    asserted_at: u64,
}

impl PremiseWitness {
    pub fn coordinate(&self) -> Witness {
        self.coordinate
    }

    pub fn assertion(&self) -> AssertionId {
        self.assertion
    }

    pub fn citation(&self) -> Span {
        self.citation
    }

    pub fn subject(&self) -> EntityId {
        self.subject
    }

    pub fn basis(&self) -> SubjectBasis {
        self.basis
    }

    pub fn predicate(&self) -> PredicateId {
        self.predicate
    }

    pub fn role(&self) -> AnswerRole {
        self.role
    }

    pub fn object_entity(&self) -> Option<EntityId> {
        self.object
    }

    pub fn modality(&self) -> ClaimModality {
        self.modality
    }

    pub fn denied(&self) -> bool {
        self.denied
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PremiseUncertainty {
    Subject,
    Predicate,
    Role,
    Modality,
    Time,
    Attribution,
    Source,
    HistoricalAttribution,
    RivalCoverage,
    NoWitness,
    Incomplete(IncompleteCause),
    Stopped(QueryStop),
    Fault,
}

#[derive(Debug)]
pub enum RequiredPremiseVerdict<'a> {
    Supported(&'a PremiseWitness),
    Contradicted(&'a PremiseWitness),
    Contested {
        affirmation: &'a PremiseWitness,
        opposition: &'a PremiseWitness,
    },
    Uncertain(PremiseUncertainty),
}

#[derive(Default)]
struct BranchPremises {
    witnesses: Vec<PremiseWitness>,
    unresolved: Option<PremiseUncertainty>,
}

impl BranchPremises {
    fn retain(
        &mut self,
        witness: PremiseWitness,
        memory: &mut FrontierReservation,
    ) -> Result<(), QueryStop> {
        if self.witnesses.len() == self.witnesses.capacity() {
            let additional = self.witnesses.capacity().max(1);
            memory.grow(additional.saturating_mul(size_of::<PremiseWitness>()))?;
            self.witnesses
                .try_reserve_exact(additional)
                .map_err(|_| QueryStop::Frontier)?;
        }
        self.witnesses.push(witness);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct RequiredTuple<'a> {
    premise: &'a PremiseRequirement,
    occurrence: &'a OccurrenceRequirement,
    anchor: Var,
    object: Option<Var>,
}

impl<'a> RequiredTuple<'a> {
    fn of(branch: &'a AnswerBranch) -> Option<Self> {
        let premise = branch.premise()?;
        let occurrence = branch
            .occurrences()
            .iter()
            .find(|item| item.occurrence() == premise.occurrence())?;
        let role = |name| {
            occurrence
                .roles()
                .iter()
                .find(|item| item.role() == name)
                .map(|item| item.field().var())
        };
        Some(Self {
            premise,
            occurrence,
            anchor: role(premise.anchor())?,
            object: role(AnswerRole::Object),
        })
    }

    fn operand(self, field: Var) -> Option<&'a Scalar> {
        self.premise
            .operands()
            .iter()
            .find(|operand| operand.field() == field)
            .map(|operand| operand.value())
    }

    fn object_operand(self) -> Option<&'a Scalar> {
        self.object.and_then(|field| self.operand(field))
    }

    fn compatible_rival(self, rival: Self) -> bool {
        self.premise.predicate().value() == rival.premise.predicate().value()
            && self.object_operand() == rival.object_operand()
            && self.premise.modality() == rival.premise.modality()
            && (self.anchor == self.premise.subject()) == (rival.anchor == rival.premise.subject())
            && self
                .occurrence
                .time()
                .iter()
                .map(|(_, time)| (time.range(), time.form(), time.unknown_policy()))
                .eq(rival
                    .occurrence
                    .time()
                    .iter()
                    .map(|(_, time)| (time.range(), time.form(), time.unknown_policy())))
    }
}

/// Premise proof intake for one checked row read. The executor owns the joins
/// and the completion certificate. This verifier owns attribution and verdicts.
pub struct RequiredPremises<'read, 'pin, 'plan> {
    read: &'read ResidentRecallRead<'pin>,
    intent: &'plan RequiredIntent,
    domain: ReadDomain,
    branches: Box<[BranchPremises]>,
    memory: FrontierReservation,
    observed: u64,
}

impl<'pin> ResidentRecallRead<'pin> {
    /// Run the checked claim read and validate premise witnesses before forwarding rows.
    pub fn execute_required_claims_with_premises<'read, 'plan>(
        &'read self,
        intent: &'plan RequiredIntent,
        coverage: RequiredCoverage,
        budget: &mut WorkBudget,
        mut consume: impl FnMut(
            BranchId,
            PulledRow,
            &mut WorkBudget,
        ) -> Result<RowConsumption, ReadFailure>,
    ) -> Result<(ReadOutcome, RequiredPremises<'read, 'pin, 'plan>), QueryStop> {
        let mut premises = RequiredPremises::new(self, intent, budget)?;
        let outcome =
            self.execute_required_claims(intent, coverage, budget, |branch, row, budget| {
                premises.observe(branch, &row, budget)?;
                consume(branch, row, budget)
            });
        Ok((outcome, premises))
    }
}

impl<'read, 'pin, 'plan> RequiredPremises<'read, 'pin, 'plan> {
    pub fn new(
        read: &'read ResidentRecallRead<'pin>,
        intent: &'plan RequiredIntent,
        budget: &mut WorkBudget,
    ) -> Result<Self, QueryStop> {
        let branches = intent.answer_requirements().branches().len();
        budget.charge(branches)?;
        let memory = budget.reserve(branches.saturating_mul(size_of::<BranchPremises>()))?;
        Ok(Self {
            read,
            intent,
            domain: ReadDomain::scoped(intent.alternatives()[0].contract().scope(), read.scoped()),
            branches: (0..branches).map(|_| BranchPremises::default()).collect(),
            memory,
            observed: 0,
        })
    }

    /// Take witnesses from one pull result before it can be used as premise evidence.
    pub fn observe(
        &mut self,
        branch: BranchId,
        row: &PulledRow,
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        let branch = self
            .intent
            .answer_requirements()
            .branch(branch)
            .ok_or(QueryFault::BranchContract)?;
        if row.row().scope() != self.domain.scope() {
            return Err(QueryFault::ScopeMismatch.into());
        }
        self.observed = self
            .observed
            .checked_add(1)
            .ok_or(QueryFault::CountOverflow)?;
        let Some(tuple) = RequiredTuple::of(branch) else {
            return Ok(());
        };
        let findings = &mut self.branches[branch.id().0 as usize];
        let memory = &mut self.memory;
        let read = self.read;
        let mut group = PremiseGroup::new(row.row(), tuple);
        let mut enclosing: Vec<PremiseGroup> = Vec::new();
        let mut has_contributions = false;
        let mut stack_memory = budget.reserve(0)?;
        let visit = row.visit_required_proof_groups(budget, |event, budget| {
            match event {
                RequiredProofEvent::BeginContribution(row) => {
                    has_contributions = true;
                    if enclosing.len() == enclosing.capacity() {
                        let additional = enclosing.capacity().max(1_usize);
                        stack_memory.grow(additional.saturating_mul(size_of::<PremiseGroup>()))?;
                        enclosing
                            .try_reserve_exact(additional)
                            .map_err(|_| QueryStop::Frontier)?;
                    }
                    enclosing.push(group);
                    group = PremiseGroup::new(row, tuple);
                }
                RequiredProofEvent::EndContribution => {
                    group.record(findings, memory)?;
                    group = enclosing.pop().ok_or(QueryFault::BranchContract)?;
                }
                RequiredProofEvent::Witness(witness)
                    if witness.occurrence() == tuple.premise.occurrence() =>
                {
                    group.observe(read, tuple, *witness, budget)?;
                }
                _ => {}
            }
            Ok(())
        });
        if let Err(error) = visit {
            findings.unresolved = Some(match &error {
                PullError::Stopped(stop) => PremiseUncertainty::Stopped(*stop),
                PullError::Fault(_) => PremiseUncertainty::Fault,
            });
            return Err(error);
        }
        if group.witness.is_none() && group.unresolved.is_none() && !has_contributions {
            group.unresolved = Some(PremiseUncertainty::Role);
        }
        group.record(findings, memory)?;
        Ok(())
    }

    /// Resolve a named obligation only against a completed read on its original domain.
    pub fn verdict(
        &self,
        branch: BranchId,
        outcome: &ReadOutcome,
        budget: &mut WorkBudget,
    ) -> Option<RequiredPremiseVerdict<'_>> {
        let requirements = self.intent.answer_requirements();
        let declared = requirements.branch(branch)?;
        let tuple = RequiredTuple::of(declared)?;
        Some(
            self.resolve(declared, tuple, outcome, budget)
                .unwrap_or_else(RequiredPremiseVerdict::Uncertain),
        )
    }

    fn resolve(
        &self,
        branch: &AnswerBranch,
        tuple: RequiredTuple<'_>,
        outcome: &ReadOutcome,
        budget: &mut WorkBudget,
    ) -> Result<RequiredPremiseVerdict<'_>, PremiseUncertainty> {
        use PremiseUncertainty as Why;
        budget.check().map_err(Why::Stopped)?;
        if outcome.domain() != self.domain {
            return Err(Why::Fault);
        }
        let exact = match outcome.status() {
            ReadStatus::ExhaustedExact(exact) => exact,
            ReadStatus::Cancelled => return Err(Why::Stopped(QueryStop::Cancelled)),
            ReadStatus::Incomplete(cause) => return Err(Why::Incomplete(*cause)),
            ReadStatus::HistoryUnavailable => return Err(Why::HistoricalAttribution),
            ReadStatus::Faulted(_) => return Err(Why::Fault),
            _ => return Err(Why::RivalCoverage),
        };
        if exact.exhausted_rows() != self.observed {
            return Err(Why::RivalCoverage);
        }
        if matches!(
            self.read
                .required_pin(ResidentReadFamily::PremiseDerivation),
            Err(RequiredResidentReadError::HistoryUnavailable(_))
        ) {
            return Err(Why::HistoricalAttribution);
        }
        let requirements = self.intent.answer_requirements();
        if exact.covered_branches().len() != requirements.branches().len() {
            return Err(Why::RivalCoverage);
        }
        for (covered, expected) in exact.covered_branches().iter().zip(requirements.branches()) {
            let occurrences = covered.occurrences();
            budget
                .charge(
                    1 + occurrences
                        .len()
                        .saturating_mul(occurrences.len().max(1).ilog2() as usize + 1),
                )
                .map_err(Why::Stopped)?;
            if covered.id() != expected.id()
                || occurrences.len() != expected.occurrences().len()
                || expected
                    .occurrences()
                    .iter()
                    .any(|item| occurrences.binary_search(&item.occurrence()).is_err())
            {
                return Err(Why::RivalCoverage);
            }
        }
        let facts = &self.branches[branch.id().0 as usize];
        let positive = best_witness(&facts.witnesses, budget, |witness| !witness.denied)?;
        let target_subject = canonical(
            self.read.scoped(),
            tuple
                .operand(tuple.premise.subject())
                .and_then(entity_scalar),
            &mut ReadGrant::new(budget).map_err(Why::Stopped)?,
        )
        .map_err(|error| match error {
            ScopedReadError::Stopped(stop) => Why::Stopped(stop),
            _ => Why::Fault,
        })?;
        let mut negative = best_witness(&facts.witnesses, budget, |witness| {
            witness.denied
                && tuple.object_operand().is_some()
                && target_subject == Some(witness.subject)
        })?;
        let mut contested = if negative.is_some() && positive.is_some() {
            opposing_pair(
                &facts.witnesses,
                &facts.witnesses,
                budget,
                tuple,
                true,
                |witness| witness.denied,
            )?
        } else {
            None
        };
        let mut unresolved = facts.unresolved;
        for &rival in tuple.premise.rivals() {
            budget.charge(1).map_err(Why::Stopped)?;
            let rival_branch = requirements.branch(rival).ok_or(Why::RivalCoverage)?;
            let rival_tuple = RequiredTuple::of(rival_branch).ok_or(Why::RivalCoverage)?;
            if !tuple.compatible_rival(rival_tuple) {
                return Err(Why::RivalCoverage);
            }
            let rival = &self.branches[rival.0 as usize];
            if rival.unresolved.is_some() {
                unresolved = Some(Why::RivalCoverage);
            }
            budget.charge(rival.witnesses.len()).map_err(Why::Stopped)?;
            let exclusive = if target_subject.is_some()
                && tuple.object_operand().and_then(entity_scalar).is_some()
            {
                rival
                    .witnesses
                    .iter()
                    .find(|witness| !witness.denied)
                    .map(|witness| self.exclusive(witness.predicate, budget))
                    .transpose()?
                    .unwrap_or(false)
            } else {
                false
            };
            let opposes = |witness: &PremiseWitness| {
                if witness.denied {
                    tuple.object_operand().is_some() && target_subject == Some(witness.subject)
                } else {
                    exclusive && target_subject.is_some_and(|subject| subject != witness.subject)
                }
            };
            if let Some(witness) = best_witness(&rival.witnesses, budget, opposes)? {
                choose(&mut negative, witness);
                if positive.is_some() {
                    let pair = opposing_pair(
                        &facts.witnesses,
                        &rival.witnesses,
                        budget,
                        tuple,
                        false,
                        opposes,
                    )?;
                    if let Some(pair) = pair
                        .filter(|pair| contested.is_none_or(|best| pair_order(*pair, best).is_lt()))
                    {
                        contested = Some(pair);
                    }
                }
            }
        }
        if let Some(reason) = unresolved {
            return Err(reason);
        }
        if let Some((affirmation, opposition)) = contested {
            return Ok(RequiredPremiseVerdict::Contested {
                affirmation,
                opposition,
            });
        }
        match (positive, negative) {
            (Some(_), Some(_)) => Err(Why::Time),
            (Some(witness), None) => Ok(RequiredPremiseVerdict::Supported(witness)),
            (None, Some(witness)) => Ok(RequiredPremiseVerdict::Contradicted(witness)),
            (None, None) => Err(Why::NoWitness),
        }
    }

    fn exclusive(
        &self,
        predicate: PredicateId,
        budget: &mut WorkBudget,
    ) -> Result<bool, PremiseUncertainty> {
        budget.charge(1).map_err(PremiseUncertainty::Stopped)?;
        let txn = self.read.transaction();
        let predicate = brain_metadata::schema::predicate::predicate_get(txn, predicate)
            .map_err(|_| PremiseUncertainty::Fault)?
            .ok_or(PremiseUncertainty::Predicate)?;
        budget.charge(1).map_err(PremiseUncertainty::Stopped)?;
        let scope = DeclScope::space(&predicate.namespace, self.read.scope().space_id_bytes);
        let vocabulary = declared_vocabulary(txn, scope).map_err(|_| PremiseUncertainty::Fault)?;
        Ok(vocabulary.is_some_and(|vocabulary| vocabulary.one_subject_per_object(&predicate.name)))
    }
}

fn choose<'a>(best: &mut Option<&'a PremiseWitness>, witness: &'a PremiseWitness) {
    if best.is_none_or(|best| witness_order(witness, best).is_lt()) {
        *best = Some(witness);
    }
}

fn witness_order(left: &PremiseWitness, right: &PremiseWitness) -> std::cmp::Ordering {
    left.coordinate
        .compare_at_pin(right.coordinate)
        .then_with(|| left.assertion.cmp(&right.assertion))
}

fn pair_order(
    left: (&PremiseWitness, &PremiseWitness),
    right: (&PremiseWitness, &PremiseWitness),
) -> std::cmp::Ordering {
    witness_order(left.0, right.0).then_with(|| witness_order(left.1, right.1))
}

fn best_witness<'a>(
    witnesses: &'a [PremiseWitness],
    budget: &mut WorkBudget,
    matches: impl Fn(&PremiseWitness) -> bool,
) -> Result<Option<&'a PremiseWitness>, PremiseUncertainty> {
    let mut best = None;
    for witness in witnesses {
        budget.charge(1).map_err(PremiseUncertainty::Stopped)?;
        if matches(witness) {
            choose(&mut best, witness);
        }
    }
    Ok(best)
}

fn opposing_pair<'a>(
    positives: &'a [PremiseWitness],
    rivals: &'a [PremiseWitness],
    budget: &mut WorkBudget,
    tuple: RequiredTuple<'_>,
    same_subject: bool,
    opposes: impl Fn(&PremiseWitness) -> bool,
) -> Result<Option<(&'a PremiseWitness, &'a PremiseWitness)>, PremiseUncertainty> {
    type Fact<'a> = (bool, &'a PremiseWitness);
    let len = positives.len().saturating_add(rivals.len());
    let _memory = budget
        .reserve(len.saturating_mul(size_of::<Fact<'_>>()))
        .map_err(PremiseUncertainty::Stopped)?;
    budget
        .charge(len.saturating_mul(len.max(1).ilog2() as usize + 1))
        .map_err(PremiseUncertainty::Stopped)?;
    let mut facts = Vec::with_capacity(len);
    facts.extend(
        positives
            .iter()
            .filter(|proof| !proof.denied)
            .map(|proof| (false, proof)),
    );
    facts.extend(
        rivals
            .iter()
            .filter(|proof| opposes(proof))
            .map(|proof| (true, proof)),
    );
    let uses = |axis| {
        tuple
            .occurrence
            .time()
            .iter()
            .any(|(_, predicate)| predicate.axis() == axis)
    };
    budget
        .charge(tuple.occurrence.time().len())
        .map_err(PremiseUncertainty::Stopped)?;
    let event = uses(TimeAxis::Event);
    let said = uses(TimeAxis::SaidAt);
    let asserted = uses(TimeAxis::Asserted);
    let key = |proof: &PremiseWitness| {
        (
            proof.modality as u8,
            same_subject.then_some(proof.subject),
            proof.object,
            event.then_some(proof.event_at),
            said.then_some(proof.said_at),
            asserted.then_some(proof.asserted_at),
        )
    };
    facts.sort_unstable_by(|&(left_polarity, left), &(right_polarity, right)| {
        (key(left), left.validity.from(), left_polarity)
            .cmp(&(key(right), right.validity.from(), right_polarity))
            .then_with(|| witness_order(left, right))
    });
    let end = |proof: &PremiseWitness| (proof.validity.to().is_none(), proof.validity.to());
    let mut active: [Option<&PremiseWitness>; 2] = [None, None];
    let mut previous = None;
    for (opposition, proof) in facts {
        budget.charge(1).map_err(PremiseUncertainty::Stopped)?;
        let group = key(proof);
        if previous != Some(group) {
            active = [None, None];
            previous = Some(group);
        }
        if proof.validity.is_empty() {
            continue;
        }
        let side = usize::from(opposition);
        if let Some(other) = active[1 - side]
            .filter(|other| other.validity.holds_at(proof.validity.from().unwrap_or(0)))
        {
            return Ok(Some(if opposition {
                (other, proof)
            } else {
                (proof, other)
            }));
        }
        if active[side].is_none_or(|other| end(proof) > end(other)) {
            active[side] = Some(proof);
        }
    }
    Ok(None)
}

#[derive(Clone, Copy)]
struct PremiseGroup {
    subject: Option<EntityId>,
    object: Option<EntityId>,
    witness: Option<PremiseWitness>,
    unresolved: Option<PremiseUncertainty>,
}

impl PremiseGroup {
    fn new(row: &PhysicalRow, tuple: RequiredTuple<'_>) -> Self {
        Self {
            subject: row.value(tuple.premise.subject()).and_then(entity_scalar),
            object: tuple
                .object
                .and_then(|field| row.value(field))
                .and_then(entity_scalar),
            witness: None,
            unresolved: None,
        }
    }

    fn observe(
        &mut self,
        read: &ResidentRecallRead<'_>,
        tuple: RequiredTuple<'_>,
        witness: Witness,
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        match verify(read, tuple, self, witness, budget)? {
            Ok(proof) => {
                if self
                    .witness
                    .is_none_or(|best| witness_order(&proof, &best).is_lt())
                {
                    self.witness = Some(proof);
                }
            }
            Err(reason) => self.unresolved = Some(reason),
        }
        Ok(())
    }

    fn record(
        self,
        facts: &mut BranchPremises,
        memory: &mut FrontierReservation,
    ) -> Result<(), QueryStop> {
        if let Some(witness) = self.witness {
            facts.retain(witness, memory)?;
        } else if self.unresolved.is_some() {
            facts.unresolved = self.unresolved;
        }
        Ok(())
    }
}

fn verify(
    read: &ResidentRecallRead<'_>,
    tuple: RequiredTuple<'_>,
    group: &PremiseGroup,
    witness: Witness,
    budget: &mut WorkBudget,
) -> Result<Result<PremiseWitness, PremiseUncertainty>, PullError> {
    use PremiseUncertainty as Why;
    let pin = match read.required_pin(ResidentReadFamily::PremiseDerivation) {
        Ok(pin) => pin,
        Err(RequiredResidentReadError::HistoryUnavailable(_)) => {
            return Ok(Err(Why::HistoricalAttribution))
        }
        Err(RequiredResidentReadError::PendingDerivations) => return Ok(Err(Why::Attribution)),
        Err(error) => return Err(resident_fault(error)),
    };
    let generation = witness.row().scope.identity();
    let Some(source) = witness.source() else {
        return Ok(Err(Why::Source));
    };
    if source.kind != IdentityType::Memory || source.scope != witness.row().scope {
        return Err(QueryFault::InvalidVersion.into());
    }
    let memory = MemoryId::from_be_bytes(source.id);
    let mut grant = ReadGrant::new(budget)?;
    let Some((source_id, source_row)) = pin
        .required_source(memory, &mut grant)
        .map_err(read_error)?
    else {
        return Ok(Err(Why::Source));
    };
    if source_id.recorded_from() != source.recorded_from {
        return Err(QueryFault::InvalidVersion.into());
    }
    let claim = claim_at_version(pin, witness.row(), Some(memory), &mut grant)?;
    let brain_metadata::VersionRow::Statement(statement) = claim.id().row() else {
        return Err(QueryFault::InvalidVersion.into());
    };
    let row = claim.row();
    let modality = brain_metadata::statement::resolve::modality_from_byte(row.modality)
        .ok_or(QueryFault::InvalidVersion)?;
    let denied = brain_metadata::statement::resolve::polarity_from_byte(row.polarity)
        .ok_or(QueryFault::InvalidVersion)?
        .is_denied();
    let Some(subject) =
        canonical(pin, claim.subject().as_entity(), &mut grant).map_err(read_error)?
    else {
        return Ok(Err(Why::Subject));
    };
    if group.subject.is_some_and(|bound| bound != subject)
        || !entity_operand(
            pin,
            tuple.operand(tuple.premise.subject()),
            subject,
            &mut grant,
        )
        .map_err(read_error)?
    {
        return Ok(Err(Why::Subject));
    }
    let predicate = PredicateId::from(row.predicate_id);
    grant.lookup().map_err(read_error)?;
    if !match tuple.premise.predicate().value() {
        Scalar::Unsigned(id) => *id == u64::from(predicate.raw()),
        Scalar::Text(name) => {
            let label =
                brain_metadata::schema::predicate::predicate_get(pin.transaction(), predicate)
                    .map_err(QueryFault::Predicate)?
                    .ok_or(QueryFault::UncoveredDomain)?;
            name.strip_prefix(label.namespace.as_str())
                .and_then(|local| local.strip_prefix(':'))
                .is_some_and(|local| local == label.name)
        }
        _ => false,
    } {
        return Ok(Err(Why::Predicate));
    }
    if !modality.is_asserted()
        || (tuple.premise.modality() == PremiseModality::Actual && !modality.is_actual())
    {
        return Ok(Err(Why::Modality));
    }
    let object = canonical(pin, claim.object().as_entity(), &mut grant).map_err(read_error)?;
    if claim.object().as_entity().is_some() && object.is_none()
        || group.object.is_some_and(|bound| Some(bound) != object)
    {
        return Ok(Err(Why::Role));
    }
    for operand in tuple.premise.operands() {
        grant.lookup().map_err(read_error)?;
        if operand.field() == tuple.premise.subject() {
            continue;
        }
        if Some(operand.field()) != tuple.object
            || !object_operand(pin, operand.value(), object, claim.object(), &mut grant)
                .map_err(read_error)?
        {
            return Ok(Err(Why::Role));
        }
    }

    for &(field, time) in tuple.occurrence.time() {
        let value = match time.axis() {
            TimeAxis::Asserted | TimeAxis::SaidAt => {
                read.required_source_time(source_id, time.axis(), &mut grant)
            }
            _ => read.required_claim_time(claim.id(), time.axis(), time.form(), &mut grant),
        }
        .map_err(resident_fault)?;
        let Some(value) = value else {
            return Ok(Err(Why::Time));
        };
        if matches!(value, Scalar::MissingTime(..))
            || Expr::OccurrenceTime(time, field)
                .evaluate(|_| Some(&value))
                .map_err(QueryFault::Binding)?
                != Truth::True
        {
            return Ok(Err(Why::Time));
        }
    }
    grant.lookup().map_err(read_error)?;
    // The opened bytes and validated UTF-8 coexist while the reader copies the source.
    let _text = grant
        .reserve_scratch((source_row.text_size as usize).saturating_mul(2))
        .map_err(read_error)?;
    let text = pin
        .source_text_reader()
        .and_then(|reader| reader.get_string_of_row(&source_row))
        .map_err(|error| read_error(ScopedReadError::SourceText(Box::new(error))))?;
    let Some(text) = text else {
        return Ok(Err(Why::Source));
    };
    let assertions = SpaceAssertionTable::for_generation(
        generation,
        pin.scope().namespace(),
        read.entity_keys(),
    );
    let mut result = Err(Why::Attribution);
    assertions
        .visit_statement_assertions(
            pin.transaction(),
            &source_row,
            statement,
            &text,
            &mut grant,
            |id, assertion, grant| {
                let basis = match assertion_basis(
                    pin, assertion, subject, predicate, modality, denied, grant,
                )? {
                    Ok(basis) => basis,
                    Err(reason) => {
                        result = Err(reason);
                        return Ok(false);
                    }
                };
                if (tuple.object_operand().is_some()
                    || group.object.is_some()
                    || tuple.anchor != tuple.premise.subject())
                    && !assertion_object(pin, assertion, claim.object(), object, grant)?
                {
                    result = Err(Why::Role);
                    return Ok(false);
                }
                let citation = assertion.span();
                if tuple.occurrence.source() == SourceRequirement::CitingExcerpt
                    && witness.span().is_none_or(|span| span != citation)
                {
                    result = Err(Why::Source);
                    return Ok(false);
                }
                result = Ok(PremiseWitness {
                    coordinate: witness,
                    assertion: id,
                    citation,
                    subject,
                    basis,
                    predicate,
                    role: tuple.premise.anchor(),
                    object,
                    modality,
                    denied,
                    validity: claim.row().validity_interval(),
                    event_at: claim.row().event_at_unix_nanos,
                    said_at: source_row.said_at_unix_nanos(),
                    asserted_at: source_row.ingested_at,
                });
                Ok(true)
            },
        )
        .map_err(read_error)?;
    Ok(result)
}

fn entity_scalar(value: &Scalar) -> Option<EntityId> {
    match value {
        Scalar::Identity(IdentityType::Entity, id) => Some(EntityId::from_bytes(*id)),
        _ => None,
    }
}

fn canonical(
    pin: &ScopedRead<'_>,
    entity: Option<EntityId>,
    grant: &mut impl ReadBudget,
) -> Result<Option<EntityId>, ScopedReadError> {
    let Some(entity) = entity else {
        return Ok(None);
    };
    Ok(pin
        .canonical_entity(entity, grant)?
        .map(|row| row.canonical().key().id()))
}

fn entity_operand(
    pin: &ScopedRead<'_>,
    expected: Option<&Scalar>,
    actual: EntityId,
    grant: &mut impl ReadBudget,
) -> Result<bool, ScopedReadError> {
    Ok(match expected {
        Some(value) => canonical(pin, entity_scalar(value), grant)? == Some(actual),
        None => true,
    })
}

fn object_operand(
    pin: &ScopedRead<'_>,
    expected: &Scalar,
    entity: Option<EntityId>,
    object: &StatementObject,
    grant: &mut impl ReadBudget,
) -> Result<bool, ScopedReadError> {
    Ok(match (expected, object) {
        (Scalar::Identity(IdentityType::Entity, _), StatementObject::Entity(_)) => {
            let expected = canonical(pin, entity_scalar(expected), grant)?;
            expected.is_some() && expected == entity
        }
        (Scalar::Text(a), StatementObject::Value(StatementValue::Text(b))) => a.as_ref() == b,
        (Scalar::Integer(a), StatementObject::Value(StatementValue::Integer(b))) => a == b,
        (Scalar::Float(a), StatementObject::Value(StatementValue::Float(b))) => a.get() == *b,
        (Scalar::Bool(a), StatementObject::Value(StatementValue::Bool(b))) => a == b,
        (Scalar::Bytes(a), StatementObject::Value(StatementValue::Blob(b))) => a.as_ref() == b,
        _ => false,
    })
}

fn filler_basis(filler: &CitedValue) -> Option<SubjectBasis> {
    let basis = SubjectBasis::of(filler.reference.as_ref());
    (basis.binds() && (filler.reference.is_some() || matches!(filler.citation, Citation::Span(_))))
        .then_some(basis)
}

fn assertion_basis(
    pin: &ScopedRead<'_>,
    assertion: &Assertion,
    subject: EntityId,
    predicate: PredicateId,
    modality: ClaimModality,
    denied: bool,
    grant: &mut impl ReadBudget,
) -> Result<Result<SubjectBasis, PremiseUncertainty>, ScopedReadError> {
    use PremiseUncertainty as Why;
    if assertion.nested() {
        return Ok(Err(Why::Attribution));
    }
    if assertion.predicate().is_none_or(
        |name| matches!(name.resolution(), PredicateResolution::Declared(id) if id != predicate),
    ) {
        return Ok(Err(Why::Predicate));
    }
    if ClaimModality::of(assertion.modality()) != Some(modality) {
        return Ok(Err(Why::Modality));
    }
    if (assertion.polarity() == brain_core::nodes::Polarity::Negative) != denied {
        return Ok(Err(Why::Attribution));
    }
    for role in assertion.roles() {
        grant.lookup()?;
        let Role::Subject(filler) = role else {
            continue;
        };
        if let Some(basis) = filler_basis(filler) {
            if canonical(pin, filler_entity(filler), grant)? == Some(subject) {
                return Ok(Ok(basis));
            }
        }
    }
    Ok(Err(Why::Subject))
}

fn assertion_object(
    pin: &ScopedRead<'_>,
    assertion: &Assertion,
    claim: &StatementObject,
    object: Option<EntityId>,
    grant: &mut impl ReadBudget,
) -> Result<bool, ScopedReadError> {
    for role in assertion.roles() {
        grant.lookup()?;
        let Role::Object(filler) = role else {
            continue;
        };
        if filler_basis(filler).is_none() {
            continue;
        }
        let matches = match (&filler.value, claim) {
            (brain_core::nodes::Value::Entity { id, .. }, StatementObject::Entity(_)) => {
                canonical(pin, Some(*id), grant)?.is_some_and(|id| Some(id) == object)
            }
            (
                brain_core::nodes::Value::Literal(value),
                StatementObject::Value(StatementValue::Text(text)),
            ) => value.as_ref() == text,
            _ => false,
        };
        if matches {
            return Ok(true);
        }
    }
    Ok(false)
}

fn filler_entity(filler: &CitedValue) -> Option<EntityId> {
    match filler.value {
        brain_core::nodes::Value::Entity { id, .. } => Some(id),
        _ => None,
    }
}

fn resident_fault(error: RequiredResidentReadError) -> PullError {
    match error {
        RequiredResidentReadError::Read(error) => read_error(error),
        RequiredResidentReadError::Time(error) => QueryFault::Binding(error).into(),
        _ => QueryFault::SourceRead.into(),
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_premise_required_tests.rs"]
mod tests;
