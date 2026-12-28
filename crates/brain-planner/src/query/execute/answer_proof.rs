//! Checked answer projection for one admitted interpretation and records pin.

use std::cmp::Ordering;
use std::mem::size_of;
use std::rc::Rc;

use brain_core::nodes::{relation::ValidityInterval, statement::StatementValue, EventDistinctKey};
use brain_core::{ClaimModality, Polarity, PredicateId, StatementObject};
use brain_metadata::query_access::ScopedRead;
use brain_metadata::statement::resolve::{modality_from_byte, polarity_from_byte};

use crate::plan::recall::{
    AnswerBranch, AnswerCardinality, AnswerNulls, AnswerRole, AnswerValueSource,
    DerivationRequirement, OccurrenceRequirement, ReductionRequirement, RequiredIntent,
    SourceRequirement, WitnessMultiplicity,
};
use crate::query::{
    BranchId, Expr, Field, IdentityType, RelationOccurrence, Scalar, Truth, Var, Witness,
};

use super::identity::type_tag;
use super::provenance::BoundProofEvent;
use super::runner::payload_bytes;
use super::scratch::{sort_by, Scratch};
use super::seek::reopen_cited_witness;
use super::{
    claim_at_version, read_error, source_at_version, validate_scoped_witness,
    ExhaustionCertificate, FrontierReservation, PullError, PulledRow, QueryFault, QueryStop,
    ReadDeclaration, ReadDomain, ReadGrant, ReadOutcome, ReadStatus, RequiredBranch,
    RequiredProofEvent, RowConsumption, WorkBudget,
};

/// The canonical binding identity supplied by the binder at this pin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InterpretationId(u128);

impl InterpretationId {
    pub const fn new(value: u128) -> Self {
        Self(value)
    }
}

/// A statement's truth coordinates belong to the claim image, while said-at belongs to its source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClaimProofCoordinates {
    predicate: PredicateId,
    polarity: Polarity,
    modality: ClaimModality,
    valid: ValidityInterval,
    event_at: Option<u64>,
}

impl ClaimProofCoordinates {
    pub fn new(
        predicate: PredicateId,
        polarity: Polarity,
        modality: ClaimModality,
        valid: ValidityInterval,
        event_at: Option<u64>,
    ) -> Self {
        Self {
            predicate,
            polarity,
            modality,
            valid,
            event_at,
        }
    }

    pub fn predicate(self) -> PredicateId {
        self.predicate
    }

    pub fn polarity(self) -> Polarity {
        self.polarity
    }

    pub fn modality(self) -> ClaimModality {
        self.modality
    }

    pub fn valid(self) -> ValidityInterval {
        self.valid
    }

    pub fn event_at(self) -> Option<u64> {
        self.event_at
    }
}

pub struct AnswerWitnessImage<'a> {
    claim: Option<(ClaimProofCoordinates, &'a StatementObject)>,
    said_at: Option<i64>,
}

impl<'a> AnswerWitnessImage<'a> {
    pub fn stored(said_at: Option<i64>) -> Self {
        Self {
            claim: None,
            said_at,
        }
    }

    pub fn claim(
        coordinates: ClaimProofCoordinates,
        object: &'a StatementObject,
        said_at: Option<i64>,
    ) -> Self {
        Self {
            claim: Some((coordinates, object)),
            said_at,
        }
    }
}

/// Reopens the exact primary and citation images and verifies their association under the pin.
pub trait AnswerProofSource {
    fn domain(&self) -> ReadDomain;

    fn reopen(
        &self,
        witness: Witness,
        terminal: bool,
        budget: &mut WorkBudget,
        visit: impl FnOnce(AnswerWitnessImage<'_>, &mut WorkBudget) -> Result<(), PullError>,
    ) -> Result<(), PullError>;
}

pub struct ScopedAnswerProofSource<'a, 'pin> {
    read: &'a ScopedRead<'pin>,
    domain: ReadDomain,
}

impl<'a, 'pin> ScopedAnswerProofSource<'a, 'pin> {
    pub fn new(scope: crate::query::QueryScope, read: &'a ScopedRead<'pin>) -> Self {
        Self {
            read,
            domain: ReadDomain::scoped(scope, read),
        }
    }
}

impl AnswerProofSource for ScopedAnswerProofSource<'_, '_> {
    fn domain(&self) -> ReadDomain {
        self.domain
    }

    fn reopen(
        &self,
        witness: Witness,
        terminal: bool,
        budget: &mut WorkBudget,
        visit: impl FnOnce(AnswerWitnessImage<'_>, &mut WorkBudget) -> Result<(), PullError>,
    ) -> Result<(), PullError> {
        let mut grant = ReadGrant::new(budget)?;
        let (claim, said_at) = if witness.source().is_some() {
            let (claim, source) = reopen_cited_witness(self.read, witness, &mut grant)?;
            if witness
                .span()
                .is_some_and(|span| span.end() > source.text_size)
            {
                return Err(QueryFault::InvalidVersion.into());
            }
            (Some(claim), source.said_at_unix_nanos())
        } else {
            match witness.row().kind {
                IdentityType::Claim => (
                    Some(claim_at_version(
                        self.read,
                        witness.row(),
                        None,
                        &mut grant,
                    )?),
                    None,
                ),
                IdentityType::Memory => (
                    None,
                    source_at_version(self.read, witness.row(), &mut grant)?
                        .ok_or(QueryFault::InvalidVersion)?
                        .said_at_unix_nanos(),
                ),
                _ => (None, None),
            }
        };
        let canonical = if let Some(StatementObject::Entity(entity)) = claim
            .as_ref()
            .filter(|_| terminal)
            .map(|claim| claim.object())
        {
            let entity = self
                .read
                .canonical_entity(*entity, &mut grant)
                .map_err(read_error)?
                .ok_or(QueryFault::InvalidVersion)?;
            Some(StatementObject::Entity(entity.canonical().key().id()))
        } else {
            None
        };
        let retained = grant.into_reservation();
        let result = if let Some(claim) = &claim {
            let row = claim.row();
            let coordinates = ClaimProofCoordinates::new(
                row.predicate_id.into(),
                polarity_from_byte(row.polarity).ok_or(QueryFault::InvalidVersion)?,
                modality_from_byte(row.modality).ok_or(QueryFault::InvalidVersion)?,
                row.validity_interval(),
                row.event_at_unix_nanos,
            );
            visit(
                AnswerWitnessImage::claim(
                    coordinates,
                    canonical.as_ref().unwrap_or(claim.object()),
                    said_at,
                ),
                budget,
            )
        } else {
            if witness.row().kind != IdentityType::Memory {
                validate_scoped_witness(self.read, self.domain.scope(), witness, budget)?;
            }
            visit(AnswerWitnessImage::stored(said_at), budget)
        };
        drop(retained);
        result
    }
}

/// Typed values are independent of their labels and source rendering.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnswerAtom {
    Scalar(Scalar),
    Object(StatementObject),
    Event(EventDistinctKey),
}

impl AnswerAtom {
    fn compare(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Scalar(left), Self::Scalar(right)) => compare_scalar(left, right),
            (Self::Object(left), Self::Object(right)) => compare_object(left, right),
            (Self::Event(left), Self::Event(right)) => left.cmp(right),
            _ => unreachable!("checked answer columns have the same type"),
        }
    }
}

fn compare_scalar(left: &Scalar, right: &Scalar) -> Ordering {
    let order = type_tag(left.scalar_type()).cmp(&type_tag(right.scalar_type()));
    if order != Ordering::Equal {
        return order;
    }
    match (left, right) {
        (Scalar::Null(_), Scalar::Null(_)) => Ordering::Equal,
        (Scalar::Null(_), _) => Ordering::Less,
        (_, Scalar::Null(_)) => Ordering::Greater,
        (Scalar::MissingTime(..), Scalar::MissingTime(..)) => Ordering::Equal,
        (Scalar::MissingTime(..), _) => Ordering::Greater,
        (_, Scalar::MissingTime(..)) => Ordering::Less,
        (Scalar::Interval(left), Scalar::Interval(right)) => left.bounds().cmp(&right.bounds()),
        _ => left
            .compare(right)
            .expect("checked answer type")
            .expect("known comparison"),
    }
}

fn compare_object(left: &StatementObject, right: &StatementObject) -> Ordering {
    use StatementObject::*;
    match (left, right) {
        (Entity(left), Entity(right)) => left.cmp(right),
        (Memory(left), Memory(right)) => left.cmp(right),
        (Statement(left), Statement(right)) => left.cmp(right),
        (Value(left), Value(right)) => compare_literal(left, right),
        _ => left.discriminant().cmp(&right.discriminant()),
    }
}

fn compare_literal(left: &StatementValue, right: &StatementValue) -> Ordering {
    use StatementValue::*;
    let kind = |value: &StatementValue| match value {
        Text(_) => 0,
        Integer(_) => 1,
        Float(_) => 2,
        Bool(_) => 3,
        UnixNanos(_) => 4,
        Blob(_) => 5,
        Time(_) => 6,
    };
    match (left, right) {
        (Text(left), Text(right)) => left.cmp(right),
        (Integer(left), Integer(right)) => left.cmp(right),
        (Float(left), Float(right)) if left == right => Ordering::Equal,
        (Float(left), Float(right)) => left.total_cmp(right),
        (Bool(left), Bool(right)) => left.cmp(right),
        (UnixNanos(left), UnixNanos(right)) => left.cmp(right),
        (Blob(left), Blob(right)) => left.cmp(right),
        (Time(left), Time(right)) => left.cmp(right),
        _ => kind(left).cmp(&kind(right)),
    }
}

fn object_bytes(object: &StatementObject) -> usize {
    match object {
        StatementObject::Value(StatementValue::Text(text)) => text.len(),
        StatementObject::Value(StatementValue::Blob(bytes)) => bytes.len(),
        StatementObject::Value(StatementValue::Time(time)) => time.as_str().len(),
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AnswerWitness {
    coordinate: Witness,
    claim: Option<ClaimProofCoordinates>,
    said_at: Option<i64>,
}

impl AnswerWitness {
    pub fn coordinate(self) -> Witness {
        self.coordinate
    }

    pub fn claim(self) -> Option<ClaimProofCoordinates> {
        self.claim
    }

    pub fn said_at(self) -> Option<i64> {
        self.said_at
    }
}

#[derive(Debug)]
pub struct AnswerOccurrence {
    id: RelationOccurrence,
    roles: Scratch<(AnswerRole, Scalar)>,
    witnesses: Scratch<AnswerWitness>,
    _payload: FrontierReservation,
}

impl AnswerOccurrence {
    pub fn id(&self) -> RelationOccurrence {
        self.id
    }

    /// Time fields keep their typed axis and distinguish null from a missing derivation.
    pub fn roles(&self) -> &[(AnswerRole, Scalar)] {
        &self.roles
    }

    pub fn witnesses(&self) -> &[AnswerWitness] {
        &self.witnesses
    }
}

#[derive(Debug)]
pub struct AnswerDerivation {
    occurrences: Scratch<AnswerOccurrence>,
    reductions: Scratch<AnswerReductionGroup>,
    binding: Scratch<(Var, Scalar)>,
    _payload: FrontierReservation,
}

impl AnswerDerivation {
    fn new(budget: &WorkBudget) -> Result<Self, QueryStop> {
        Ok(Self {
            occurrences: Scratch::default(),
            reductions: Scratch::default(),
            binding: Scratch::default(),
            _payload: budget.reserve(0)?,
        })
    }

    fn compare(&self, other: &Self, budget: &mut WorkBudget) -> Result<Ordering, QueryStop> {
        let order = compare_sequence(
            &self.binding,
            &other.binding,
            budget,
            |left, right, budget| {
                budget.charge(payload_bytes(&left.1).min(payload_bytes(&right.1)))?;
                Ok(left
                    .0
                    .cmp(&right.0)
                    .then_with(|| compare_scalar(&left.1, &right.1)))
            },
        )?;
        if order != Ordering::Equal {
            return Ok(order);
        }
        let order = compare_sequence(
            &self.occurrences,
            &other.occurrences,
            budget,
            |left, right, budget| {
                let order = left.id.cmp(&right.id);
                if order != Ordering::Equal {
                    return Ok(order);
                }
                compare_sequence(
                    &left.witnesses,
                    &right.witnesses,
                    budget,
                    |left, right, _| Ok(left.coordinate.compare_at_pin(right.coordinate)),
                )
            },
        )?;
        if order != Ordering::Equal {
            return Ok(order);
        }
        compare_sequence(
            &self.reductions,
            &other.reductions,
            budget,
            AnswerReductionGroup::compare,
        )
    }

    fn order_groups(&mut self, budget: &mut WorkBudget) -> Result<(), QueryStop> {
        sort_by(&mut self.reductions, |left, right| {
            left.compare(right, budget)
        })
    }

    fn delivery_bytes(&self, bytes: &mut usize, budget: &mut WorkBudget) -> Result<(), QueryStop> {
        let mut pending = Scratch::default();
        pending.push(self, budget)?;
        while let Some(derivation) = pending.pop() {
            budget.charge(1)?;
            let binding = std::mem::size_of_val(&*derivation.binding);
            *bytes = bytes
                .checked_add(3 * size_of::<usize>() + binding)
                .ok_or(QueryStop::Work)?;
            for (_, value) in &*derivation.binding {
                budget.charge(1)?;
                *bytes = bytes
                    .checked_add(payload_bytes(value))
                    .ok_or(QueryStop::Work)?;
            }
            for occurrence in &*derivation.occurrences {
                budget.charge(
                    occurrence
                        .roles
                        .len()
                        .saturating_add(occurrence.witnesses.len())
                        .saturating_add(1),
                )?;
                let header = size_of::<RelationOccurrence>() + 2 * size_of::<usize>();
                *bytes = bytes
                    .checked_add(
                        header
                            + std::mem::size_of_val(&*occurrence.roles)
                            + std::mem::size_of_val(&*occurrence.witnesses),
                    )
                    .ok_or(QueryStop::Work)?;
                for (_, value) in &*occurrence.roles {
                    *bytes = bytes
                        .checked_add(payload_bytes(value))
                        .ok_or(QueryStop::Work)?;
                }
            }
            for reduction in &*derivation.reductions {
                budget.charge(1 + reduction.contributions.len())?;
                *bytes = bytes
                    .checked_add(size_of::<usize>())
                    .ok_or(QueryStop::Work)?;
                for contribution in &*reduction.contributions {
                    pending.push(contribution, budget)?;
                }
            }
        }
        Ok(())
    }

    pub fn occurrences(&self) -> &[AnswerOccurrence] {
        &self.occurrences
    }

    pub fn reductions(&self) -> &[AnswerReductionGroup] {
        &self.reductions
    }

    pub fn binding(&self) -> &[(Var, Scalar)] {
        &self.binding
    }
}

#[derive(Debug, Default)]
pub struct AnswerReductionGroup {
    contributions: Scratch<AnswerDerivation>,
}

impl AnswerReductionGroup {
    fn compare(&self, other: &Self, budget: &mut WorkBudget) -> Result<Ordering, QueryStop> {
        compare_sequence(
            &self.contributions,
            &other.contributions,
            budget,
            AnswerDerivation::compare,
        )
    }

    pub fn contributions(&self) -> &[AnswerDerivation] {
        &self.contributions
    }
}

fn compare_sequence<T>(
    left: &[T],
    right: &[T],
    budget: &mut WorkBudget,
    mut compare: impl FnMut(&T, &T, &mut WorkBudget) -> Result<Ordering, QueryStop>,
) -> Result<Ordering, QueryStop> {
    for (left, right) in left.iter().zip(right) {
        budget.charge(1)?;
        let order = compare(left, right, budget)?;
        if order != Ordering::Equal {
            return Ok(order);
        }
    }
    Ok(left.len().cmp(&right.len()))
}

/// Owned, metered proof of one output row. Roles refer to witnesses within their occurrence.
#[derive(Debug)]
pub struct AnswerProof {
    domain: ReadDomain,
    interpretation: InterpretationId,
    branch: BranchId,
    record: Scratch<AnswerAtom>,
    derivation: AnswerDerivation,
    coordinates: Scratch<Witness>,
    compare_work: usize,
    _payload: FrontierReservation,
}

impl AnswerProof {
    pub fn domain(&self) -> ReadDomain {
        self.domain
    }

    pub fn interpretation(&self) -> InterpretationId {
        self.interpretation
    }

    pub fn branch(&self) -> BranchId {
        self.branch
    }

    pub fn record(&self) -> &[AnswerAtom] {
        &self.record
    }

    pub fn derivation(&self) -> &AnswerDerivation {
        &self.derivation
    }

    /// A stable index of versioned witness incidences for selection and delivery.
    pub fn coordinates(&self) -> &[Witness] {
        &self.coordinates
    }

    /// Size of the in-process frame: fixed typed slots plus their variable-width
    /// payload, group counts, and references into the page's source table.
    pub fn delivery_bytes(&self, budget: &mut WorkBudget) -> Result<usize, QueryStop> {
        let header = size_of::<InterpretationId>() + size_of::<BranchId>() + size_of::<usize>();
        let mut bytes = header
            .checked_add(std::mem::size_of_val(&*self.record))
            .and_then(|size| size.checked_add(self.compare_work))
            .and_then(|size| size.checked_add(std::mem::size_of_val(&*self.coordinates)))
            .ok_or(QueryStop::Work)?;
        self.derivation.delivery_bytes(&mut bytes, budget)?;
        Ok(bytes)
    }

    fn compare_record(&self, other: &Self, budget: &mut WorkBudget) -> Result<Ordering, QueryStop> {
        budget.charge(
            self.record
                .len()
                .saturating_add(self.compare_work.min(other.compare_work)),
        )?;
        for (left, right) in self.record.iter().zip(other.record.iter()) {
            let order = left.compare(right);
            if order != Ordering::Equal {
                return Ok(order);
            }
        }
        Ok(self.record.len().cmp(&other.record.len()))
    }

    fn compare(&self, other: &Self, budget: &mut WorkBudget) -> Result<Ordering, QueryStop> {
        let order = self
            .compare_record(other, budget)?
            .then(self.branch.cmp(&other.branch));
        if order != Ordering::Equal {
            return Ok(order);
        }
        let order = compare_sequence(
            &self.coordinates,
            &other.coordinates,
            budget,
            |left, right, _| Ok(left.compare_at_pin(*right)),
        )?;
        if order != Ordering::Equal {
            return Ok(order);
        }
        self.derivation.compare(&other.derivation, budget)
    }
}

struct OccurrenceBuilder<'a> {
    requirement: &'a OccurrenceRequirement,
    order: usize,
    proof: AnswerOccurrence,
    terminal: Option<[u8; 16]>,
}

struct Projection<'a> {
    branch: &'a AnswerBranch,
    frames: Scratch<Frame>,
    open: Option<OccurrenceBuilder<'a>>,
    terminal_values: Scratch<(RelationOccurrence, StatementObject)>,
    coordinates: Scratch<Witness>,
    payload: FrontierReservation,
}

enum Frame {
    Derivation(AnswerDerivation),
    Reduction(AnswerReductionGroup),
}

fn required_value(value: Option<&Scalar>, field: Field) -> Result<&Scalar, PullError> {
    let value = value.ok_or(QueryFault::SourceContract)?;
    field.check(value)?;
    Ok(value)
}

fn occurrence_field(fields: &[(Var, Scalar)], var: Var) -> Option<&Scalar> {
    fields
        .iter()
        .find_map(|(field, value)| (*field == var).then_some(value))
}

impl<'a> Projection<'a> {
    fn new(branch: &'a AnswerBranch, budget: &WorkBudget) -> Result<Self, PullError> {
        let mut frames = Scratch::default();
        frames.push(Frame::Derivation(AnswerDerivation::new(budget)?), budget)?;
        Ok(Self {
            branch,
            frames,
            open: None,
            terminal_values: Scratch::default(),
            coordinates: Scratch::default(),
            payload: budget.reserve(0)?,
        })
    }

    fn derivation(&mut self) -> Result<&mut AnswerDerivation, PullError> {
        match self.frames.last_mut() {
            Some(Frame::Derivation(derivation)) => Ok(derivation),
            _ => Err(QueryFault::SourceContract.into()),
        }
    }

    fn start_occurrence(
        &mut self,
        id: RelationOccurrence,
        fields: &[(Var, Scalar)],
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        if self.open.is_some() {
            return Err(QueryFault::SourceContract.into());
        }
        budget.charge(self.branch.occurrences().len())?;
        let (order, requirement) = self
            .branch
            .occurrences()
            .iter()
            .enumerate()
            .find(|(_, requirement)| requirement.occurrence() == id)
            .ok_or(QueryFault::SourceContract)?;
        let mut roles = Scratch::default();
        roles.ensure(requirement.roles().len(), budget)?;
        let mut payload = budget.reserve(0)?;
        for role in requirement.roles() {
            budget.charge(fields.len().saturating_add(1))?;
            let value = required_value(occurrence_field(fields, role.field().var()), role.field())?;
            let bytes = payload_bytes(value);
            budget.charge(bytes)?;
            payload.grow(bytes)?;
            roles.push((role.role(), value.clone()), budget)?;
        }
        for &(var, predicate) in requirement.time() {
            budget.charge(fields.len().saturating_add(1))?;
            let expression = Expr::OccurrenceTime(predicate, var);
            if expression.evaluate(|var| occurrence_field(fields, var))? != Truth::True {
                return Err(QueryFault::SourceContract.into());
            }
        }
        let mut terminal = None;
        for value in self.branch.values() {
            budget.charge(1)?;
            if let AnswerValueSource::ClaimObject { occurrence, claim } = value.source() {
                if occurrence == id {
                    budget.charge(fields.len())?;
                    let Some(Scalar::Identity(IdentityType::Claim, claim)) =
                        occurrence_field(fields, claim)
                    else {
                        return Err(QueryFault::SourceContract.into());
                    };
                    if terminal
                        .replace(*claim)
                        .is_some_and(|former| former != *claim)
                    {
                        return Err(QueryFault::SourceContract.into());
                    }
                }
            }
        }
        self.open = Some(OccurrenceBuilder {
            requirement,
            order,
            proof: AnswerOccurrence {
                id,
                roles,
                witnesses: Scratch::default(),
                _payload: payload,
            },
            terminal,
        });
        Ok(())
    }

    fn witness(
        &mut self,
        witness: Witness,
        domain: ReadDomain,
        source: &impl AnswerProofSource,
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        let open = self.open.as_mut().ok_or(QueryFault::SourceContract)?;
        if open.requirement.occurrence() != witness.occurrence()
            || std::iter::once(witness.row())
                .chain(witness.source())
                .any(|row| {
                    row.scope != domain.scope()
                        || domain.record().is_none_or(|cut| row.recorded_from > cut)
                })
        {
            return Err(QueryFault::SourceContract.into());
        }
        let terminal =
            open.terminal == Some(witness.row().id) && witness.row().kind == IdentityType::Claim;
        source.reopen(witness, terminal, budget, |image, budget| {
            let claim = image.claim.map(|(facts, _)| facts);
            if (witness.row().kind == IdentityType::Claim) != claim.is_some() {
                return Err(QueryFault::InvalidVersion.into());
            }
            if terminal {
                let (_, object) = image.claim.ok_or(QueryFault::InvalidVersion)?;
                let bytes = object_bytes(object);
                if matches!(object, StatementObject::Value(StatementValue::Float(value)) if !value.is_finite()) {
                    return Err(QueryFault::SourceContract.into());
                }
                budget.charge(self.terminal_values.len().saturating_add(bytes))?;
                if let Some((_, previous)) = self.terminal_values.iter().find(|(id, _)| *id == open.proof.id) {
                    if compare_object(previous, object) != Ordering::Equal {
                        return Err(QueryFault::SourceContract.into());
                    }
                } else {
                    self.payload.grow(bytes)?;
                    self.terminal_values.push((open.proof.id, object.clone()), budget)?;
                }
            }
            open.proof.witnesses.push(AnswerWitness {
                coordinate: witness, claim, said_at: image.said_at,
            }, budget)?;
            self.coordinates.push(witness, budget)?;
            Ok(())
        })
    }

    fn end_occurrence(&mut self, budget: &mut WorkBudget) -> Result<(), PullError> {
        let open = self.open.take().ok_or(QueryFault::SourceContract)?;
        budget.charge(open.proof.witnesses.len())?;
        let satisfied =
            open.proof
                .witnesses
                .iter()
                .any(|witness| match open.requirement.source() {
                    SourceRequirement::Version => true,
                    SourceRequirement::CitingSource => witness.coordinate.source().is_some(),
                    SourceRequirement::CitingExcerpt => witness.coordinate.span().is_some(),
                });
        if !satisfied {
            return Err(QueryFault::AnswerSource(open.proof.id).into());
        }
        if let Some(terminal) = open.terminal {
            budget.charge(open.proof.witnesses.len())?;
            if !open.proof.witnesses.iter().any(|witness| {
                let row = witness.coordinate.row();
                row.kind == IdentityType::Claim && row.id == terminal
            }) {
                return Err(QueryFault::SourceContract.into());
            }
        }
        let branch = self.branch;
        let derivation = self.derivation()?;
        // Occurrence order comes from the checked logical plan.
        budget.charge(
            branch
                .occurrences()
                .len()
                .saturating_mul(derivation.occurrences.len()),
        )?;
        let position = derivation
            .occurrences
            .iter()
            .position(|prior| {
                branch.occurrences()[open.order + 1..]
                    .iter()
                    .any(|requirement| requirement.occurrence() == prior.id)
            })
            .unwrap_or(derivation.occurrences.len());
        derivation.occurrences.push(open.proof, budget)?;
        derivation.occurrences[position..].rotate_right(1);
        Ok(())
    }

    fn event(
        &mut self,
        event: BoundProofEvent<'_>,
        domain: ReadDomain,
        source: &impl AnswerProofSource,
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        match event {
            BoundProofEvent::BeginOccurrence(id, fields) => {
                self.start_occurrence(id, fields, budget)
            }
            BoundProofEvent::EndOccurrence => self.end_occurrence(budget),
            BoundProofEvent::Proof(RequiredProofEvent::Witness(witness)) => {
                self.witness(*witness, domain, source, budget)
            }
            BoundProofEvent::Proof(RequiredProofEvent::BeginReduction) => {
                self.frames
                    .push(Frame::Reduction(AnswerReductionGroup::default()), budget)?;
                Ok(())
            }
            BoundProofEvent::Proof(RequiredProofEvent::BeginContribution(binding)) => {
                let mut derivation = AnswerDerivation::new(budget)?;
                derivation.binding.ensure(binding.values().len(), budget)?;
                for (field, value) in binding.shape().fields().iter().zip(binding.values()) {
                    let bytes = payload_bytes(value);
                    budget.charge(bytes.saturating_add(1))?;
                    derivation._payload.grow(bytes)?;
                    derivation
                        .binding
                        .push((field.var(), value.clone()), budget)?;
                }
                self.frames.push(Frame::Derivation(derivation), budget)?;
                Ok(())
            }
            BoundProofEvent::Proof(RequiredProofEvent::EndContribution) => {
                let Some(Frame::Derivation(mut derivation)) = self.frames.pop() else {
                    return Err(QueryFault::SourceContract.into());
                };
                let Some(Frame::Reduction(group)) = self.frames.last_mut() else {
                    return Err(QueryFault::SourceContract.into());
                };
                derivation.order_groups(budget)?;
                group.contributions.push(derivation, budget)?;
                Ok(())
            }
            BoundProofEvent::Proof(RequiredProofEvent::EndReduction) => {
                let Some(Frame::Reduction(mut group)) = self.frames.pop() else {
                    return Err(QueryFault::SourceContract.into());
                };
                sort_by(&mut group.contributions, |left, right| {
                    left.compare(right, budget)
                })?;
                self.derivation()?.reductions.push(group, budget)?;
                Ok(())
            }
        }
    }

    fn atom(
        &mut self,
        answer: crate::plan::recall::AnswerValue,
        row: &PulledRow,
        budget: &mut WorkBudget,
    ) -> Result<AnswerAtom, PullError> {
        let value = |var| row.row().value(var).ok_or(QueryFault::SourceContract);
        match answer.source() {
            AnswerValueSource::Row(var) => {
                let value = value(var)?;
                value.require_derived()?;
                if (value.is_null() && answer.nulls() == AnswerNulls::Required)
                    || answer.kind() != crate::plan::recall::AnswerType::Scalar(value.scalar_type())
                {
                    return Err(QueryFault::SourceContract.into());
                }
                let bytes = payload_bytes(value);
                budget.charge(bytes)?;
                self.payload.grow(bytes)?;
                Ok(AnswerAtom::Scalar(value.clone()))
            }
            AnswerValueSource::Exists { witness } => {
                let binding = value(witness)?;
                if binding.is_null() {
                    return Err(QueryFault::SourceContract.into());
                }
                binding.require_derived()?;
                Ok(AnswerAtom::Scalar(Scalar::Bool(true)))
            }
            AnswerValueSource::ClaimObject { occurrence, .. } => {
                budget.charge(self.terminal_values.len())?;
                let object = self
                    .terminal_values
                    .iter()
                    .find_map(|(id, object)| (*id == occurrence).then_some(object))
                    .ok_or(QueryFault::SourceContract)?;
                let bytes = object_bytes(object);
                budget.charge(bytes)?;
                self.payload.grow(bytes)?;
                Ok(AnswerAtom::Object(object.clone()))
            }
            AnswerValueSource::EventKey { field, projection } => {
                let Scalar::Bytes(bytes) = value(field)? else {
                    return Err(QueryFault::SourceContract.into());
                };
                budget.charge(bytes.len())?;
                // The decoder holds a decoded object and a canonical typed key.
                let mut scratch = budget.reserve(bytes.len())?;
                scratch.grow(bytes.len())?;
                let key = projection
                    .storage()
                    .key_from_order(bytes)
                    .ok_or(QueryFault::SourceContract)?;
                self.payload.grow(bytes.len())?;
                Ok(AnswerAtom::Event(key))
            }
        }
    }
}

fn covered(
    requirement: &DerivationRequirement,
    available: &[Witness],
    budget: &mut WorkBudget,
) -> Result<bool, QueryStop> {
    requirement.satisfied(|id| {
        budget.charge(1 + available.len())?;
        Ok(available.iter().any(|witness| witness.occurrence() == id))
    })
}

/// The bound request decides whether exact absence or an incompatible witnessed pair warrants abstention.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AnswerNegativeRule {
    #[default]
    InsufficientOnEmpty,
    ScopedAbsence,
    AbstainOnConflict,
    ScopedAbsenceOrConflict,
}

/// The driver consumes each row here and passes the resulting read outcome to finalization.
pub struct AnswerProjector<'a> {
    intent: &'a RequiredIntent,
    interpretation: InterpretationId,
    domain: ReadDomain,
    negative: AnswerNegativeRule,
    enrollment: Rc<()>,
    proofs: Scratch<AnswerProof>,
    branch_rows: Scratch<u64>,
    rows: u64,
    witnessed_conflict: bool,
    _enrollment_memory: FrontierReservation,
}

impl<'a> AnswerProjector<'a> {
    pub fn new(
        intent: &'a RequiredIntent,
        interpretation: InterpretationId,
        domain: ReadDomain,
        negative: AnswerNegativeRule,
        budget: &mut WorkBudget,
    ) -> Result<(Self, ReadDeclaration), PullError> {
        let mut branch_rows = Scratch::default();
        branch_rows.ensure(intent.alternatives().len(), budget)?;
        let mut declaration_memory =
            budget.reserve(size_of::<ReadDeclaration>() + 2 * size_of::<usize>())?;
        for plan in intent.alternatives() {
            if plan.contract().scope() != domain.scope() {
                return Err(QueryFault::ScopeMismatch.into());
            }
            budget.charge(plan.contract().occurrences().len().saturating_add(1))?;
            declaration_memory.grow(
                size_of::<RequiredBranch>() + std::mem::size_of_val(plan.contract().occurrences()),
            )?;
            branch_rows.push(0, budget)?;
        }
        let enrollment = Rc::new(());
        let declaration = ReadDeclaration::new(
            domain,
            intent
                .answer_requirements()
                .branches()
                .iter()
                .zip(intent.alternatives())
                .map(|(branch, plan)| {
                    RequiredBranch::new(branch.id(), plan.contract().occurrences().into())
                })
                .collect(),
        )
        .with_answer(Rc::clone(&enrollment), declaration_memory);
        let projector = Self {
            intent,
            interpretation,
            domain,
            negative,
            enrollment,
            proofs: Scratch::default(),
            branch_rows,
            rows: 0,
            witnessed_conflict: false,
            _enrollment_memory: budget.reserve(2 * size_of::<usize>())?,
        };
        Ok((projector, declaration))
    }

    pub fn consume(
        &mut self,
        id: BranchId,
        row: &PulledRow,
        source: &impl AnswerProofSource,
        budget: &mut WorkBudget,
    ) -> Result<RowConsumption, PullError> {
        if source.domain() != self.domain || row.row().scope() != self.domain.scope() {
            return Err(QueryFault::ScopeMismatch.into());
        }
        let branch = self
            .intent
            .answer_requirements()
            .branch(id)
            .ok_or(QueryFault::BranchContract)?;
        let mut projection = Projection::new(branch, budget)?;
        row.proof.visit_bound_groups(budget, |event, budget| {
            projection.event(event, self.domain, source, budget)
        })?;
        let [Frame::Derivation(derivation)] = &mut *projection.frames else {
            return Err(QueryFault::SourceContract.into());
        };
        let valid_empty_reduction = !branch.reduction().aggregates().is_empty()
            && branch.reduction().group().is_empty()
            && matches!(&*derivation.reductions, [group] if group.contributions.is_empty());
        if projection.open.is_some()
            || (!valid_empty_reduction
                && !covered(branch.derivation(), &projection.coordinates, budget)?)
        {
            return Err(QueryFault::SourceContract.into());
        }
        let Some(Frame::Derivation(mut derivation)) = projection.frames.pop() else {
            return Err(QueryFault::SourceContract.into());
        };
        derivation.order_groups(budget)?;
        let mut record = Scratch::default();
        let mut compare_work = 0usize;
        record.ensure(branch.values().len(), budget)?;
        for &value in branch.values() {
            budget.charge(1)?;
            compare_work = compare_work.saturating_add(match value.source() {
                AnswerValueSource::Row(var) | AnswerValueSource::EventKey { field: var, .. } => {
                    row.row().value(var).map_or(0, payload_bytes)
                }
                _ => 0,
            });
            let atom = projection.atom(value, row, budget)?;
            if let AnswerAtom::Object(object) = &atom {
                compare_work = compare_work.saturating_add(object_bytes(object));
            }
            record.push(atom, budget)?;
        }
        sort_by(&mut projection.coordinates, |left, right| {
            budget.charge(1)?;
            Ok::<_, QueryStop>(left.compare_at_pin(*right))
        })?;
        let branch_rows = &mut self.branch_rows[id.0 as usize];
        let next = branch_rows
            .checked_add(1)
            .ok_or(QueryFault::CountOverflow)?;
        let total = self.rows.checked_add(1).ok_or(QueryFault::CountOverflow)?;
        let proof = AnswerProof {
            domain: self.domain,
            interpretation: self.interpretation,
            branch: id,
            record,
            derivation,
            coordinates: projection.coordinates,
            compare_work,
            _payload: projection.payload,
        };
        let mut conflict = self.witnessed_conflict;
        if !conflict && self.intent.answer_requirements().cardinality() == AnswerCardinality::Single
        {
            if let Some(first) = self.proofs.first() {
                conflict = first.compare_record(&proof, budget)? != Ordering::Equal;
            }
        }
        self.proofs.push(proof, budget)?;
        self.witnessed_conflict = conflict;
        *branch_rows = next;
        self.rows = total;
        Ok(RowConsumption::Continue)
    }

    pub fn finish(self, outcome: ReadOutcome, budget: &mut WorkBudget) -> AnswerResolution<'a> {
        self.finish_shared(Rc::new(outcome), budget)
    }

    pub fn finish_shared(
        self,
        outcome: Rc<ReadOutcome>,
        budget: &mut WorkBudget,
    ) -> AnswerResolution<'a> {
        let cardinality = self.intent.answer_requirements().cardinality();
        let mut result = AnswerResolution {
            outcome,
            intent: self.intent,
            interpretation: self.interpretation,
            witnessed_conflict: self.witnessed_conflict,
            proofs: self.proofs,
            branch_rows: self.branch_rows,
            members: Scratch::default(),
            cardinality,
            negative: self.negative,
            fault: None,
            _enrollment_memory: self._enrollment_memory,
        };
        if !result.outcome.matches_answer(&self.enrollment)
            || result.outcome.domain() != self.domain
            || matches!(result.outcome.status(), ReadStatus::ExhaustedExact(certificate)
                if certificate.exhausted_rows() != self.rows)
        {
            result.proofs.clear();
            result.fault = Some(ResolutionFault::ReadContract);
        } else if let Err(fault) = result.select(budget) {
            result.fault = Some(fault);
        }
        result
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProofValidity {
    Validated,
    Partial,
    Unavailable,
}

/// The assembly driver reports delivery of all selected mandatory evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnswerDelivery {
    Complete,
    Pending,
    Failed(AnswerDeliveryFailure),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnswerDeliveryFailure {
    Budget(QueryStop),
    LeaseExpired,
    Revoked,
    RequiredSource,
    BundleTooWide,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnswerAmbiguity {
    Interpretation,
    Values,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolutionFault {
    ReadContract,
    WitnessMultiplicity(BranchId),
    Stopped(QueryStop),
}

impl From<QueryStop> for ResolutionFault {
    fn from(stop: QueryStop) -> Self {
        Self::Stopped(stop)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum AnswerInsufficiency<'a> {
    Execution(&'a ReadStatus),
    Resolution(ResolutionFault),
    Delivery(AnswerDelivery),
    NoMatch,
}

#[derive(Debug)]
pub enum SupportedAbstention<'a> {
    ScopedAbsence(CompleteAnswerProof<'a>),
    IncompatibleValues {
        left: &'a AnswerProof,
        right: &'a AnswerProof,
    },
}

#[derive(Debug)]
pub enum CompleteAnswer<'a> {
    Single(&'a [AnswerAtom]),
    Exists(bool),
    Set(AnswerRecords<'a>),
    Aggregate(AnswerRecords<'a>),
}

#[derive(Clone, Copy, Debug)]
pub struct CompleteAnswerProof<'a> {
    interpretation: InterpretationId,
    intent: &'a RequiredIntent,
    certificate: &'a ExhaustionCertificate,
    proofs: &'a [AnswerProof],
}

impl<'a> CompleteAnswerProof<'a> {
    pub fn interpretation(self) -> InterpretationId {
        self.interpretation
    }

    pub fn intent(self) -> &'a RequiredIntent {
        self.intent
    }

    pub fn certificate(self) -> &'a ExhaustionCertificate {
        self.certificate
    }

    pub fn proofs(self) -> &'a [AnswerProof] {
        self.proofs
    }
}

#[derive(Debug)]
pub enum AnswerDisposition<'a> {
    Complete(CompleteAnswer<'a>, CompleteAnswerProof<'a>),
    Ambiguous(AnswerAmbiguity),
    SupportedAbstention(SupportedAbstention<'a>),
    Insufficient(AnswerInsufficiency<'a>),
}

#[derive(Clone, Copy, Debug)]
pub struct AnswerRecords<'a> {
    proofs: &'a [AnswerProof],
    positions: &'a [usize],
}

impl<'a> AnswerRecords<'a> {
    pub fn iter(self) -> impl ExactSizeIterator<Item = &'a [AnswerAtom]> {
        self.positions
            .iter()
            .map(move |&index| self.proofs[index].record())
    }
}

pub struct AnswerResolution<'a> {
    outcome: Rc<ReadOutcome>,
    intent: &'a RequiredIntent,
    interpretation: InterpretationId,
    witnessed_conflict: bool,
    proofs: Scratch<AnswerProof>,
    branch_rows: Scratch<u64>,
    members: Scratch<usize>,
    cardinality: AnswerCardinality,
    negative: AnswerNegativeRule,
    fault: Option<ResolutionFault>,
    _enrollment_memory: FrontierReservation,
}

impl AnswerResolution<'_> {
    fn select(&mut self, budget: &mut WorkBudget) -> Result<(), ResolutionFault> {
        sort_by(&mut self.proofs, |left, right| left.compare(right, budget))?;
        let mut keep = 0;
        let mut examined = 0;
        let mut quota_short = None;
        while examined < self.proofs.len() {
            budget.charge(1)?;
            let member = keep;
            let mut member_end = examined + 1;
            while member_end < self.proofs.len()
                && self.proofs[examined].compare_record(&self.proofs[member_end], budget)?
                    == Ordering::Equal
            {
                member_end += 1;
            }
            let mut arm = examined;
            while arm < member_end {
                let id = self.proofs[arm].branch;
                let requirement = self
                    .intent
                    .answer_requirements()
                    .branch(id)
                    .expect("projected branch is enrolled")
                    .witnesses();
                let mut arm_end = arm + 1;
                while arm_end < member_end && self.proofs[arm_end].branch == id {
                    budget.charge(1)?;
                    arm_end += 1;
                }
                let mut kept = 0;
                for end in arm..arm_end {
                    budget.charge(1)?;
                    let choose = match requirement {
                        WitnessMultiplicity::Canonical => kept == 0,
                        WitnessMultiplicity::Corroborating(quota) => {
                            kept < quota.get()
                                && (kept == 0
                                    || self.proofs[keep - 1].compare(&self.proofs[end], budget)?
                                        != Ordering::Equal)
                        }
                        WitnessMultiplicity::All => true,
                    };
                    if choose {
                        self.proofs.swap(keep, end);
                        keep += 1;
                        kept += 1;
                    }
                }
                if matches!(requirement, WitnessMultiplicity::Corroborating(quota) if kept < quota.get())
                {
                    quota_short.get_or_insert(id);
                }
                arm = arm_end;
            }
            self.members.push(member, budget)?;
            examined = member_end;
        }
        self.proofs.truncate(keep);
        if let Some(id) = quota_short {
            return Err(ResolutionFault::WitnessMultiplicity(id));
        }
        Ok(())
    }

    pub fn proofs(&self) -> &[AnswerProof] {
        &self.proofs
    }

    /// The offsets of the first selected proof for each ordered, typed member.
    pub fn member_offsets(&self) -> &[usize] {
        &self.members
    }

    pub fn coverage(&self) -> &ReadOutcome {
        &self.outcome
    }

    /// Counts validated physical outputs, including rows later compacted by witness selection.
    pub fn branch_rows(&self, branch: BranchId) -> Option<u64> {
        self.branch_rows.get(branch.0 as usize).copied()
    }

    pub fn reduction(&self, branch: BranchId) -> Option<&ReductionRequirement> {
        self.intent
            .answer_requirements()
            .branch(branch)
            .map(AnswerBranch::reduction)
    }

    pub fn validity(&self) -> ProofValidity {
        if self.fault.is_none() && matches!(self.outcome.status(), ReadStatus::ExhaustedExact(_)) {
            ProofValidity::Validated
        } else if self.proofs.is_empty() {
            ProofValidity::Unavailable
        } else {
            ProofValidity::Partial
        }
    }

    pub fn disposition(
        &self,
        delivery: AnswerDelivery,
        budget: &WorkBudget,
    ) -> AnswerDisposition<'_> {
        self.disposition_checked(delivery, budget.check())
    }

    pub fn disposition_checked(
        &self,
        delivery: AnswerDelivery,
        live: Result<(), QueryStop>,
    ) -> AnswerDisposition<'_> {
        use AnswerDisposition::{Ambiguous, Complete, Insufficient};
        if let Err(stop) = live {
            return Insufficient(AnswerInsufficiency::Resolution(ResolutionFault::Stopped(
                stop,
            )));
        }
        if matches!(self.outcome.status(), ReadStatus::Cancelled) {
            return Insufficient(AnswerInsufficiency::Execution(self.outcome.status()));
        }
        if let Some(fault @ ResolutionFault::ReadContract) = self.fault {
            return Insufficient(AnswerInsufficiency::Resolution(fault));
        }
        if let Some(fault @ ResolutionFault::Stopped(_)) = self.fault {
            return if self.witnessed_conflict {
                Ambiguous(AnswerAmbiguity::Values)
            } else {
                Insufficient(AnswerInsufficiency::Resolution(fault))
            };
        }
        if matches!(self.outcome.status(), ReadStatus::Ambiguous) {
            return Ambiguous(AnswerAmbiguity::Interpretation);
        }
        if let (AnswerCardinality::Single, [left, right, ..]) = (self.cardinality, &*self.members) {
            if matches!(
                self.negative,
                AnswerNegativeRule::AbstainOnConflict | AnswerNegativeRule::ScopedAbsenceOrConflict
            ) && delivery == AnswerDelivery::Complete
                && self.fault.is_none()
            {
                return AnswerDisposition::SupportedAbstention(
                    SupportedAbstention::IncompatibleValues {
                        left: &self.proofs[*left],
                        right: &self.proofs[*right],
                    },
                );
            }
            return Ambiguous(AnswerAmbiguity::Values);
        }
        let ReadStatus::ExhaustedExact(certificate) = self.outcome.status() else {
            return Insufficient(AnswerInsufficiency::Execution(self.outcome.status()));
        };
        if let Some(fault) = self.fault {
            return Insufficient(AnswerInsufficiency::Resolution(fault));
        }
        if delivery != AnswerDelivery::Complete {
            return Insufficient(AnswerInsufficiency::Delivery(delivery));
        }
        let records = AnswerRecords {
            proofs: &self.proofs,
            positions: &self.members,
        };
        let proof = CompleteAnswerProof {
            interpretation: self.interpretation,
            intent: self.intent,
            certificate,
            proofs: &self.proofs,
        };
        match self.cardinality {
            AnswerCardinality::Exists => {
                Complete(CompleteAnswer::Exists(!self.members.is_empty()), proof)
            }
            AnswerCardinality::Set => Complete(CompleteAnswer::Set(records), proof),
            AnswerCardinality::Aggregate => Complete(CompleteAnswer::Aggregate(records), proof),
            AnswerCardinality::Single => match self.proofs.first() {
                Some(row) => Complete(CompleteAnswer::Single(row.record()), proof),
                None if matches!(
                    self.negative,
                    AnswerNegativeRule::ScopedAbsence | AnswerNegativeRule::ScopedAbsenceOrConflict
                ) =>
                {
                    AnswerDisposition::SupportedAbstention(SupportedAbstention::ScopedAbsence(
                        proof,
                    ))
                }
                None => Insufficient(AnswerInsufficiency::NoMatch),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{atomic::AtomicBool, Arc};
    use std::time::{Duration, Instant};

    use brain_core::time::Span;
    use brain_core::SpaceId;
    use brain_metadata::RecordStamp;
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    use crate::executor::QueryDeadline;
    use crate::plan::recall::{AnswerDeclaration, RequiredProjection};
    use crate::query::{
        execute_required_rows, AggregateExpr, Estimate, EvidenceProjection, JoinKey, JoinKind,
        OccurrenceTimePredicate, OperatorBudget, PhysicalRowPlan, ProjectedRow, Projection,
        QueryScope, ReadFailure, ReadPinIdentity, ReadRequest, ReadSource, RequiredRowSource,
        RowIdentity, RowOperator, RowPlan, RowPull, RowShape, RowSource, RowStep, ScalarType,
        TimeAxis, TimeForm, TimeRange, VersionedRow,
    };

    use super::*;

    const START: Var = Var(0);
    const ENTRY: Var = Var(1);
    const EXIT: Var = Var(2);
    const CLAIM: Var = Var(3);
    const EVENT: Var = Var(4);
    const SAID: Var = Var(5);
    const COUNT: Var = Var(6);
    const LINK: RelationOccurrence = RelationOccurrence(7);
    const TERMINAL: RelationOccurrence = RelationOccurrence(3);

    struct Fact {
        id: u8,
        endpoint: u8,
        object: StatementObject,
    }

    struct Fixture {
        domain: ReadDomain,
        facts: Vec<Fact>,
        refuse_source: Option<u8>,
        stop_at_eof: bool,
    }

    impl Fixture {
        fn new(facts: Vec<Fact>) -> Self {
            let owner = SpaceIdentity::new(
                NamespaceUuid::allocate(),
                SpaceId(uuid::Uuid::from_u128(1)),
                uuid::Uuid::from_u128(1),
            )
            .unwrap();
            let domain = ReadDomain::new(
                QueryScope::from_authorized(owner),
                ReadPinIdentity::new(17),
                Some(RecordStamp::new(20, 1, 0)),
                Some(7),
            );
            Self {
                domain,
                facts,
                refuse_source: None,
                stop_at_eof: false,
            }
        }

        fn witness(&self, occurrence: RelationOccurrence, id: u8) -> Witness {
            let version = |kind, id, recorded| VersionedRow {
                scope: self.domain.scope(),
                kind,
                id: [id; 16],
                recorded_from: RecordStamp::new(recorded, 1, 0),
            };
            Witness::new(
                occurrence,
                version(IdentityType::Claim, id, 15),
                version(IdentityType::Memory, 9, 12),
                Span::new(1, 3).unwrap(),
            )
            .unwrap()
        }
    }

    impl RowSource for Fixture {
        fn scope(&self) -> QueryScope {
            self.domain.scope()
        }

        fn open<'a>(
            &'a self,
            request: ReadRequest<'a, '_>,
            _: &mut WorkBudget,
        ) -> Result<Box<dyn RowPull + 'a>, PullError> {
            let occurrence = request.source().occurrence();
            let contract = request.contract();
            let mut cursor = 0;
            Ok(Box::new(move |budget: &mut WorkBudget| {
                budget.charge(1)?;
                let mut output = ProjectedRow::new(contract, budget)?;
                let id = if occurrence == LINK {
                    if cursor > 0 {
                        return Ok(RowStep::Exhausted);
                    }
                    output.push(&Scalar::Identity(IdentityType::Entity, [1; 16]))?;
                    output.push(&Scalar::Identity(IdentityType::Entity, [2; 16]))?;
                    1
                } else {
                    let Some(fact) = self.facts.get(cursor) else {
                        return if self.stop_at_eof {
                            Err(QueryStop::Rows.into())
                        } else {
                            Ok(RowStep::Exhausted)
                        };
                    };
                    output.push(&Scalar::Identity(IdentityType::Entity, [fact.endpoint; 16]))?;
                    output.push(&Scalar::Identity(IdentityType::Claim, [fact.id; 16]))?;
                    output.push(&Scalar::Time(TimeAxis::Event, 5))?;
                    output.push(&Scalar::said_at(-3))?;
                    fact.id
                };
                cursor += 1;
                budget.candidate()?;
                let witness = self.witness(occurrence, id);
                output.witness(witness, budget)?;
                Ok(RowStep::Row(
                    output.finish(RowIdentity::Stored(witness.row()))?,
                ))
            }))
        }
    }

    impl RequiredRowSource for Fixture {
        fn read_domain(&self) -> ReadDomain {
            self.domain
        }

        fn validate_witness(&self, _: Witness, budget: &mut WorkBudget) -> Result<(), PullError> {
            Ok(budget.charge(1)?)
        }
    }

    impl AnswerProofSource for Fixture {
        fn domain(&self) -> ReadDomain {
            self.domain
        }

        fn reopen(
            &self,
            witness: Witness,
            _: bool,
            budget: &mut WorkBudget,
            visit: impl FnOnce(AnswerWitnessImage<'_>, &mut WorkBudget) -> Result<(), PullError>,
        ) -> Result<(), PullError> {
            budget.charge(1)?;
            let id = witness.row().id[0];
            if self.refuse_source == Some(id) {
                return Err(QueryFault::InvalidVersion.into());
            }
            let link = StatementObject::Entity(brain_core::EntityId::from_bytes([2; 16]));
            let object = if witness.occurrence() == LINK {
                &link
            } else {
                &self.facts.iter().find(|fact| fact.id == id).unwrap().object
            };
            visit(
                AnswerWitnessImage::claim(
                    ClaimProofCoordinates::new(
                        PredicateId(4),
                        Polarity::Affirmed,
                        ClaimModality::Actual,
                        ValidityInterval::new(Some(7), Some(9)).unwrap(),
                        Some(5),
                    ),
                    object,
                    Some(-3),
                ),
                budget,
            )
        }
    }

    fn intent(fixture: &Fixture, cardinality: AnswerCardinality) -> RequiredIntent {
        let scope = fixture.domain.scope();
        let plan = |operator, inputs| RowPlan::new(scope, operator, inputs).unwrap();
        let scan = |id, fields| {
            plan(
                RowOperator::Scan(
                    ReadSource::new("facts", id, RowShape::new(fields).unwrap(), vec![]).unwrap(),
                ),
                vec![],
            )
        };
        let entity = ScalarType::Identity(IdentityType::Entity);
        let left = scan(
            LINK,
            vec![
                Field::required(START, entity),
                Field::required(ENTRY, entity),
            ],
        );
        let right = scan(
            TERMINAL,
            vec![
                Field::required(EXIT, entity),
                Field::required(CLAIM, ScalarType::Identity(IdentityType::Claim)),
                Field::time(EVENT, TERMINAL, TimeAxis::Event, TimeForm::Point),
                Field::time(SAID, TERMINAL, TimeAxis::SaidAt, TimeForm::Point),
            ],
        );
        let right = plan(
            RowOperator::Filter(Expr::And(Box::new([
                Expr::OccurrenceTime(
                    OccurrenceTimePredicate::new(
                        TERMINAL,
                        TimeRange::new(TimeAxis::Event, Some(5), Some(6)).unwrap(),
                        TimeForm::Point,
                    )
                    .unwrap(),
                    EVENT,
                ),
                Expr::OccurrenceTime(
                    OccurrenceTimePredicate::new(
                        TERMINAL,
                        TimeRange::said_at(Some(-3), Some(-2)).unwrap(),
                        TimeForm::Point,
                    )
                    .unwrap(),
                    SAID,
                ),
            ]))),
            vec![right],
        );
        let joined = plan(
            RowOperator::Join {
                kind: JoinKind::Inner,
                keys: Box::new([JoinKey {
                    left: ENTRY,
                    right: EXIT,
                }]),
                residual: None,
            },
            vec![left, right],
        );
        let (root, output, value, projection) = match cardinality {
            AnswerCardinality::Single | AnswerCardinality::Set => (
                joined,
                CLAIM,
                AnswerValueSource::ClaimObject {
                    occurrence: TERMINAL,
                    claim: CLAIM,
                },
                RequiredProjection::Path,
            ),
            AnswerCardinality::Exists => (
                joined,
                CLAIM,
                AnswerValueSource::Exists { witness: CLAIM },
                RequiredProjection::Path,
            ),
            AnswerCardinality::Aggregate => (
                plan(
                    RowOperator::Aggregate {
                        group: Box::new([]),
                        values: Box::new([(COUNT, AggregateExpr::Count { value: None })]),
                    },
                    vec![joined],
                ),
                COUNT,
                AnswerValueSource::Row(COUNT),
                RequiredProjection::Aggregate,
            ),
        };
        let output = plan(
            RowOperator::Project(Projection {
                values: Box::new([output]),
                premise: Box::new([]),
                evidence: EvidenceProjection::Occurrences(Box::new([LINK, TERMINAL])),
            }),
            vec![root],
        );
        RequiredIntent::checked(
            projection,
            cardinality,
            vec![(
                output,
                AnswerDeclaration {
                    values: vec![value],
                    roles: vec![
                        (LINK, AnswerRole::Subject, START),
                        (TERMINAL, AnswerRole::Entry, EXIT),
                    ],
                    sources: vec![
                        (LINK, SourceRequirement::CitingExcerpt),
                        (TERMINAL, SourceRequirement::CitingSource),
                    ],
                    premise: None,
                    witnesses: WitnessMultiplicity::All,
                },
            )],
        )
        .unwrap()
    }

    fn physical(plan: &RowPlan) -> PhysicalRowPlan {
        PhysicalRowPlan::new(
            plan.contract().scope(),
            plan.operator().clone(),
            plan.inputs().iter().map(physical).collect(),
            OperatorBudget::default(),
            Estimate::Unknown,
        )
        .unwrap()
    }

    fn read<'a>(
        fixture: &Fixture,
        intent: &'a RequiredIntent,
        budget: &mut WorkBudget,
    ) -> AnswerResolution<'a> {
        let (mut projector, declaration) = AnswerProjector::new(
            intent,
            InterpretationId::new(2),
            fixture.domain,
            AnswerNegativeRule::ScopedAbsence,
            budget,
        )
        .unwrap();
        let plan = physical(&intent.alternatives()[0]);
        let outcome = execute_required_rows(
            declaration,
            budget,
            |_| Ok(SourceRef(fixture)),
            |_, _| Ok(&plan),
            |branch, row, budget| {
                projector
                    .consume(branch, &row, fixture, budget)
                    .map_err(ReadFailure::from)
            },
        );
        projector.finish(outcome, budget)
    }

    struct SourceRef<'a>(&'a Fixture);

    impl RowSource for SourceRef<'_> {
        fn scope(&self) -> QueryScope {
            self.0.scope()
        }

        fn open<'a>(
            &'a self,
            request: ReadRequest<'a, '_>,
            budget: &mut WorkBudget,
        ) -> Result<Box<dyn RowPull + 'a>, PullError> {
            self.0.open(request, budget)
        }
    }

    impl RequiredRowSource for SourceRef<'_> {
        fn read_domain(&self) -> ReadDomain {
            self.0.read_domain()
        }

        fn validate_witness(
            &self,
            witness: Witness,
            budget: &mut WorkBudget,
        ) -> Result<(), PullError> {
            self.0.validate_witness(witness, budget)
        }
    }

    fn grant() -> WorkBudget {
        WorkBudget::new(
            1_000,
            60_000,
            1 << 20,
            QueryDeadline::new(
                Instant::now() + Duration::from_secs(30),
                Arc::new(AtomicBool::new(false)),
            ),
        )
        .unwrap()
    }

    #[test]
    fn answer_proofs_preserve_typed_values_roles_and_time_axes() {
        for object in [
            StatementObject::Value(StatementValue::Integer(11)),
            StatementObject::Value(StatementValue::Text("11".into())),
            StatementObject::Value(StatementValue::Bool(false)),
            StatementObject::Value(StatementValue::UnixNanos(11)),
            StatementObject::Entity(brain_core::EntityId::from_bytes([11; 16])),
        ] {
            let fixture = Fixture::new(vec![Fact {
                id: 2,
                endpoint: 2,
                object: object.clone(),
            }]);
            let bound = intent(&fixture, AnswerCardinality::Single);
            let mut budget = grant();
            let resolution = read(&fixture, &bound, &mut budget);
            assert!(
                matches!(
                    resolution.disposition(AnswerDelivery::Complete, &budget),
                    AnswerDisposition::Complete(CompleteAnswer::Single([AnswerAtom::Object(value)]), _) if value == &object
                ),
                "{:?}",
                resolution.coverage()
            );
            assert!(matches!(
                resolution.disposition(AnswerDelivery::Pending, &budget),
                AnswerDisposition::Insufficient(AnswerInsufficiency::Delivery(
                    AnswerDelivery::Pending
                ))
            ));
            let proof = &resolution.proofs()[0];
            let [link, terminal] = proof.derivation().occurrences() else {
                panic!("joined proof");
            };
            assert_eq!((link.id(), terminal.id()), (LINK, TERMINAL));
            assert!(link.roles().contains(&(
                AnswerRole::Subject,
                Scalar::Identity(IdentityType::Entity, [1; 16])
            )));
            assert!(terminal.roles().contains(&(
                AnswerRole::Entry,
                Scalar::Identity(IdentityType::Entity, [2; 16])
            )));
            assert!(terminal
                .roles()
                .contains(&(AnswerRole::Field(SAID), Scalar::said_at(-3))));
            assert_eq!(
                link.witnesses()[0].coordinate().source(),
                terminal.witnesses()[0].coordinate().source()
            );
            let witness = terminal.witnesses()[0];
            assert_eq!(witness.said_at(), Some(-3));
            assert_eq!(witness.claim().unwrap().event_at(), Some(5));
            assert!(witness.claim().unwrap().valid().holds_at(7));
            assert!(!witness.claim().unwrap().valid().holds_at(9));
            assert_eq!(witness.coordinate().row().recorded_from.recorded_at(), 15);
        }

        let fixture = Fixture::new(vec![Fact {
            id: 2,
            endpoint: 3,
            object: StatementObject::Value(StatementValue::Integer(11)),
        }]);
        let mut budget = grant();
        let bound = intent(&fixture, AnswerCardinality::Single);
        let result = read(&fixture, &bound, &mut budget);
        assert!(matches!(
            result.disposition(AnswerDelivery::Complete, &budget),
            AnswerDisposition::SupportedAbstention(SupportedAbstention::ScopedAbsence(proof))
                if proof.certificate().exhausted_rows() == 0
        ));
        let bound = intent(&fixture, AnswerCardinality::Exists);
        let result = read(&fixture, &bound, &mut budget);
        assert!(matches!(
            result.disposition(AnswerDelivery::Complete, &budget),
            AnswerDisposition::Complete(CompleteAnswer::Exists(false), _)
        ));
        let bound = intent(&fixture, AnswerCardinality::Aggregate);
        let result = read(&fixture, &bound, &mut budget);
        let AnswerDisposition::Complete(CompleteAnswer::Aggregate(records), _) =
            result.disposition(AnswerDelivery::Complete, &budget)
        else {
            panic!("{:?}", result.coverage());
        };
        assert_eq!(
            records.iter().next(),
            Some(&[AnswerAtom::Scalar(Scalar::Unsigned(0))][..])
        );
        assert!(result.proofs()[0].derivation().reductions()[0]
            .contributions()
            .is_empty());

        let mut fixture = Fixture::new(vec![
            Fact {
                id: 2,
                endpoint: 2,
                object: StatementObject::Value(StatementValue::Integer(11)),
            },
            Fact {
                id: 3,
                endpoint: 2,
                object: StatementObject::Value(StatementValue::Text("11".into())),
            },
            Fact {
                id: 4,
                endpoint: 2,
                object: StatementObject::Value(StatementValue::Integer(11)),
            },
        ]);
        let bound = intent(&fixture, AnswerCardinality::Set);
        let result = read(&fixture, &bound, &mut budget);
        let AnswerDisposition::Complete(CompleteAnswer::Set(records), _) =
            result.disposition(AnswerDelivery::Complete, &budget)
        else {
            panic!("{:?}", result.coverage());
        };
        assert_eq!(records.iter().len(), 2);
        assert_eq!(result.proofs().len(), 3);
        let bound = intent(&fixture, AnswerCardinality::Single);
        fixture.stop_at_eof = true;
        let result = read(&fixture, &bound, &mut budget);
        assert!(matches!(
            result.coverage().status(),
            ReadStatus::Incomplete(_)
        ));
        assert!(matches!(
            result.disposition(AnswerDelivery::Complete, &budget),
            AnswerDisposition::Ambiguous(AnswerAmbiguity::Values)
        ));
        fixture.stop_at_eof = false;
        fixture.refuse_source = Some(3);
        let result = read(&fixture, &bound, &mut budget);
        assert!(matches!(
            result.disposition(AnswerDelivery::Complete, &budget),
            AnswerDisposition::Insufficient(AnswerInsufficiency::Execution(ReadStatus::Faulted(_)))
        ));
    }
}
