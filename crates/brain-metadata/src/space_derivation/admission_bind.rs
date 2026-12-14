use brain_core::nodes::assertion::{
    Assertion, AssertionError, AssertionLiteral, AssertionTime, EntityProvenance, Predicate,
    SlotCitation, SlotRole, SlotValue, Slots, SourceRole, MAX_SLOT_SPAN_BYTES,
};
use brain_core::nodes::assertion_derivation::{
    AdmissionReason, AssertionCandidate, AssertionPredicateDef, AssertionRole, CandidatePredicate,
    CandidateSlot, CitationRef, DetectedSpan, DowngradeReason, QuantityInputError,
    RoleMultiplicity, RoleValueKind, ScalarKind, SlotDowngrade, SpanId, VerifiedCitation,
    MAX_SLOT_DOWNGRADES,
};
use brain_core::nodes::source_context::{SourceContext, SourceDocument, SourceIdentity};
use brain_core::time::{CivilDateTime, Span};
use brain_core::{EntityId, EntityTypeId, PredicateId};

use crate::assertion_ports::AdmissionInput;

pub enum EntityEvidence<'a> {
    Finding(&'a DetectedSpan),
    Speaker(&'a SourceIdentity),
    Listener(&'a SourceIdentity),
    Document(&'a SourceDocument),
}

/// All lookups use the admission input's exact space and pinned schema generation.
pub trait AdmissionResolver {
    /// Returns the declaration identified by a canonical spelling or alias.
    fn resolve_predicate(&self, surface: &str) -> Option<PredicateId>;

    /// Returns a canonical inverse and the destination of each original role, if oriented elsewhere.
    fn inverse(&self, id: PredicateId) -> Option<(PredicateId, &[SlotRole])>;

    /// Returns the active schema's entity type binding for this source role.
    fn source_type(&self, role: SourceRole) -> Option<EntityTypeId>;

    /// Resolves a typed identity without publishing mutations.
    fn resolve_entity(
        &self,
        entity_type: EntityTypeId,
        evidence: EntityEvidence<'_>,
    ) -> Option<EntityId>;
}

#[derive(Debug)]
pub struct BoundCandidate {
    assertion: Assertion,
    downgrades: Box<[SlotDowngrade]>,
}

impl BoundCandidate {
    pub const fn assertion(&self) -> &Assertion {
        &self.assertion
    }

    pub fn into_parts(self) -> (Assertion, Box<[SlotDowngrade]>) {
        (self.assertion, self.downgrades)
    }
}

pub struct AdmissionBindings<'a> {
    input: &'a AdmissionInput<'a>,
    resolver: &'a dyn AdmissionResolver,
}

struct PredicateBinding<'a> {
    declared: &'a AssertionPredicateDef,
    canonical_id: PredicateId,
    destinations: Option<&'a [SlotRole]>,
}

enum BoundSlot {
    Value(SlotValue),
    Downgraded {
        value: SlotValue,
        reason: DowngradeReason,
        fits_role: bool,
    },
}

impl<'a> AdmissionBindings<'a> {
    pub const fn new(input: &'a AdmissionInput<'a>, resolver: &'a dyn AdmissionResolver) -> Self {
        Self { input, resolver }
    }

    pub fn bind_candidate(
        &self,
        ordinal: u32,
        candidate: &AssertionCandidate,
        time: AssertionTime,
    ) -> Result<BoundCandidate, AdmissionReason> {
        let (surface, binding) = self.bind_predicate(candidate)?;
        let mut predicate = binding
            .as_ref()
            .map_or(Predicate::Unresolved { surface }, |binding| {
                Predicate::Canonical(binding.canonical_id)
            });
        let evidence = candidate
            .evidence()
            .iter()
            .map(|&citation| self.citation(citation).map(VerifiedCitation::span))
            .collect::<Result<Vec<_>, _>>()?;
        let quantities = candidate
            .quantities()
            .iter()
            .map(|quantity| {
                quantity
                    .verify(self.input.findings(), self.input.text())
                    .map_err(|err| match err {
                        QuantityInputError::Citation(_) => AdmissionReason::InvalidCitation,
                        QuantityInputError::Quantity(err) => assertion_refusal(err),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let reporter = candidate
            .reporter()
            .map(|value| match self.bind_slot(value, None)? {
                BoundSlot::Value(value) => Ok(value),
                BoundSlot::Downgraded { .. } => Err(AdmissionReason::IncompatibleValue),
            })
            .transpose()?;

        let mut values = Vec::with_capacity(candidate.roles().len());
        let mut downgrades = Vec::new();
        for slot in candidate.roles() {
            let original = usize::from(slot.role.ordinal());
            let role = binding
                .as_ref()
                .map(|binding| &binding.declared.roles[original]);
            let destination = binding
                .as_ref()
                .and_then(|binding| binding.destinations)
                .map_or(slot.role, |destinations| destinations[original]);
            let value = match self.bind_slot(&slot.value, role)? {
                BoundSlot::Value(value) => value,
                BoundSlot::Downgraded {
                    value,
                    reason,
                    fits_role,
                } => {
                    if downgrades.len() == MAX_SLOT_DOWNGRADES {
                        return Err(AdmissionReason::InvalidAssertion);
                    }
                    downgrades.push(SlotDowngrade {
                        ordinal,
                        role: destination,
                        reason,
                    });
                    if !fits_role {
                        predicate = Predicate::Unresolved { surface };
                    }
                    value
                }
            };
            values.push((destination, value));
        }
        if binding
            .as_ref()
            .is_some_and(|binding| binding.destinations.is_some())
        {
            values.sort_unstable_by_key(|(role, _)| *role);
            downgrades.sort_unstable_by_key(|downgrade| downgrade.role);
        }
        let slots = Slots::new(values, quantities).map_err(assertion_refusal)?;
        let assertion = Assertion::new(
            self.input.key().memory_id(),
            ordinal,
            evidence,
            reporter,
            predicate,
            candidate.fact_type(),
            slots,
            candidate.polarity(),
            candidate.modality(),
            time,
            self.input.text(),
        )
        .map_err(assertion_refusal)?;
        Ok(BoundCandidate {
            assertion,
            downgrades: downgrades.into_boxed_slice(),
        })
    }

    fn bind_predicate(
        &self,
        candidate: &AssertionCandidate,
    ) -> Result<(Span, Option<PredicateBinding<'_>>), AdmissionReason> {
        let (id, surface) = match candidate.predicate() {
            CandidatePredicate::Declared { id, surface } => (id, surface),
            CandidatePredicate::Unresolved { surface } => return Ok((surface, None)),
        };
        let quote = self.citation(CitationRef::Text(surface))?;
        let schema = self.input.schema();
        let declared = schema
            .predicate(id)
            .ok_or(AdmissionReason::InvalidReference)?;
        if !declared.fact_types.contains(&candidate.fact_type()) {
            return Err(AdmissionReason::InvalidRoleShape);
        }
        let mut supplied = candidate.roles().iter().peekable();
        for (ordinal, role) in declared.roles.iter().enumerate() {
            if supplied
                .next_if(|slot| usize::from(slot.role.ordinal()) == ordinal)
                .is_none()
                && role.multiplicity == RoleMultiplicity::Required
            {
                return Err(AdmissionReason::InvalidRoleShape);
            }
        }
        if supplied.next().is_some() {
            return Err(AdmissionReason::InvalidRoleShape);
        }
        let (canonical_id, destinations) =
            if let Some((inverse, destinations)) = self.resolver.inverse(id) {
                let canonical = schema
                    .predicate(inverse)
                    .ok_or(AdmissionReason::InvalidReference)?;
                validate_inverse(declared, canonical, destinations, candidate)?;
                (inverse, Some(destinations))
            } else {
                (id, None)
            };
        if let Some(matched) = self.resolver.resolve_predicate(quote.text()) {
            let matched_canonical = self.resolver.inverse(matched).map_or(matched, |(id, _)| id);
            if schema.predicate(matched).is_none() || matched_canonical != canonical_id {
                return Err(AdmissionReason::InvalidReference);
            }
        }
        Ok((
            surface,
            Some(PredicateBinding {
                declared,
                canonical_id,
                destinations,
            }),
        ))
    }

    fn bind_slot(
        &self,
        candidate: &CandidateSlot,
        role: Option<&AssertionRole>,
    ) -> Result<BoundSlot, AdmissionReason> {
        let value = match *candidate {
            CandidateSlot::SpanId(id) => return self.bind_finding(id, role),
            CandidateSlot::Literal { citation, value } => {
                let quote = self.citation(citation)?;
                if !matches_literal(role, value, quote.text()) {
                    return Err(AdmissionReason::IncompatibleValue);
                }
                cited_literal(quote.span(), value)
            }
            CandidateSlot::Unresolved { citation } => {
                if role.is_some() {
                    return Err(AdmissionReason::IncompatibleValue);
                }
                SlotValue::Unresolved {
                    span: self.citation(citation)?.span(),
                }
            }
            CandidateSlot::SourceRole(source_role) => {
                let evidence = self
                    .input
                    .source_context()
                    .and_then(|source| source_evidence(source, source_role))
                    .ok_or(AdmissionReason::InvalidReference)?;
                let entity_type = self
                    .resolver
                    .source_type(source_role)
                    .filter(|&entity_type| matches_entity(role, entity_type))
                    .ok_or(AdmissionReason::IncompatibleValue)?;
                let id = self
                    .resolver
                    .resolve_entity(entity_type, evidence)
                    .ok_or(AdmissionReason::IncompatibleValue)?;
                SlotValue::Entity {
                    id,
                    provenance: EntityProvenance::SourceRole(source_role),
                }
            }
        };
        Ok(BoundSlot::Value(value))
    }

    fn bind_finding(
        &self,
        id: SpanId,
        role: Option<&AssertionRole>,
    ) -> Result<BoundSlot, AdmissionReason> {
        let quote = self.citation(CitationRef::Finding(id))?;
        let finding = quote.finding().ok_or(AdmissionReason::InvalidCitation)?;
        let label = self
            .input
            .schema()
            .detection_labels()
            .get(finding.label)
            .ok_or(AdmissionReason::InvalidReference)?;
        let span = quote.span();
        if quote.text().len() > MAX_SLOT_SPAN_BYTES {
            return Err(AdmissionReason::InvalidAssertion);
        }
        let has_text = !quote.text().trim().is_empty();
        let fits_role = has_text && matches_literal(role, AssertionLiteral::Text, quote.text());
        let reason = match label.entity_type.filter(|_| has_text) {
            Some(entity_type) if matches_entity(role, entity_type) => {
                if let Some(id) = self
                    .resolver
                    .resolve_entity(entity_type, EntityEvidence::Finding(finding))
                {
                    return Ok(BoundSlot::Value(SlotValue::Entity {
                        id,
                        provenance: EntityProvenance::Span(span),
                    }));
                }
                DowngradeReason::UnresolvedEntity
            }
            Some(_) if fits_role => DowngradeReason::IncompatibleEntityEvidence,
            Some(_) => return Err(AdmissionReason::IncompatibleValue),
            None if fits_role || accepts_entity(role) => DowngradeReason::MissingEntityEvidence,
            None => return Err(AdmissionReason::IncompatibleValue),
        };
        let value = if has_text {
            cited_literal(span, AssertionLiteral::Text)
        } else {
            SlotValue::Unresolved { span }
        };
        Ok(BoundSlot::Downgraded {
            value,
            reason,
            fits_role,
        })
    }

    fn citation(&self, citation: CitationRef) -> Result<VerifiedCitation<'a>, AdmissionReason> {
        citation
            .verify(self.input.findings(), self.input.text())
            .map_err(|_| AdmissionReason::InvalidCitation)
    }
}

fn validate_inverse(
    declared: &AssertionPredicateDef,
    canonical: &AssertionPredicateDef,
    destinations: &[SlotRole],
    candidate: &AssertionCandidate,
) -> Result<(), AdmissionReason> {
    if destinations.len() != declared.roles.len()
        || destinations.len() != canonical.roles.len()
        || !canonical.fact_types.contains(&candidate.fact_type())
    {
        return Err(AdmissionReason::InvalidRoleShape);
    }
    let mut used = vec![false; destinations.len()];
    for (role, destination) in declared.roles.iter().zip(destinations) {
        let index = usize::from(destination.ordinal());
        let target = canonical
            .roles
            .get(index)
            .ok_or(AdmissionReason::InvalidRoleShape)?;
        if std::mem::replace(&mut used[index], true)
            || role.multiplicity != target.multiplicity
            || role.value_kinds.len() != target.value_kinds.len()
            || !role
                .value_kinds
                .iter()
                .all(|kind| target.value_kinds.contains(kind))
        {
            return Err(AdmissionReason::InvalidRoleShape);
        }
    }
    if let (Some(original), Some(inverse)) = (declared.relation, canonical.relation) {
        if destinations[usize::from(original.from_role.ordinal())] != inverse.to_role
            || destinations[usize::from(original.to_role.ordinal())] != inverse.from_role
        {
            return Err(AdmissionReason::InvalidRoleShape);
        }
    }
    Ok(())
}

fn source_evidence(source: &SourceContext, role: SourceRole) -> Option<EntityEvidence<'_>> {
    match role {
        SourceRole::Speaker => source.speaker().map(EntityEvidence::Speaker),
        SourceRole::Listener => source.listener().map(EntityEvidence::Listener),
        SourceRole::Document => source.document().map(EntityEvidence::Document),
    }
}

fn cited_literal(span: Span, value: AssertionLiteral) -> SlotValue {
    SlotValue::Literal {
        value,
        citation: SlotCitation::Span(span),
    }
}

fn matches_entity(role: Option<&AssertionRole>, entity_type: EntityTypeId) -> bool {
    role.is_none_or(|role| {
        role.value_kinds
            .contains(&RoleValueKind::Entity(entity_type))
    })
}

fn accepts_entity(role: Option<&AssertionRole>) -> bool {
    role.is_none_or(|role| {
        role.value_kinds
            .iter()
            .any(|kind| matches!(kind, RoleValueKind::Entity(_)))
    })
}

fn matches_literal(role: Option<&AssertionRole>, value: AssertionLiteral, quote: &str) -> bool {
    role.is_none_or(|role| {
        role.value_kinds.iter().any(|kind| match (kind, value) {
            (RoleValueKind::Scalar(ScalarKind::Text), AssertionLiteral::Text)
            | (
                RoleValueKind::Scalar(ScalarKind::Number),
                AssertionLiteral::Integer(_) | AssertionLiteral::Float(_),
            )
            | (RoleValueKind::Scalar(ScalarKind::Bool), AssertionLiteral::Bool(_))
            | (RoleValueKind::Scalar(ScalarKind::Timestamp), AssertionLiteral::Integer(_)) => true,
            (RoleValueKind::Scalar(ScalarKind::Date), AssertionLiteral::Text) => {
                is_civil_date(quote)
            }
            (RoleValueKind::Enum(variants), AssertionLiteral::Text) => {
                variants.iter().any(|variant| variant.as_ref() == quote)
            }
            _ => false,
        })
    })
}

fn is_civil_date(text: &str) -> bool {
    let [a, b, c, d, b'-', e, f, b'-', g, h] = text.as_bytes() else {
        return false;
    };
    [a, b, c, d, e, f, g, h].into_iter().all(u8::is_ascii_digit)
        && CivilDateTime::new(
            text[..4].parse().expect("four decimal digits"),
            text[5..7].parse().expect("two decimal digits"),
            text[8..].parse().expect("two decimal digits"),
            0,
            0,
            0,
            0,
        )
        .is_ok()
}

fn assertion_refusal(error: AssertionError) -> AdmissionReason {
    match error {
        AssertionError::Citation { .. } | AssertionError::TextCitation => {
            AdmissionReason::InvalidCitation
        }
        AssertionError::SlotOrder => AdmissionReason::InvalidRoleShape,
        AssertionError::NonFiniteLiteral => AdmissionReason::IncompatibleValue,
        _ => AdmissionReason::InvalidAssertion,
    }
}
