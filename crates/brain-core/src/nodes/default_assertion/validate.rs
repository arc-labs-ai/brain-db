use std::collections::HashSet;

use crate::nodes::assertion_derivation::{SchemaGenerationId, MAX_DERIVATION_CANDIDATES};
use crate::time::{Span, SpanError};

use super::{
    Assertion, AssertionKind, AssertionParts, AssertionTime, AssertionTimeError, Attribution,
    AttributionAgent, Circumstance, Citation, CitedValue, Fallback, Link, Modality, Polarity,
    Predicate, PredicateResolution, Recurrence, Role, StateProperty, StructuralSlot, Value,
    ValueError,
};

const MAX_TEXT_BYTES: usize = 4096;
const MAX_LABEL_BYTES: usize = 256;
const MAX_FILLERS: usize = 4096;
const MAX_ATTRIBUTION: usize = 16;
const MAX_LINKS: usize = 32;

#[derive(Debug, thiserror::Error)]
pub enum AssertionError {
    #[error("assertion local identity must be nonzero")]
    ZeroIdentity,
    #[error("assertion local identity {0} occurs more than once in the set")]
    DuplicateIdentity(u32),
    #[error("{0} must contain text")]
    EmptyText(&'static str),
    #[error("{field} exceeds its limit of {limit}")]
    Limit { field: &'static str, limit: usize },
    #[error("invalid {field} citation")]
    Citation {
        field: &'static str,
        #[source]
        source: SpanError,
    },
    #[error("predicate resolution must match the assertion fallback level")]
    FallbackPredicate,
    #[error("invalid predicate citation")]
    Predicate(#[source] ValueError),
    #[error("an unstructured assertion requires literal content and may only name about entities and source time")]
    UnstructuredShape,
    #[error("about is reserved for unstructured assertions")]
    StructuredAbout,
    #[error("{0:?} has an unsupported value kind")]
    SlotKind(StructuralSlot),
    #[error("{0:?} accepts at most one filler")]
    SlotCardinality(StructuralSlot),
    #[error("invalid {slot:?} value")]
    SlotValue {
        slot: StructuralSlot,
        #[source]
        source: ValueError,
    },
    #[error("the time quote must use the filler citation")]
    TimeCitation,
    #[error("invalid assertion time citation")]
    Time(#[source] AssertionTimeError),
    #[error("a stated property requires a predicate")]
    PropertyWithoutPredicate,
}

impl Assertion {
    pub fn set_nested(&mut self, nested: bool) {
        self.parts.nested = nested;
    }

    pub fn new(parts: AssertionParts, memory_text: &str) -> Result<Self, AssertionError> {
        if parts.id == 0 {
            return Err(AssertionError::ZeroIdentity);
        }
        check_text(&parts.text, "assertion text", MAX_TEXT_BYTES)?;
        check_citation(parts.span, "assertion span", memory_text)?;
        check_limit(
            parts.roles.len().saturating_add(parts.circumstances.len()),
            "slot fillers",
            MAX_FILLERS,
        )?;
        check_limit(
            parts.attribution.len(),
            "attribution steps",
            MAX_ATTRIBUTION,
        )?;
        check_limit(parts.links.len(), "assertion links", MAX_LINKS)?;
        check_fallback(&parts)?;
        if parts.property.is_some() && parts.predicate.is_none() {
            return Err(AssertionError::PropertyWithoutPredicate);
        }
        if let Some(predicate) = &parts.predicate {
            predicate
                .validate_for_text(memory_text)
                .map_err(AssertionError::Predicate)?;
        }
        check_slots(&parts, memory_text)?;
        for step in &parts.attribution {
            if let AttributionAgent::Literal(text) = &step.agent {
                check_text(text, "attribution agent", MAX_TEXT_BYTES)?;
            }
            if let Some(span) = step.span {
                check_citation(span, "attribution span", memory_text)?;
            }
        }
        Ok(Self { parts })
    }

    /// An assertion set contains at most one row for each local identity.
    pub fn validate_identities(assertions: &[Self]) -> Result<(), AssertionError> {
        check_limit(assertions.len(), "assertions", MAX_DERIVATION_CANDIDATES)?;
        let mut ids = HashSet::with_capacity(assertions.len());
        for assertion in assertions {
            if !ids.insert(assertion.id()) {
                return Err(AssertionError::DuplicateIdentity(assertion.id()));
            }
        }
        Ok(())
    }

    #[must_use]
    pub const fn id(&self) -> u32 {
        self.parts.id
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.parts.text
    }

    #[must_use]
    pub const fn span(&self) -> Span {
        self.parts.span
    }

    #[must_use]
    pub const fn kind(&self) -> AssertionKind {
        self.parts.kind
    }

    #[must_use]
    pub const fn predicate(&self) -> Option<&Predicate> {
        self.parts.predicate.as_ref()
    }

    #[must_use]
    pub fn roles(&self) -> &[Role] {
        &self.parts.roles
    }

    #[must_use]
    pub fn circumstances(&self) -> &[Circumstance] {
        &self.parts.circumstances
    }

    #[must_use]
    pub fn time(&self) -> Option<&AssertionTime> {
        self.circumstances()
            .iter()
            .find_map(|circumstance| match circumstance {
                Circumstance::Time(CitedValue {
                    value: Value::Time(time),
                    ..
                }) => Some(time.as_ref()),
                _ => None,
            })
    }

    #[must_use]
    pub const fn polarity(&self) -> Polarity {
        self.parts.polarity
    }

    #[must_use]
    pub const fn modality(&self) -> Modality {
        self.parts.modality
    }

    #[must_use]
    pub const fn recurrence(&self) -> Recurrence {
        self.parts.recurrence
    }

    /// The property of the subject whose value the object states, if any.
    #[must_use]
    pub const fn property(&self) -> Option<&StateProperty> {
        self.parts.property.as_ref()
    }

    #[must_use]
    pub fn attribution(&self) -> &[Attribution] {
        &self.parts.attribution
    }

    #[must_use]
    pub fn links(&self) -> &[Link] {
        &self.parts.links
    }

    /// A nested assertion cannot be published as a standalone fact.
    #[must_use]
    pub const fn nested(&self) -> bool {
        self.parts.nested
    }

    #[must_use]
    pub const fn schema_generation(&self) -> SchemaGenerationId {
        self.parts.schema_generation
    }

    #[must_use]
    pub const fn fallback(&self) -> &Fallback {
        &self.parts.fallback
    }
}

impl Role {
    #[must_use]
    pub const fn slot(&self) -> StructuralSlot {
        match self {
            Self::Subject(_) => StructuralSlot::Subject,
            Self::Object(_) => StructuralSlot::Object,
            Self::Recipient(_) => StructuralSlot::Recipient,
            Self::Participant(_) => StructuralSlot::Participant,
            Self::Content { .. } => StructuralSlot::Content,
            Self::Origin(_) => StructuralSlot::Origin,
            Self::Destination(_) => StructuralSlot::Destination,
            Self::Qualifier { .. } => StructuralSlot::Qualifiers,
            Self::About(_) => StructuralSlot::About,
        }
    }

    #[must_use]
    pub const fn filler(&self) -> &CitedValue {
        match self {
            Self::Subject(value)
            | Self::Object(value)
            | Self::Recipient(value)
            | Self::Participant(value)
            | Self::Content { value, .. }
            | Self::Origin(value)
            | Self::Destination(value)
            | Self::Qualifier { value, .. }
            | Self::About(value) => value,
        }
    }
}

impl Circumstance {
    #[must_use]
    pub const fn slot(&self) -> StructuralSlot {
        match self {
            Self::Location(_) => StructuralSlot::Location,
            Self::Time(_) => StructuralSlot::Time,
            Self::Reason { .. } => StructuralSlot::Reason,
            Self::Manner(_) => StructuralSlot::Manner,
            Self::Condition(_) => StructuralSlot::Condition,
            Self::Quantity(_) => StructuralSlot::Quantity,
        }
    }

    #[must_use]
    pub const fn filler(&self) -> &CitedValue {
        match self {
            Self::Location(value)
            | Self::Time(value)
            | Self::Reason { value, .. }
            | Self::Manner(value)
            | Self::Condition(value)
            | Self::Quantity(value) => value,
        }
    }
}

impl StructuralSlot {
    #[must_use]
    pub const fn embeds_proposition(self) -> bool {
        matches!(self, Self::Content | Self::Condition | Self::Reason)
    }

    /// Whether a proposition filling this slot is asserted only through its parent.
    ///
    /// Content is what someone says, believes, wants or asks, and a condition is when the
    /// parent applies; neither is stated as fact. A reason the speaker gives is.
    #[must_use]
    pub const fn suspends_assertion(self) -> bool {
        matches!(self, Self::Content | Self::Condition)
    }

    #[must_use]
    pub const fn allows(self, value: &Value) -> bool {
        use Value::{Assertion, Entity, Literal, Quantity, Time};

        match self {
            Self::Subject => matches!(value, Entity { .. } | Literal(_) | Assertion(_)),
            Self::Object => matches!(
                value,
                Entity { .. } | Literal(_) | Quantity(_) | Assertion(_)
            ),
            Self::Recipient | Self::Participant | Self::Location => {
                matches!(value, Entity { .. } | Literal(_))
            }
            Self::Content | Self::Reason | Self::Condition => {
                matches!(value, Assertion(_) | Literal(_))
            }
            Self::Origin | Self::Destination => {
                matches!(value, Entity { .. } | Literal(_) | Quantity(_))
            }
            Self::Qualifiers => true,
            Self::About => matches!(value, Entity { .. }),
            Self::Time => matches!(value, Time(_)),
            Self::Manner => matches!(value, Literal(_)),
            Self::Quantity => matches!(value, Quantity(_)),
        }
    }

    #[must_use]
    pub const fn is_single(self) -> bool {
        matches!(
            self,
            Self::Content | Self::Origin | Self::Destination | Self::Time
        )
    }
}

fn check_fallback(parts: &AssertionParts) -> Result<(), AssertionError> {
    let resolution = parts.predicate.as_ref().map(Predicate::resolution);
    match (&parts.fallback, resolution) {
        (Fallback::Declared, Some(PredicateResolution::Declared(_)))
        | (Fallback::Open, Some(PredicateResolution::Open)) => {
            if parts
                .roles
                .iter()
                .any(|role| matches!(role, Role::About(_)))
            {
                return Err(AssertionError::StructuredAbout);
            }
        }
        (Fallback::Unstructured { .. }, None) => {
            let mut has_content = false;
            for role in &parts.roles {
                match role {
                    Role::About(_) => {}
                    Role::Content {
                        value:
                            CitedValue {
                                value: Value::Literal(_),
                                ..
                            },
                        question: None,
                    } => {
                        has_content = true;
                    }
                    _ => return Err(AssertionError::UnstructuredShape),
                }
            }
            if !has_content || !parts.circumstances.is_empty() {
                return Err(AssertionError::UnstructuredShape);
            }
        }
        _ => return Err(AssertionError::FallbackPredicate),
    }
    Ok(())
}

fn check_slots(parts: &AssertionParts, memory_text: &str) -> Result<(), AssertionError> {
    for role in &parts.roles {
        if let Role::Qualifier { label, .. } = role {
            check_text(label, "qualifier label", MAX_LABEL_BYTES)?;
        }
    }

    let slots = parts
        .roles
        .iter()
        .map(|role| (role.slot(), role.filler()))
        .chain(
            parts
                .circumstances
                .iter()
                .map(|circumstance| (circumstance.slot(), circumstance.filler())),
        );
    let mut filled = [false; StructuralSlot::Quantity as usize + 1];
    for (slot, filler) in slots {
        if slot.is_single()
            && !(slot.embeds_proposition() && matches!(filler.value, Value::Assertion(_)))
            && std::mem::replace(&mut filled[slot as usize], true)
        {
            return Err(AssertionError::SlotCardinality(slot));
        }
        if !slot.allows(&filler.value) {
            return Err(AssertionError::SlotKind(slot));
        }
        filler
            .validate_for_text(memory_text)
            .map_err(|source| AssertionError::SlotValue { slot, source })?;
        if let Value::Time(time) = &filler.value {
            if time
                .span()
                .is_some_and(|span| filler.citation != Citation::Span(span))
            {
                return Err(AssertionError::TimeCitation);
            }
            time.validate_for_text(memory_text)
                .map_err(AssertionError::Time)?;
        }
    }
    Ok(())
}

fn check_text(text: &str, field: &'static str, limit: usize) -> Result<(), AssertionError> {
    check_limit(text.len(), field, limit)?;
    if text.trim().is_empty() {
        return Err(AssertionError::EmptyText(field));
    }
    Ok(())
}

fn check_limit(count: usize, field: &'static str, limit: usize) -> Result<(), AssertionError> {
    if count > limit {
        return Err(AssertionError::Limit { field, limit });
    }
    Ok(())
}

fn check_citation(
    span: Span,
    field: &'static str,
    memory_text: &str,
) -> Result<(), AssertionError> {
    span.slice(memory_text)
        .map(|_| ())
        .map_err(|source| AssertionError::Citation { field, source })
}
