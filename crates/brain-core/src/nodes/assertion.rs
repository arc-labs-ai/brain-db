use std::{fmt, marker::PhantomData};

use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::ids::{EntityId, MemoryId, PredicateId};
use crate::time::{EventTime, Span, SpanError};

pub const MAX_EVIDENCE_SPANS: usize = 16;
pub const MAX_QUANTITIES: usize = 8;
pub const MAX_SLOT_SPAN_BYTES: usize = 1024;
pub const MAX_PREDICATE_SPAN_BYTES: usize = 256;
pub const MAX_QUANTITY_UNIT_BYTES: usize = 64;

const MAX_SLOTS: usize = u16::MAX as usize + 1;

#[derive(Debug, Error)]
pub enum AssertionError {
    #[error("evidence must contain at least one span")]
    EmptyEvidence,
    #[error("{field} exceeds its limit of {limit}")]
    Limit { field: &'static str, limit: usize },
    #[error("invalid {field} citation {span:?}")]
    Citation {
        field: &'static str,
        span: Span,
        #[source]
        error: SpanError,
    },
    #[error("quantity value must be finite")]
    Quantity,
    #[error("a floating-point literal must be finite")]
    NonFiniteLiteral,
    #[error("a textual literal requires a span citation")]
    TextCitation,
    #[error("slot roles must be unique and in schema order")]
    SlotOrder,
    #[error("{modality:?} modality is invalid for {fact_type:?}")]
    InvalidModality {
        fact_type: FactType,
        modality: Modality,
    },
    #[error("observed-at time is only valid on the event axis")]
    ObservedValidity,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Predicate {
    Canonical(PredicateId),
    Unresolved { surface: Span },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactType {
    Event,
    State,
    Preference,
    Attribute,
    Relationship,
    Rule,
}

impl FactType {
    fn allows(self, modality: Modality) -> bool {
        match self {
            Self::Event | Self::State | Self::Relationship => true,
            Self::Preference | Self::Attribute => matches!(
                modality,
                Modality::Actual | Modality::Habitual | Modality::Hypothetical | Modality::Desired
            ),
            Self::Rule => matches!(
                modality,
                Modality::Actual | Modality::Permitted | Modality::Hypothetical
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceRole {
    Speaker,
    Listener,
    Document,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityProvenance {
    Span(Span),
    SourceRole(SourceRole),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotCitation {
    Span(Span),
    SourceRole(SourceRole),
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionLiteral {
    Text,
    Integer(i64),
    Float(f64),
    Bool(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotValue {
    Entity {
        id: EntityId,
        provenance: EntityProvenance,
    },
    Literal {
        value: AssertionLiteral,
        citation: SlotCitation,
    },
    Unresolved {
        span: Span,
    },
}

impl SlotValue {
    fn validate(&self, field: &'static str) -> Result<(), AssertionError> {
        match self {
            Self::Literal {
                value: AssertionLiteral::Text,
                citation: SlotCitation::SourceRole(_),
            } => return Err(AssertionError::TextCitation),
            Self::Literal {
                value: AssertionLiteral::Float(value),
                ..
            } if !value.is_finite() => return Err(AssertionError::NonFiniteLiteral),
            _ => {}
        }
        if let Some(span) = self.cited_span() {
            check_span_limit(span, field, MAX_SLOT_SPAN_BYTES)?;
        }
        Ok(())
    }

    fn cited_span(&self) -> Option<Span> {
        match *self {
            Self::Entity {
                provenance: EntityProvenance::Span(span),
                ..
            }
            | Self::Literal {
                citation: SlotCitation::Span(span),
                ..
            }
            | Self::Unresolved { span } => Some(span),
            Self::Entity {
                provenance: EntityProvenance::SourceRole(_),
                ..
            }
            | Self::Literal {
                citation: SlotCitation::SourceRole(_),
                ..
            } => None,
        }
    }
}

/// An ordinal in the assertion's ordered roles.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SlotRole(u16);

impl SlotRole {
    #[must_use]
    pub const fn new(ordinal: u16) -> Self {
        Self(ordinal)
    }

    #[must_use]
    pub const fn ordinal(self) -> u16 {
        self.0
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Slots {
    #[serde(deserialize_with = "deserialize_slots")]
    values: BoundedRows<(SlotRole, SlotValue), MAX_SLOTS>,
    quantities: BoundedRows<Quantity, MAX_QUANTITIES>,
}

impl Slots {
    pub fn new(
        values: Vec<(SlotRole, SlotValue)>,
        quantities: Vec<Quantity>,
    ) -> Result<Self, AssertionError> {
        let values = BoundedRows::new(values, "slots")?;
        validate_slot_order(&values.0)?;
        Ok(Self {
            values,
            quantities: BoundedRows::new(quantities, "quantities")?,
        })
    }

    #[must_use]
    pub fn values(&self) -> &[(SlotRole, SlotValue)] {
        &self.values.0
    }

    #[must_use]
    pub fn quantities(&self) -> &[Quantity] {
        &self.quantities.0
    }
}

fn validate_slot_order(slots: &[(SlotRole, SlotValue)]) -> Result<(), AssertionError> {
    if slots.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
        return Err(AssertionError::SlotOrder);
    }
    Ok(())
}

fn deserialize_slots<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BoundedRows<(SlotRole, SlotValue), MAX_SLOTS>, D::Error> {
    let values = BoundedRows::deserialize(deserializer)?;
    validate_slot_order(&values.0).map_err(de::Error::custom)?;
    Ok(values)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "QuantityFields")]
pub struct Quantity {
    value: f64,
    amount: Span,
    unit: Option<Span>,
    of: Option<Span>,
    approximate: bool,
}

impl Quantity {
    pub fn new(
        value: f64,
        amount: Span,
        unit: Option<Span>,
        of: Option<Span>,
        approximate: bool,
    ) -> Result<Self, AssertionError> {
        if !value.is_finite() {
            return Err(AssertionError::Quantity);
        }
        check_span_limit(amount, "quantity amount", MAX_SLOT_SPAN_BYTES)?;
        if let Some(unit) = unit {
            check_span_limit(unit, "quantity unit", MAX_QUANTITY_UNIT_BYTES)?;
        }
        if let Some(of) = of {
            check_span_limit(of, "quantity referent", MAX_SLOT_SPAN_BYTES)?;
        }
        Ok(Self {
            value,
            amount,
            unit,
            of,
            approximate,
        })
    }

    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }

    #[must_use]
    pub const fn amount(&self) -> Span {
        self.amount
    }

    #[must_use]
    pub const fn unit(&self) -> Option<Span> {
        self.unit
    }

    #[must_use]
    pub const fn of(&self) -> Option<Span> {
        self.of
    }

    #[must_use]
    pub const fn approximate(&self) -> bool {
        self.approximate
    }

    fn validate_for_text(&self, text: &str) -> Result<(), AssertionError> {
        check_citation(self.amount, "quantity amount", text)?;
        if let Some(unit) = self.unit {
            check_citation(unit, "quantity unit", text)?;
        }
        if let Some(of) = self.of {
            check_citation(of, "quantity referent", text)?;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QuantityFields {
    value: f64,
    amount: Span,
    unit: Option<Span>,
    of: Option<Span>,
    approximate: bool,
}

impl TryFrom<QuantityFields> for Quantity {
    type Error = AssertionError;

    fn try_from(fields: QuantityFields) -> Result<Self, Self::Error> {
        Self::new(
            fields.value,
            fields.amount,
            fields.unit,
            fields.of,
            fields.approximate,
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    Affirmed,
    Denied,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Actual,
    Habitual,
    Planned,
    Scheduled,
    Hypothetical,
    Permitted,
    Desired,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AssertionTimeFields")]
pub struct AssertionTime {
    event_time: EventTime,
    validity: Option<EventTime>,
}

impl AssertionTime {
    pub fn new(event_time: EventTime, validity: Option<EventTime>) -> Result<Self, AssertionError> {
        if matches!(validity, Some(EventTime::ObservedAt)) {
            return Err(AssertionError::ObservedValidity);
        }
        Ok(Self {
            event_time,
            validity,
        })
    }

    #[must_use]
    pub const fn event_time(&self) -> &EventTime {
        &self.event_time
    }

    #[must_use]
    pub const fn validity(&self) -> Option<&EventTime> {
        self.validity.as_ref()
    }

    fn validate_for_text(&self, text: &str) -> Result<(), AssertionError> {
        if let EventTime::Resolved { quote, .. } = &self.event_time {
            check_citation(*quote, "event time", text)?;
        }
        if let Some(EventTime::Resolved { quote, .. }) = &self.validity {
            check_citation(*quote, "validity", text)?;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssertionTimeFields {
    event_time: EventTime,
    validity: Option<EventTime>,
}

impl TryFrom<AssertionTimeFields> for AssertionTime {
    type Error = AssertionError;

    fn try_from(fields: AssertionTimeFields) -> Result<Self, Self::Error> {
        Self::new(fields.event_time, fields.validity)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Assertion {
    fields: AssertionFields,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AssertionFields {
    memory_id: MemoryId,
    local_id: u32,
    evidence: BoundedRows<Span, MAX_EVIDENCE_SPANS>,
    reporter: Option<SlotValue>,
    predicate: Predicate,
    fact_type: FactType,
    slots: Slots,
    polarity: Polarity,
    modality: Modality,
    time: AssertionTime,
}

impl TryFrom<AssertionFields> for Assertion {
    type Error = AssertionError;

    fn try_from(fields: AssertionFields) -> Result<Self, Self::Error> {
        if fields.evidence.0.is_empty() {
            return Err(AssertionError::EmptyEvidence);
        }
        if !fields.fact_type.allows(fields.modality) {
            return Err(AssertionError::InvalidModality {
                fact_type: fields.fact_type,
                modality: fields.modality,
            });
        }
        if let Predicate::Unresolved { surface } = fields.predicate {
            check_span_limit(surface, "predicate surface", MAX_PREDICATE_SPAN_BYTES)?;
        }
        let assertion = Self { fields };
        for (field, value) in assertion.slot_values() {
            value.validate(field)?;
        }
        Ok(assertion)
    }
}

impl<'de> Deserialize<'de> for Assertion {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::try_from(AssertionFields::deserialize(deserializer)?).map_err(de::Error::custom)
    }
}

impl Assertion {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        memory_id: MemoryId,
        local_id: u32,
        evidence: Vec<Span>,
        reporter: Option<SlotValue>,
        predicate: Predicate,
        fact_type: FactType,
        slots: Slots,
        polarity: Polarity,
        modality: Modality,
        time: AssertionTime,
        memory_text: &str,
    ) -> Result<Self, AssertionError> {
        let assertion = Self::try_from(AssertionFields {
            memory_id,
            local_id,
            evidence: BoundedRows::new(evidence, "evidence spans")?,
            reporter,
            predicate,
            fact_type,
            slots,
            polarity,
            modality,
            time,
        })?;
        assertion.validate_for_text(memory_text)?;
        Ok(assertion)
    }

    /// Decoded assertions require citation checks against the live source before use.
    pub fn validate_for_text(&self, memory_text: &str) -> Result<(), AssertionError> {
        for &span in self.evidence() {
            check_citation(span, "evidence", memory_text)?;
        }
        if let Predicate::Unresolved { surface } = *self.predicate() {
            check_citation(surface, "predicate surface", memory_text)?;
        }
        for (field, value) in self.slot_values() {
            if let Some(span) = value.cited_span() {
                check_citation(span, field, memory_text)?;
            }
        }
        for quantity in self.slots().quantities() {
            quantity.validate_for_text(memory_text)?;
        }
        self.time().validate_for_text(memory_text)
    }

    fn slot_values(&self) -> impl Iterator<Item = (&'static str, &SlotValue)> {
        self.reporter()
            .map(|reporter| ("reporter", reporter))
            .into_iter()
            .chain(
                self.slots()
                    .values()
                    .iter()
                    .map(|(_, value)| ("slot", value)),
            )
    }

    #[must_use]
    pub const fn memory_id(&self) -> MemoryId {
        self.fields.memory_id
    }

    #[must_use]
    pub const fn local_id(&self) -> u32 {
        self.fields.local_id
    }

    #[must_use]
    pub fn evidence(&self) -> &[Span] {
        &self.fields.evidence.0
    }

    #[must_use]
    pub const fn reporter(&self) -> Option<&SlotValue> {
        self.fields.reporter.as_ref()
    }

    #[must_use]
    pub const fn predicate(&self) -> &Predicate {
        &self.fields.predicate
    }

    #[must_use]
    pub const fn fact_type(&self) -> FactType {
        self.fields.fact_type
    }

    #[must_use]
    pub const fn slots(&self) -> &Slots {
        &self.fields.slots
    }

    #[must_use]
    pub const fn polarity(&self) -> Polarity {
        self.fields.polarity
    }

    #[must_use]
    pub const fn modality(&self) -> Modality {
        self.fields.modality
    }

    #[must_use]
    pub const fn time(&self) -> &AssertionTime {
        &self.fields.time
    }
}

fn check_span_limit(span: Span, field: &'static str, limit: usize) -> Result<(), AssertionError> {
    if (span.end() - span.start()) as usize > limit {
        return Err(AssertionError::Limit { field, limit });
    }
    Ok(())
}

fn check_citation(span: Span, field: &'static str, text: &str) -> Result<(), AssertionError> {
    span.slice(text)
        .map(|_| ())
        .map_err(|error| AssertionError::Citation { field, span, error })
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
struct BoundedRows<T, const LIMIT: usize>(Box<[T]>);

impl<T, const LIMIT: usize> Default for BoundedRows<T, LIMIT> {
    fn default() -> Self {
        Self(Box::default())
    }
}

impl<T, const LIMIT: usize> BoundedRows<T, LIMIT> {
    fn new(rows: Vec<T>, field: &'static str) -> Result<Self, AssertionError> {
        if rows.len() > LIMIT {
            return Err(AssertionError::Limit {
                field,
                limit: LIMIT,
            });
        }
        Ok(Self(rows.into_boxed_slice()))
    }
}

impl<'de, T: Deserialize<'de>, const LIMIT: usize> Deserialize<'de> for BoundedRows<T, LIMIT> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RowsVisitor<T, const LIMIT: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const LIMIT: usize> Visitor<'de> for RowsVisitor<T, LIMIT> {
            type Value = BoundedRows<T, LIMIT>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a sequence of at most {LIMIT} rows")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let count = seq.size_hint().unwrap_or(0);
                if count > LIMIT {
                    return Err(de::Error::invalid_length(count, &self));
                }
                let mut rows = Vec::with_capacity(count);
                while let Some(row) = seq.next_element()? {
                    if rows.len() == LIMIT {
                        return Err(de::Error::invalid_length(LIMIT + 1, &self));
                    }
                    rows.push(row);
                }
                Ok(BoundedRows(rows.into_boxed_slice()))
            }
        }

        deserializer.deserialize_seq(RowsVisitor(PhantomData))
    }
}
