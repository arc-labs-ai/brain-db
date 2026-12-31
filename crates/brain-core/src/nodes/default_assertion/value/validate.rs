use std::cmp::Ordering;

use thiserror::Error;

use crate::ids::EntityId;
use crate::nodes::assertion::{
    MAX_PREDICATE_GLOSS_BYTES, MAX_PREDICATE_LEMMA_BYTES, MAX_PREDICATE_SPAN_BYTES, MAX_QUANTITIES,
    MAX_QUANTITY_UNIT_BYTES, MAX_SLOT_SPAN_BYTES,
};
use crate::nodes::source_context::{Locale, SourceContextError};
use crate::time::{Span, SpanError};

use super::{
    Alias, Citation, CitedValue, Entity, EntityType, EntityTypeResolution, Predicate,
    PredicateResolution, Quantity, QuantityBound, QuantityOf, QuantityParts, QuantityRef,
    QuantitySpans, QuantityUnit, QuantityValue, RoleReference, Value,
};

/// The base form of the association sense: the name of the system schema's generic
/// association relation type.
const ASSOCIATION_BASE_FORM: &str = "related_to";
/// The definition of the association sense.
// protocol-token: definition text of Brain's built-in association predicate
const ASSOCIATION_DEFINITION: &str = "be associated in a way the source does not state";
/// The association sense cites no wording, so it has no language.
const ASSOCIATION_LANG: &str = "und";

const MAX_ENTITY_ALIASES: usize = 32;
const MAX_LANGUAGE_BYTES: usize = 256;
const MAX_DECIMAL_BYTES: usize = 64;

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum ValueError {
    #[error("{field} exceeds its limit of {limit}")]
    Limit { field: &'static str, limit: usize },
    #[error("{0} must contain nonblank text")]
    EmptyText(&'static str),
    #[error("{0} must be trimmed and contain no control characters")]
    InvalidTerm(&'static str),
    #[error("invalid {field} language tag")]
    Language {
        field: &'static str,
        #[source]
        error: SourceContextError,
    },
    #[error("invalid {field} citation")]
    Citation {
        field: &'static str,
        #[source]
        error: SpanError,
    },
    #[error("{0} differs from its cited source text")]
    CitationText(&'static str),
    #[error("predicate text and span must be present together")]
    PredicateCitation,
    #[error("{0} requires a resolved identity")]
    Identity(&'static str),
    #[error("an entity reference requires a source span or source role")]
    InferredEntity,
    #[error("entity mention text requires a source span")]
    EntityMentionCitation,
    #[error("quantity must be a signed or unsigned decimal with digits before the decimal point")]
    Decimal,
    #[error("quantity range low endpoint exceeds its high endpoint")]
    QuantityRange,
    #[error("a lower or upper quantity bound qualifies a single amount, never a range")]
    QuantityBound,
    #[error("quantity subset reference ordinal exceeds the quantity limit")]
    QuantityReference,
    #[error(
        "a deictic reference resolves only by the source context, any other only by the composer"
    )]
    ReferenceResolution,
}

impl Predicate {
    pub fn new(
        base_form: Box<str>,
        definition: Box<str>,
        text: Option<Box<str>>,
        span: Option<Span>,
        lang: Box<str>,
        resolution: PredicateResolution,
        memory_text: &str,
    ) -> Result<Self, ValueError> {
        term(&base_form, "predicate base form", MAX_PREDICATE_LEMMA_BYTES)?;
        term(
            &definition,
            "predicate definition",
            MAX_PREDICATE_GLOSS_BYTES,
        )?;
        language(&lang, "predicate")?;
        if matches!(resolution, PredicateResolution::Declared(id) if id.raw() == 0) {
            return Err(ValueError::Identity("declared predicate"));
        }
        let predicate = Self {
            base_form,
            definition,
            text,
            span,
            lang,
            resolution,
            symmetric: false,
        };
        predicate.validate_for_text(memory_text)?;
        Ok(predicate)
    }

    /// The same sense, marked as holding identically with its two
    /// participants swapped ("friend", "married to", "met") or not ("parent
    /// of", "reports to").
    #[must_use]
    pub fn with_symmetric(self, symmetric: bool) -> Self {
        Self { symmetric, ..self }
    }

    /// Whether the relation holds the same with its participants swapped.
    #[must_use]
    pub const fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    /// The sense of an association the source states without a predicate: two named
    /// referents joined inside one noun phrase (a possessive, compound, modifier or
    /// appositive). It asserts only that the participants are related, never how; it cites
    /// no predicate wording and belongs to no language.
    ///
    /// - Chat "Leah's bakery Rise and Crumb opened" → `Leah related_to Rise and Crumb`, not
    ///   `Leah owns Rise and Crumb`.
    /// - Flight log "Acme flight 12 landed" → `Acme related_to flight 12`, not
    ///   `Acme operates flight 12`.
    /// - Legal filing "the Northwind Holdings Vega lease expired" → `Northwind Holdings
    ///   related_to Vega lease`.
    ///
    /// An association holds the same from either participant, so it is symmetric.
    #[must_use]
    pub fn association() -> Self {
        Self {
            base_form: ASSOCIATION_BASE_FORM.into(),
            definition: ASSOCIATION_DEFINITION.into(),
            text: None,
            span: None,
            lang: ASSOCIATION_LANG.into(),
            resolution: PredicateResolution::Open,
            symmetric: true,
        }
    }

    /// Whether this is the [`Predicate::association`] sense.
    #[must_use]
    pub fn is_association(&self) -> bool {
        self.span.is_none()
            && &*self.base_form == ASSOCIATION_BASE_FORM
            && &*self.definition == ASSOCIATION_DEFINITION
    }

    pub fn validate_for_text(&self, memory_text: &str) -> Result<(), ValueError> {
        match (self.text(), self.span()) {
            (Some(text), Some(span)) => check_quote(
                text,
                span,
                "predicate text",
                MAX_PREDICATE_SPAN_BYTES,
                memory_text,
            ),
            (None, None) => Ok(()),
            _ => Err(ValueError::PredicateCitation),
        }
    }

    #[must_use]
    pub fn base_form(&self) -> &str {
        &self.base_form
    }

    #[must_use]
    pub fn definition(&self) -> &str {
        &self.definition
    }

    #[must_use]
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    #[must_use]
    pub const fn span(&self) -> Option<Span> {
        self.span
    }

    #[must_use]
    pub fn lang(&self) -> &str {
        &self.lang
    }

    #[must_use]
    pub const fn resolution(&self) -> PredicateResolution {
        self.resolution
    }
}

impl Entity {
    pub fn new(
        id: EntityId,
        label: Box<str>,
        lang: Option<Box<str>>,
        aliases: Vec<Alias>,
        r#type: Option<EntityType>,
        unnamed: bool,
        memory_text: &str,
    ) -> Result<Self, ValueError> {
        entity_identity(id)?;
        check_text(&label, "entity label", MAX_SLOT_SPAN_BYTES)?;
        if let Some(lang) = &lang {
            language(lang, "entity")?;
        }
        check_limit("entity aliases", aliases.len(), MAX_ENTITY_ALIASES)?;
        for alias in &aliases {
            check_quote(
                &alias.text,
                alias.span,
                "entity alias",
                MAX_SLOT_SPAN_BYTES,
                memory_text,
            )?;
        }
        Ok(Self {
            id,
            label,
            lang,
            aliases,
            r#type,
            unnamed,
        })
    }

    #[must_use]
    pub const fn id(&self) -> EntityId {
        self.id
    }

    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    #[must_use]
    pub fn lang(&self) -> Option<&str> {
        self.lang.as_deref()
    }

    #[must_use]
    pub fn aliases(&self) -> &[Alias] {
        &self.aliases
    }

    #[must_use]
    pub const fn r#type(&self) -> Option<&EntityType> {
        self.r#type.as_ref()
    }

    #[must_use]
    pub const fn unnamed(&self) -> bool {
        self.unnamed
    }
}

impl EntityType {
    pub fn new(
        base_form: Box<str>,
        definition: Box<str>,
        resolution: EntityTypeResolution,
    ) -> Result<Self, ValueError> {
        term(
            &base_form,
            "entity type base form",
            MAX_PREDICATE_LEMMA_BYTES,
        )?;
        term(
            &definition,
            "entity type definition",
            MAX_PREDICATE_GLOSS_BYTES,
        )?;
        if matches!(resolution, EntityTypeResolution::Declared(id) if id.raw() == 0) {
            return Err(ValueError::Identity("declared entity type"));
        }
        Ok(Self {
            base_form,
            definition,
            resolution,
        })
    }

    #[must_use]
    pub fn base_form(&self) -> &str {
        &self.base_form
    }

    #[must_use]
    pub fn definition(&self) -> &str {
        &self.definition
    }

    #[must_use]
    pub const fn resolution(&self) -> EntityTypeResolution {
        self.resolution
    }
}

impl Citation {
    pub fn validate(self, memory_text: &str) -> Result<(), ValueError> {
        if let Self::Span(span) = self {
            cited_text(span, "slot", MAX_SLOT_SPAN_BYTES, memory_text)?;
        }
        Ok(())
    }
}

impl CitedValue {
    pub fn validate_for_text(&self, memory_text: &str) -> Result<(), ValueError> {
        self.citation.validate(memory_text)?;
        if let Some(role) = &self.schema_role {
            term(role, "schema role", MAX_PREDICATE_LEMMA_BYTES)?;
        }
        if let Some(span) = self.reference.as_ref().and_then(RoleReference::span) {
            cited_text(span, "reference", MAX_SLOT_SPAN_BYTES, memory_text)?;
        }
        match &self.value {
            Value::Entity {
                id,
                text,
                open_type,
            } => {
                if open_type
                    .as_ref()
                    .is_some_and(|kind| kind.resolution() != EntityTypeResolution::Open)
                {
                    return Err(ValueError::Identity("open entity type"));
                }
                entity_identity(*id)?;
                if self.citation == Citation::Inferred {
                    return Err(ValueError::InferredEntity);
                }
                if let Some(text) = text {
                    let Citation::Span(span) = self.citation else {
                        return Err(ValueError::EntityMentionCitation);
                    };
                    check_quote(
                        text,
                        span,
                        "entity mention",
                        MAX_SLOT_SPAN_BYTES,
                        memory_text,
                    )?;
                }
                Ok(())
            }
            Value::Literal(text) => check_text(text, "literal text", MAX_SLOT_SPAN_BYTES),
            Value::Quantity(quantity) => quantity.validate_for_text(memory_text),
            Value::Time(_) | Value::Assertion(_) => Ok(()),
        }
    }
}

impl Quantity {
    pub fn new(parts: QuantityParts, memory_text: &str) -> Result<Self, ValueError> {
        parts.value.validate()?;
        if !parts.bound.admits(&parts.value) {
            return Err(ValueError::QuantityBound);
        }
        check_text(&parts.unit.text, "quantity unit", MAX_QUANTITY_UNIT_BYTES)?;
        if let Some(code) = &parts.unit.code {
            term(code, "quantity unit code", MAX_QUANTITY_UNIT_BYTES)?;
        }
        term(&parts.property, "quantity property", MAX_SLOT_SPAN_BYTES)?;
        match &parts.of {
            Some(QuantityOf::Entity(id)) => entity_identity(*id)?,
            Some(QuantityOf::Role(role)) => {
                term(role, "quantity referent role", MAX_PREDICATE_LEMMA_BYTES)?;
            }
            None => {}
        }
        if parts
            .subset_of
            .is_some_and(|reference| usize::from(reference.ordinal) >= MAX_QUANTITIES)
        {
            return Err(ValueError::QuantityReference);
        }
        let quantity = Self { parts };
        quantity.validate_for_text(memory_text)?;
        Ok(quantity)
    }

    pub fn validate_for_text(&self, memory_text: &str) -> Result<(), ValueError> {
        if let Some(span) = self.parts.spans.value {
            cited_text(span, "quantity value", MAX_SLOT_SPAN_BYTES, memory_text)?;
        }
        if let Some(span) = self.parts.spans.unit {
            check_quote(
                &self.parts.unit.text,
                span,
                "quantity unit",
                MAX_QUANTITY_UNIT_BYTES,
                memory_text,
            )?;
        }
        if let Some(span) = self.parts.spans.of {
            cited_text(span, "quantity referent", MAX_SLOT_SPAN_BYTES, memory_text)?;
        }
        Ok(())
    }

    #[must_use]
    pub const fn value(&self) -> &QuantityValue {
        &self.parts.value
    }

    #[must_use]
    pub const fn unit(&self) -> &QuantityUnit {
        &self.parts.unit
    }

    #[must_use]
    pub fn property(&self) -> &str {
        &self.parts.property
    }

    #[must_use]
    pub const fn of(&self) -> Option<&QuantityOf> {
        self.parts.of.as_ref()
    }

    #[must_use]
    pub const fn bound(&self) -> QuantityBound {
        self.parts.bound
    }

    #[must_use]
    pub const fn subset_of(&self) -> Option<QuantityRef> {
        self.parts.subset_of
    }

    #[must_use]
    pub const fn inferred(&self) -> bool {
        self.parts.inferred
    }

    #[must_use]
    pub const fn derived(&self) -> bool {
        self.parts.derived
    }

    #[must_use]
    pub const fn spans(&self) -> QuantitySpans {
        self.parts.spans
    }
}

impl QuantityValue {
    fn validate(&self) -> Result<(), ValueError> {
        match self {
            Self::Value(value) => Decimal::parse(value).map(|_| ()),
            Self::Range { low, high } => {
                if Self::compare_decimals(low, high)?.is_gt() {
                    return Err(ValueError::QuantityRange);
                }
                Ok(())
            }
        }
    }

    /// Compares exact values, treating different spellings of the same decimal as equal.
    pub fn compare_decimals(left: &str, right: &str) -> Result<Ordering, ValueError> {
        Ok(Decimal::parse(left)?.compare(Decimal::parse(right)?))
    }
}

struct Decimal<'a> {
    negative: bool,
    whole: &'a str,
    fraction: &'a str,
}

impl<'a> Decimal<'a> {
    fn parse(text: &'a str) -> Result<Self, ValueError> {
        check_limit("quantity decimal", text.len(), MAX_DECIMAL_BYTES)?;
        let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
        let (whole, fraction) = match digits.split_once('.') {
            Some((_, "")) => return Err(ValueError::Decimal),
            Some(parts) => parts,
            None => (digits, ""),
        };
        if whole.is_empty()
            || !whole
                .bytes()
                .chain(fraction.bytes())
                .all(|b| b.is_ascii_digit())
        {
            return Err(ValueError::Decimal);
        }
        let whole = whole.trim_start_matches('0');
        let fraction = fraction.trim_end_matches('0');
        Ok(Self {
            negative: text.starts_with('-') && !(whole.is_empty() && fraction.is_empty()),
            whole,
            fraction,
        })
    }

    fn compare(self, other: Self) -> Ordering {
        let magnitude = || {
            self.whole
                .len()
                .cmp(&other.whole.len())
                .then_with(|| self.whole.cmp(other.whole))
                .then_with(|| self.fraction.cmp(other.fraction))
        };
        match (self.negative, other.negative) {
            (false, false) => magnitude(),
            (true, true) => magnitude().reverse(),
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
        }
    }
}

fn language(text: &str, field: &'static str) -> Result<(), ValueError> {
    check_limit(field, text.len(), MAX_LANGUAGE_BYTES)?;
    Locale::new(text.into())
        .map(|_| ())
        .map_err(|error| ValueError::Language { field, error })
}

fn entity_identity(id: EntityId) -> Result<(), ValueError> {
    if id.to_bytes() == [0; 16] {
        return Err(ValueError::Identity("entity"));
    }
    Ok(())
}

fn term(text: &str, field: &'static str, limit: usize) -> Result<(), ValueError> {
    check_text(text, field, limit)?;
    if text.trim() != text || text.chars().any(char::is_control) {
        return Err(ValueError::InvalidTerm(field));
    }
    Ok(())
}

fn check_text(text: &str, field: &'static str, limit: usize) -> Result<(), ValueError> {
    check_limit(field, text.len(), limit)?;
    if text.trim().is_empty() {
        return Err(ValueError::EmptyText(field));
    }
    Ok(())
}

fn check_quote(
    quote: &str,
    span: Span,
    field: &'static str,
    limit: usize,
    memory_text: &str,
) -> Result<(), ValueError> {
    check_text(quote, field, limit)?;
    if quote != cited_text(span, field, limit, memory_text)? {
        return Err(ValueError::CitationText(field));
    }
    Ok(())
}

fn cited_text<'a>(
    span: Span,
    field: &'static str,
    limit: usize,
    memory_text: &'a str,
) -> Result<&'a str, ValueError> {
    check_limit(field, (span.end() - span.start()) as usize, limit)?;
    span.slice(memory_text)
        .map_err(|error| ValueError::Citation { field, error })
}

fn check_limit(field: &'static str, count: usize, limit: usize) -> Result<(), ValueError> {
    if count > limit {
        return Err(ValueError::Limit { field, limit });
    }
    Ok(())
}
