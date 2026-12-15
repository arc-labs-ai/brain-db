use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::LazyLock;

use brain_core::nodes::assertion::{
    MAX_PREDICATE_GLOSS_BYTES, MAX_PREDICATE_LEMMA_BYTES, MAX_QUANTITY_UNIT_BYTES,
    MAX_SLOT_SPAN_BYTES,
};
use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionCandidateParts, CandidateAttribution, CandidateAttributionAgent,
    CandidateCitation, CandidateEntity, CandidateEntityRef, CandidateLink, CandidateOutcome,
    CandidatePredicate, CandidateQuantity, CandidateQuantityOf, CandidateQuantityParts,
    CandidateQuantityRef, CandidateQuantitySpans, CandidateRef, CandidateRole, CandidateSlot,
    CandidateSourceRole, CitationRef, ComposeFailure, ComposeLimits, ComposeReason,
    ComposedAssertions, ComposedCandidate, LabelGroupKind, ProposedTime, ProposedTimeUse, SpanId,
    TimeRejectionPath, VerifiedCitation, MAX_DERIVATION_CANDIDATES,
};
use brain_core::nodes::{
    AnchorOffset, AnchorRelation, AssertionEntityType, AssertionKind, AssertionPredicate,
    AssertionTime, AssertionTimeError, AttributionBasis, EntityTypeResolution, LinkKind, Modality,
    Polarity, PredicateResolution, QuantityUnit, QuantityValue, Question, Recurrence,
    StructuralSlot, Zone,
};
use brain_core::time::{Span, TimePrecision, ZoneOffset};
use brain_core::PredicateId;
use schemars::{schema_for, JsonSchema};
use serde::Deserialize;
use serde_json::Value;

use crate::framework::assertion_stages::{ComposeInput, StageOutput};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Envelope {
    predicates: Vec<Predicate>,
    #[schemars(with = "Vec<Assertion>")]
    assertions: Vec<Value>,
}

pub fn response_schema(limits: ComposeLimits) -> Value {
    static SCHEMA: LazyLock<Value> = LazyLock::new(|| {
        let mut schema = schema_for!(Envelope).to_value();
        strict_schema(&mut schema);
        schema
    });
    let mut schema = SCHEMA.clone();
    let max = limits.max_candidates.min(MAX_DERIVATION_CANDIDATES);
    schema["properties"]["predicates"]["maxItems"] = max.into();
    schema["properties"]["assertions"]["maxItems"] = max.into();
    schema["$defs"]["Assertion"]["properties"]["slots"]["maxItems"] = limits.max_roles.into();
    schema
}

fn strict_schema(schema: &mut Value) {
    match schema {
        Value::Object(fields) => {
            fields.remove("$schema");
            fields.remove("title");
            fields.remove("format");
            // Serde's tagged variants are disjoint.
            if let Some(variants) = fields.remove("oneOf") {
                fields.insert("anyOf".into(), variants);
            }
            if let Some(value) = fields.remove("const") {
                fields.insert("enum".into(), Value::Array(vec![value]));
            }
            if let Some(properties) = fields.get("properties").and_then(Value::as_object) {
                let required = properties.keys().cloned().map(Value::String).collect();
                fields.insert("required".into(), Value::Array(required));
            }
            fields.values_mut().for_each(strict_schema);
        }
        Value::Array(items) => items.iter_mut().for_each(strict_schema),
        _ => {}
    }
}

pub fn decode(
    input: ComposeInput<'_>,
    document: &str,
) -> Result<StageOutput<ComposedAssertions>, ComposeFailure> {
    input.check_document_size(document.len())?;
    let envelope: Envelope =
        serde_json::from_str(document).map_err(|_| ComposeFailure::InvalidOutput)?;
    let max = input
        .limits()
        .candidates
        .max_candidates
        .min(MAX_DERIVATION_CANDIDATES);
    if envelope.assertions.len() > max || envelope.predicates.len() > max {
        return Err(ComposeFailure::LimitExceeded);
    }
    let predicates = PredicateTable::new(&envelope.predicates);
    let assertions = (0u32..)
        .zip(envelope.assertions)
        .map(|(ordinal, value)| ComposedCandidate {
            ordinal,
            outcome: match Assertion::decode(value, ordinal + 1, &input, &predicates) {
                Ok(candidate) => CandidateOutcome::Decoded(candidate),
                Err(reason) => CandidateOutcome::Rejected(reason),
            },
        })
        .collect();
    input.complete(document.len(), assertions)
}

macro_rules! wire_enum {
    ($wire:ident => $domain:ident { $($variant:ident),+ $(,)? }) => {
        #[derive(Clone, Copy, Deserialize, JsonSchema)]
        #[serde(rename_all = "snake_case")]
        enum $wire { $($variant),+ }

        impl From<$wire> for $domain {
            fn from(value: $wire) -> Self {
                match value {
                    $($wire::$variant => Self::$variant),+
                }
            }
        }
    };
}

wire_enum!(Kind => AssertionKind { Event, State });
wire_enum!(WirePolarity => Polarity { Positive, Negative });
wire_enum!(WireModality => Modality {
    Actual, Possible, Expected, Intended, Scheduled, Desired, Required, Permitted, Counterfactual
});
wire_enum!(WireRecurrence => Recurrence { Single, Recurring });
wire_enum!(SlotName => StructuralSlot {
    Subject, Object, Recipient, Participant, Content, Origin, Destination, Qualifiers, About,
    Location, Time, Reason, Manner, Condition, Quantity
});
wire_enum!(Precision => TimePrecision {
    Year, Season, Month, Week, Day, PartOfDay, Hour, Minute, Second, Nanos
});
wire_enum!(Relation => AnchorRelation { Before, After, During, Starts, Ends, Until });
wire_enum!(Basis => AttributionBasis { Observed, Reported, Recorded, Inferred });
wire_enum!(WireLinkKind => LinkKind { Corrects, ExceptionTo, InsteadOf, PartOf, Supports });

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Assertion {
    kind: Kind,
    predicate_key: Option<NonZeroU32>,
    polarity: WirePolarity,
    modality: WireModality,
    recurrence: WireRecurrence,
    fact: Fact,
    #[schemars(with = "Vec<Role>")]
    slots: Vec<Value>,
    #[schemars(length(max = 50))]
    parts: Vec<Part>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Fact {
    #[schemars(length(min = 1, max = 16))]
    spans: Vec<ByteSpan>,
}

impl Fact {
    fn bind(self, input: &ComposeInput<'_>) -> Result<(Box<str>, CitationRef), ComposeReason> {
        let [first, rest @ ..] = self.spans.as_slice() else {
            return Err(ComposeReason::MalformedCitation);
        };
        if self.spans.len() > 16 {
            return Err(ComposeReason::LimitExceeded);
        }
        let first = first.verify(input)?;
        let mut text = String::from(first.text());
        let mut end = first.span().end();
        for span in rest {
            let part = span.verify(input)?;
            if part.span().start() < end {
                return Err(ComposeReason::MalformedCitation);
            }
            text.push(' ');
            text.push_str(part.text());
            end = part.span().end();
        }
        let span =
            Span::new(first.span().start(), end).map_err(|_| ComposeReason::MalformedCitation)?;
        Ok((text.into_boxed_str(), CitationRef::Text(span)))
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Part {
    PredicateSpan(ByteSpan),
    Link(Link),
    Attribution(Attribution),
    Nested,
}

impl Assertion {
    fn decode(
        value: Value,
        id: u32,
        input: &ComposeInput<'_>,
        predicates: &PredicateTable<'_>,
    ) -> Result<AssertionCandidate, ComposeReason> {
        let row: Self =
            serde_json::from_value(value).map_err(|_| ComposeReason::MalformedCandidate)?;
        if row.slots.len() > input.limits().candidates.max_roles || row.parts.len() > 50 {
            return Err(ComposeReason::LimitExceeded);
        }
        let (text, span) = row.fact.bind(input)?;
        let mut predicate_span = None;
        let mut attribution = Vec::new();
        let mut links = Vec::new();
        let mut nested = false;
        for part in row.parts {
            match part {
                Part::PredicateSpan(span) if predicate_span.is_none() => {
                    predicate_span = Some(span)
                }
                Part::Link(link) => links.push(link.into_candidate()),
                Part::Attribution(step) => attribution.push(step.bind(input)?),
                Part::Nested if !nested => nested = true,
                Part::PredicateSpan(_) | Part::Nested => {
                    return Err(ComposeReason::DuplicateIdentity)
                }
            }
        }
        let predicate = match row.predicate_key {
            Some(key) => Some(predicates.get(key)?.bind(input, predicate_span)?),
            None if predicate_span.is_none() => None,
            None => return Err(ComposeReason::InvalidReference),
        };
        let (mut roles, mut circumstances) = (Vec::new(), Vec::new());
        for slot in row.slots {
            let field = Role::decode(slot, input)?;
            match field.slot() {
                StructuralSlot::Location
                | StructuralSlot::Time
                | StructuralSlot::Reason
                | StructuralSlot::Manner
                | StructuralSlot::Condition
                | StructuralSlot::Quantity => circumstances.push(field),
                _ => roles.push(field),
            }
        }
        AssertionCandidate::new(AssertionCandidateParts {
            id,
            text,
            span,
            kind: row.kind.into(),
            predicate,
            roles,
            circumstances,
            polarity: row.polarity.into(),
            modality: row.modality.into(),
            recurrence: row.recurrence.into(),
            attribution,
            links,
            nested,
            schema_generation: input.schema().schema_generation_id(),
        })
    }
}

#[derive(Clone, Copy, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ByteSpan {
    #[schemars(range(min = 0, max = u32::MAX))]
    start: i64,
    #[schemars(range(min = 0, max = u32::MAX))]
    end: i64,
}

impl ByteSpan {
    fn verify<'a>(self, input: &ComposeInput<'a>) -> Result<VerifiedCitation<'a>, ComposeReason> {
        let window_start = input.text_start();
        let absolute = |offset| u32::try_from(offset).ok()?.checked_add(window_start);
        let span = absolute(self.start)
            .zip(absolute(self.end))
            .and_then(|(start, end)| Span::new(start, end).ok())
            .ok_or(ComposeReason::MalformedCitation)?;
        input.verify_local_citation(CitationRef::Text(span))
    }

    fn citation(self, input: &ComposeInput<'_>) -> Result<CitationRef, ComposeReason> {
        self.verify(input)
            .map(|quote| CitationRef::Text(quote.span()))
    }
}

#[derive(Clone, Copy, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct FindingQuote {
    span_id: u32,
}

#[derive(Clone, Copy, Deserialize, JsonSchema)]
#[serde(untagged)]
enum Quote {
    Span(ByteSpan),
    Finding(FindingQuote),
}

impl Quote {
    fn citation(self, input: &ComposeInput<'_>) -> Result<CitationRef, ComposeReason> {
        match self {
            Self::Span(span) => span.citation(input),
            Self::Finding(quote) => {
                let citation = CitationRef::Finding(SpanId(quote.span_id));
                input.verify_citation(citation)?;
                Ok(citation)
            }
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum Predicate {
    Declared(DeclaredPredicate),
    Open(OpenPredicate),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct DeclaredPredicate {
    #[serde(flatten)]
    sense: PredicateSense,
    declared_id: u32,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct OpenPredicate {
    #[serde(flatten)]
    sense: PredicateSense,
}

#[derive(Deserialize, JsonSchema)]
struct PredicateSense {
    key: NonZeroU32,
    #[schemars(length(min = 1, max = MAX_PREDICATE_LEMMA_BYTES))]
    base_form: Box<str>,
    #[schemars(length(min = 1, max = MAX_PREDICATE_GLOSS_BYTES))]
    definition: Box<str>,
}

#[derive(Eq, Hash, PartialEq)]
enum PredicateIdentity<'a> {
    Declared(u32),
    Open(&'a str, &'a str),
}

struct PredicateTable<'a> {
    entries: HashMap<NonZeroU32, &'a Predicate>,
    duplicates: HashSet<NonZeroU32>,
}

impl<'a> PredicateTable<'a> {
    fn new(predicates: &'a [Predicate]) -> Self {
        let mut entries = HashMap::with_capacity(predicates.len());
        let mut identities = HashMap::with_capacity(predicates.len());
        let mut duplicates = HashSet::new();
        for row in predicates {
            let (sense, declared_id) = row.parts();
            if entries.insert(sense.key, row).is_some() {
                duplicates.insert(sense.key);
            }
            let identity = declared_id.map_or(
                PredicateIdentity::Open(&sense.base_form, &sense.definition),
                PredicateIdentity::Declared,
            );
            if let Some(previous) = identities.insert(identity, sense.key) {
                duplicates.extend([previous, sense.key]);
            }
        }
        Self {
            entries,
            duplicates,
        }
    }

    fn get(&self, key: NonZeroU32) -> Result<&'a Predicate, ComposeReason> {
        if self.duplicates.contains(&key) {
            return Err(ComposeReason::DuplicateIdentity);
        }
        self.entries
            .get(&key)
            .copied()
            .ok_or(ComposeReason::InvalidReference)
    }
}

impl Predicate {
    fn parts(&self) -> (&PredicateSense, Option<u32>) {
        match self {
            Self::Declared(row) => (&row.sense, Some(row.declared_id)),
            Self::Open(row) => (&row.sense, None),
        }
    }

    fn bind(
        &self,
        input: &ComposeInput<'_>,
        surface: Option<ByteSpan>,
    ) -> Result<CandidatePredicate, ComposeReason> {
        let (sense, declared_id) = self.parts();
        let resolution = match declared_id.map(PredicateId::from) {
            Some(id) if input.schema().predicate(id).is_some() => PredicateResolution::Declared(id),
            Some(_) => return Err(ComposeReason::SchemaMismatch),
            None => PredicateResolution::Open,
        };
        let quote = surface.map(|span| span.verify(input)).transpose()?;
        let span = quote.as_ref().map(|quote| quote.span());
        let sense = AssertionPredicate::new(
            sense.base_form.clone(),
            sense.definition.clone(),
            quote.map(|quote| quote.text().into()),
            span,
            input
                .source()
                .and_then(|source| source.lang())
                .unwrap_or("und")
                .into(),
            resolution,
            input.memory_text(),
        )
        .map_err(|_| ComposeReason::MalformedCandidate)?;
        Ok(CandidatePredicate {
            sense,
            citation: span.map(CitationRef::Text),
        })
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(tag = "slot", rename_all = "snake_case", deny_unknown_fields)]
enum Role {
    Subject(Filler),
    Object(Filler),
    Recipient(Filler),
    Participant(Filler),
    Content(Content),
    Origin(Filler),
    Destination(Filler),
    Qualifiers(Qualifier),
    About(Filler),
    Location(Filler),
    Time(Filler),
    Reason(Reason),
    Manner(Filler),
    Condition(Filler),
    Quantity(Filler),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Filler {
    #[schemars(with = "SlotValue")]
    value: Value,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Content {
    #[schemars(with = "SlotValue")]
    value: Value,
    question: Option<WireQuestion>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Qualifier {
    #[schemars(with = "SlotValue")]
    value: Value,
    label: Box<str>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Reason {
    #[schemars(with = "SlotValue")]
    value: Value,
    purpose: Option<bool>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum WireQuestion {
    Whether,
    Which(SlotName),
}

impl From<WireQuestion> for Question {
    fn from(value: WireQuestion) -> Self {
        match value {
            WireQuestion::Whether => Self::Whether,
            WireQuestion::Which(slot) => Self::Which(slot.into()),
        }
    }
}

impl Role {
    fn decode(value: Value, input: &ComposeInput<'_>) -> Result<CandidateRole, ComposeReason> {
        let role: Self = serde_json::from_value(value).map_err(|_| ComposeReason::InvalidSlot)?;
        let (slot, filler) = match role {
            Self::Subject(filler) => (StructuralSlot::Subject, filler),
            Self::Object(filler) => (StructuralSlot::Object, filler),
            Self::Recipient(filler) => (StructuralSlot::Recipient, filler),
            Self::Participant(filler) => (StructuralSlot::Participant, filler),
            Self::Origin(filler) => (StructuralSlot::Origin, filler),
            Self::Destination(filler) => (StructuralSlot::Destination, filler),
            Self::About(filler) => (StructuralSlot::About, filler),
            Self::Location(filler) => (StructuralSlot::Location, filler),
            Self::Time(filler) => (StructuralSlot::Time, filler),
            Self::Manner(filler) => (StructuralSlot::Manner, filler),
            Self::Condition(filler) => (StructuralSlot::Condition, filler),
            Self::Quantity(filler) => (StructuralSlot::Quantity, filler),
            Self::Content(role) => {
                return Ok(CandidateRole::Content {
                    value: decode_slot(role.value, input)?,
                    question: role.question.map(Into::into),
                })
            }
            Self::Reason(role) => {
                return Ok(CandidateRole::Reason {
                    value: decode_slot(role.value, input)?,
                    purpose: role.purpose,
                })
            }
            Self::Qualifiers(role) => {
                return Ok(CandidateRole::Qualifier {
                    label: role.label,
                    value: decode_slot(role.value, input)?,
                })
            }
        };
        Ok(CandidateRole::Slot {
            slot,
            value: decode_slot(filler.value, input)?,
        })
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum SlotValue {
    Entity(EntitySlot),
    Literal(Literal),
    Quantity(Box<Quantity>),
    Time(Box<Time>),
    Assertion(AssertionReference),
}

fn decode_slot(value: Value, input: &ComposeInput<'_>) -> Result<CandidateSlot, ComposeReason> {
    let malformed = if value.get("time").is_some() {
        ComposeReason::MalformedTime
    } else if value.get("quantity").is_some() {
        ComposeReason::MalformedQuantity
    } else {
        ComposeReason::InvalidSlot
    };
    let slot: SlotValue = serde_path_to_error::deserialize(value).map_err(|error| {
        if matches!(malformed, ComposeReason::MalformedTime) {
            let path = error.path().to_string();
            let field = path.strip_prefix("time.").unwrap_or_default();
            let field = field
                .strip_prefix("parts[")
                .and_then(|part| part.split_once("].").map(|(_, field)| field))
                .unwrap_or(field);
            ComposeReason::MalformedTimeAt(TimeRejectionPath::for_field(field))
        } else {
            malformed
        }
    })?;
    match slot {
        SlotValue::Entity(entity) => Ok(CandidateSlot::Entity(entity.bind(input)?)),
        SlotValue::Literal(value) => value.bind(input),
        SlotValue::Quantity(value) => value.bind(input),
        SlotValue::Time(value) => value.bind(input),
        SlotValue::Assertion(value) => Ok(CandidateSlot::Assertion {
            target: CandidateRef::Local(value.id.get()),
            citation: value.citation.bind(input)?,
        }),
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum Citation {
    Quote(Quote),
    Source(SourceRole),
    Marker(CitationMarker),
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum CitationMarker {
    Inferred,
}

wire_enum!(SourceRole => CandidateSourceRole { Creator, Audience, Source, SegmentCreator });

impl Citation {
    fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateCitation, ComposeReason> {
        Ok(match self {
            Self::Quote(quote) => CandidateCitation::Quote(quote.citation(input)?),
            Self::Source(role) => CandidateCitation::Source(role.into()),
            Self::Marker(CitationMarker::Inferred) => CandidateCitation::Inferred,
        })
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum Entity {
    Finding(FindingQuote),
    Source(SourceRole),
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum EntitySlot {
    Finding(EntityFinding),
    Span(EntitySpan),
    Source(EntitySource),
    SourceRole(SourceRole),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct EntityFinding {
    span_id: u32,
    proposed_type: Option<ProposedEntityType>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct EntitySpan {
    span: ByteSpan,
    proposed_type: Option<ProposedEntityType>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct EntitySource {
    source_role: SourceRole,
    proposed_type: ProposedEntityType,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ProposedEntityType {
    base_form: Box<str>,
    definition: Box<str>,
}

impl EntitySlot {
    fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateEntity, ComposeReason> {
        let (reference, proposed_type) = match self {
            Self::Finding(row) => (
                CandidateEntityRef::Finding(SpanId(row.span_id)),
                row.proposed_type,
            ),
            Self::Span(row) => {
                let span = row.span.verify(input)?.span();
                let mut findings = input.window_findings().iter().filter(|finding| {
                    finding.span == span
                        && input.schema().detection_labels().kind(finding.label)
                            == Some(LabelGroupKind::Entity)
                });
                let Some(finding) = findings.next() else {
                    return Err(ComposeReason::MalformedCitation);
                };
                if findings.next().is_some() {
                    return Err(ComposeReason::MalformedCitation);
                }
                (CandidateEntityRef::Finding(finding.id), row.proposed_type)
            }
            Self::Source(row) => (
                CandidateEntityRef::Source(row.source_role.into()),
                Some(row.proposed_type),
            ),
            Self::SourceRole(role) => (CandidateEntityRef::Source(role.into()), None),
        };
        let proposed_type = proposed_type
            .map(|kind| {
                AssertionEntityType::new(
                    kind.base_form,
                    kind.definition,
                    EntityTypeResolution::Open,
                )
                .map_err(|_| ComposeReason::InvalidSlot)
            })
            .transpose()?;
        Ok(CandidateEntity {
            reference,
            proposed_type,
            unnamed: false,
        })
    }
}

impl Entity {
    fn into_reference(self) -> CandidateEntityRef {
        match self {
            Self::Finding(quote) => CandidateEntityRef::Finding(SpanId(quote.span_id)),
            Self::Source(role) => CandidateEntityRef::Source(role.into()),
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum Literal {
    Quoted(Quote),
    Free(FreeLiteral),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct FreeLiteral {
    #[schemars(length(min = 1, max = MAX_SLOT_SPAN_BYTES))]
    text: Box<str>,
    citation: NonTextCitation,
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum NonTextCitation {
    Source(SourceRole),
    Marker(CitationMarker),
}

impl Literal {
    fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateSlot, ComposeReason> {
        let (text, citation) = match self {
            Self::Quoted(quote) => {
                let citation = quote.citation(input)?;
                (
                    input.verify_local_citation(citation)?.text().into(),
                    CandidateCitation::Quote(citation),
                )
            }
            Self::Free(row) => (
                row.text,
                match row.citation {
                    NonTextCitation::Source(role) => CandidateCitation::Source(role.into()),
                    NonTextCitation::Marker(CitationMarker::Inferred) => {
                        CandidateCitation::Inferred
                    }
                },
            ),
        };
        Ok(CandidateSlot::Literal { text, citation })
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct AssertionReference {
    id: NonZeroU32,
    citation: Citation,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Quantity {
    magnitude: Magnitude,
    unit: Unit,
    property: Box<str>,
    of: Option<Referent>,
    approximate: bool,
    subset_of: Option<Subset>,
    inferred: bool,
    derived: bool,
    value_span: Option<Quote>,
    of_span: Option<Quote>,
    citation: Citation,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Magnitude {
    Span(ByteSpan),
    Value(DecimalText),
    Range(Range),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Range {
    low: Decimal,
    high: Decimal,
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum Decimal {
    Span(ByteSpan),
    Normalized(DecimalText),
}

#[derive(Deserialize, JsonSchema)]
#[serde(transparent)]
struct DecimalText(
    #[schemars(regex(pattern = r"^[+-]?[0-9]+(\.[0-9]+)?$"), length(max = 64))] Box<str>,
);

impl Decimal {
    fn bind(self, input: &ComposeInput<'_>) -> Result<Box<str>, ComposeReason> {
        match self {
            Self::Span(span) => Ok(span.verify(input)?.text().into()),
            Self::Normalized(value) => Ok(value.0),
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Unit {
    surface: Surface,
    code: Option<Box<str>>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum Surface {
    Quote(Quote),
    Free(FreeText),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct FreeText {
    text: Box<str>,
}

impl Surface {
    fn bind(
        self,
        input: &ComposeInput<'_>,
    ) -> Result<(Box<str>, Option<CitationRef>), ComposeReason> {
        match self {
            Self::Quote(quote) => {
                let citation = quote.citation(input)?;
                Ok((
                    input.verify_local_citation(citation)?.text().into(),
                    Some(citation),
                ))
            }
            Self::Free(row) => Ok((row.text, None)),
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Referent {
    Entity(Entity),
    Role(Box<str>),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Subset {
    assertion: NonZeroU32,
    ordinal: u16,
}

impl Quantity {
    fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateSlot, ComposeReason> {
        let mut value_span = self
            .value_span
            .map(|span| span.citation(input))
            .transpose()?;
        let value = match self.magnitude {
            Magnitude::Span(span) => {
                if value_span.is_some() {
                    return Err(ComposeReason::MalformedQuantity);
                }
                let quote = span.verify(input)?;
                value_span = Some(CitationRef::Text(quote.span()));
                QuantityValue::Value(quote.text().into())
            }
            Magnitude::Value(value) => QuantityValue::Value(value.0),
            Magnitude::Range(Range { low, high }) => QuantityValue::Range {
                low: low.bind(input)?,
                high: high.bind(input)?,
            },
        };
        let (unit, unit_span) = self.unit.surface.bind(input)?;
        let spans = CandidateQuantitySpans {
            value: value_span,
            unit: unit_span,
            of: self.of_span.map(|span| span.citation(input)).transpose()?,
        };
        if !valid_text(&unit, MAX_QUANTITY_UNIT_BYTES)
            || self
                .unit
                .code
                .as_deref()
                .is_some_and(|code| !valid_text(code, MAX_QUANTITY_UNIT_BYTES))
            || !valid_text(&self.property, MAX_SLOT_SPAN_BYTES)
        {
            return Err(ComposeReason::MalformedQuantity);
        }
        let of = match self.of {
            Some(Referent::Entity(entity)) => {
                Some(CandidateQuantityOf::Entity(entity.into_reference()))
            }
            Some(Referent::Role(role)) if valid_text(&role, 256) => {
                Some(CandidateQuantityOf::Role(role))
            }
            Some(Referent::Role(_)) => return Err(ComposeReason::MalformedQuantity),
            None => None,
        };
        let quantity = CandidateQuantity::new(CandidateQuantityParts {
            value,
            unit: QuantityUnit {
                text: unit,
                code: self.unit.code,
            },
            property: self.property,
            of,
            approximate: self.approximate,
            subset_of: self.subset_of.map(|reference| CandidateQuantityRef {
                assertion: CandidateRef::Local(reference.assertion.get()),
                ordinal: reference.ordinal,
            }),
            inferred: self.inferred,
            derived: self.derived,
            spans,
        })?;
        Ok(CandidateSlot::Quantity {
            value: Box::new(quantity),
            citation: self.citation.bind(input)?,
        })
    }
}

fn valid_text(text: &str, max_bytes: usize) -> bool {
    !text.trim().is_empty() && text.len() <= max_bytes
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Time {
    span: Option<Quote>,
    value: Option<Box<str>>,
    precision: Precision,
    zone: WireZone,
    approximate: bool,
    #[schemars(length(max = 2))]
    parts: Vec<TimePart>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum TimePart {
    Anchor(Anchor),
    Text(Box<str>),
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum WireZone {
    Floating,
    Iana(Box<str>),
    Offset(Box<str>),
}

impl WireZone {
    fn bind(self) -> Result<Zone, ComposeReason> {
        match self {
            Self::Floating => Ok(Zone::Floating),
            Self::Iana(id) => Ok(Zone::Iana(id)),
            Self::Offset(offset) => {
                let [sign @ (b'+' | b'-'), h1 @ b'0'..=b'9', h2 @ b'0'..=b'9', b':', m1 @ b'0'..=b'9', m2 @ b'0'..=b'9'] =
                    offset.as_bytes()
                else {
                    return Err(ComposeReason::MalformedTime);
                };
                let pair =
                    |first: u8, second: u8| i32::from(first - b'0') * 10 + i32::from(second - b'0');
                let hours = pair(*h1, *h2);
                let minutes = pair(*m1, *m2);
                if minutes >= 60 {
                    return Err(ComposeReason::MalformedTime);
                }
                let seconds = hours * 3600 + minutes * 60;
                ZoneOffset::from_seconds(if *sign == b'-' { -seconds } else { seconds })
                    .map(Zone::Offset)
                    .map_err(|_| ComposeReason::MalformedTime)
            }
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Anchor {
    target: AnchorTarget,
    relation: Relation,
    offset: Option<Offset>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum AnchorTarget {
    Assertion(NonZeroU32),
    Carried(CarriedAssertion),
    Source(SourceAnchor),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct CarriedAssertion {
    carried: NonZeroU32,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum SourceAnchor {
    CreatedAt,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Offset {
    Exact(Box<str>),
    AtMost(Box<str>),
}

impl Time {
    fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateSlot, ComposeReason> {
        let malformed = |field| ComposeReason::MalformedTimeAt(TimeRejectionPath::for_field(field));
        let (citation, span, mut text) = match self.span {
            Some(quote) => {
                let citation = quote.citation(input).map_err(|_| malformed("span"))?;
                let quote = input
                    .verify_local_citation(citation)
                    .map_err(|_| malformed("span"))?;
                (
                    Some(citation),
                    Some(quote.span()),
                    Some(quote.text().into()),
                )
            }
            None => (None, None, None),
        };
        let mut anchor = None;
        for part in self.parts {
            match part {
                TimePart::Anchor(value) if anchor.is_none() => anchor = Some(value),
                TimePart::Text(value) if text.is_none() => text = Some(value),
                TimePart::Anchor(_) => return Err(malformed("anchor")),
                TimePart::Text(_) => return Err(malformed("text")),
            }
        }
        let usage = anchor.map_or(ProposedTimeUse::Standalone, |anchor| {
            let relation = anchor.relation.into();
            let offset = anchor.offset.map(|offset| match offset {
                Offset::Exact(value) => AnchorOffset::Exact(value),
                Offset::AtMost(value) => AnchorOffset::AtMost(value),
            });
            match anchor.target {
                AnchorTarget::Assertion(id) => ProposedTimeUse::Assertion {
                    target: CandidateRef::Local(id.get()),
                    relation,
                    offset,
                },
                AnchorTarget::Carried(reference) => ProposedTimeUse::Assertion {
                    target: CandidateRef::Carried(reference.carried.get()),
                    relation,
                    offset,
                },
                AnchorTarget::Source(SourceAnchor::CreatedAt) => {
                    ProposedTimeUse::CreatedAt { relation, offset }
                }
            }
        });
        let time = AssertionTime::new(
            text,
            span,
            self.value,
            self.precision.into(),
            self.zone.bind().map_err(|_| malformed("zone"))?,
            self.approximate,
            None,
        )
        .map_err(|error| {
            malformed(match error {
                AssertionTimeError::Text => "text",
                AssertionTimeError::Citation(_) | AssertionTimeError::CitationText => "span",
                AssertionTimeError::Value | AssertionTimeError::Bounds => "value",
                AssertionTimeError::Zone => "zone",
                AssertionTimeError::Offset => "anchor.offset",
            })
        })?;
        time.validate_for_text(input.memory_text())
            .map_err(|_| malformed("span"))?;
        Ok(CandidateSlot::Time(Box::new(ProposedTime::new(
            time, usage, citation,
        )?)))
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Attribution {
    agent: Agent,
    basis: Basis,
    span: Option<Quote>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum NamedAgent {
    Entity(Entity),
    Literal(Surface),
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum Agent {
    Named(NamedAgent),
    Source(SourceRole),
}

impl Attribution {
    fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateAttribution, ComposeReason> {
        let mut span = self.span.map(|span| span.citation(input)).transpose()?;
        let agent = match self.agent {
            Agent::Named(NamedAgent::Entity(entity)) => {
                CandidateAttributionAgent::Entity(entity.into_reference())
            }
            Agent::Named(NamedAgent::Literal(surface)) => {
                let (text, agent_span) = surface.bind(input)?;
                span = span.or(agent_span);
                CandidateAttributionAgent::Literal(text)
            }
            Agent::Source(role) => CandidateAttributionAgent::Source(role.into()),
        };
        Ok(CandidateAttribution {
            agent,
            basis: self.basis.into(),
            span,
        })
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Link {
    kind: WireLinkKind,
    target: NonZeroU32,
}

impl Link {
    fn into_candidate(self) -> CandidateLink {
        CandidateLink {
            kind: self.kind.into(),
            target: CandidateRef::Local(self.target.get()),
        }
    }
}
