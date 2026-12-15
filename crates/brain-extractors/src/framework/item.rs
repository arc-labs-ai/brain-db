//! Extractor output types.
//!
//! `ExtractedItem` is what `Extractor::run` emits before resolver
//! and persistence. Mentions carry qnames (not interned ids) so
//! the resolver can fail gracefully if the registry doesn't have
//! the target type yet.

use serde::{Deserialize, Serialize};

/// Sum type covering all per-mention output kinds.
// The `Mention` suffix is the domain noun — every payload here is a
// span-level "mention" (vs. a resolved entity / statement / relation).
// Stripping the suffix would conflate the variants with the underlying
// resolved-form types of the same names elsewhere in `brain-core`.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExtractedItem {
    EntityMention(EntityMention),
    StatementMention(StatementMention),
    RelationMention(RelationMention),
    RoleClaim(Box<(StatementMention, brain_metadata::ClaimRoles)>),
    AnsweredQuestion {
        text: String,
        answer: brain_metadata::SourceSpan,
        extractor_id: u32,
    },
}

impl ExtractedItem {
    #[must_use]
    pub fn confidence(&self) -> f32 {
        match self {
            Self::EntityMention(m) => m.confidence,
            Self::StatementMention(m) => m.confidence,
            Self::RelationMention(m) => m.confidence,
            Self::RoleClaim(claim) => claim.0.confidence,
            Self::AnsweredQuestion { .. } => 1.0,
        }
    }

    #[must_use]
    pub fn extractor_id(&self) -> u32 {
        match self {
            Self::EntityMention(m) => m.extractor_id,
            Self::StatementMention(m) => m.extractor_id,
            Self::RelationMention(m) => m.extractor_id,
            Self::RoleClaim(claim) => claim.0.extractor_id,
            Self::AnsweredQuestion { extractor_id, .. } => *extractor_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityMention {
    /// Canonical type qname e.g. `"fixture:Person"`. Resolver
    /// converts to `EntityTypeId` at persistence time.
    pub entity_type_qname: String,
    /// The matched text. UTF-8 slice of `memory.text[start..end]`.
    pub text: String,
    /// Byte-offset range within `memory.text`. UTF-8-safe; both
    /// ends fall on character boundaries.
    pub start: usize,
    pub end: usize,
    pub confidence: f32,
    pub extractor_id: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementMention {
    /// Statement kind on the mention wire: the `brain_core::StatementKind`
    /// byte plus one. 1=Fact, 2=Preference, 3=Event, 4=Attribute,
    /// 5=Relation, 6=Directive; 7 or above is a user-declared `Custom`
    /// kind (`StatementKind::FIRST_CUSTOM_BYTE` is 6). The kind set is
    /// open, so a consumer must not treat the six built-ins as
    /// exhaustive. The apply pass decodes this byte back by subtracting
    /// one, and a 0 decodes as Fact.
    pub kind: u8,
    /// Optional — extractor may not always extract subject inline.
    pub subject_text: Option<String>,
    /// Canonical predicate qname e.g. `"brain:prefers"`.
    pub predicate_qname: String,
    /// Optional — Memory / Statement object kinds carry no inline
    /// text.
    pub object_text: Option<String>,
    pub confidence: f32,
    pub extractor_id: u32,
    /// LLM's per-extraction statefulness signal. The extractor pipeline
    /// uses this verbatim for `brain:fact` wildcard-sink rows; for
    /// schema-declared predicates the registry's
    /// `PredicateDefinition.is_stateful` wins.
    pub is_stateful: bool,
    /// When true, the statement's subject is the *source memory itself*
    /// (`SubjectRef::Memory`), not an entity — `subject_text` is ignored.
    pub subject_is_memory: bool,
    /// When true, `object_text` names an entity (e.g. "Acme Corp", "Paris")
    /// and the apply pass resolves/mints it as an entity-object node; when
    /// false it's a literal value kept as text ("blue", "200"). The LLM tier
    /// sets this; a declared predicate's `object_type_constraint` overrides it,
    /// and an object already surfaced as an entity this cycle links regardless.
    pub object_is_entity: bool,
    /// Timestamp for a statement projected directly by an extractor.
    pub event_at_unix_nanos: Option<u64>,
    /// When true, the subject is the *writing space itself* — a first-person
    /// statement ("I prefer dark roast", "yo soy vegetariano", "私は…"). The LLM
    /// tier sets this from meaning, NOT a pronoun list, so it is language-neutral.
    /// The apply pass routes such statements to the space's self-entity
    /// (`EntityId::from(space_id)`) instead of dropping the first-person surface
    /// as non-referential.
    pub subject_is_self: bool,
    /// When true, the source text RETRACTS this prior fact ("not at Google
    /// anymore", "no longer drinks coffee"): the apply pass tombstones the
    /// matching current statement(s) for (subject, predicate, object) instead
    /// of creating a new row. The LLM sets this from meaning, not a keyword
    /// list.
    pub retract: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationMention {
    /// Canonical relation-type qname e.g. `"example:managed_by"`.
    pub relation_type_qname: String,
    /// Required: relation mentions always carry both endpoints.
    pub subject_text: String,
    pub object_text: String,
    pub confidence: f32,
    pub extractor_id: u32,
}

/// The provider envelope keeps each proposal at its response ordinal.
pub mod composition {
    use std::collections::HashSet;
    use std::num::NonZeroU32;

    use brain_core::nodes::assertion::{MAX_QUANTITY_UNIT_BYTES, MAX_SLOT_SPAN_BYTES};
    use brain_core::nodes::assertion_derivation::{
        AssertionCandidate, AssertionCandidateParts, CandidateAttribution,
        CandidateAttributionAgent, CandidateCitation, CandidateEntity, CandidateEntityRef,
        CandidateLink, CandidateOutcome, CandidatePredicate, CandidateQuantity,
        CandidateQuantityOf, CandidateQuantityParts, CandidateQuantityRef, CandidateQuantitySpans,
        CandidateRef, CandidateRole, CandidateSlot, CandidateSourceRole, CitationRef,
        ComposeFailure, ComposeReason, ComposedAssertions, ComposedCandidate, ProposedTime,
        ProposedTimeUse, SpanId, TimeRejectionPath, MAX_DERIVATION_CANDIDATES,
    };
    use brain_core::nodes::{
        AnchorOffset, AnchorRelation, AssertionEntityType, AssertionKind, AssertionPredicate,
        AssertionTime, AssertionTimeError, AttributionBasis, EntityTypeResolution, LinkKind,
        Modality, Polarity, PredicateResolution, QuantityUnit, QuantityValue, Question, Recurrence,
        StructuralSlot, Zone,
    };
    use brain_core::time::{Span, TimePrecision, ZoneOffset};
    use brain_core::PredicateId;
    use serde::{Deserialize, Deserializer};
    use serde_json::Value;

    use crate::framework::assertion_stages::{ComposeInput, StageOutput};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Envelope {
        candidates: Vec<Value>,
    }

    pub fn decode(
        input: ComposeInput<'_>,
        document: &str,
    ) -> Result<StageOutput<ComposedAssertions>, ComposeFailure> {
        input.check_document_size(document.len())?;
        let envelope: Envelope =
            serde_json::from_str(document).map_err(|_| ComposeFailure::InvalidOutput)?;
        if envelope.candidates.len()
            > input
                .limits()
                .candidates
                .max_candidates
                .min(MAX_DERIVATION_CANDIDATES)
        {
            return Err(ComposeFailure::LimitExceeded);
        }
        let local_ids: HashSet<_> = envelope
            .candidates
            .iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_u64()?;
                u32::try_from(id).ok()
            })
            .collect();
        let candidates = (0u32..)
            .zip(envelope.candidates)
            .map(|(ordinal, value)| ComposedCandidate {
                ordinal,
                outcome: match Candidate::decode(value, &input) {
                    Ok(mut candidate) => {
                        candidate.remap_references(|target| match target {
                            CandidateRef::Local(id)
                                if !local_ids.contains(&id)
                                    && input
                                        .carried_times()
                                        .iter()
                                        .any(|(carried, _)| *carried == id) =>
                            {
                                CandidateRef::Carried(id)
                            }
                            _ => target,
                        });
                        CandidateOutcome::Decoded(candidate)
                    }
                    Err(reason) => CandidateOutcome::Rejected(reason),
                },
            })
            .collect();
        input.complete(document.len(), candidates)
    }

    macro_rules! wire_enum {
        ($wire:ident => $domain:ident { $($variant:ident),+ $(,)? }) => {
            #[derive(Clone, Copy, Deserialize)]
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

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Candidate {
        id: NonZeroU32,
        text: Box<str>,
        span: Quote,
        kind: Kind,
        #[serde(deserialize_with = "nullable")]
        predicate: Option<Predicate>,
        roles: Vec<Value>,
        circumstances: Vec<Value>,
        polarity: WirePolarity,
        modality: WireModality,
        recurrence: WireRecurrence,
        attribution: Vec<Attribution>,
        links: Vec<Link>,
        nested: bool,
        schema_generation: Box<str>,
    }

    impl Candidate {
        fn decode(
            value: Value,
            input: &ComposeInput<'_>,
        ) -> Result<AssertionCandidate, ComposeReason> {
            let row: Self =
                serde_json::from_value(value).map_err(|_| ComposeReason::MalformedCandidate)?;
            if row.roles.len().saturating_add(row.circumstances.len())
                > input.limits().candidates.max_roles
                || row.attribution.len() > 16
                || row.links.len() > 32
            {
                return Err(ComposeReason::LimitExceeded);
            }
            let schema_generation = input.schema().schema_generation_id();
            if !matches_generation(&row.schema_generation, schema_generation.as_bytes()) {
                return Err(ComposeReason::SchemaMismatch);
            }
            let span = row.span.citation(input)?;
            let predicate = row
                .predicate
                .map(|predicate| predicate.bind(input))
                .transpose()?;
            let bind_roles = |rows: Vec<Value>| {
                rows.into_iter()
                    .map(|role| Role::decode(role, input))
                    .collect::<Result<Vec<_>, _>>()
            };
            AssertionCandidate::new(AssertionCandidateParts {
                id: row.id.get(),
                text: row.text,
                span,
                kind: row.kind.into(),
                predicate,
                roles: bind_roles(row.roles)?,
                circumstances: bind_roles(row.circumstances)?,
                polarity: row.polarity.into(),
                modality: row.modality.into(),
                recurrence: row.recurrence.into(),
                attribution: row
                    .attribution
                    .into_iter()
                    .map(|step| step.bind(input))
                    .collect::<Result<_, _>>()?,
                links: row.links.into_iter().map(Link::into_candidate).collect(),
                nested: row.nested,
                schema_generation,
            })
        }
    }

    fn matches_generation(encoded: &str, bytes: &[u8; 32]) -> bool {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        encoded.len() == 2 * bytes.len()
            && encoded
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .zip(bytes)
                .all(|(pair, byte)| {
                    *pair == [HEX[usize::from(byte >> 4)], HEX[usize::from(byte & 15)]]
                })
    }

    #[derive(Clone, Copy, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ByteSpan {
        start: u32,
        end: u32,
    }

    #[derive(Clone, Copy, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FindingQuote {
        span_id: u32,
    }

    #[derive(Clone, Copy, Deserialize)]
    #[serde(untagged)]
    enum Quote {
        Span(ByteSpan),
        Finding(FindingQuote),
    }

    impl Quote {
        fn citation(self, input: &ComposeInput<'_>) -> Result<CitationRef, ComposeReason> {
            let citation = match self {
                Self::Span(span) => CitationRef::Text(
                    Span::new(span.start, span.end)
                        .map_err(|_| ComposeReason::MalformedCitation)?,
                ),
                Self::Finding(quote) => CitationRef::Finding(SpanId(quote.span_id)),
            };
            input.verify_citation(citation)?;
            Ok(citation)
        }
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Predicate {
        base_form: Box<str>,
        definition: Box<str>,
        #[serde(deserialize_with = "nullable")]
        text: Option<Box<str>>,
        #[serde(deserialize_with = "nullable")]
        span: Option<Quote>,
        lang: Box<str>,
        resolution: Resolution,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum Resolution {
        Declared(PredicateId),
        Open,
    }

    impl Predicate {
        fn bind(self, input: &ComposeInput<'_>) -> Result<CandidatePredicate, ComposeReason> {
            let resolution = match self.resolution {
                Resolution::Declared(id) => {
                    if input.schema().predicate(id).is_none() {
                        return Err(ComposeReason::MalformedCandidate);
                    }
                    PredicateResolution::Declared(id)
                }
                Resolution::Open => PredicateResolution::Open,
            };
            let citation = self.span.map(|span| span.citation(input)).transpose()?;
            let span = citation
                .map(|citation| input.verify_citation(citation).map(|q| q.span()))
                .transpose()?;
            let sense = AssertionPredicate::new(
                self.base_form,
                self.definition,
                self.text,
                span,
                self.lang,
                resolution,
                input.memory_text(),
            )
            .map_err(|error| match error {
                brain_core::nodes::ValueError::PredicateCitation
                | brain_core::nodes::ValueError::Citation { .. }
                | brain_core::nodes::ValueError::CitationText(_) => {
                    ComposeReason::MalformedCitation
                }
                _ => ComposeReason::MalformedCandidate,
            })?;
            Ok(CandidatePredicate { sense, citation })
        }
    }

    #[derive(Deserialize)]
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

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Filler {
        value: Value,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Content {
        value: Value,
        #[serde(deserialize_with = "nullable")]
        question: Option<WireQuestion>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Qualifier {
        value: Value,
        label: Box<str>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Reason {
        value: Value,
        #[serde(deserialize_with = "nullable")]
        purpose: Option<bool>,
    }

    #[derive(Deserialize)]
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
            let role: Self =
                serde_json::from_value(value).map_err(|_| ComposeReason::InvalidSlot)?;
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

    #[derive(Deserialize)]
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
                ComposeReason::MalformedTimeAt(TimeRejectionPath::for_field(field))
            } else {
                malformed
            }
        })?;
        match slot {
            SlotValue::Entity(entity) => Ok(CandidateSlot::Entity(entity.bind()?)),
            SlotValue::Literal(value) => Ok(CandidateSlot::Literal {
                text: value.text,
                citation: value.citation.bind(input)?,
            }),
            SlotValue::Quantity(value) => value.bind(input),
            SlotValue::Time(value) => value.bind(input),
            SlotValue::Assertion(value) => Ok(CandidateSlot::Assertion {
                target: CandidateRef::Local(value.id.get()),
                citation: value.citation.bind(input)?,
            }),
        }
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Citation {
        Quote(Quote),
        Source(SourceRole),
        Marker(CitationMarker),
    }

    #[derive(Deserialize)]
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

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Entity {
        Finding(FindingQuote),
        Source(SourceRole),
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum EntitySlot {
        Finding(EntityFinding),
        Source(EntitySource),
        SourceRole(SourceRole),
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct EntityFinding {
        span_id: u32,
        proposed_type: Option<ProposedEntityType>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct EntitySource {
        source_role: SourceRole,
        proposed_type: ProposedEntityType,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ProposedEntityType {
        base_form: Box<str>,
        definition: Box<str>,
    }

    impl EntitySlot {
        fn bind(self) -> Result<CandidateEntity, ComposeReason> {
            let (reference, proposed_type) = match self {
                Self::Finding(row) => (
                    CandidateEntityRef::Finding(SpanId(row.span_id)),
                    row.proposed_type,
                ),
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

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Literal {
        text: Box<str>,
        citation: Citation,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct AssertionReference {
        id: NonZeroU32,
        citation: Citation,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Quantity {
        #[serde(default, deserialize_with = "present")]
        value: Option<Box<str>>,
        #[serde(default, deserialize_with = "present")]
        range: Option<Range>,
        unit: Unit,
        property: Box<str>,
        #[serde(deserialize_with = "nullable")]
        of: Option<Referent>,
        approximate: bool,
        #[serde(deserialize_with = "nullable")]
        subset_of: Option<Subset>,
        inferred: bool,
        derived: bool,
        spans: QuantitySpans,
        citation: Citation,
    }

    fn nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
        d: D,
    ) -> Result<Option<T>, D::Error> {
        Option::deserialize(d)
    }

    fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
        d: D,
    ) -> Result<Option<T>, D::Error> {
        T::deserialize(d).map(Some)
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Range {
        low: Box<str>,
        high: Box<str>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Unit {
        text: Box<str>,
        #[serde(deserialize_with = "nullable")]
        code: Option<Box<str>>,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum Referent {
        Entity(Entity),
        Role(Box<str>),
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Subset {
        assertion: NonZeroU32,
        ordinal: u16,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct QuantitySpans {
        #[serde(deserialize_with = "nullable")]
        value: Option<Quote>,
        #[serde(deserialize_with = "nullable")]
        unit: Option<Quote>,
        #[serde(deserialize_with = "nullable")]
        of: Option<Quote>,
    }

    impl Quantity {
        fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateSlot, ComposeReason> {
            let value = match (self.value, self.range) {
                (Some(value), None) => QuantityValue::Value(value),
                (None, Some(Range { low, high })) => QuantityValue::Range { low, high },
                _ => return Err(ComposeReason::MalformedQuantity),
            };
            let check_span = |span: Quote| span.citation(input);
            let spans = CandidateQuantitySpans {
                value: self.spans.value.map(check_span).transpose()?,
                unit: self.spans.unit.map(check_span).transpose()?,
                of: self.spans.of.map(check_span).transpose()?,
            };
            if !valid_text(&self.unit.text, MAX_QUANTITY_UNIT_BYTES)
                || self
                    .unit
                    .code
                    .as_deref()
                    .is_some_and(|code| !valid_text(code, MAX_QUANTITY_UNIT_BYTES))
                || !valid_text(&self.property, MAX_SLOT_SPAN_BYTES)
            {
                return Err(ComposeReason::MalformedQuantity);
            }
            if let Some(unit) = spans.unit {
                if input.verify_citation(unit)?.text() != self.unit.text.as_ref() {
                    return Err(ComposeReason::MalformedCitation);
                }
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
                    text: self.unit.text,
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

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Time {
        #[serde(deserialize_with = "nullable")]
        text: Option<Box<str>>,
        #[serde(deserialize_with = "nullable")]
        span: Option<Quote>,
        #[serde(deserialize_with = "nullable")]
        value: Option<Box<str>>,
        precision: Precision,
        zone: WireZone,
        approximate: bool,
        #[serde(deserialize_with = "nullable")]
        anchor: Option<Anchor>,
    }

    #[derive(Deserialize)]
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
                    let pair = |first: u8, second: u8| {
                        i32::from(first - b'0') * 10 + i32::from(second - b'0')
                    };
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

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Anchor {
        target: AnchorTarget,
        relation: Relation,
        #[serde(deserialize_with = "nullable")]
        offset: Option<Offset>,
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum AnchorTarget {
        Assertion(NonZeroU32),
        Source(SourceAnchor),
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum SourceAnchor {
        CreatedAt,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum Offset {
        Exact(Box<str>),
        AtMost(Box<str>),
    }

    impl Time {
        fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateSlot, ComposeReason> {
            let malformed =
                |field| ComposeReason::MalformedTimeAt(TimeRejectionPath::for_field(field));
            let (citation, span) = match self.span {
                Some(quote) => {
                    let citation = quote.citation(input).map_err(|_| malformed("span"))?;
                    let span = input
                        .verify_citation(citation)
                        .map_err(|_| malformed("span"))?
                        .span();
                    (Some(citation), Some(span))
                }
                None => (None, None),
            };
            let usage = self.anchor.map_or(ProposedTimeUse::Standalone, |anchor| {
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
                    AnchorTarget::Source(SourceAnchor::CreatedAt) => {
                        ProposedTimeUse::CreatedAt { relation, offset }
                    }
                }
            });
            let time = AssertionTime::new(
                self.text,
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

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Attribution {
        agent: Agent,
        basis: Basis,
        #[serde(deserialize_with = "nullable")]
        span: Option<Quote>,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum NamedAgent {
        Entity(Entity),
        Literal(Box<str>),
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Agent {
        Named(NamedAgent),
        Source(SourceRole),
    }

    impl Attribution {
        fn bind(self, input: &ComposeInput<'_>) -> Result<CandidateAttribution, ComposeReason> {
            let span = self.span.map(|span| span.citation(input)).transpose()?;
            let agent = match self.agent {
                Agent::Named(NamedAgent::Entity(entity)) => {
                    CandidateAttributionAgent::Entity(entity.into_reference())
                }
                Agent::Named(NamedAgent::Literal(text)) => CandidateAttributionAgent::Literal(text),
                Agent::Source(role) => CandidateAttributionAgent::Source(role.into()),
            };
            Ok(CandidateAttribution {
                agent,
                basis: self.basis.into(),
                span,
            })
        }
    }

    #[derive(Deserialize)]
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
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn em() -> EntityMention {
        EntityMention {
            entity_type_qname: "fixture:Person".into(),
            text: "Alice".into(),
            start: 0,
            end: 5,
            confidence: 0.7,
            extractor_id: 1,
        }
    }

    #[test]
    fn entity_mention_round_trips_serde_json() {
        let m = em();
        let s = serde_json::to_string(&ExtractedItem::EntityMention(m.clone())).unwrap();
        let back: ExtractedItem = serde_json::from_str(&s).unwrap();
        assert_eq!(back, ExtractedItem::EntityMention(m));
    }

    #[test]
    fn statement_mention_includes_optional_subject_object() {
        let m = StatementMention {
            kind: 2, // Preference
            subject_text: Some("Alice".into()),
            subject_is_memory: false,
            predicate_qname: "brain:prefers".into(),
            object_text: Some("async meetings".into()),
            confidence: 0.85,
            extractor_id: 2,
            is_stateful: true,
            object_is_entity: false,
            event_at_unix_nanos: None,
            subject_is_self: false,
            retract: false,
        };
        let s = serde_json::to_string(&ExtractedItem::StatementMention(m.clone())).unwrap();
        assert!(s.contains("\"subject_text\":\"Alice\""));
        assert!(s.contains("\"predicate_qname\":\"brain:prefers\""));
        let back: ExtractedItem = serde_json::from_str(&s).unwrap();
        assert_eq!(back, ExtractedItem::StatementMention(m));
    }

    #[test]
    fn relation_mention_requires_subject_and_object() {
        let m = RelationMention {
            relation_type_qname: "example:managed_by".into(),
            subject_text: "Bob".into(),
            object_text: "Priya".into(),
            confidence: 0.9,
            extractor_id: 3,
        };
        let s = serde_json::to_string(&ExtractedItem::RelationMention(m.clone())).unwrap();
        let back: ExtractedItem = serde_json::from_str(&s).unwrap();
        assert_eq!(back, ExtractedItem::RelationMention(m));
    }

    #[test]
    fn extracted_item_confidence_helper() {
        let item = ExtractedItem::EntityMention(em());
        assert!((item.confidence() - 0.7).abs() < 1e-6);
        assert_eq!(item.extractor_id(), 1);
    }
}
