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
    /// Canonical type qname e.g. `"brain:Person"`. Resolver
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
    /// Canonical relation-type qname e.g. `"brain:reports_to"`.
    pub relation_type_qname: String,
    /// Required: relation mentions always carry both endpoints.
    pub subject_text: String,
    pub object_text: String,
    pub confidence: f32,
    pub extractor_id: u32,
}

/// The provider envelope keeps each proposed assertion at its response ordinal.
pub mod composition {
    use std::num::NonZeroU32;
    use std::sync::OnceLock;

    use brain_core::nodes::assertion::{
        AssertionLiteral, FactType, Modality, Polarity, SlotRole, SourceRole, MAX_EVIDENCE_SPANS,
        MAX_QUANTITIES,
    };
    use brain_core::nodes::assertion_derivation::{
        AssertionCandidate, CandidateOutcome, CandidatePredicate, CandidateQuantity, CandidateRole,
        CandidateSlot, CitationRef, ComposeFailure, ComposeReason, ComposedAssertions,
        ComposedCandidate, LabelGroupKind, ProposedTime, ProposedTimeUse, SpanId,
        TimeRejectionPath, MAX_DERIVATION_CANDIDATES, MAX_TIME_PROPOSALS,
    };
    use brain_core::time::{
        Alignment, CivilDateTime, Direction, RelativeAnchor, Span, TimeExpression, TimeExtent,
        TimePoint, TimePrecision, TimeUnit,
    };
    use brain_core::PredicateId;
    use schemars::{generate::SchemaSettings, JsonSchema};
    use serde::Deserialize;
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
        let candidates = (0u32..)
            .zip(envelope.candidates)
            .map(|(ordinal, value)| ComposedCandidate {
                ordinal,
                outcome: match Candidate::decode(value, &input) {
                    Ok(candidate) => CandidateOutcome::Decoded(candidate),
                    Err(reason) => CandidateOutcome::Rejected(reason),
                },
            })
            .collect();
        input.complete(document.len(), candidates)
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Candidate {
        evidence: Vec<Citation>,
        reporter: Option<Slot>,
        predicate_id: Option<PredicateId>,
        predicate_surface: Citation,
        fact_type: FactType,
        roles: Vec<Role>,
        quantities: Value,
        polarity: Polarity,
        modality: Modality,
        #[serde(default)]
        times: Value,
    }

    impl Candidate {
        fn decode(
            value: Value,
            input: &ComposeInput<'_>,
        ) -> Result<AssertionCandidate, ComposeReason> {
            let candidate: Self =
                serde_json::from_value(value).map_err(|_| ComposeReason::MalformedCandidate)?;
            if candidate.evidence.len() > MAX_EVIDENCE_SPANS
                || candidate.roles.len() > input.limits().candidates.max_roles
            {
                return Err(ComposeReason::LimitExceeded);
            }
            let surface = candidate.predicate_surface.span(input)?;
            let predicate = match candidate.predicate_id {
                Some(id) => CandidatePredicate::Declared { id, surface },
                None => CandidatePredicate::Unresolved { surface },
            };
            let quantities: Vec<Quantity> = decode_array(
                candidate.quantities,
                MAX_QUANTITIES,
                ComposeReason::MalformedQuantity,
            )?;
            let times = decode_times(candidate.times, input)?;
            let grounding = SlotGrounding {
                input,
                times: &times,
            };
            AssertionCandidate::new(
                candidate
                    .evidence
                    .into_iter()
                    .map(Citation::into_ref)
                    .collect(),
                candidate
                    .reporter
                    .map(|slot| grounding.bind(slot))
                    .transpose()?,
                predicate,
                candidate.fact_type,
                candidate
                    .roles
                    .into_iter()
                    .map(|role| {
                        Ok(CandidateRole {
                            role: role.role,
                            value: grounding.bind(role.value)?,
                        })
                    })
                    .collect::<Result<_, _>>()?,
                quantities
                    .into_iter()
                    .map(Quantity::into_candidate)
                    .collect::<Result<_, _>>()?,
                candidate.polarity,
                candidate.modality,
                times,
            )
        }
    }

    fn decode_array<T: serde::de::DeserializeOwned>(
        value: Value,
        limit: usize,
        malformed: ComposeReason,
    ) -> Result<Vec<T>, ComposeReason> {
        let rows = value.as_array().ok_or(malformed)?;
        if rows.len() > limit {
            return Err(ComposeReason::LimitExceeded);
        }
        serde_json::from_value(value).map_err(|_| malformed)
    }

    fn decode_times(
        value: Value,
        input: &ComposeInput<'_>,
    ) -> Result<Vec<ProposedTime>, ComposeReason> {
        let Value::Array(rows) = value else {
            return Err(ComposeReason::MalformedTimeAt(TimeRejectionPath::ARRAY));
        };
        if rows.len() > MAX_TIME_PROPOSALS {
            return Err(ComposeReason::LimitExceeded);
        }
        rows.into_iter()
            .enumerate()
            .map(|(index, row)| {
                let malformed = |field| {
                    ComposeReason::MalformedTimeAt(TimeRejectionPath::for_proposal(index, field))
                };
                let time: Time = serde_path_to_error::deserialize(row)
                    .map_err(|error| time_decode_error(index, &error))?;
                time.into_candidate(input).map_err(malformed)
            })
            .collect()
    }

    fn time_decode_error(
        index: usize,
        error: &serde_path_to_error::Error<serde_json::Error>,
    ) -> ComposeReason {
        let mut path = error.path().to_string();
        let message = error.inner().to_string();
        if let Some(field) = message
            .strip_prefix("missing field `")
            .and_then(|s| s.strip_suffix('`'))
        {
            if path == "." {
                path.clear();
            } else {
                path.push('.');
            }
            path.push_str(field);
        }
        ComposeReason::MalformedTimeAt(TimeRejectionPath::for_proposal(index, &path))
    }

    #[derive(Clone, Copy, Deserialize, JsonSchema)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum Citation {
        SpanId(u32),
        Span(Span),
    }

    impl Citation {
        fn into_ref(self) -> CitationRef {
            match self {
                Self::SpanId(id) => CitationRef::Finding(SpanId(id)),
                Self::Span(span) => CitationRef::Text(span),
            }
        }

        fn span(self, input: &ComposeInput<'_>) -> Result<Span, ComposeReason> {
            self.into_ref()
                .verify(input.findings(), input.text())
                .map(|citation| citation.span())
                .map_err(|_| ComposeReason::MalformedCitation)
        }

        fn time_quote(self, input: &ComposeInput<'_>) -> Option<(CitationRef, Span)> {
            let quote = self.into_ref();
            let verified = quote.verify(input.findings(), input.text()).ok()?;
            if let Some(finding) = verified.finding() {
                if input.schema().detection_labels().kind(finding.label)
                    != Some(LabelGroupKind::TimeExpression)
                {
                    return None;
                }
            }
            Some((quote, verified.span()))
        }
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum Slot {
        SpanId(u32),
        Literal {
            citation: Citation,
            value: AssertionLiteral,
        },
        Unresolved {
            citation: Citation,
        },
        SourceRole(SourceRole),
    }

    struct SlotGrounding<'a, 'source> {
        input: &'a ComposeInput<'source>,
        times: &'a [ProposedTime],
    }

    impl SlotGrounding<'_, '_> {
        fn bind(&self, slot: Slot) -> Result<CandidateSlot, ComposeReason> {
            let slot = match slot {
                Slot::SpanId(id) => CandidateSlot::SpanId(SpanId(id)),
                Slot::Literal { citation, value } => CandidateSlot::Literal {
                    citation: citation.into_ref(),
                    value,
                },
                Slot::Unresolved { citation } => CandidateSlot::Unresolved {
                    citation: citation.into_ref(),
                },
                Slot::SourceRole(role) => return Ok(CandidateSlot::SourceRole(role)),
            };
            let Some(citation) = slot.citation() else {
                return Ok(slot);
            };
            let input = self.input;
            let Ok(quote) = citation.verify(input.findings(), input.text()) else {
                return Ok(slot);
            };
            let labels = input.schema().detection_labels();
            if let Some(finding) = quote.finding() {
                return match labels.kind(finding.label) {
                    Some(LabelGroupKind::TimeExpression) => Err(ComposeReason::MalformedCitation),
                    Some(LabelGroupKind::Entity) => Ok(CandidateSlot::SpanId(finding.id)),
                    _ if self.is_time_quote(quote.span()) => Err(ComposeReason::MalformedCitation),
                    _ => Ok(slot),
                };
            }

            let span = quote.span();
            let key = |span: Span| (span.start(), span.end());
            let findings = input.findings().as_slice();
            let start = findings.partition_point(|finding| key(finding.span) < key(span));
            let mut entity = None;
            let mut ambiguous = false;
            for finding in findings[start..]
                .iter()
                .take_while(|finding| finding.span == span)
            {
                match labels.kind(finding.label) {
                    Some(LabelGroupKind::TimeExpression) => {
                        return Err(ComposeReason::MalformedCitation)
                    }
                    Some(LabelGroupKind::Entity) => {
                        ambiguous |= entity.replace(finding.id).is_some();
                    }
                    _ => {}
                }
            }
            if self.is_time_quote(span) {
                return Err(ComposeReason::MalformedCitation);
            }
            Ok(match entity {
                Some(id) if !ambiguous => CandidateSlot::SpanId(id),
                _ => slot,
            })
        }

        fn is_time_quote(&self, span: Span) -> bool {
            self.times.iter().any(|time| {
                time.verify_quote(self.input.findings(), self.input.text())
                    .is_ok_and(|quote| quote.is_some_and(|quote| quote.span() == span))
            })
        }
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Role {
        role: SlotRole,
        value: Slot,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Quantity {
        value: f64,
        amount: Citation,
        unit: Option<Citation>,
        of: Option<Citation>,
        approximate: bool,
    }

    impl Quantity {
        fn into_candidate(self) -> Result<CandidateQuantity, ComposeReason> {
            CandidateQuantity::new(
                self.value,
                self.amount.into_ref(),
                self.unit.map(Citation::into_ref),
                self.of.map(Citation::into_ref),
                self.approximate,
            )
        }
    }

    #[derive(Deserialize, JsonSchema)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum Time {
        Absolute {
            value: AbsolutePoint,
            precision: TimePrecision,
            use_as: TimeUse,
            quote: Citation,
        },
        Relative {
            anchor: RelativeAnchor,
            #[schemars(range(min = 0))]
            offset: i32,
            unit: TimeUnit,
            align: Alignment,
            direction: Direction,
            span: Extent,
            approximate: bool,
            use_as: TimeUse,
            quote: Citation,
        },
        BetweenAssertions {
            start: u32,
            end: u32,
            quote: Citation,
        },
        AfterAssertion {
            anchor: u32,
            quote: Citation,
        },
        ObservedAsOf,
        Unknown {
            quote: Citation,
        },
    }

    impl Time {
        fn into_candidate(self, input: &ComposeInput<'_>) -> Result<ProposedTime, &'static str> {
            Ok(match self {
                Self::Absolute {
                    value,
                    precision,
                    use_as,
                    quote,
                } => {
                    let (quote, span) = quote.time_quote(input).ok_or("absolute.quote")?;
                    let point = value.into_point().ok_or("absolute.value.instant")?;
                    ProposedTime::Expression {
                        expression: TimeExpression::absolute(point, precision, span),
                        use_as: use_as.into_use(),
                        quote,
                    }
                }
                Self::Relative {
                    anchor,
                    offset,
                    unit,
                    align,
                    direction,
                    span,
                    approximate,
                    use_as,
                    quote,
                } => {
                    let (quote, quote_span) = quote.time_quote(input).ok_or("relative.quote")?;
                    let expression = TimeExpression::relative(
                        anchor,
                        offset,
                        unit,
                        align,
                        direction,
                        span.into_extent(),
                        approximate,
                        quote_span,
                    )
                    .map_err(|_| {
                        if offset < 0 {
                            "relative.offset"
                        } else {
                            "relative.align"
                        }
                    })?;
                    ProposedTime::Expression {
                        expression,
                        use_as: use_as.into_use(),
                        quote,
                    }
                }
                Self::BetweenAssertions { start, end, quote } => ProposedTime::BetweenAssertions {
                    start,
                    end,
                    quote: quote.time_quote(input).ok_or("between_assertions.quote")?.0,
                },
                Self::AfterAssertion { anchor, quote } => ProposedTime::AfterAssertion {
                    anchor,
                    quote: quote.time_quote(input).ok_or("after_assertion.quote")?.0,
                },
                Self::ObservedAsOf => ProposedTime::ObservedAsOf,
                Self::Unknown { quote } => ProposedTime::Unanchored {
                    quote: quote.time_quote(input).ok_or("unknown.quote")?.0,
                },
            })
        }
    }

    #[derive(Deserialize, JsonSchema)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum AbsolutePoint {
        Civil(CivilDateTime),
        /// Decimal Unix nanoseconds.
        Instant(String),
    }

    impl AbsolutePoint {
        fn into_point(self) -> Option<TimePoint> {
            match self {
                Self::Civil(dt) => Some(TimePoint::Civil(dt)),
                Self::Instant(nanos) => nanos.parse().ok().map(TimePoint::Instant),
            }
        }
    }

    #[derive(Deserialize, JsonSchema)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum Extent {
        Point,
        Duration { amount: NonZeroU32, unit: TimeUnit },
    }

    impl Extent {
        fn into_extent(self) -> TimeExtent {
            match self {
                Self::Point => TimeExtent::Point,
                Self::Duration { amount, unit } => TimeExtent::Duration(amount, unit),
            }
        }
    }

    #[derive(Deserialize, JsonSchema)]
    #[serde(rename_all = "snake_case")]
    enum TimeUse {
        Event,
        ValidFrom,
        ValidUntil,
    }

    impl TimeUse {
        fn into_use(self) -> ProposedTimeUse {
            match self {
                Self::Event => ProposedTimeUse::Event,
                Self::ValidFrom => ProposedTimeUse::ValidFrom,
                Self::ValidUntil => ProposedTimeUse::ValidUntil,
            }
        }
    }

    pub fn time_response_schema() -> &'static Value {
        static SCHEMA: OnceLock<Value> = OnceLock::new();
        SCHEMA.get_or_init(|| {
            let schema = SchemaSettings::draft2020_12()
                .with(|settings| {
                    settings.inline_subschemas = true;
                    settings.meta_schema = None;
                })
                .into_generator()
                .into_root_schema_for::<Time>();
            let mut schema = Value::from(schema);
            // Provider schemas use anyOf. The externally tagged alternatives are disjoint.
            fn provider_keywords(schema: &mut Value) {
                match schema {
                    Value::Object(fields) => {
                        if let Some(alternatives) = fields.remove("oneOf") {
                            fields.insert("anyOf".into(), alternatives);
                        }
                        if fields.get("type").and_then(Value::as_str) == Some("integer") {
                            fields.remove("format");
                        }
                        fields.values_mut().for_each(provider_keywords);
                    }
                    Value::Array(values) => values.iter_mut().for_each(provider_keywords),
                    _ => {}
                }
            }
            provider_keywords(&mut schema);
            schema
        })
    }

    #[cfg(test)]
    mod compose_slot_tests {
        use super::*;
        use brain_core::nodes::assertion_derivation::{
            AssertionSchema, ComposeLimits, DetectedMatch, DetectionLabel, DetectionLabelGroup,
            DetectionLabelId, SchemaGenerationId, SchemaViewLimits,
        };
        use brain_core::{EntityTypeId, MemoryId};
        use std::time::{Duration, Instant};

        use crate::framework::assertion_stages::{ComposeStageLimits, DetectInput, DetectLimits};

        #[test]
        fn exact_slot_citations_preserve_typed_evidence_and_time_boundaries() {
            let label = |id, key: &str, entity_type| DetectionLabel {
                id: DetectionLabelId(id),
                key: key.into(),
                prompt: key.into(),
                entity_type,
            };
            let schema = AssertionSchema::new(
                SchemaGenerationId::from_bytes([1; 32]),
                Box::new([DetectionLabelGroup {
                    key: "entities".into(),
                    kind: LabelGroupKind::Entity,
                    labels: Box::new([
                        label(0, "person", Some(EntityTypeId::from(1_u32))),
                        label(1, "place", Some(EntityTypeId::from(2_u32))),
                    ]),
                }]),
                Box::new([]),
                SchemaViewLimits {
                    max_entries: 8,
                    max_text_bytes: 128,
                },
            )
            .unwrap();
            let text = "Alex saw a tower at dawn";
            let name = Span::new(0, 4).unwrap();
            let time = Span::new(20, 24).unwrap();
            let deadline = Instant::now() + Duration::from_secs(1);
            let detected = DetectInput {
                memory_id: MemoryId::pack(0, 2, 0),
                text,
                schema: &schema,
                deadline,
                limits: DetectLimits {
                    max_group_windows: 1,
                    max_findings: 2,
                },
            }
            .complete(
                [0, 1]
                    .map(|id| DetectedMatch {
                        label: DetectionLabelId(id),
                        span: name,
                        score: 0.9,
                    })
                    .into(),
            )
            .unwrap();
            let input = ComposeInput::new(
                text,
                None,
                &detected,
                &schema,
                deadline,
                ComposeStageLimits {
                    max_document_bytes: 1024,
                    candidates: ComposeLimits {
                        max_candidates: 1,
                        max_roles: 4,
                    },
                },
            )
            .unwrap();
            let grounding = SlotGrounding {
                input: &input,
                times: &[ProposedTime::Unanchored {
                    quote: CitationRef::Text(time),
                }],
            };
            let literal = |citation| Slot::Literal {
                citation,
                value: AssertionLiteral::Text,
            };
            assert_eq!(
                grounding.bind(literal(Citation::Span(name))),
                Ok(CandidateSlot::Literal {
                    citation: CitationRef::Text(name),
                    value: AssertionLiteral::Text,
                })
            );
            assert_eq!(
                grounding.bind(literal(Citation::SpanId(1))),
                Ok(CandidateSlot::SpanId(SpanId(1)))
            );
            assert_eq!(
                grounding.bind(literal(Citation::Span(time))),
                Err(ComposeReason::MalformedCitation)
            );
            assert_eq!(
                grounding.bind(Slot::SourceRole(SourceRole::Listener)),
                Ok(CandidateSlot::SourceRole(SourceRole::Listener))
            );
        }
    }

    #[cfg(test)]
    mod time_tests {
        use super::*;
        use serde_json::json;

        fn relative() -> Value {
            json!({"relative": {
                "anchor": "SaidAt", "offset": 1, "unit": "Day",
                "align": "None", "direction": "Past", "span": "point",
                "approximate": false, "use_as": "event", "quote": {"span_id": 2}
            }})
        }

        #[test]
        fn compose_time_schema_and_decoder_share_structured_forms() {
            let schema = jsonschema::JSONSchema::compile(time_response_schema()).unwrap();
            let point = relative();
            let mut duration = point.clone();
            duration["relative"]["span"] = json!({"duration": {"amount": 2, "unit": "Week"}});
            duration["relative"]["anchor"] = json!({"Assertion": 3});
            duration["relative"]["unit"] = json!("Week");
            duration["relative"]["align"] = json!({"Weekday": 1});
            duration["relative"]["direction"] = json!("Future");
            duration["relative"]["approximate"] = json!(true);
            duration["relative"]["use_as"] = json!("valid_from");
            for form in [
                point,
                duration,
                json!({"unknown": {"quote": {"span_id": 2}}}),
                json!({"absolute": {
                    "value": {"civil": {"year": 2024, "month": 2, "day": 29,
                        "hour": 0, "minute": 0, "second": 0, "nanosecond": 0}},
                    "precision": "Day", "use_as": "event", "quote": {"span_id": 2}
                }}),
                json!({"absolute": {
                    "value": {"instant": "1700000000000000000"},
                    "precision": "Nanos", "use_as": "valid_until",
                    "quote": {"span": {"start": 0, "end": 2}}
                }}),
                json!({"between_assertions": {"start": 0, "end": 1, "quote": {"span_id": 2}}}),
                json!({"after_assertion": {"anchor": 0, "quote": {"span_id": 2}}}),
                json!("observed_as_of"),
            ] {
                assert!(schema.is_valid(&form), "{form}");
                assert!(
                    serde_json::from_value::<Time>(form.clone()).is_ok(),
                    "{form}"
                );
            }

            let mut malformed = relative();
            malformed["relative"]["span"] = json!({"duration": {"amount": 0, "unit": "Day"}});
            assert!(!schema.is_valid(&malformed));
            let err = serde_path_to_error::deserialize::<_, Time>(malformed)
                .err()
                .unwrap();
            assert_eq!(
                time_decode_error(1, &err).to_string(),
                "time expression is malformed at times[1].relative.span.duration.amount"
            );
        }

        #[test]
        fn compose_time_path_excludes_provider_keys_and_values() {
            let mut missing = relative();
            missing["relative"]
                .as_object_mut()
                .unwrap()
                .remove("direction");
            let missing = serde_path_to_error::deserialize::<_, Time>(missing)
                .err()
                .unwrap();
            assert_eq!(
                time_decode_error(0, &missing).to_string(),
                "time expression is malformed at times[0].relative.direction"
            );
            let mut unknown = relative();
            unknown["relative"]["private provider content"] = json!("private value");
            let unknown = serde_path_to_error::deserialize::<_, Time>(unknown)
                .err()
                .unwrap();
            assert_eq!(
                time_decode_error(2, &unknown).to_string(),
                "time expression is malformed at times[2].relative"
            );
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
            entity_type_qname: "brain:Person".into(),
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
            relation_type_qname: "brain:reports_to".into(),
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
