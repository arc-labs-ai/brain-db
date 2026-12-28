//! Assertion time, inspection and derivation receipt fragments.

use std::{fmt, marker::PhantomData};

use brain_core::ids::{EntityId, PredicateId};
use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason,
    AdmitFailure, AssertionId, AssertionRowRef, ComposeDisposition, ComposeFailure, ComposeReason,
    ComposeRefusal, DetectFailure, DowngradeReason, FactFieldPath, SchemaGenerationId,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{AgentKind, SourceKind, Utterance, UtteranceParts};
use brain_core::nodes::{
    AnchorOffset, AnchorRelation, AssertionKind, AssertionTime, AssertionTimeBound,
    AssertionTimeBounds, Attachment, AttributionAgent, AttributionBasis, AudienceMember,
    Circumstance, Citation, CitedValue, CreatedAt, DeclaredAgent, Fallback, IdentityRule, LinkKind,
    Modality, Polarity, PredicateResolution, PropertyValues, Quantity, QuantityBound, QuantityOf,
    QuantitySpans, QuantityUnit, QuantityValue, Question, Recurrence, ReferenceBasis,
    ReferenceLabel, ReferenceResolution, Role, RoleReference, SegmentSource, Source, SourceContext,
    SourceContextError, SourceContextParts, StructuralSlot, Value, Zone,
};
use brain_core::time::{Span, SpanError, TimePoint, TimePrecision, ZoneOffset};
use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

mod inspect_paging;

pub use inspect_paging::{
    InspectCollection, InspectCursor, InspectCursors, InspectPage, MalformedInspectCursor,
};

pub const ASSERTION_INSPECT_MAX_ROWS: usize = 64;
pub const DERIVATION_RECEIPT_MAX_ROWS: usize = 64;
const MAX_SLOT_FILLERS: usize = 4096;
const MAX_ATTRIBUTION: usize = 16;
const MAX_LINKS: usize = 32;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromotedAssertionView {
    #[serde(with = "assertion_id")]
    pub assertion_id: AssertionId,
    pub time: Option<PromotedTimeView>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromotedTimeView {
    #[serde(with = "AssertionTimeBoundCodec")]
    pub start: AssertionTimeBound,
    #[serde(with = "AssertionTimeBoundCodec")]
    pub end: AssertionTimeBound,
    pub precision: TimePrecision,
    pub approximate: bool,
    pub span: Option<Span>,
    pub anchor: Option<AssertionTimeAnchorView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

impl PromotedTimeView {
    pub fn new(
        bounds: AssertionTimeBounds,
        precision: TimePrecision,
        approximate: bool,
        span: Option<Span>,
        anchor: Option<AssertionTimeAnchorView>,
        visible_source_text: Option<&str>,
    ) -> Result<Self, SpanError> {
        let text = span
            .zip(visible_source_text)
            .map(|(span, text)| span.slice(text).map(str::to_owned))
            .transpose()?;
        Ok(Self {
            start: bounds.start(),
            end: bounds.end(),
            precision,
            approximate,
            span,
            anchor,
            text,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AssertionTimeBound", rename_all = "snake_case")]
enum AssertionTimeBoundCodec {
    Known(TimePoint),
    Uncertain(TimePoint),
    Open,
    Unknown,
    Unresolved,
}

/// Bounded native projection of the checked owner assertion.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionInspectRow {
    #[serde(with = "assertion_id")]
    pub assertion_id: AssertionId,
    #[serde(with = "schema_generation_id")]
    pub schema_generation_id: SchemaGenerationId,
    pub text: Box<str>,
    pub span: Span,
    #[serde(with = "AssertionKindCodec")]
    pub kind: AssertionKind,
    pub predicate: Option<AssertionPredicateView>,
    roles: BoundedRows<AssertionFillerView, MAX_SLOT_FILLERS>,
    circumstances: BoundedRows<AssertionFillerView, MAX_SLOT_FILLERS>,
    #[serde(with = "PolarityCodec")]
    pub polarity: Polarity,
    #[serde(with = "ModalityCodec")]
    pub modality: Modality,
    #[serde(with = "RecurrenceCodec")]
    pub recurrence: Recurrence,
    /// The property of the subject whose value the object states; absent
    /// when the assertion states none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub property: Option<AssertionPropertyView>,
    attribution: BoundedRows<AttributionView, MAX_ATTRIBUTION>,
    links: BoundedRows<AssertionLinkView, MAX_LINKS>,
    pub nested: bool,
    pub fallback: AssertionFallbackView,
}

impl AssertionInspectRow {
    pub fn roles(&self) -> &[AssertionFillerView] {
        &self.roles.0
    }

    pub fn circumstances(&self) -> &[AssertionFillerView] {
        &self.circumstances.0
    }

    pub fn time(&self) -> Option<&AssertionTimeView> {
        self.circumstances()
            .iter()
            .find_map(|entry| match (entry.slot, &entry.value) {
                (StructuralSlot::Time, AssertionValueView::Time(time)) => Some(time.as_ref()),
                _ => None,
            })
    }

    pub fn attribution(&self) -> &[AttributionView] {
        &self.attribution.0
    }

    pub fn links(&self) -> &[AssertionLinkView] {
        &self.links.0
    }
}

impl From<AssertionRowRef<'_>> for AssertionInspectRow {
    fn from(row: AssertionRowRef<'_>) -> Self {
        let assertion = row.assertion();
        Self {
            assertion_id: row.id(),
            schema_generation_id: row.schema_generation_id(),
            text: assertion.text().into(),
            span: assertion.span(),
            kind: assertion.kind(),
            predicate: assertion
                .predicate()
                .map(|predicate| AssertionPredicateView {
                    base_form: predicate.base_form().into(),
                    definition: predicate.definition().into(),
                    text: predicate.text().map(Into::into),
                    span: predicate.span(),
                    lang: predicate.lang().into(),
                    resolution: predicate.resolution(),
                    symmetric: predicate.is_symmetric(),
                }),
            roles: BoundedRows(
                assertion
                    .roles()
                    .iter()
                    .map(AssertionFillerView::from)
                    .collect(),
            ),
            circumstances: BoundedRows(
                assertion
                    .circumstances()
                    .iter()
                    .map(AssertionFillerView::from)
                    .collect(),
            ),
            polarity: assertion.polarity(),
            modality: assertion.modality(),
            recurrence: assertion.recurrence(),
            property: assertion.property().map(|property| AssertionPropertyView {
                name: property.name().into(),
                values: property.values(),
            }),
            attribution: BoundedRows(
                assertion
                    .attribution()
                    .iter()
                    .map(|step| AttributionView {
                        agent: step.agent.clone(),
                        basis: step.basis,
                        span: step.span,
                    })
                    .collect(),
            ),
            links: BoundedRows(
                assertion
                    .links()
                    .iter()
                    .map(|link| AssertionLinkView {
                        kind: link.kind,
                        target: link.target,
                    })
                    .collect(),
            ),
            nested: assertion.nested(),
            fallback: match assertion.fallback() {
                Fallback::Declared => AssertionFallbackView::Declared,
                Fallback::Open => AssertionFallbackView::Open,
                Fallback::Unstructured { created_at } => AssertionFallbackView::Unstructured {
                    created_at: created_at.as_ref().map(CreatedAtView::from),
                },
            },
        }
    }
}

/// The stated property: its normalized name, and `one` when the subject holds
/// a single value of it at a time or `many` when values accumulate.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionPropertyView {
    pub name: Box<str>,
    #[serde(with = "PropertyValuesCodec")]
    pub values: PropertyValues,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "PropertyValues", rename_all = "snake_case")]
enum PropertyValuesCodec {
    One,
    Many,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionPredicateView {
    pub base_form: Box<str>,
    pub definition: Box<str>,
    pub text: Option<Box<str>>,
    pub span: Option<Span>,
    pub lang: Box<str>,
    #[serde(with = "PredicateResolutionCodec")]
    pub resolution: PredicateResolution,
    /// Whether the relation holds the same with its participants swapped.
    pub symmetric: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionFillerView {
    #[serde(with = "StructuralSlotCodec")]
    pub slot: StructuralSlot,
    pub value: AssertionValueView,
    #[serde(with = "CitationCodec")]
    pub citation: Citation,
    pub schema_role: Option<Box<str>>,
    /// The composer's label for the filler's words and how their referent
    /// was decided; null when the composer labels no words for it.
    pub reference: Option<RoleReferenceView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<Box<str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub question: Option<QuestionView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub purpose: Option<bool>,
}

impl AssertionFillerView {
    fn new(slot: StructuralSlot, filler: &CitedValue) -> Self {
        Self {
            slot,
            value: AssertionValueView::from(&filler.value),
            citation: filler.citation,
            schema_role: filler.schema_role.clone(),
            reference: filler.reference.as_ref().map(RoleReferenceView::from),
            label: None,
            question: None,
            purpose: None,
        }
    }
}

impl From<&Role> for AssertionFillerView {
    fn from(role: &Role) -> Self {
        let mut view = Self::new(role.slot(), role.filler());
        match role {
            Role::Content { question, .. } => {
                view.question = question.map(|question| match question {
                    Question::Whether => QuestionView::Whether,
                    Question::Which(slot) => QuestionView::Which(slot),
                });
            }
            Role::Qualifier { label, .. } => view.label = Some(label.clone()),
            _ => {}
        }
        view
    }
}

impl From<&Circumstance> for AssertionFillerView {
    fn from(circumstance: &Circumstance) -> Self {
        let mut view = Self::new(circumstance.slot(), circumstance.filler());
        if let Circumstance::Reason { purpose, .. } = circumstance {
            view.purpose = *purpose;
        }
        view
    }
}

/// A filler's reference record on the wire.
///
/// - Chat "I moved" by Velk →
///   `{"span":{..},"label":"speaker","resolution":{"basis":"declared","agent":"creator"}}`.
/// - Retail chat "customers love it" →
///   `{"span":{..},"label":"described","resolution":{"basis":"generic"}}`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleReferenceView {
    /// The cited words; null when the composer cites none (an implied subject).
    pub span: Option<Span>,
    pub label: ReferenceLabelView,
    pub resolution: ReferenceResolutionView,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceLabelView {
    Speaker,
    Addressee,
    Reader,
    SpeakerGroup,
    Narrator,
    Named,
    ProForm,
    Described,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "basis", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceResolutionView {
    /// The source context declares the agent the deictic words denote.
    Declared { agent: DeclaredAgentView },
    /// The composer named the referent and the filler is its entity.
    Composer,
    /// An identity rule bound the words to an entity the composer named
    /// otherwise; splitting the words off finds every role it decided.
    Identity { rule: IdentityRuleView },
    /// No individual is meant; the filler is the cited words, a kind or
    /// generic mention.
    Generic,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityRuleView {
    /// A one-word person name beginning the name of one declared individual.
    ShortForm,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclaredAgentView {
    Creator,
    SegmentCreator,
    Audience,
    AudienceGroup,
    Organization,
    Source,
}

impl From<&RoleReference> for RoleReferenceView {
    fn from(reference: &RoleReference) -> Self {
        let label = match reference.label() {
            ReferenceLabel::Speaker => ReferenceLabelView::Speaker,
            ReferenceLabel::Addressee => ReferenceLabelView::Addressee,
            ReferenceLabel::Reader => ReferenceLabelView::Reader,
            ReferenceLabel::SpeakerGroup => ReferenceLabelView::SpeakerGroup,
            ReferenceLabel::Narrator => ReferenceLabelView::Narrator,
            ReferenceLabel::Named => ReferenceLabelView::Named,
            ReferenceLabel::ProForm => ReferenceLabelView::ProForm,
            ReferenceLabel::Described => ReferenceLabelView::Described,
        };
        let resolution = match reference.resolution() {
            ReferenceResolution::Declared(agent) => ReferenceResolutionView::Declared {
                agent: match agent {
                    DeclaredAgent::Creator => DeclaredAgentView::Creator,
                    DeclaredAgent::SegmentCreator => DeclaredAgentView::SegmentCreator,
                    DeclaredAgent::Audience => DeclaredAgentView::Audience,
                    DeclaredAgent::AudienceGroup => DeclaredAgentView::AudienceGroup,
                    DeclaredAgent::Organization => DeclaredAgentView::Organization,
                    DeclaredAgent::Source => DeclaredAgentView::Source,
                },
            },
            ReferenceResolution::Composer => ReferenceResolutionView::Composer,
            ReferenceResolution::Identity(rule) => ReferenceResolutionView::Identity {
                rule: match rule {
                    IdentityRule::ShortForm => IdentityRuleView::ShortForm,
                },
            },
            ReferenceResolution::Generic => ReferenceResolutionView::Generic,
        };
        Self {
            span: reference.span(),
            label,
            resolution,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionView {
    Whether,
    Which(#[serde(with = "StructuralSlotCodec")] StructuralSlot),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionValueView {
    Entity {
        #[serde(with = "entity_id")]
        id: EntityId,
        text: Option<Box<str>>,
    },
    Literal(Box<str>),
    Quantity(Box<QuantityView>),
    Time(Box<AssertionTimeView>),
    Assertion(#[serde(with = "assertion_id")] AssertionId),
}

impl From<&Value> for AssertionValueView {
    fn from(value: &Value) -> Self {
        match value {
            Value::Entity { id, text, .. } => Self::Entity {
                id: *id,
                text: text.clone(),
            },
            Value::Literal(text) => Self::Literal(text.clone()),
            Value::Quantity(quantity) => {
                Self::Quantity(Box::new(QuantityView::from(quantity.as_ref())))
            }
            Value::Time(time) => Self::Time(Box::new(AssertionTimeView::from(time.as_ref()))),
            Value::Assertion(target) => Self::Assertion(*target),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantityView {
    #[serde(with = "QuantityValueCodec")]
    pub value: QuantityValue,
    #[serde(with = "QuantityUnitCodec")]
    pub unit: QuantityUnit,
    pub property: Box<str>,
    pub of: Option<QuantityOfView>,
    pub bound: QuantityBoundView,
    pub subset_of: Option<QuantityRefView>,
    pub inferred: bool,
    pub derived: bool,
    #[serde(with = "QuantitySpansCodec")]
    pub spans: QuantitySpans,
}

impl From<&Quantity> for QuantityView {
    fn from(quantity: &Quantity) -> Self {
        Self {
            value: quantity.value().clone(),
            unit: quantity.unit().clone(),
            property: quantity.property().into(),
            of: quantity.of().map(|of| match of {
                QuantityOf::Entity(id) => QuantityOfView::Entity(*id),
                QuantityOf::Role(role) => QuantityOfView::Role(role.clone()),
            }),
            bound: quantity.bound().into(),
            subset_of: quantity.subset_of().map(|target| QuantityRefView {
                assertion: target.assertion,
                ordinal: target.ordinal,
            }),
            inferred: quantity.inferred(),
            derived: quantity.derived(),
            spans: quantity.spans(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantityOfView {
    Entity(#[serde(with = "entity_id")] EntityId),
    Role(Box<str>),
}

/// How a quantity's stated amount bounds its value.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantityBoundView {
    Exact,
    Approximate,
    AtLeast,
    AtMost,
}

impl From<QuantityBound> for QuantityBoundView {
    fn from(bound: QuantityBound) -> Self {
        match bound {
            QuantityBound::Exact => Self::Exact,
            QuantityBound::Approximate => Self::Approximate,
            QuantityBound::AtLeast => Self::AtLeast,
            QuantityBound::AtMost => Self::AtMost,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantityRefView {
    #[serde(with = "assertion_id")]
    pub assertion: AssertionId,
    pub ordinal: u16,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionTimeView {
    pub text: Option<Box<str>>,
    pub span: Option<Span>,
    pub value: Option<Box<str>>,
    pub precision: TimePrecision,
    #[serde(with = "ZoneCodec")]
    pub zone: Zone,
    pub approximate: bool,
    pub anchor: Option<AssertionTimeAnchorView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explanation: Option<AssertionTimeExplanationView>,
    /// How the time repeats, as a canonical RFC 5545 recurrence rule
    /// (`FREQ=MONTHLY;BYDAY=1MO`). A repeating time names no single calendar
    /// date: its value is absent, a time of day, or the period the rule holds
    /// over. Absent for a time that does not repeat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<Box<str>>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionTimeExplanationView {
    pub precision: Box<str>,
    pub anchor: Option<Box<str>>,
    /// The clock relative expressions resolved against: the source said-at, or Brain's
    /// ingestion time when the source states none. Absent when the cited segments state
    /// different said-at times.
    pub reference: Option<ReferenceBasisView>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceBasisView {
    SaidAt,
    IngestedAt,
}

impl From<ReferenceBasis> for ReferenceBasisView {
    fn from(basis: ReferenceBasis) -> Self {
        match basis {
            ReferenceBasis::SaidAt => Self::SaidAt,
            ReferenceBasis::IngestedAt => Self::IngestedAt,
        }
    }
}

impl From<ReferenceBasisView> for ReferenceBasis {
    fn from(basis: ReferenceBasisView) -> Self {
        match basis {
            ReferenceBasisView::SaidAt => Self::SaidAt,
            ReferenceBasisView::IngestedAt => Self::IngestedAt,
        }
    }
}

impl AssertionTimeView {
    pub fn validate(&self) -> Result<AssertionTime, brain_core::nodes::AssertionTimeError> {
        let anchor = self
            .anchor
            .as_ref()
            .map(|anchor| {
                brain_core::nodes::TimeAnchor::new(
                    anchor.target,
                    anchor.relation,
                    anchor.offset.as_ref().map(|offset| match offset {
                        AnchorOffsetView::Exact(value) => AnchorOffset::Exact(value.clone()),
                        AnchorOffsetView::AtMost(value) => AnchorOffset::AtMost(value.clone()),
                    }),
                )
            })
            .transpose()?;
        let time = AssertionTime::new(
            self.text.clone(),
            self.span,
            self.value.clone(),
            self.precision,
            self.zone.clone(),
            self.approximate,
            anchor,
        )?;
        let time = match &self.explanation {
            Some(explanation) => time.with_explanation(
                explanation.precision.clone(),
                explanation.anchor.clone(),
                explanation.reference.map(Into::into),
            )?,
            None => time,
        };
        match self.rule.as_deref() {
            Some(rule) => time.with_rule(
                brain_core::time::RecurrenceRule::parse(rule)
                    .map_err(|_| brain_core::nodes::AssertionTimeError::Rule)?,
            ),
            None => Ok(time),
        }
    }
}

impl From<&AssertionTime> for AssertionTimeView {
    fn from(time: &AssertionTime) -> Self {
        Self {
            text: time.text().map(Into::into),
            span: time.span(),
            value: time.value().map(Into::into),
            precision: time.precision(),
            zone: time.zone().clone(),
            approximate: time.approximate(),
            rule: time.rule().map(|rule| rule.to_string().into_boxed_str()),
            explanation: time
                .explanation()
                .map(|explanation| AssertionTimeExplanationView {
                    precision: explanation.precision.into(),
                    anchor: explanation.anchor.map(Into::into),
                    reference: explanation.reference.map(Into::into),
                }),
            anchor: time.anchor().map(|anchor| AssertionTimeAnchorView {
                target: anchor.target(),
                relation: anchor.relation(),
                offset: anchor.offset().map(|offset| match offset {
                    AnchorOffset::Exact(duration) => AnchorOffsetView::Exact(duration.clone()),
                    AnchorOffset::AtMost(duration) => AnchorOffsetView::AtMost(duration.clone()),
                }),
            }),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionTimeAnchorView {
    #[serde(with = "assertion_id")]
    pub target: AssertionId,
    #[serde(with = "AnchorRelationCodec")]
    pub relation: AnchorRelation,
    pub offset: Option<AnchorOffsetView>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorOffsetView {
    Exact(Box<str>),
    AtMost(Box<str>),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreatedAtView {
    pub value: TimePoint,
    pub precision: TimePrecision,
    pub zone: Option<CreatedAtZoneView>,
}

impl From<&CreatedAt> for CreatedAtView {
    fn from(time: &CreatedAt) -> Self {
        Self {
            value: time.value(),
            precision: time.precision(),
            zone: time.zone().map(|zone| match zone {
                Zone::Iana(name) => CreatedAtZoneView::Iana(name.clone()),
                Zone::Offset(offset) => CreatedAtZoneView::Offset(*offset),
                Zone::Floating => CreatedAtZoneView::Floating,
            }),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CreatedAtZoneView {
    Iana(Box<str>),
    Offset(ZoneOffset),
    Floating,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionFallbackView {
    Declared,
    Open,
    Unstructured { created_at: Option<CreatedAtView> },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttributionView {
    #[serde(with = "AttributionAgentCodec")]
    pub agent: AttributionAgent,
    #[serde(with = "AttributionBasisCodec")]
    pub basis: AttributionBasis,
    pub span: Option<Span>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionLinkView {
    #[serde(with = "LinkKindCodec")]
    pub kind: LinkKind,
    #[serde(with = "assertion_id")]
    pub target: AssertionId,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssertionInspectView {
    pub assertions: InspectPage<AssertionInspectRow>,
    pub receipt: Option<InspectReceiptView>,
}

impl AssertionInspectView {
    pub fn assertions(&self) -> &[AssertionInspectRow] {
        self.assertions.rows()
    }
}

pub type InspectReceiptView = DerivationReceiptView<
    DetectReceiptView<InspectPage<DetectedSpanView>>,
    ComposeReceiptView<InspectPage<u32>, InspectPage<ComposeReceiptRowView>>,
    AdmitReceiptView<
        InspectPage<AdmitReceiptRowView>,
        InspectPage<SlotDowngradeView>,
        InspectPage<AdmissionDiagnosticView>,
    >,
>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DerivationReceiptView<
    Detect = DetectReceiptView,
    Compose = ComposeReceiptView,
    Admit = AdmitReceiptView,
> {
    /// Schema identity of the settled set, including when it has no assertions.
    #[serde(with = "schema_generation_id")]
    pub schema_generation_id: SchemaGenerationId,
    pub detect: Detect,
    pub compose: Compose,
    pub admit: Admit,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectReceiptView<Findings = ReceiptRows<DetectedSpanView>> {
    NotRun,
    Failed(#[serde(with = "DetectFailureCodec")] DetectFailure),
    Completed { findings: Findings },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComposeReceiptView<Spans = ReceiptRows<u32>, Outcomes = ReceiptRows<ComposeReceiptRowView>>
{
    NotRun,
    Failed(#[serde(with = "ComposeFailureCodec")] ComposeFailure),
    Completed {
        used: Spans,
        unused: Spans,
        outcomes: Outcomes,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmitReceiptView<
    Outcomes = ReceiptRows<AdmitReceiptRowView>,
    Downgrades = ReceiptRows<SlotDowngradeView>,
    Diagnostics = ReceiptRows<AdmissionDiagnosticView>,
> {
    NotRun,
    Failed(#[serde(with = "AdmitFailureCodec")] AdmitFailure),
    Completed {
        outcomes: Outcomes,
        downgrades: Downgrades,
        diagnostics: Diagnostics,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectedSpanView {
    pub id: u32,
    /// Declaration ordinal within the receipt's schema generation.
    pub label: u16,
    pub span: Span,
    pub score: f32,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeReceiptRowView {
    pub ordinal: u32,
    #[serde(with = "ComposeDispositionCodec")]
    pub outcome: ComposeDisposition,
    #[serde(skip)]
    pub time_path: Option<FactFieldPath>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AdmitReceiptRowView {
    pub ordinal: u32,
    #[serde(with = "AdmissionDispositionCodec")]
    pub disposition: AdmissionDisposition,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SlotDowngradeView {
    pub ordinal: u32,
    #[serde(with = "StructuralSlotCodec")]
    pub slot: StructuralSlot,
    pub filler: u16,
    #[serde(with = "DowngradeReasonCodec")]
    pub reason: DowngradeReason,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(
    try_from = "AdmissionDiagnosticCodec",
    into = "AdmissionDiagnosticCodec"
)]
pub struct AdmissionDiagnosticView(pub AdmissionDiagnostic);

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ReceiptFields<T>")]
#[serde(bound(deserialize = "T: Deserialize<'de>"))]
pub struct ReceiptRows<T> {
    rows: BoundedRows<T, DERIVATION_RECEIPT_MAX_ROWS>,
    total: u32,
    returned: u32,
}

impl<T> ReceiptRows<T> {
    pub fn new(rows: Vec<T>, total: u32) -> Result<Self, AssertionReadError> {
        let rows = BoundedRows::new(rows)?;
        rows.is_truncated(total)?;
        let returned = rows.0.len() as u32;
        Ok(Self {
            rows,
            total,
            returned,
        })
    }

    pub fn rows(&self) -> &[T] {
        &self.rows.0
    }

    pub const fn total(&self) -> u32 {
        self.total
    }

    pub const fn returned(&self) -> u32 {
        self.returned
    }
}

#[derive(Deserialize)]
struct ReceiptFields<T> {
    rows: BoundedRows<T, DERIVATION_RECEIPT_MAX_ROWS>,
    total: u32,
    returned: u32,
}

impl<T> TryFrom<ReceiptFields<T>> for ReceiptRows<T> {
    type Error = AssertionReadError;

    fn try_from(fields: ReceiptFields<T>) -> Result<Self, Self::Error> {
        let view = Self::new(fields.rows.0, fields.total)?;
        if view.returned != fields.returned {
            return Err(AssertionReadError::Returned);
        }
        Ok(view)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum AssertionReadError {
    #[error("read slice exceeds its limit of {limit} rows")]
    RowLimit { limit: usize },
    #[error("read slice has more rows than its total")]
    Total,
    #[error("returned count differs from the read slice length")]
    Returned,
    #[error("inspect page has an invalid row count or next position")]
    Page,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(transparent)]
struct BoundedRows<T, const LIMIT: usize>(Vec<T>);

impl<T, const LIMIT: usize> Default for BoundedRows<T, LIMIT> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T, const LIMIT: usize> BoundedRows<T, LIMIT> {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn new(rows: Vec<T>) -> Result<Self, AssertionReadError> {
        if rows.len() > LIMIT {
            return Err(AssertionReadError::RowLimit { limit: LIMIT });
        }
        Ok(Self(rows))
    }

    fn is_truncated(&self, total: u32) -> Result<bool, AssertionReadError> {
        if self.0.len() > total as usize {
            return Err(AssertionReadError::Total);
        }
        Ok(self.0.len() < total as usize)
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
                let count = seq.size_hint().unwrap_or_default();
                if count > LIMIT {
                    return Err(de::Error::invalid_length(count, &self));
                }
                let mut rows = Vec::with_capacity(count);
                while rows.len() < LIMIT {
                    let Some(row) = seq.next_element()? else {
                        return Ok(BoundedRows(rows));
                    };
                    rows.push(row);
                }
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(LIMIT + 1, &self));
                }
                Ok(BoundedRows(rows))
            }
        }

        deserializer.deserialize_seq(RowsVisitor(PhantomData))
    }
}

pub mod assertion_id {
    use brain_core::nodes::assertion_derivation::{
        AssertionId, DerivationGeneration, DerivationKey,
    };
    use brain_core::MemoryId;
    use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Fields {
        memory_id: MemoryId,
        generation: u64,
        ordinal: u32,
    }

    pub fn serialize<S: Serializer>(id: &AssertionId, serializer: S) -> Result<S::Ok, S::Error> {
        Fields {
            memory_id: id.memory_id(),
            generation: id.generation().get(),
            ordinal: id.ordinal(),
        }
        .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<AssertionId, D::Error> {
        let fields = Fields::deserialize(deserializer)?;
        let generation = DerivationGeneration::new(fields.generation).map_err(de::Error::custom)?;
        let key = DerivationKey::new(fields.memory_id, generation).map_err(de::Error::custom)?;
        Ok(key.assertion_id(fields.ordinal))
    }

    pub mod optional {
        use super::*;

        pub fn serialize<S: Serializer>(
            id: &Option<AssertionId>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            match id {
                Some(id) => super::serialize(id, serializer),
                None => serializer.serialize_none(),
            }
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<AssertionId>, D::Error> {
            super::deserialize(deserializer).map(Some)
        }
    }
}

mod entity_id {
    use brain_core::ids::EntityId;
    use serde::{Deserializer, Serializer};

    use crate::cbor::byte_array16;

    pub fn serialize<S: Serializer>(id: &EntityId, serializer: S) -> Result<S::Ok, S::Error> {
        byte_array16::serialize(&id.to_bytes(), serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<EntityId, D::Error> {
        byte_array16::deserialize(deserializer).map(EntityId::from_bytes)
    }
}

/// Native schema identity is a CBOR byte string of exactly 32 bytes.
pub mod schema_generation_id {
    use std::fmt;

    use brain_core::nodes::assertion_derivation::SchemaGenerationId;
    use serde::{de, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        id: &SchemaGenerationId,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(id.as_bytes())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SchemaGenerationId, D::Error> {
        struct IdVisitor;

        impl de::Visitor<'_> for IdVisitor {
            type Value = SchemaGenerationId;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 32-byte CBOR byte string")
            }

            fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
                let bytes = bytes
                    .try_into()
                    .map_err(|_| E::invalid_length(bytes.len(), &self))?;
                Ok(SchemaGenerationId::from_bytes(bytes))
            }
        }

        deserializer.deserialize_bytes(IdVisitor)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "DetectFailure", rename_all = "snake_case")]
enum DetectFailureCodec {
    Deferred,
    Deadline,
    Provider,
    InvalidOutput,
    LimitExceeded,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ComposeFailure", rename_all = "snake_case")]
enum ComposeFailureCodec {
    Deferred,
    Deadline,
    Provider,
    Unavailable,
    InvalidOutput,
    LimitExceeded,
    Declined,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AdmitFailure", rename_all = "snake_case")]
enum AdmitFailureCodec {
    Deferred,
    Deadline,
    StaleAttempt,
    OwnerRefused,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ComposeReason", rename_all = "snake_case")]
enum ComposeReasonCodec {
    QuoteNotFound,
    QuoteAmbiguous,
    InvalidPredicate,
    InvalidSource,
    InvalidSchema,
    MalformedCandidate,
    MalformedCitation,
    MalformedTime,
    #[serde(skip)]
    MalformedTimeAt(FactFieldPath),
    MalformedQuantity,
    LimitExceeded,
    SchemaMismatch,
    InvalidSlot,
    InvalidReference,
    DuplicateIdentity,
    NounPhraseDecomposition,
    UnsourcedDenial,
    SpeechAct,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ComposeDisposition", rename_all = "snake_case")]
enum ComposeDispositionCodec {
    Decoded,
    #[serde(skip)]
    Rejected(ComposeReason),
    #[serde(rename = "rejected")]
    Refused(#[serde(with = "ComposeRefusalCodec")] ComposeRefusal),
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ComposeRefusal", deny_unknown_fields)]
struct ComposeRefusalCodec {
    #[serde(getter = "ComposeRefusal::reason", with = "ComposeReasonCodec")]
    reason: ComposeReason,
    #[serde(getter = "ComposeRefusal::path")]
    path: FactFieldPath,
}

impl From<ComposeRefusalCodec> for ComposeRefusal {
    fn from(value: ComposeRefusalCodec) -> Self {
        Self::new(value.reason, value.path)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AdmissionReason", rename_all = "snake_case")]
enum AdmissionReasonCodec {
    ComposeRejected(#[serde(with = "ComposeReasonCodec")] ComposeReason),
    InvalidCitation,
    InvalidReference,
    CyclicReference,
    InvalidRoleShape,
    IncompatibleValue,
    InvalidAssertion,
    DuplicateIdentity,
    OutOfScopeReference,
    StaleReference,
    InvalidLink,
    InvalidTimeAnchor,
    InvalidQuantityReference,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AdmissionDisposition", rename_all = "snake_case")]
enum AdmissionDispositionCodec {
    Admitted(#[serde(with = "assertion_id")] AssertionId),
    Dropped(#[serde(with = "AdmissionReasonCodec")] AdmissionReason),
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "DowngradeReason", rename_all = "snake_case")]
enum DowngradeReasonCodec {
    MissingEntityEvidence,
    IncompatibleEntityEvidence,
    UnresolvedEntity,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AssertionKind", rename_all = "snake_case")]
enum AssertionKindCodec {
    Event,
    State,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Polarity", rename_all = "snake_case")]
pub enum PolarityCodec {
    Positive,
    Negative,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Modality", rename_all = "snake_case")]
pub enum ModalityCodec {
    Actual,
    Possible,
    Expected,
    Intended,
    Scheduled,
    Desired,
    Required,
    Permitted,
    Counterfactual,
    Recommended,
    Asked,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Recurrence", rename_all = "snake_case")]
pub enum RecurrenceCodec {
    Single,
    Recurring,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "PredicateResolution", rename_all = "snake_case")]
enum PredicateResolutionCodec {
    Declared(PredicateId),
    Open,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "StructuralSlot", rename_all = "snake_case")]
enum StructuralSlotCodec {
    Subject,
    Object,
    Recipient,
    Participant,
    Content,
    Origin,
    Destination,
    Qualifiers,
    About,
    Location,
    Time,
    Reason,
    Manner,
    Condition,
    Quantity,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Citation", rename_all = "snake_case")]
enum CitationCodec {
    Span(Span),
    Creator,
    PrimaryAudience,
    Inferred,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "QuantityValue", rename_all = "snake_case")]
enum QuantityValueCodec {
    Value(Box<str>),
    Range { low: Box<str>, high: Box<str> },
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "QuantityUnit", deny_unknown_fields)]
struct QuantityUnitCodec {
    text: Box<str>,
    code: Option<Box<str>>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "QuantitySpans", deny_unknown_fields)]
struct QuantitySpansCodec {
    value: Option<Span>,
    unit: Option<Span>,
    of: Option<Span>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Zone", rename_all = "snake_case")]
enum ZoneCodec {
    Iana(Box<str>),
    Offset(ZoneOffset),
    Floating,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AnchorRelation", rename_all = "snake_case")]
enum AnchorRelationCodec {
    Before,
    After,
    During,
    Starts,
    Ends,
    Until,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AttributionAgent", rename_all = "snake_case")]
enum AttributionAgentCodec {
    Entity(#[serde(with = "entity_id")] EntityId),
    Literal(Box<str>),
    Creator,
    Audience,
    Source,
    SegmentCreator,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AttributionBasis", rename_all = "snake_case")]
enum AttributionBasisCodec {
    Stated,
    Observed,
    Reported,
    Recorded,
    Inferred,
    Shared,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "LinkKind", rename_all = "snake_case")]
enum LinkKindCodec {
    Corrects,
    ExceptionTo,
    InsteadOf,
    PartOf,
    Supports,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AdmissionDiagnosticCodec {
    ordinal: u32,
    #[serde(with = "AdmissionDiagnosticKindCodec")]
    kind: AdmissionDiagnosticKind,
    #[serde(deserialize_with = "diagnostic_path")]
    path: Option<FactFieldPath>,
}

fn diagnostic_path<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<FactFieldPath>, D::Error> {
    Option::deserialize(deserializer)
}

impl From<AdmissionDiagnosticView> for AdmissionDiagnosticCodec {
    fn from(value: AdmissionDiagnosticView) -> Self {
        let AdmissionDiagnostic {
            ordinal,
            kind,
            path,
        } = value.0;
        Self {
            ordinal,
            kind,
            path,
        }
    }
}

impl TryFrom<AdmissionDiagnosticCodec> for AdmissionDiagnosticView {
    type Error = &'static str;

    fn try_from(value: AdmissionDiagnosticCodec) -> Result<Self, Self::Error> {
        let AdmissionDiagnosticCodec {
            ordinal,
            kind,
            path,
        } = value;
        if kind.is_repair() && path.is_none() {
            return Err("field repair has no path");
        }
        Ok(Self(AdmissionDiagnostic {
            ordinal,
            kind,
            path,
        }))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AdmissionDiagnosticKind", rename_all = "snake_case")]
enum AdmissionDiagnosticKindCodec {
    StringifiedFieldRepaired,
    QuoteNormalized,
    MissingFactLink,
    AmbiguousFactLink,
    SelfFactLink,
    InvalidFactLink,
    DeclaredRoleMismatch,
    DeclaredValueMismatch,
    MissingTimeAnchor,
    UnresolvedTimeAnchor,
    SlotQuoteNotFound,
    SlotQuoteAmbiguous,
    TimeInvalidEdtf,
    TimePrecisionMismatch,
    TimeDurationMismatch,
    TimeActualAfterCreatedAt,
    TimeUnsplitRange,
    TimeYearFromReference,
    UngroundedValue,
    ReplacedValueDenied,
    UnresolvedReference,
    TimeInvalidRecurrence,
    TimeRecurringPoint,
}

/// Native provenance and creation time carried separately from memory text.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceContextView {
    pub created_at: Option<CreatedAtView>,
    pub creator: Option<SourceIdentity>,
    pub submitter: Option<SourceIdentity>,
    audience: BoundedRows<AudienceView, 4096>,
    pub source: Option<SourceView>,
    attachments: BoundedRows<AttachmentView, 16>,
    pub lang: Option<Box<str>>,
    pub region: Option<Box<str>>,
    segments: BoundedRows<SegmentSourceView, 4096>,
    /// What kind of content the memory is. Omitted when undeclared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_kind: Option<SourceKindWire>,
    /// What kind of agent the creator is. Omitted when undeclared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creator_kind: Option<AgentKindWire>,
    /// Everyone taking part in the content. Omitted when empty.
    #[serde(default, skip_serializing_if = "BoundedRows::is_empty")]
    participants: BoundedRows<SourceIdentity, { brain_core::nodes::MAX_PARTICIPANTS }>,
    /// A declared group the content addresses as its reader. Omitted when undeclared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience_group: Option<SourceIdentity>,
    /// The principal an agent creator acts for. Omitted when undeclared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_behalf_of: Option<SourceIdentity>,
    /// The organization the creator speaks for. Omitted when undeclared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organization: Option<SourceIdentity>,
}

/// What kind of content a memory is; see [`brain_core::nodes::SourceKind`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKindWire {
    ConversationTurn,
    Document,
    Email,
    Note,
    Log,
    ToolOutput,
    Instructions,
    Narrative,
    Form,
}

impl From<SourceKindWire> for SourceKind {
    fn from(kind: SourceKindWire) -> Self {
        match kind {
            SourceKindWire::ConversationTurn => Self::ConversationTurn,
            SourceKindWire::Document => Self::Document,
            SourceKindWire::Email => Self::Email,
            SourceKindWire::Note => Self::Note,
            SourceKindWire::Log => Self::Log,
            SourceKindWire::ToolOutput => Self::ToolOutput,
            SourceKindWire::Instructions => Self::Instructions,
            SourceKindWire::Narrative => Self::Narrative,
            SourceKindWire::Form => Self::Form,
        }
    }
}

impl From<SourceKind> for SourceKindWire {
    fn from(kind: SourceKind) -> Self {
        match kind {
            SourceKind::ConversationTurn => Self::ConversationTurn,
            SourceKind::Document => Self::Document,
            SourceKind::Email => Self::Email,
            SourceKind::Note => Self::Note,
            SourceKind::Log => Self::Log,
            SourceKind::ToolOutput => Self::ToolOutput,
            SourceKind::Instructions => Self::Instructions,
            SourceKind::Narrative => Self::Narrative,
            SourceKind::Form => Self::Form,
        }
    }
}

/// What kind of agent produced a memory; see [`brain_core::nodes::AgentKind`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentKindWire {
    Person,
    Agent,
    Service,
    Tool,
    Device,
}

impl From<AgentKindWire> for AgentKind {
    fn from(kind: AgentKindWire) -> Self {
        match kind {
            AgentKindWire::Person => Self::Person,
            AgentKindWire::Agent => Self::Agent,
            AgentKindWire::Service => Self::Service,
            AgentKindWire::Tool => Self::Tool,
            AgentKindWire::Device => Self::Device,
        }
    }
}

impl From<AgentKind> for AgentKindWire {
    fn from(kind: AgentKind) -> Self {
        match kind {
            AgentKind::Person => Self::Person,
            AgentKind::Agent => Self::Agent,
            AgentKind::Service => Self::Service,
            AgentKind::Tool => Self::Tool,
            AgentKind::Device => Self::Device,
        }
    }
}

impl SourceContextView {
    /// The same view with the utterance fields a writer declares.
    ///
    /// # Errors
    /// More than [`brain_core::nodes::MAX_PARTICIPANTS`] participants.
    pub fn with_utterance(mut self, utterance: UtteranceParts) -> Result<Self, SourceContextError> {
        let utterance = Utterance::new(utterance)?;
        self.set_utterance(&utterance);
        Ok(self)
    }

    fn set_utterance(&mut self, utterance: &Utterance) {
        self.source_kind = utterance.source_kind().map(Into::into);
        self.creator_kind = utterance.creator_kind().map(Into::into);
        self.participants = BoundedRows(utterance.participants().to_vec());
        self.audience_group = utterance.audience_group().cloned();
        self.on_behalf_of = utterance.on_behalf_of().cloned();
        self.organization = utterance.organization().cloned();
    }

    /// The declared participants.
    #[must_use]
    pub fn participants(&self) -> &[SourceIdentity] {
        &self.participants.0
    }

    pub fn validate(&self, text: &str) -> Result<SourceContext, SourceContextError> {
        let created_at = self
            .created_at
            .as_ref()
            .map(CreatedAtView::validate)
            .transpose()?;
        let segments = self
            .segments
            .0
            .iter()
            .map(|segment| {
                Ok(SegmentSource::new(
                    segment.span,
                    segment
                        .created_at
                        .as_ref()
                        .map(CreatedAtView::validate)
                        .transpose()?,
                    segment.creator.clone(),
                ))
            })
            .collect::<Result<_, _>>()?;
        SourceContext::new(
            SourceContextParts {
                created_at,
                creator: self.creator.clone(),
                submitter: self.submitter.clone(),
                audience: self
                    .audience
                    .0
                    .iter()
                    .map(|member| AudienceMember {
                        agent: member.agent.clone(),
                        primary: member.primary,
                    })
                    .collect(),
                source: self.source.as_ref().map(|source| Source {
                    id: source.id.clone(),
                    title: source.title.clone(),
                    part_of: source.part_of.clone(),
                }),
                attachments: self
                    .attachments
                    .0
                    .iter()
                    .map(|attachment| Attachment {
                        text: attachment.text.clone(),
                        media_type: attachment.media_type.clone(),
                    })
                    .collect(),
                lang: self.lang.clone(),
                region: self.region.clone(),
                segments,
            },
            text,
        )
        .and_then(|context| {
            Ok(context.with_utterance(Utterance::new(UtteranceParts {
                source_kind: self.source_kind.map(Into::into),
                creator_kind: self.creator_kind.map(Into::into),
                participants: self.participants.0.clone(),
                audience_group: self.audience_group.clone(),
                on_behalf_of: self.on_behalf_of.clone(),
                organization: self.organization.clone(),
            })?))
        })
    }
}

impl From<&SourceContext> for SourceContextView {
    fn from(source: &SourceContext) -> Self {
        let mut view = Self {
            created_at: source.created_at().map(CreatedAtView::from),
            creator: source.creator().cloned(),
            submitter: source.submitter().cloned(),
            audience: BoundedRows(
                source
                    .audience()
                    .iter()
                    .map(|member| AudienceView {
                        agent: member.agent.clone(),
                        primary: member.primary,
                    })
                    .collect(),
            ),
            source: source.source().map(|source| SourceView {
                id: source.id.clone(),
                title: source.title.clone(),
                part_of: source.part_of.clone(),
            }),
            attachments: BoundedRows(source.attachments().iter().map(Into::into).collect()),
            lang: source.lang().map(Into::into),
            region: source.region().map(Into::into),
            segments: BoundedRows(
                source
                    .segments()
                    .iter()
                    .map(|segment| SegmentSourceView {
                        span: segment.span(),
                        created_at: segment.created_at().map(CreatedAtView::from),
                        creator: segment.creator().cloned(),
                    })
                    .collect(),
            ),
            source_kind: None,
            creator_kind: None,
            participants: BoundedRows::default(),
            audience_group: None,
            on_behalf_of: None,
            organization: None,
        };
        view.set_utterance(source.utterance());
        view
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AudienceView {
    agent: SourceIdentity,
    primary: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceView {
    pub id: Option<Box<str>>,
    pub title: Option<Box<str>>,
    pub part_of: Option<Box<str>>,
}

/// Something attached to a memory's source, as the writer described it: the
/// description is part of what the memory says.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttachmentView {
    /// The supplied text describing the attachment.
    pub text: Box<str>,
    /// The supplied media type of the attachment.
    pub media_type: Box<str>,
}

impl From<&Attachment> for AttachmentView {
    fn from(attachment: &Attachment) -> Self {
        Self {
            text: attachment.text.clone(),
            media_type: attachment.media_type.clone(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentSourceView {
    span: Span,
    created_at: Option<CreatedAtView>,
    creator: Option<SourceIdentity>,
}

impl CreatedAtView {
    pub fn validate(&self) -> Result<CreatedAt, SourceContextError> {
        CreatedAt::new(
            self.value,
            self.precision,
            self.zone.as_ref().map(|zone| match zone {
                CreatedAtZoneView::Iana(name) => Zone::Iana(name.clone()),
                CreatedAtZoneView::Offset(offset) => Zone::Offset(*offset),
                CreatedAtZoneView::Floating => Zone::Floating,
            }),
        )
    }
}

#[cfg(test)]
mod time_view_tests {
    use brain_core::nodes::{AssertionTime, AssertionTimeError, Zone};
    use brain_core::time::{RecurrenceRule, TimePrecision};

    use super::AssertionTimeView;

    fn repeating(value: Option<&str>) -> AssertionTime {
        AssertionTime::new(
            Some("on the first Monday of each month".into()),
            None,
            value.map(Into::into),
            TimePrecision::Unknown,
            Zone::Floating,
            false,
            None,
        )
        .unwrap()
        .with_rule(RecurrenceRule::parse("FREQ=MONTHLY;BYDAY=1MO").unwrap())
        .unwrap()
    }

    #[test]
    fn a_repeating_time_reads_back_with_its_rule_and_no_date() {
        let time = repeating(None);
        let view = AssertionTimeView::from(&time);
        assert_eq!(view.rule.as_deref(), Some("FREQ=MONTHLY;BYDAY=1MO"));
        assert_eq!(view.value, None);
        let mut bytes = Vec::new();
        ciborium::into_writer(&view, &mut bytes).unwrap();
        let decoded: AssertionTimeView = ciborium::from_reader(bytes.as_slice()).unwrap();
        assert_eq!(decoded.validate().unwrap(), time);
    }

    #[test]
    fn a_time_view_naming_a_date_and_a_rule_or_a_malformed_rule_is_refused() {
        let mut view = AssertionTimeView::from(&repeating(None));
        view.value = Some("2026-12-21".into());
        assert_eq!(
            view.validate().unwrap_err(),
            AssertionTimeError::RecurringPoint
        );
        let mut view = AssertionTimeView::from(&repeating(None));
        view.rule = Some("the first Monday of each month".into());
        assert_eq!(view.validate().unwrap_err(), AssertionTimeError::Rule);
        let view = AssertionTimeView::from(&repeating(Some("T09:30")));
        assert_eq!(view.validate().unwrap().value(), Some("T09:30"));
    }
}

#[cfg(test)]
mod modality_view_tests {
    use brain_core::nodes::Modality;
    use serde::{Deserialize, Serialize};

    use super::ModalityCodec;

    #[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
    struct Inspected(#[serde(with = "ModalityCodec")] Modality);

    #[test]
    fn an_asked_assertion_reads_back_on_inspect_as_asked() {
        let json = serde_json::to_value(Inspected(Modality::Asked)).unwrap();
        assert_eq!(json, serde_json::json!("asked"));
        let mut bytes = Vec::new();
        ciborium::into_writer(&Inspected(Modality::Asked), &mut bytes).unwrap();
        let decoded: Inspected = ciborium::from_reader(bytes.as_slice()).unwrap();
        assert_eq!(decoded, Inspected(Modality::Asked));
    }
}
