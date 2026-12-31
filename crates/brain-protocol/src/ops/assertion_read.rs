//! Assertion time, inspection and derivation receipt fragments.

use std::{fmt, marker::PhantomData};

use brain_core::ids::{EntityId, PredicateId};
use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason,
    AdmitFailure, AssertionId, AssertionRowRef, ComposeDisposition, ComposeFailure, ComposeReason,
    ComposeRefusal, DesignationFailure, DetectFailure, DowngradeReason, FactFieldPath, LinkFailure,
    Listed, OpenedRole, PlacementFailure, ReferentKeyKind, RefusalDetail, RefusedLink, RefusedRole,
    RefusedWords, RoleOpening, SchemaGenerationId,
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
use serde::{Deserialize, Deserializer, Serialize, Serializer};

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
        /// The referring roles decoded facts kept open, by ordinal and path:
        /// at most [`DERIVATION_RECEIPT_MAX_ROWS`] rows and their total.
        opened: ReceiptRows<OpenedRoleView>,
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

/// One referring role a decoded fact kept open: the compose row's ordinal,
/// where the role stands, its slot and reference label, the kind of key its
/// referent waits under (`null` when it is kept as its words), the key's
/// words else the role's words, and why placement could not place it. A key
/// always carries its words.
///
/// - Ops log "the standby generator tripped" →
///   `{"ordinal":0,"path":"facts[0].roles[0]","slot":"subject","label":"described",
///   "key":"description","words":"standby generator","cause":"no_identity"}`.
/// - Chat "They are so cute" → `{"ordinal":2,"path":"facts[2].roles[0]",
///   "slot":"subject","label":"pro_form","key":null,"words":"They","cause":"no_referent"}`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "OpenedRoleCodec", into = "OpenedRoleCodec")]
pub struct OpenedRoleView(pub OpenedRole);

impl ReceiptRows<OpenedRoleView> {
    /// The first `limit` opened roles the receipt lists, never more than
    /// [`DERIVATION_RECEIPT_MAX_ROWS`], with the total the receipt counted.
    pub fn opened(opened: &Listed<OpenedRole>, limit: usize) -> Self {
        let rows: Vec<_> = opened
            .iter()
            .take(limit.min(DERIVATION_RECEIPT_MAX_ROWS))
            .cloned()
            .map(OpenedRoleView)
            .collect();
        let returned = rows.len() as u32;
        Self {
            rows: BoundedRows(rows),
            total: opened.total(),
            returned,
        }
    }
}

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
    #[serde(rename = "provider")]
    Unavailable,
    InvalidOutput,
    LimitExceeded,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ComposeFailure", rename_all = "snake_case")]
enum ComposeFailureCodec {
    Deferred,
    Deadline,
    #[serde(rename = "provider")]
    ProviderRefused,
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
    Refused(
        #[serde(
            serialize_with = "serialize_refusal",
            deserialize_with = "deserialize_refusal"
        )]
        ComposeRefusal,
    ),
}

/// A rejected compose outcome on the wire: its reason, its path and what it
/// refused. `detail` is present exactly when the reason is
/// `invalid_reference`, and null otherwise.
///
/// - Clinical note "she objected", a role quoting words cited nowhere →
///   `{"reason":"invalid_reference","path":"facts[0].roles[0]","detail":
///   {"kind":"role","relation":"object","slot":"subject","label":"named",
///   "words":"Ilse Varga","cause":"uncited"}}`.
/// - Ticket quote missing → `{"reason":"quote_not_found","path":"facts[1].quote","detail":null}`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ComposeRefusalView {
    #[serde(with = "ComposeReasonCodec")]
    reason: ComposeReason,
    path: FactFieldPath,
    detail: Option<RefusalDetailView>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum RefusalDetailView {
    /// A referring role whose name or description cannot designate its
    /// referent.
    Role {
        #[serde(deserialize_with = "present")]
        relation: Option<RefusalWordsView>,
        #[serde(with = "StructuralSlotCodec")]
        slot: StructuralSlot,
        #[serde(with = "ReferenceLabelCodec")]
        label: ReferenceLabel,
        #[serde(deserialize_with = "present")]
        words: Option<RefusalWordsView>,
        #[serde(with = "DesignationFailureCodec")]
        cause: DesignationFailure,
    },
    /// A fact link naming no fact.
    Link {
        #[serde(deserialize_with = "present")]
        relation: Option<RefusalWordsView>,
        #[serde(with = "LinkFailureCodec")]
        cause: LinkFailure,
    },
}

/// A nullable field that must be present: `null` is absent, a missing field
/// is refused.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    Option::deserialize(deserializer)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenedRoleCodec {
    ordinal: u32,
    path: FactFieldPath,
    #[serde(with = "StructuralSlotCodec")]
    slot: StructuralSlot,
    #[serde(with = "ReferenceLabelCodec")]
    label: ReferenceLabel,
    #[serde(deserialize_with = "present")]
    key: Option<ReferentKeyView>,
    #[serde(deserialize_with = "present")]
    words: Option<RefusalWordsView>,
    #[serde(with = "PlacementFailureCodec")]
    cause: PlacementFailure,
}

/// The kind of key an open referent waits under.
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReferentKeyView {
    Name,
    Description,
}

impl From<ReferentKeyKind> for ReferentKeyView {
    fn from(kind: ReferentKeyKind) -> Self {
        match kind {
            ReferentKeyKind::Name => Self::Name,
            ReferentKeyKind::Description => Self::Description,
        }
    }
}

impl From<ReferentKeyView> for ReferentKeyKind {
    fn from(view: ReferentKeyView) -> Self {
        match view {
            ReferentKeyView::Name => Self::Name,
            ReferentKeyView::Description => Self::Description,
        }
    }
}

impl From<OpenedRoleView> for OpenedRoleCodec {
    fn from(OpenedRoleView(role): OpenedRoleView) -> Self {
        let opening = &role.opening;
        Self {
            ordinal: role.ordinal,
            path: opening.path(),
            slot: opening.slot(),
            label: opening.label(),
            key: opening.key().map(ReferentKeyView::from),
            words: refusal_words(opening.words()),
            cause: opening.cause(),
        }
    }
}

impl TryFrom<OpenedRoleCodec> for OpenedRoleView {
    type Error = &'static str;

    fn try_from(codec: OpenedRoleCodec) -> Result<Self, Self::Error> {
        if codec.key.is_some() && codec.words.is_none() {
            return Err("an opened role's key has no words");
        }
        Ok(Self(OpenedRole {
            ordinal: codec.ordinal,
            opening: RoleOpening::new(
                codec.path,
                codec.slot,
                codec.label,
                codec.key.map(ReferentKeyKind::from),
                codec.words.map(|RefusalWordsView(words)| words),
                codec.cause,
            ),
        }))
    }
}

/// Refusal words: trimmed, nonblank and at most 255 bytes; any other text is
/// refused, never repaired.
struct RefusalWordsView(RefusedWords);

impl Serialize for RefusalWordsView {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.as_str())
    }
}

impl<'de> Deserialize<'de> for RefusalWordsView {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = Box::<str>::deserialize(deserializer)?;
        RefusedWords::exact(&text).map(Self).ok_or_else(|| {
            de::Error::custom("refusal words are blank, untrimmed or longer than 255 bytes")
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ReferenceLabel", rename_all = "snake_case")]
enum ReferenceLabelCodec {
    Speaker,
    Addressee,
    Reader,
    SpeakerGroup,
    Narrator,
    Named,
    ProForm,
    Described,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "PlacementFailure", rename_all = "snake_case")]
enum PlacementFailureCodec {
    NoAgent,
    NoIdentity,
    Contradicted,
    NoReferent,
    NoMembers,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "DesignationFailure", rename_all = "snake_case")]
enum DesignationFailureCodec {
    Uncited,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "LinkFailure", rename_all = "snake_case")]
enum LinkFailureCodec {
    NoWindowFact,
    NoPriorFact,
}

fn refusal_words(words: Option<&RefusedWords>) -> Option<RefusalWordsView> {
    words.cloned().map(RefusalWordsView)
}

impl From<&RefusalDetail> for RefusalDetailView {
    fn from(detail: &RefusalDetail) -> Self {
        match detail {
            RefusalDetail::Role(role) => Self::Role {
                relation: refusal_words(role.relation()),
                slot: role.slot(),
                label: role.label(),
                words: refusal_words(role.words()),
                cause: role.cause(),
            },
            RefusalDetail::Link(link) => Self::Link {
                relation: refusal_words(link.relation()),
                cause: link.cause(),
            },
        }
    }
}

impl From<RefusalDetailView> for RefusalDetail {
    fn from(view: RefusalDetailView) -> Self {
        let words = |words: Option<RefusalWordsView>| words.map(|RefusalWordsView(words)| words);
        match view {
            RefusalDetailView::Role {
                relation,
                slot,
                label,
                words: spelled,
                cause,
            } => Self::Role(RefusedRole::new(
                words(relation),
                slot,
                label,
                words(spelled),
                cause,
            )),
            RefusalDetailView::Link { relation, cause } => {
                Self::Link(RefusedLink::new(words(relation), cause))
            }
        }
    }
}

fn serialize_refusal<S: Serializer>(
    refusal: &ComposeRefusal,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    ComposeRefusalView {
        reason: refusal.reason(),
        path: refusal.path(),
        detail: refusal.detail().map(RefusalDetailView::from),
    }
    .serialize(serializer)
}

/// A rejected compose outcome whose detail agrees with its reason; a detail
/// on another reason, or an `invalid_reference` without one, is refused.
fn deserialize_refusal<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<ComposeRefusal, D::Error> {
    let view = ComposeRefusalView::deserialize(deserializer)?;
    let refusal = match view.detail {
        Some(detail) if view.reason == ComposeReason::InvalidReference => {
            ComposeRefusal::unresolved(view.path, detail.into())
        }
        Some(_) => {
            return Err(de::Error::custom(
                "a refusal detail belongs only to invalid_reference",
            ))
        }
        None => ComposeRefusal::new(view.reason, view.path),
    };
    if !refusal.is_recorded() {
        return Err(de::Error::custom(
            "invalid_reference requires its refusal detail",
        ));
    }
    Ok(refusal)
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
    SelfRelation,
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
    AgentDesignationIgnored,
    TimeInvalidRecurrence,
    TimeRecurringPoint,
    SameAsMalformed,
    SameAsNoEntity,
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

#[cfg(test)]
mod refusal_view_tests {
    use brain_core::nodes::assertion_derivation::{
        ComposeDisposition, ComposeReason, ComposeRefusal, DesignationFailure, FactFieldPath,
        LinkFailure, Listed, OpenedRole, PlacementFailure, ReferentKeyKind, RefusalDetail,
        RefusedLink, RefusedRole, RefusedWords, RoleOpening, MAX_RECEIPT_LISTED_ROWS,
    };
    use brain_core::nodes::{ReferenceLabel, StructuralSlot};
    use serde::de::DeserializeOwned;
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};

    use super::{
        ComposeDispositionCodec, OpenedRoleView, ReceiptRows, DERIVATION_RECEIPT_MAX_ROWS,
    };

    #[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
    struct Outcome(#[serde(with = "ComposeDispositionCodec")] ComposeDisposition);

    fn refused(refusal: ComposeRefusal) -> Outcome {
        Outcome(ComposeDisposition::Refused(refusal))
    }

    fn undesignated(
        path: &str,
        relation: Option<&str>,
        slot: StructuralSlot,
        label: ReferenceLabel,
        words: Option<&str>,
        cause: DesignationFailure,
    ) -> Outcome {
        refused(ComposeRefusal::unresolved(
            path.parse().unwrap(),
            RefusalDetail::Role(RefusedRole::new(
                relation.and_then(RefusedWords::new),
                slot,
                label,
                words.and_then(RefusedWords::new),
                cause,
            )),
        ))
    }

    /// `value` on the wire as JSON, after checking it reads back whole from
    /// both JSON and CBOR.
    fn wire<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(value: &T) -> Value {
        let json = serde_json::to_value(value).unwrap();
        assert_eq!(&serde_json::from_value::<T>(json.clone()).unwrap(), value);
        let mut bytes = Vec::new();
        ciborium::into_writer(value, &mut bytes).unwrap();
        assert_eq!(
            &ciborium::from_reader::<T, _>(bytes.as_slice()).unwrap(),
            value
        );
        json
    }

    #[test]
    fn a_designation_refusal_names_its_relation_slot_label_words_and_cause_on_the_wire() {
        // Probate filing: a named role whose name and words are cited nowhere.
        let subject = undesignated(
            "facts[3].roles[0]",
            Some("object"),
            StructuralSlot::Subject,
            ReferenceLabel::Named,
            Some("Ilse Varga"),
            DesignationFailure::Uncited,
        );
        assert_eq!(
            wire(&subject),
            json!({"rejected": {
                "reason": "invalid_reference",
                "path": "facts[3].roles[0]",
                "detail": {
                    "kind": "role",
                    "relation": "object",
                    "slot": "subject",
                    "label": "named",
                    "words": "Ilse Varga",
                    "cause": "uncited",
                },
            }})
        );
        // Retail chat in French: a described object with non-ASCII words cited nowhere.
        let object = undesignated(
            "facts[0].roles[1]",
            Some("rembourser"),
            StructuralSlot::Object,
            ReferenceLabel::Described,
            Some("la cliente épuisée"),
            DesignationFailure::Uncited,
        );
        assert_eq!(
            wire(&object)["rejected"]["detail"]["words"],
            json!("la cliente épuisée")
        );
        // Infrastructure ticket: a qualifier with neither relation nor words.
        let qualifier = undesignated(
            "facts[2].roles[4]",
            None,
            StructuralSlot::Qualifiers,
            ReferenceLabel::Described,
            None,
            DesignationFailure::Uncited,
        );
        let json = wire(&qualifier);
        let detail = &json["rejected"]["detail"];
        assert_eq!(detail["relation"], Value::Null);
        assert_eq!(detail["words"], Value::Null);
        assert_eq!(detail["slot"], json!("qualifiers"));
        assert_eq!(detail["cause"], json!("uncited"));
        for cause in DesignationFailure::ALL {
            let name = cause.as_str();
            // Ops log "pump P-7 lost pressure".
            let outcome = undesignated(
                "facts[1].roles[2]",
                Some("lose"),
                StructuralSlot::Subject,
                ReferenceLabel::Described,
                Some("pump P-7"),
                cause,
            );
            assert_eq!(wire(&outcome)["rejected"]["detail"]["cause"], json!(name));
        }
    }

    #[test]
    fn a_link_refusal_and_a_refusal_without_detail_read_back_on_the_wire() {
        for (cause, name) in [
            (LinkFailure::NoWindowFact, "no_window_fact"),
            (LinkFailure::NoPriorFact, "no_prior_fact"),
        ] {
            let outcome = refused(ComposeRefusal::unresolved(
                "facts[1].links".parse().unwrap(),
                RefusalDetail::Link(RefusedLink::new(RefusedWords::new("appeal"), cause)),
            ));
            assert_eq!(
                wire(&outcome)["rejected"]["detail"],
                json!({"kind": "link", "relation": "appeal", "cause": name})
            );
        }
        let quote = refused(ComposeRefusal::new(
            ComposeReason::QuoteNotFound,
            "facts[1].quote".parse().unwrap(),
        ));
        assert_eq!(
            wire(&quote),
            json!({"rejected": {"reason": "quote_not_found", "path": "facts[1].quote", "detail": null}})
        );
    }

    #[test]
    fn a_refusal_detail_that_disagrees_with_its_reason_or_is_malformed_is_refused() {
        let role = json!({
            "kind": "role", "relation": "object", "slot": "subject",
            "label": "named", "words": "Ilse Varga", "cause": "uncited",
        });
        let read = |reason: &str, detail: Value| {
            serde_json::from_value::<Outcome>(json!({"rejected": {
                "reason": reason, "path": "facts[0].roles[0]", "detail": detail,
            }}))
        };
        assert!(read("invalid_reference", role.clone()).is_ok());
        assert!(read("invalid_reference", Value::Null).is_err());
        assert!(read("quote_not_found", role.clone()).is_err());
        let malformed = |field: &str, value: Value| {
            let mut detail = role.clone();
            detail[field] = value;
            read("invalid_reference", detail).is_err()
        };
        assert!(malformed("words", json!(" Ilse Varga")));
        assert!(malformed("words", json!("   ")));
        assert!(malformed("words", json!("x".repeat(256))));
        assert!(malformed("relation", json!("")));
        assert!(malformed("cause", json!("unknown")));
        // A designation the composer can canonicalize is never refused.
        for removed in [
            "blank",
            "named_without_name",
            "described_with_name",
            "undesignated",
        ] {
            assert!(malformed("cause", json!(removed)), "{removed}");
        }
        // A placement failure is an opening, never a refusal cause.
        assert!(malformed("cause", json!("no_referent")));
        assert!(malformed("slot", json!("nowhere")));
        assert!(malformed("label", json!("someone")));
        assert!(malformed("kind", json!("person")));
        assert!(malformed("extra", json!(1)));
        for field in ["cause", "relation", "words"] {
            let mut missing = role.clone();
            missing.as_object_mut().unwrap().remove(field);
            assert!(read("invalid_reference", missing).is_err(), "{field}");
        }
    }

    fn opened(
        ordinal: u32,
        path: &str,
        slot: StructuralSlot,
        label: ReferenceLabel,
        key: Option<ReferentKeyKind>,
        words: Option<&str>,
        cause: PlacementFailure,
    ) -> OpenedRoleView {
        let path: FactFieldPath = path.parse().unwrap();
        OpenedRoleView(OpenedRole {
            ordinal,
            opening: RoleOpening::new(
                path,
                slot,
                label,
                key,
                words.map(|words| RefusedWords::exact(words).unwrap()),
                cause,
            ),
        })
    }

    #[test]
    fn an_opened_role_names_its_key_kind_words_and_placement_cause_on_the_wire() {
        // Ops log "the standby generator tripped", no identity declared.
        let generator = opened(
            0,
            "facts[0].roles[0]",
            StructuralSlot::Subject,
            ReferenceLabel::Described,
            Some(ReferentKeyKind::Description),
            Some("standby generator"),
            PlacementFailure::NoIdentity,
        );
        assert_eq!(
            wire(&generator),
            json!({
                "ordinal": 0,
                "path": "facts[0].roles[0]",
                "slot": "subject",
                "label": "described",
                "key": "description",
                "words": "standby generator",
                "cause": "no_identity",
            })
        );
        // Lab note in German: a named nurse the context declares nowhere.
        let nurse = opened(
            3,
            "facts[3].roles[1]",
            StructuralSlot::Object,
            ReferenceLabel::Named,
            Some(ReferentKeyKind::Name),
            Some("Schwester Jürgensen"),
            PlacementFailure::Contradicted,
        );
        let json = wire(&nurse);
        assert_eq!(json["key"], json!("name"));
        assert_eq!(json["words"], json!("Schwester Jürgensen"));
        // Chat "They are so cute", kept as its words; and a role with no words.
        let they = opened(
            2,
            "facts[2].roles[0]",
            StructuralSlot::Subject,
            ReferenceLabel::ProForm,
            None,
            Some("They"),
            PlacementFailure::NoReferent,
        );
        assert_eq!(wire(&they)["key"], Value::Null);
        let wordless = opened(
            1,
            "facts[1].roles[2]",
            StructuralSlot::Participant,
            ReferenceLabel::ProForm,
            None,
            None,
            PlacementFailure::NoMembers,
        );
        let json = wire(&wordless);
        assert_eq!((&json["key"], &json["words"]), (&Value::Null, &Value::Null));
        for (cause, name) in [
            (PlacementFailure::NoAgent, "no_agent"),
            (PlacementFailure::NoIdentity, "no_identity"),
            (PlacementFailure::Contradicted, "contradicted"),
            (PlacementFailure::NoReferent, "no_referent"),
            (PlacementFailure::NoMembers, "no_members"),
        ] {
            let row = opened(
                0,
                "facts[0].roles[1]",
                StructuralSlot::Recipient,
                ReferenceLabel::Described,
                Some(ReferentKeyKind::Description),
                Some("presiding judge"),
                cause,
            );
            assert_eq!(wire(&row)["cause"], json!(name));
        }
    }

    #[test]
    fn a_malformed_opened_role_is_refused_on_the_wire() {
        let row = json!({
            "ordinal": 0, "path": "facts[0].roles[0]", "slot": "subject",
            "label": "described", "key": "description", "words": "standby generator",
            "cause": "no_identity",
        });
        assert!(serde_json::from_value::<OpenedRoleView>(row.clone()).is_ok());
        let malformed = |field: &str, value: Value| {
            let mut bad = row.clone();
            bad[field] = value;
            serde_json::from_value::<OpenedRoleView>(bad).is_err()
        };
        // A key with no words.
        assert!(malformed("words", Value::Null));
        assert!(malformed("words", json!(" standby generator")));
        assert!(malformed("words", json!("")));
        assert!(malformed("key", json!("words")));
        assert!(malformed("cause", json!("uncited")));
        assert!(malformed("path", json!("facts[0].nowhere")));
        assert!(malformed("label", json!("someone")));
        assert!(malformed("extra", json!(true)));
        for field in ["key", "words", "cause", "ordinal", "path"] {
            let mut missing = row.clone();
            missing.as_object_mut().unwrap().remove(field);
            assert!(
                serde_json::from_value::<OpenedRoleView>(missing).is_err(),
                "{field}"
            );
        }
    }

    #[test]
    fn opened_rows_keep_their_total_and_at_most_the_receipt_row_limit() {
        let roles: Vec<OpenedRole> = (0..4097)
            .map(|ordinal| {
                opened(
                    ordinal,
                    "facts[0].roles[0]",
                    StructuralSlot::Subject,
                    ReferenceLabel::ProForm,
                    None,
                    Some("She"),
                    PlacementFailure::NoReferent,
                )
                .0
            })
            .collect();
        let listed = Listed::keep(roles.clone(), "opened roles").unwrap();
        let all = ReceiptRows::<OpenedRoleView>::opened(&listed, usize::MAX);
        // The receipt lists at most its listed-row bound, and the view returns
        // at most its own row limit of those.
        let returned = MAX_RECEIPT_LISTED_ROWS.min(DERIVATION_RECEIPT_MAX_ROWS);
        assert_eq!(listed.len(), MAX_RECEIPT_LISTED_ROWS);
        assert_eq!(all.rows().len(), returned);
        assert_eq!(all.total(), roles.len() as u32);
        assert_eq!(all.returned(), returned as u32);
        let two = ReceiptRows::<OpenedRoleView>::opened(&listed, 2);
        assert_eq!(two.rows().len(), 2);
        assert_eq!(two.rows()[1].0, roles[1]);
        let none = ReceiptRows::<OpenedRoleView>::opened(&Listed::default(), 8);
        assert_eq!((none.total(), none.returned()), (0, 0));
        wire(&all);
    }
}
